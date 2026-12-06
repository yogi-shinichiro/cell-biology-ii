"""Scrollable/zoomable exact-frame polyline editor for the local Tk app."""
import math
import queue
import threading
import json
from pathlib import Path
from copy import deepcopy
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from manual_traces import delete_trace, load_traces, polyline_length, record_segments, save_segments, segments_length


class TraceEditor:
    def __init__(self, parent, video, roi, trace_file, targets, initial_index=0, on_saved=None, polarity="bright", roi_polygon=None,learning_model=None,candidates_file=None,analysis_interval="5"):
        self.video, self.roi, self.trace_file = video, roi, trace_file
        self.on_saved = on_saved
        self.polarity = polarity
        self.roi_polygon = deepcopy(roi_polygon)
        self.learning_model=learning_model
        self.analysis_candidates={}
        if candidates_file and Path(candidates_file).exists():
            from manual_traces import video_identity
            candidates=json.loads(Path(candidates_file).read_text(encoding='utf-8'))
            if candidates.get('version')!=1 or candidates.get('video')!=video_identity(video):
                raise ValueError('解析候補と動画が一致しません。')
            self.analysis_candidates=candidates.get('frames',{})
        self.cap = cv2.VideoCapture(str(video))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.fps <= 0 or self.count < 1:
            self.cap.release()
            raise ValueError("動画を読み込めません。")
        self.window = tk.Toplevel(parent)
        self.window.title("手動補正 v7：AI下書き・保存・次の画像へ")
        sw, sh = parent.winfo_screenwidth(), parent.winfo_screenheight()
        self.window.geometry(f"{min(1050, sw-70)}x{min(800, sh-90)}+30+30")
        self.window.minsize(550, 420)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.dirty, self.segments, self.history = False, [[]], []
        self.assistance=None;self.ai_busy=False;self.ai_events=queue.Queue()
        self.auto_save_next=None
        self.active_segment = 0
        self.drag_index, self.index, self.photo = None, None, None
        self.full_frame = False
        self.time_var, self.target_var, self.status = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.step_seconds = tk.StringVar(value=str(analysis_interval))
        self.line_var = tk.StringVar()
        self.show_auto = tk.BooleanVar(value=False)
        top = ttk.Frame(self.window, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="画像を選ぶ：").pack(side="left")
        names = {}
        for label, index in targets:
            names.setdefault(index, []).append(label)
        saved = load_traces(trace_file, video)
        for index in map(int, saved['frames']):
            names.setdefault(index, []).append("保存済み補正")
        for index in map(int,self.analysis_candidates):names.setdefault(index,[]).append('解析の自動候補')
        self.targets = {f"{' / '.join(labels)}（{index/self.fps:.6f}秒）": index
                        for index, labels in sorted(names.items())}
        self.combo = ttk.Combobox(top, textvariable=self.target_var, values=list(self.targets), state="readonly", width=58)
        self.combo.pack(side="left", fill="x", expand=True)
        self.combo.bind("<<ComboboxSelected>>", lambda event: self.load_index(self.targets[self.target_var.get()]))
        times = ttk.Frame(self.window, padding=(6, 0))
        times.pack(fill="x")
        ttk.Label(times, text="任意の動画時刻（秒）：").pack(side="left")
        ttk.Entry(times, textvariable=self.time_var, width=12).pack(side="left")
        ttk.Button(times, text="この時刻へ", command=self.load_time).pack(side="left", padx=4)
        ttk.Button(times, text="次の解析時刻", command=self.next_target).pack(side='left',padx=4)
        navigation = ttk.Frame(self.window, padding=(6, 4, 6, 0))
        navigation.pack(fill="x")
        ttk.Label(navigation, text="移動間隔（秒）：").pack(side="left")
        ttk.Entry(navigation, textvariable=self.step_seconds, width=10).pack(side="left")
        ttk.Button(navigation, text="指定秒数前へ", command=lambda: self.move_seconds(-1)).pack(side="left", padx=4)
        ttk.Button(navigation, text="指定秒数後へ", command=lambda: self.move_seconds(1)).pack(side="left")
        ttk.Label(navigation, text="初期値は解析間隔と同じ").pack(side="left", padx=6)
        tools = ttk.Frame(self.window, padding=6)
        tools.pack(fill="x")
        for label, callback in [("1つ戻す", self.undo), ("末尾の点を削除", self.delete_last_point), ("全消去", self.clear),
                                ("全体／枠内表示", self.toggle_crop),
                                ("＋拡大", lambda: self.zoom(1.25)), ("－縮小", lambda: self.zoom(0.8))]:
            ttk.Button(tools, text=label, command=callback).pack(side="left", padx=2)
        lines = ttk.Frame(self.window, padding=(6, 0, 6, 6))
        lines.pack(fill="x")
        self.line_combo = ttk.Combobox(lines, textvariable=self.line_var, state="readonly", width=22)
        self.line_combo.pack(side="left", padx=2)
        self.line_combo.bind("<<ComboboxSelected>>", self.select_line)
        ttk.Button(lines, text="線を区切って次の場所へ", command=self.new_segment).pack(side="left", padx=2)
        ttk.Button(lines, text="この線を削除", command=self.delete_segment).pack(side="left", padx=2)
        automatic = ttk.Frame(self.window, padding=(6, 0, 6, 6))
        automatic.pack(fill="x")
        ttk.Checkbutton(automatic, text="水色の自動線を表示（参考）", variable=self.show_auto,
                        command=self.render).pack(side="left")
        ttk.Button(automatic, text="水色を選択解除", command=self.hide_automatic).pack(side="left", padx=6)
        self.ai_button=ttk.Button(automatic,text='案内点からAI下書き',command=self.make_ai_draft)
        self.ai_button.pack(side='left',padx=4)
        ttk.Button(automatic,text='保存済み補正からAI下書き',command=self.draft_from_saved).pack(side='left',padx=4)
        actions = ttk.Frame(self.window, padding=(6, 0, 6, 6))
        actions.pack(fill="x")
        self.save_button=ttk.Button(actions, text="このフレームの補正を保存", command=self.save)
        self.save_button.pack(side="left", padx=3)
        ttk.Button(actions, text="保存済み補正からAI → 自動保存 → 次へ", command=self.draft_save_next).pack(side="left", padx=3)
        ttk.Button(actions, text="保存済み補正を解除", command=self.remove_saved).pack(side="left", padx=3)
        ttk.Button(actions, text="閉じる", command=self.close).pack(side="right")
        ttk.Label(self.window, text="1か所を描いたら「線を区切って次の場所へ」。離れた線の間はつながず、赤線の長さだけを合計します。\n"
                  "修正する線は左の一覧で選べます。点はドラッグで移動。測る部分はすべて赤線で指定し、水色は長さに含めません。\n"
                  "端と曲がりに2点以上置き「案内点からAI下書き」で線の候補を作れます。誤った線や見えない部分もつながるため、必ず直してから保存してください。\n"
                  "ホイールで拡大縮小、中央ボタンを押しながら移動。保存後に元の画面で再計算してください。",
                  wraplength=min(950, sw-120), padding=(6, 2)).pack(fill="x")
        ttk.Label(self.window, textvariable=self.status, padding=6, wraplength=min(950, sw-120)).pack(fill="x")
        view = ttk.Frame(self.window)
        view.pack(fill="both", expand=True)
        view.rowconfigure(0, weight=1)
        view.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(view, bg="#333333", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(view, orient="vertical", command=self.canvas.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(view, orient="horizontal", command=self.canvas.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", lambda event: setattr(self, "drag_index", None))
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<ButtonPress-2>", lambda event: self.canvas.scan_mark(event.x, event.y))
        self.canvas.bind("<B2-Motion>", lambda event: self.canvas.scan_dragto(event.x, event.y, gain=1))
        self.load_index(initial_index)

    @property
    def points(self):
        return self.segments[self.active_segment]

    @points.setter
    def points(self, value):
        self.segments[self.active_segment] = value

    def remember(self):
        self.history.append((deepcopy(self.segments), self.active_segment,deepcopy(self.assistance)))

    def select_line(self, event=None):
        if self.ai_busy:return
        index = self.line_combo.current()
        if index >= 0:
            self.active_segment = index
            self.drag_index = None
            self.draw_points()

    def new_segment(self):
        if self.ai_busy:return
        if not self.points:
            return
        if len(self.points) < 2:
            messagebox.showinfo("線を確認", "今の線に2点以上指定するか、「この線を削除」を押してください。", parent=self.window)
            return
        self.remember()
        self.segments.append([])
        self.active_segment = len(self.segments)-1
        self.drag_index, self.dirty = None, True
        self.draw_points()

    def delete_segment(self):
        if self.ai_busy:return
        self.remember()
        self.segments.pop(self.active_segment)
        if not self.segments:
            self.segments = [[]]
        self.active_segment = min(self.active_segment, len(self.segments)-1)
        self.drag_index, self.dirty = None, True
        self.draw_points()

    def delete_last_point(self):
        if self.ai_busy:return
        if self.points:
            self.remember()
            self.points.pop()
            self.drag_index, self.dirty = None, True
            self.draw_points()

    def hide_automatic(self):
        self.show_auto.set(False)
        self.render()

    def load_time(self):
        try:
            seconds = float(self.time_var.get())
            if not math.isfinite(seconds) or not 0 <= seconds <= (self.count-1)/self.fps:
                raise ValueError()
            self.load_index(round(seconds*self.fps))
        except ValueError:
            messagebox.showerror("時刻を確認", "動画内の時刻を秒で入力してください。", parent=self.window)

    def move_seconds(self, direction):
        try:
            seconds = float(self.step_seconds.get())
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError()
            offset = round(seconds*self.fps)
            if offset < 1:
                raise ValueError()
        except ValueError:
            messagebox.showerror("移動間隔を確認", f"1フレーム（約{1/self.fps:.4f}秒）以上の秒数を入力してください。", parent=self.window)
            return
        self.load_index(max(0, min(self.count-1, self.index + direction*offset)))

    def can_leave(self):
        if self.ai_busy:
            self.status.set('AI下書きを計算中です。完了までお待ちください。')
            return False
        if not self.dirty:
            return True
        prompt='表示中はAIの未確認候補です。赤線が実際の糸全体に沿うことを確認して保存しますか？' if self.assistance else '今のフレームの補正を保存しますか？'
        answer = messagebox.askyesnocancel("未保存の補正", prompt, parent=self.window)
        if answer is None:
            return False
        return self.save() if answer else True

    def load_index(self, index):
        if not self.can_leave():
            return
        index = int(index)
        if not 0 <= index < self.count:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok:
            messagebox.showerror("読込エラー", "フレームを読み込めません。", parent=self.window)
            return
        self.index, self.frame = index, frame
        self.height, self.width = frame.shape[:2]
        data = load_traces(self.trace_file, self.video)
        record = data['frames'].get(str(index))
        self.assistance=deepcopy(record.get('assistance')) if record else None
        self.segments = record_segments(record, self.width, self.height) if record else [[]]
        self.active_segment = 0
        self.history, self.dirty, self.drag_index = [], False, None
        candidate=self.analysis_candidates.get(str(index)) if not record else None
        if candidate and candidate.get('segments'):
            if (candidate.get('width'),candidate.get('height'))!=(self.width,self.height):raise ValueError('解析候補の画像サイズが一致しません。')
            self.segments=record_segments(candidate,self.width,self.height)
            self.assistance={'algorithm':'analysis_reference_guided_candidate','reference_frame':candidate.get('reference_frame'),
                             'reference_video_time_s':candidate.get('reference_time_s',candidate.get('reference_frame',0)/self.fps),
                             'detection_status':candidate.get('final_status',candidate.get('detection_status')),
                             'requires_human_review':True,'accepted_automatically':False}
            self.dirty=True
        self.time_var.set(f"{index/self.fps:.6f}")
        self.target_var.set(next((label for label, i in self.targets.items() if i == index),
                                 f"フレーム {index}（{index/self.fps:.6f}秒）"))
        # Show an automatic candidate in cyan; never silently adopt it as manual.
        self.reference_image = frame.copy()
        if self.roi and not candidate:
            from actomyosin_analyzer import segment
            from types import SimpleNamespace
            args = SimpleNamespace(background_size=31, polarity=getattr(self, "polarity", "bright"), threshold=None,
                                   min_area=30, max_move_px=80, ambiguity_px=10, max_spur_length=12, max_hole_area=36,
                                   roi_polygon=self.roi_polygon,learning_model=self.learning_model,model_threshold=None,video=str(self.video))
            _, _, skel, _, _, _ = segment(frame, self.roi, args, None)
            x, y, w, h = self.roi
            self.reference_image[y:y+h, x:x+w][skel] = (255, 255, 0)
        self.set_region()

    def set_region(self):
        if self.full_frame or self.roi is None:
            self.region = (0, 0, self.width, self.height)
        else:
            self.region = self.roi
        _, _, w, h = self.region
        self.scale = min(2.5, (self.window.winfo_screenwidth()-130)/w,
                         max(200, self.window.winfo_screenheight()-400)/h)
        self.render()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def render(self):
        x, y, w, h = self.region
        source = self.reference_image if self.show_auto.get() else self.frame
        image = Image.fromarray(cv2.cvtColor(source[y:y+h, x:x+w], cv2.COLOR_BGR2RGB))
        dw, dh = max(1, round(w*self.scale)), max(1, round(h*self.scale))
        self.sx, self.sy = dw/w, dh/h
        self.photo = ImageTk.PhotoImage(image.resize((dw, dh)))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, dw, dh))
        if self.roi_polygon:
            coords=[v for px,py in self.roi_polygon for v in ((px-x)*self.sx,(py-y)*self.sy)]
            self.canvas.create_polygon(*coords,fill="",outline="lime",width=2)
        self.draw_points()

    def draw_points(self):
        self.canvas.delete("trace")
        x, y, _, _ = self.region
        for number, points in enumerate(self.segments):
            coords = [value for px, py in points for value in ((px-x)*self.sx, (py-y)*self.sy)]
            active = number == self.active_segment
            if len(points) >= 2:
                self.canvas.create_line(*coords, fill="red" if active else "#cc3333", width=2,
                                        tags=("trace", "segment_line"))
            for i in range(0, len(coords), 2):
                px, py = coords[i:i+2]
                self.canvas.create_oval(px-3, py-3, px+3, py+3, fill="red",
                                        outline="white" if active else "#aaaaaa", tags="trace")
            if coords:
                self.canvas.create_text(coords[0]+8, coords[1]-8, text=str(number+1), fill="white", tags="trace")
        labels = [f"線{i+1}：{polyline_length(p):.1f}px（{len(p)}点）" for i, p in enumerate(self.segments)]
        self.line_combo.configure(values=labels)
        self.line_combo.current(self.active_segment)
        has_points = any(self.segments)
        marker = "未保存" if self.dirty else "保存済み" if has_points else "手動の点なし"
        count = sum(len(p) for p in self.segments)
        self.status.set(f"フレーム {self.index} ／ {self.index/self.fps:.6f}秒 ／ {count}点 ／ "
                        f"赤線の合計 {segments_length(self.segments):.2f} px（線間の距離は含めない）／ {marker}")
        if self.assistance and self.dirty:
            self.status.set(self.status.get()+' ／ AI下書き・未確認。端点と途中が実際の糸に沿うか確認してから保存してください。')
        elif self.assistance and self.assistance.get('saved_automatically') and not self.assistance.get('reviewed_on_save'):
            self.status.set(self.status.get()+' ／ AI自動保存・未確認')
        self.save_button.config(text='赤線を確認して保存（AI下書き）' if self.assistance and self.dirty else 'このフレームの補正を保存')

    def event_point(self, event):
        x, y, w, h = self.region
        px = self.canvas.canvasx(event.x)/self.sx+x
        py = self.canvas.canvasy(event.y)/self.sy+y
        if not x <= px <= min(x+w-1, self.width-1) or not y <= py <= min(y+h-1, self.height-1):
            return None
        return [px, py]

    def press(self, event):
        if self.ai_busy:return
        point = self.event_point(event)
        if point is None:
            return
        nearest = min(range(len(self.points)), key=lambda i: math.hypot(
            (self.points[i][0]-point[0])*self.sx, (self.points[i][1]-point[1])*self.sy), default=None)
        self.remember()
        if not (getattr(event, "state", 0) & 1) and nearest is not None and math.hypot((self.points[nearest][0]-point[0])*self.sx,
                                              (self.points[nearest][1]-point[1])*self.sy) <= 8:
            self.drag_index = nearest
        else:
            self.points.append(point)
        self.dirty = True
        self.draw_points()

    def drag(self, event):
        if self.ai_busy:return
        point = self.event_point(event)
        if self.drag_index is not None and point is not None:
            self.points[self.drag_index] = point
            self.dirty = True
            self.draw_points()

    def undo(self):
        if self.ai_busy:return
        if self.history:
            self.segments, self.active_segment,self.assistance = self.history.pop()
            self.drag_index = None
            self.dirty = True
            self.draw_points()

    def clear(self):
        if self.ai_busy:return
        self.remember()
        self.assistance=None
        self.segments, self.active_segment, self.drag_index, self.dirty = [[]], 0, None, True
        self.draw_points()

    def zoom(self, factor):
        self.scale = min(8, max(0.15, self.scale*factor))
        self.render()

    def wheel(self, event):
        if event.delta:
            self.zoom(1.2 if event.delta > 0 else 1/1.2)
        return "break"

    def toggle_crop(self):
        self.full_frame = not self.full_frame
        self.set_region()

    def save(self, auto_generated=False):
        if self.ai_busy:return False
        try:
            assistance=deepcopy(self.assistance)
            if auto_generated:
                assistance=dict(assistance or {},saved_automatically=True,reviewed_on_save=False,requires_human_review=True)
            data = save_segments(self.trace_file, self.video, self.index, self.segments, self.width, self.height, self.fps,
                source='ai_auto_saved' if auto_generated else 'ai_assisted_reviewed' if assistance else 'manual_drawn',assistance=assistance)
        except (ValueError, OSError) as exc:
            messagebox.showerror("補正を保存できません", str(exc), parent=self.window)
            return False
        self.segments = record_segments(data['frames'][str(self.index)], self.width, self.height)
        self.assistance=deepcopy(data['frames'][str(self.index)].get('assistance'))
        self.active_segment = min(self.active_segment, len(self.segments)-1)
        self.dirty = False
        self.draw_points()
        if self.on_saved:
            self.on_saved(self.index)
        return True

    def remove_saved(self):
        if self.ai_busy:return
        if messagebox.askyesno("補正を解除", "このフレームの保存済み補正を解除し、自動検出に戻しますか？", parent=self.window):
            delete_trace(self.trace_file, self.video, self.index)
            self.dirty = False
            self.load_index(self.index)
            if self.on_saved:
                self.on_saved(self.index)

    def close(self):
        if self.can_leave():
            self.cap.release()
            self.window.destroy()

    def next_target(self):
        indices=sorted(set(self.targets.values()))
        index=next((i for i in indices if i>self.index),None)
        if index is not None:self.load_index(index)

    def make_ai_draft(self):
        if self.ai_busy:return
        if self.roi is None or len(self.points)<2:
            messagebox.showinfo('案内点を指定','糸の両端と曲がりに、順番に2点以上置いてください。',parent=self.window)
            return
        self.ai_busy=True;self.ai_button.config(state='disabled')
        self.status.set('AI下書きを計算中です。候補は自動保存しません。')
        frame=self.frame.copy();guides=deepcopy(self.points);reference=deepcopy(self.assistance)
        roi=self.roi;polygon=deepcopy(self.roi_polygon);model=self.learning_model;polarity=self.polarity
        def worker():
            try:
                from guided_trace import draft_path
                points,metadata=draft_path(frame,roi,guides,model,polarity,polygon)
                if reference and reference.get('reference_frame') is not None:
                    metadata['reference_frame']=reference['reference_frame']
                    metadata['reference_video_time_s']=reference['reference_video_time_s']
                self.ai_events.put((True,(points,metadata)))
            except Exception as exc:self.ai_events.put((False,str(exc)))
        threading.Thread(target=worker,daemon=True).start()
        self.window.after(100,self.poll_ai_draft)

    def poll_ai_draft(self):
        try:ok,value=self.ai_events.get_nowait()
        except queue.Empty:
            self.window.after(100,self.poll_ai_draft);return
        self.ai_busy=False;self.ai_button.config(state='normal')
        if not ok:
            self.auto_save_next=None
            if self.assistance and self.assistance.get('algorithm')=='nearest_confirmed_trace_guidance' and self.history:
                self.segments,self.active_segment,self.assistance=self.history.pop()
                self.dirty=any(self.segments);self.draw_points()
            self.status.set('AI下書きを作れませんでした。案内点を調整してください。')
            messagebox.showerror('AI下書き',value,parent=self.window);return
        points,metadata=value;self.remember();self.points=points
        self.assistance=metadata;self.dirty=True;self.drag_index=None
        self.draw_points()

        pending=self.auto_save_next;self.auto_save_next=None
        if pending is not None:
            if self.save(auto_generated=True):
                if pending!=self.index:self.load_index(pending)
                else:self.status.set(self.status.get()+' ／ 動画の最後まで保存しました。')

    def draft_save_next(self):
        """One explicit click drafts and saves this frame, then advances once."""
        if self.ai_busy:return
        try:
            seconds=float(self.step_seconds.get());offset=round(seconds*self.fps)
            if not math.isfinite(seconds) or seconds<=0 or offset<1:raise ValueError()
        except (ValueError,OverflowError):
            messagebox.showerror('移動間隔を確認','移動間隔に1フレーム以上の秒数を入力してください。',parent=self.window);return
        self.auto_save_next=min(self.count-1,self.index+offset)
        try:
            if not self.draft_from_saved():self.auto_save_next=None
        except Exception:
            self.auto_save_next=None;raise

    def draft_from_saved(self):
        if self.ai_busy:return
        if any(self.segments):
            messagebox.showinfo('赤線を保護','この時刻には赤線があります。未補正の時刻に移動して使用してください。',parent=self.window)
            return
        data=load_traces(self.trace_file,self.video)
        candidates=sorted((abs(int(k)-self.index),int(k),v) for k,v in data['frames'].items() if int(k)!=self.index)
        if not candidates:
            messagebox.showinfo('先に補正を保存','まず数時刻の糸をなぞり、正しいことを確認して保存してください。',parent=self.window)
            return
        _,index,record=candidates[0];lines=record_segments(record,self.width,self.height)
        if len(lines)!=1:
            messagebox.showinfo('複数の線','近い時刻の補正に複数の線があります。対応する糸の両端と曲がりを指定し、線ごとに「案内点からAI下書き」を使用してください。',parent=self.window)
            return
        import numpy as np
        p=np.array(lines[0],float);distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        keep=np.r_[True,np.diff(distance)>1e-8];p=p[keep];distance=distance[keep]
        if len(p)<2:return
        steps=np.linspace(0,distance[-1],min(40,max(2,int(distance[-1]/25)+2)))
        guides=np.column_stack([np.interp(steps,distance,p[:,0]),np.interp(steps,distance,p[:,1])]).tolist()
        self.remember();self.points=guides;self.dirty=True
        self.assistance={'algorithm':'nearest_confirmed_trace_guidance','reference_frame':index,
                         'reference_video_time_s':index/self.fps,'requires_human_review':True,'accepted_automatically':False}
        self.draw_points();self.make_ai_draft()
        return self.ai_busy
