"""Windows local launcher. Run with Python 3.10+; select ROI by dragging."""
import os
import math
import csv
import json
from collections import Counter
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from types import SimpleNamespace
from output_naming import make_output_directory, result_file, has_result_file

ROOT = Path(__file__).resolve().parent
DEPS = ROOT / "tmp" / "python_deps"
if DEPS.is_dir():
    sys.path.insert(0, str(DEPS))

try:
    import cv2
    from PIL import Image, ImageTk
except ImportError as exc:
    messagebox.showerror("ライブラリがありません", f"{exc}\n必要なライブラリをインストールしてください。")
    raise SystemExit(1)


def result_message(output):
    """Distinguish process completion from successful measurements."""
    if not has_result_file(output,'actomyosin_results.csv') and not has_result_file(output,'addition_summary.csv') and has_result_file(output,'area_density_results.csv'):
        with result_file(output,'area_density_results.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        outlines=sum(r['area_source']=='manual_outline' for r in rows)
        return True,f"面積・濃さの処理終了：{len(rows)}時点、手動の面積輪郭{outlines}時点。\n固定範囲の信号は検出・追跡に依存せず測定しています。\nchecksのarea_overlayで糸・背景・固定範囲に器具や反射が混ざっていないか確認してください。"
    if not has_result_file(output, "actomyosin_results.csv") and has_result_file(output, "addition_summary.csv"):
        with result_file(output, "addition_summary.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        messages = ["動画の最初のフレーム（0秒）を基準にした収縮率"]
        valid = 0
        for row in rows:
            label = (f"添加 {float(row['addition_time_requested_s']):g} 秒の直前" if row["phase"] == "before_addition"
                     else "動画の最後")
            if row["status"] == "ok" and row["contraction_from_start_percent"]:
                valid += 1
                messages.append(f"{label}（測定 {float(row['video_time_s']):.3f}秒）："
                                f"{float(row['contraction_from_start_percent']):.2f} %"
                                + ("（手動補正）" if row.get("measurement_method") == "manual_polyline" else ""))
            else:
                messages.append(f"{label}：測定不可（{row['status']}）")
        messages.append("addition_checks内の赤線を確認してください。負の値は見かけの伸長です。")
        return valid == len(rows) and bool(rows), "\n".join(messages)
    with result_file(output, "actomyosin_results.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    valid = sum(row.get("status") == "ok" and bool(row.get("length_px")) for row in rows)
    guided=[r for r in rows if r.get('measurement_method')=='reference_guided_automatic']
    guided_note=''
    if guided:
        accepted=sum(r.get('status')=='ok' for r in guided)
        made=sum(bool(json.loads(r.get('detected_segments_json') or '[]')) for r in guided)
        guided_note=f' 保存済み補正を参照した自動検出：{len(guided)}時点を処理、線の候補{made}、測定採用{accepted}、要確認{made-accepted}、候補なし{len(guided)-made}時点。「解析の候補を確認・修正」から候補を開けます。'
    if valid == 0:
        reasons = Counter(row.get("status") for row in rows)
        detail = ("抽出対象が測定範囲の端に接触しています。シャーレの反射を範囲から外し、糸の両端には余白を残してください。"
                  if reasons.get("touches_roi_border") else
                  "糸を正しく検出できていません。checksの画像と測定範囲を確認してください。")
        if any(str(reason).startswith('visibility_') for reason in reasons):
            detail = '糸の見えにくさ・追跡・検出の不確かさにより、長さを空欄にしました。明るさの差の設定、糸の周囲の余白、検出画像を確認してください。'
        return False, f"処理は終了しましたが、有効な測定は0/{len(rows)}時点です。収縮率は求められていません。\n{detail}\n見えにくさのCSV・グラフは別に保存されています。追跡できない時点はそちらも空欄です。"+guided_note
    if not rows[0].get("baseline_length_px"):
        return False, (f"長さの測定は{valid}/{len(rows)}時点で成功しましたが、基準フレームの検出に失敗したため、"
                       "収縮率は求められていません。基準時刻・範囲・検出画像を確認してください。"+guided_note)
    near = sum(row.get("near_roi_border") == "True" for row in rows)
    warning = f" 範囲の端まで8px以内の時点が{near}件あります。" if near else ""
    manual = sum(row.get("measurement_method") == "manual_polyline" for row in rows)
    warning+=guided_note
    visibility_missing = sum(str(row.get('status', '')).startswith('visibility_') for row in rows)
    if visibility_missing:
        warning += f' 見えにくさ・追跡などの判定で{visibility_missing}時点の自動測定を空欄にしました。'
    return True, (f"処理終了：{valid}/{len(rows)}時点が測定できました（手動補正{manual}時点）。"
                  "収縮と見えにくさは別々のCSV・グラフに保存しています。"
                  "checks内の赤い中心線が糸全体に沿っているか、全時点で確認してください。" + warning)


class App:
    def __init__(self, window):
        self.window = window
        window.title("アクトミオシン糸の解析 v10 — 補正画像の模様も照合して自動検出")
        screen_w, screen_h = window.winfo_screenwidth(), window.winfo_screenheight()
        window.geometry(f"{min(760, screen_w-60)}x{min(760, screen_h-90)}+20+20")
        window.minsize(480, 350)
        self.preview_height = min(420, max(220, screen_h-400))
        self.video = None
        self.roi = None
        self.roi_polygon = None
        self.frame = None
        self.drag = None
        self.rectangle = None
        self.process = None
        self.job_mode = "series"
        self.output = None
        self.events = queue.Queue()
        self.preview_sec = tk.StringVar(value="0")
        self.baseline = tk.StringVar()
        self.atp = tk.StringVar()
        self.interval = tk.StringVar(value="5")
        self.polarity = tk.StringVar(value="bright")
        self.addition_times = tk.StringVar()
        self.learning_model = tk.StringVar()
        self.learning_quality = tk.StringVar()
        self.area_status=tk.StringVar(value='面積の輪郭と背景は別に指定します。中心線だけでは糸の面積は測れません。')
        self.visibility_min_contrast = tk.StringVar(value='3')
        self.use_learning_model = tk.BooleanVar(value=False)
        self.use_reference_detection=tk.BooleanVar(value=True)
        self.learning_loading=False
        self.learning_events=queue.Queue()
        self.manual_learning_events=queue.Queue();self.manual_learning_busy=False
        self.status = tk.StringVar(value="動画を選択してください。動画は外部に送信しません。")
        self.roi_text = tk.StringVar(value="画像上でドラッグして、糸1本を囲んでください。")
        # Keep every control reachable even with Windows display scaling.
        shell = ttk.Frame(window)
        shell.pack(fill="both", expand=True)
        self.viewport = tk.Canvas(shell, highlightthickness=0)
        scrollbar = ttk.Scrollbar(shell, orient="vertical", command=self.viewport.yview)
        scrollbar.pack(side="right", fill="y")
        self.viewport.pack(side="left", fill="both", expand=True)
        self.viewport.configure(yscrollcommand=scrollbar.set)
        panel = ttk.Frame(self.viewport, padding=10)
        content = self.viewport.create_window(0, 0, anchor="nw", window=panel)
        panel.bind("<Configure>", lambda event: self.viewport.configure(scrollregion=self.viewport.bbox("all")))
        self.viewport.bind("<Configure>", lambda event: self.viewport.itemconfigure(content, width=event.width))
        window.bind_all("<MouseWheel>", self.scroll)
        top = ttk.Frame(panel)
        top.pack(fill="x")
        ttk.Button(top, text="1. 動画を選ぶ", command=self.choose).pack(side="left")
        ttk.Label(top, text="  表示時刻（秒）").pack(side="left")
        ttk.Entry(top, textvariable=self.preview_sec, width=8).pack(side="left")
        ttk.Button(top, text="画像を表示", command=self.show_frame).pack(side="left", padx=6)
        self.canvas = tk.Canvas(panel, width=240, height=self.preview_height, bg="#333333", highlightthickness=0)
        self.canvas.pack(pady=8)
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.end)
        ttk.Label(panel, textvariable=self.roi_text, wraplength=460).pack()
        inspection = ttk.Frame(panel)
        inspection.pack(pady=4)
        ttk.Button(inspection, text="範囲を数値で指定", command=self.edit_roi).pack(side="left", padx=4)
        ttk.Button(inspection, text="検出を拡大確認", command=self.check_detection).pack(side="left", padx=4)
        ttk.Button(panel, text="多角形で範囲を指定（頂点をクリック）", command=self.edit_polygon).pack(pady=4)
        ttk.Button(panel, text="手動で糸をなぞる（クリックで補正）", command=self.open_manual_trace).pack(pady=4)
        ttk.Checkbutton(panel,text='保存済み補正を使って未補正時刻も自動検出',variable=self.use_reference_detection).pack(pady=3)
        ttk.Label(panel,text='「解析を実行」で候補作成まで行います。画像で確認できない候補は長さを空欄にします。',wraplength=460).pack()
        learning=ttk.LabelFrame(panel,text="糸と背景を教える（深層学習・試作）",padding=6)
        learning.pack(fill='x',pady=5)
        ttk.Button(learning,text="糸／背景を教える画面を開く",command=self.open_labeler).pack(pady=3)
        self.manual_learning_button=ttk.Button(learning,text='この動画の保存済み手動補正を教師データにする',command=self.import_manual_learning)
        self.manual_learning_button.pack(pady=3)
        ttk.Button(learning,text="最新の学習モデルを使う",command=self.choose_latest_model).pack(pady=3)
        ttk.Checkbutton(learning,text="学習モデルで自動検出する",variable=self.use_learning_model).pack()
        ttk.Label(learning,textvariable=self.learning_model,wraplength=460).pack()
        ttk.Label(learning,textvariable=self.learning_quality,wraplength=460).pack()
        fields = ttk.Frame(panel)
        fields.pack(pady=8)
        for i, (title, variable) in enumerate([
                ("基準時刻（秒）", self.baseline), ("添加時刻（秒）", self.atp),
                ("解析間隔（秒）", self.interval)]):
            group = ttk.Frame(fields)
            group.grid(row=i//2, column=i%2, padx=8, pady=4, sticky="w")
            ttk.Label(group, text=title).pack(side="left")
            ttk.Entry(group, textvariable=variable, width=8).pack(side="left")
        group = ttk.Frame(fields)
        group.grid(row=1, column=1, padx=8, pady=4, sticky="w")
        ttk.Label(group, text="糸の明るさ ").pack(side="left")
        ttk.Combobox(group, textvariable=self.polarity, values=["bright", "dark"],
                     state="readonly", width=9).pack(side="left")
        ttk.Label(panel, text="bright＝背景より明るい糸 ／ dark＝背景より暗い糸\n"
                  "基準には添加前の時刻を指定。先頭からの変化だけなら両時刻を0にします。",
                  justify="center", wraplength=480).pack()
        buttons = ttk.Frame(panel)
        buttons.pack(pady=8)
        self.start = ttk.Button(buttons, text="2. 解析を実行", command=self.run)
        self.start.pack(side="left", padx=6)
        ttk.Button(buttons, text="結果フォルダーを開く", command=self.open_output).pack(side="left")
        graphs = ttk.Frame(panel);graphs.pack(pady=4)
        ttk.Button(graphs, text='収縮グラフを見る', command=lambda:self.open_graph('contraction_plot.png')).pack(side='left', padx=4)
        ttk.Button(graphs, text='見えにくさグラフを見る', command=lambda:self.open_graph('visibility_plot.png')).pack(side='left', padx=4)
        ttk.Button(panel,text='面積と濃さグラフを見る',command=lambda:self.open_graph('area_density_plot.png')).pack(pady=4)
        ttk.Button(panel,text='解析の候補を確認・修正',command=self.open_detection_candidates).pack(pady=4)
        ttk.Label(panel, textvariable=self.status, wraplength=480).pack(fill="x")
        window.protocol("WM_DELETE_WINDOW", self.close)
        window.after(200, self.poll)

    def scroll(self, event):
        if event.delta:
            self.viewport.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def choose(self):
        filename = filedialog.askopenfilename(initialdir=ROOT, filetypes=[("動画", "*.mp4 *.avi *.mov"), ("すべて", "*.*")])
        if filename:
            self.video = Path(filename)
            self.roi = None
            self.roi_polygon = None
            self.preview_sec.set("0")
            self.show_frame()

    def show_frame(self):
        if self.video is None:
            return
        cap = cv2.VideoCapture(str(self.video))
        try:
            seconds = float(self.preview_sec.get())
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not 0 <= seconds <= (count-1)/fps:
                raise ValueError("表示時刻が動画の範囲外です。")
            index = round(seconds*fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, self.frame = cap.read()
            if not ok:
                raise ValueError("動画を読み込めませんでした。")
            self.display_frame_index=index
            h, w = self.frame.shape[:2]
            self.scale = min(450/w, self.preview_height/h)
            self.display_w, self.display_h = round(w*self.scale), round(h*self.scale)
            image = Image.fromarray(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
            self.photo = ImageTk.PhotoImage(image.resize((self.display_w, self.display_h)))
            self.canvas.delete("all")
            self.canvas.config(width=self.display_w, height=self.display_h)
            self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
            self.rectangle = None
            self.draw_roi()
            self.status.set(f"{self.video.name} ／ {index/fps:.2f}秒 ／ {w}×{h}")
            self.refresh_area_status()
        except Exception as exc:
            messagebox.showerror("表示できません", str(exc))
        finally:
            cap.release()

    def coords(self, event):
        return max(0, min(event.x, self.display_w-1)), max(0, min(event.y, self.display_h-1))

    def begin(self, event):
        if self.frame is None:
            return
        self.drag = self.coords(event)
        self.roi_polygon = None
        if self.rectangle:
            self.canvas.delete(self.rectangle)
        self.rectangle = self.canvas.create_rectangle(*self.drag, *self.drag, outline="lime", width=2)

    def move(self, event):
        if self.drag is not None:
            self.canvas.coords(self.rectangle, *self.drag, *self.coords(event))

    def end(self, event):
        if self.drag is None:
            return
        x1, y1 = self.drag
        x2, y2 = self.coords(event)
        self.drag = None
        h, w = self.frame.shape[:2]
        left, right = sorted((round(x1*w/self.display_w), round(x2*w/self.display_w)))
        top, bottom = sorted((round(y1*h/self.display_h), round(y2*h/self.display_h)))
        self.roi = (left, top, right-left, bottom-top) if right-left >= 3 and bottom-top >= 3 else None
        self.draw_roi()

    def draw_roi(self):
        if self.rectangle:
            self.canvas.delete(self.rectangle)
        self.rectangle = None
        if self.roi:
            x, y, w, h = self.roi
            ih, iw = self.frame.shape[:2]
            sx, sy = self.display_w/iw, self.display_h/ih
            if self.roi_polygon:
                coords = [v for px,py in self.roi_polygon for v in (px*sx,py*sy)]
                self.rectangle = self.canvas.create_polygon(*coords,fill="",outline="lime",width=2)
                self.roi_text.set(f"多角形の測定範囲：{len(self.roi_polygon)}頂点（内側だけを自動検出）")
            else:
                self.rectangle = self.canvas.create_rectangle(x*sx, y*sy, (x+w)*sx, (y+h)*sy, outline="lime", width=2)
                self.roi_text.set(f"測定範囲 X, Y, 幅, 高さ = {self.roi}")
        else:
            self.roi_text.set("画像上でドラッグして、糸1本を囲んでください。")

    def run(self,area_only=False):
        if str(self.start["state"]) == "disabled":
            return
        if self.video is None or self.roi is None:
            messagebox.showinfo("範囲を指定", "動画を選び、画像上でドラッグして測定範囲を指定してください。")
            return
        try:
            baseline, atp, interval = map(float, (self.baseline.get(), self.atp.get(), self.interval.get()))
        except ValueError:
            messagebox.showerror("時刻を指定", "基準時刻・添加時刻・解析間隔を数値で入力してください。")
            return
        if not all(math.isfinite(v) for v in (baseline, atp, interval)):
            messagebox.showerror("時刻を確認", "時刻と解析間隔には有限の数値を入力してください。")
            return
        if baseline < 0 or atp < 0 or interval <= 0:
            messagebox.showerror("時刻を確認", "時刻は0秒以上、解析間隔は0より大きい値にしてください。")
            return
        if baseline > atp:
            messagebox.showerror("基準時刻を確認",
                                 f"基準時刻（{baseline:g}秒）が添加時刻（{atp:g}秒）より後になっています。\n\n"
                                 "基準時刻には添加前の時刻を指定してください。\n"
                                 "例：ATPを1秒で添加したなら、基準を0秒、添加時刻を1秒にします。\n"
                                 "実際の添加時刻が異なる場合は、実験記録に合わせて入力してください。")
            return
        cap = cv2.VideoCapture(str(self.video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not cap.isOpened() or fps <= 0 or count < 1:
                messagebox.showerror("動画を確認", "動画を読み込めません。動画を選び直してください。")
                return
            last_time = (count-1)/fps
            if atp > last_time:
                messagebox.showerror("時刻を確認", f"この動画は約{count/fps:.1f}秒です。動画内の添加時刻を秒で入力してください。")
                return
            if baseline < atp and round(baseline*fps)/fps >= atp:
                messagebox.showerror("基準時刻を確認", "基準と添加時刻が近すぎます。基準に、もう少し前の時刻を指定してください。")
                return
        finally:
            cap.release()
        try:
            if area_only:
                from area_density import load_annotations,annotation_path
                data=load_annotations(annotation_path(self.video,ROOT),self.video)
                if not data.get('background_polygon'):raise ValueError('先に「背景だけを面で囲む」で背景を指定してください。')
                status='ok'
            else:
                _, _, _, status, _, _ = self.detect_at(baseline)
        except Exception as exc:
            messagebox.showerror("検出を確認", str(exc))
            return
        if status != "ok":
            if not (self.use_reference_detection.get() and self.manual_trace_path().exists()):
                messagebox.showerror("基準フレームを測定できません",
                                 f"基準時刻での判定：{status}\n"
                                 "「検出を拡大確認」で赤線を確認し、枠や基準時刻を見直してください。\n"
                                 "枠の上下左右に余白を残し、シャーレの縁を外してください。")
                return
        try:
            addition_times = self.get_addition_times()
            learning_arguments=[] if area_only else self.learning_arguments()
        except ValueError as exc:
            messagebox.showerror("添加時刻を確認", str(exc))
            return
        self.output = make_output_directory(self.video, ROOT / "local_results")
        command = [sys.executable, *(["-S"] if DEPS.is_dir() else []), "-u",
                   str(ROOT / "actomyosin_analyzer.py"), "--video", str(self.video),
                   "--output", str(self.output), "--roi", *map(str, self.roi), "--baseline-sec", str(baseline),
                   "--atp-sec", str(atp), "--interval", str(interval), "--polarity", self.polarity.get()]
        command += ["--addition-times", *map(str, addition_times)]
        command += self.manual_arguments()
        if not self.use_reference_detection.get():command+=['--no-reference-detection']
        command += self.polygon_arguments()
        command += learning_arguments
        command += self.area_arguments()
        if area_only:command += ['--area-only']
        command += self.visibility_arguments()
        command += ["--output-prefix", self.output.name]
        self.job_mode = "area_only" if area_only else "series"
        self.start.config(state="disabled")
        self.status.set("解析中です。完了までこの画面を開いたままお待ちください。")
        threading.Thread(target=self.worker, args=(command, self.output), daemon=True).start()

    def get_addition_times(self):
        text = self.addition_times.get().strip() or self.atp.get().strip()
        try:
            times = sorted(set(map(float, text.replace("、", ",").replace("，", ",").replace(",", " ").split())))
        except ValueError:
            raise ValueError("添加時刻を秒で入力してください。複数なら 5,60 のようにカンマで区切ります。")
        if not times or not all(math.isfinite(t) and t >= 0 for t in times):
            raise ValueError("添加時刻には0以上の有限の数値を入力してください。0秒には直前のフレームがありません。")
        cap = cv2.VideoCapture(str(self.video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not cap.isOpened() or fps <= 0 or count < 1:
                raise ValueError("動画を読み込めません。動画を選び直してください。")
            if times[-1] > count/fps:
                raise ValueError(f"動画は約{count/fps:.2f}秒です。動画内の添加時刻を指定してください。")
        finally:
            cap.release()
        return times

    def run_additions(self):
        if str(self.start["state"]) == "disabled":
            return
        if self.video is None or self.roi is None:
            messagebox.showinfo("範囲を指定", "動画を選び、糸を囲んでください。")
            return
        try:
            times = self.get_addition_times()
            learning_arguments=self.learning_arguments()
            self.visibility_arguments()
        except ValueError as exc:
            messagebox.showerror("添加時刻を確認", str(exc))
            return
        self.output = make_output_directory(self.video, ROOT / "local_results")
        command = [sys.executable, *(["-S"] if DEPS.is_dir() else []), "-u",
                   str(ROOT / "actomyosin_analyzer.py"), "--video", str(self.video), "--output", str(self.output),
                   "--roi", *map(str, self.roi), "--polarity", self.polarity.get(),
                   "--addition-summary-only", "--addition-times", *map(str, times)]
        command += self.manual_arguments()
        if not self.use_reference_detection.get():command+=['--no-reference-detection']
        command += self.polygon_arguments()
        command += learning_arguments
        command += self.area_arguments()
        command += self.visibility_arguments()
        command += ["--output-prefix", self.output.name]
        self.job_mode = "addition_summary"
        self.start.config(state="disabled")
        self.status.set("動画の先頭・添加直前・最後のフレームを測定しています。")
        threading.Thread(target=self.worker, args=(command, self.output), daemon=True).start()

    def edit_roi(self):
        if self.frame is None:
            messagebox.showinfo("動画を選択", "先に動画を選んでください。")
            return
        text = simpledialog.askstring("測定範囲", "左上X, 左上Y, 幅, 高さ（半角数値、カンマ区切り）",
                                      initialvalue=", ".join(map(str, self.roi)) if self.roi else "")
        if text is None:
            return
        try:
            roi = tuple(map(int, text.replace(",", " ").split()))
            x, y, w, h = roi
            ih, iw = self.frame.shape[:2]
            if x < 0 or y < 0 or w < 3 or h < 3 or x+w > iw or y+h > ih:
                raise ValueError()
        except ValueError:
            messagebox.showerror("範囲を確認", "動画内に収まる X, Y, 幅, 高さ の4つの整数を入力してください。")
            return
        self.roi = roi
        self.roi_polygon = None
        self.draw_roi()

    def area_arguments(self):
        from area_density import annotation_path
        p=annotation_path(self.video,ROOT)
        return ['--area-annotations',str(p)] if p.exists() else []

    def refresh_area_status(self):
        if self.video is None:return
        from area_density import load_annotations,annotation_path
        data=load_annotations(annotation_path(self.video,ROOT),self.video)
        index=getattr(self,'display_frame_index',0)
        bg='指定済み' if data.get('background_polygon') else '未指定'
        outline='指定済み' if str(index) in data['frames'] else '未指定'
        self.area_status.set(f'背景：{bg} ／ 表示時刻の面積輪郭：{outline} ／ 保存した輪郭：{len(data["frames"])}時点')

    def edit_area_polygon(self,background,append=False):
        if self.video is None or self.frame is None:
            messagebox.showinfo('画像を表示','動画を選んで画像を表示してください。');return
        if str(self.start['state'])=='disabled':return
        try:
            from area_density import load_annotations,annotation_path,save_polygon
            from polygon_roi_editor import PolygonROIEditor
            video=self.video;index=self.display_frame_index;frame=self.frame.copy();h,w=frame.shape[:2]
            path=annotation_path(video,ROOT);data=load_annotations(path,video)
            points=data.get('background_polygon') if background else data['frames'].get(str(index),{}).get('polygon')
            if append:points=None
            def applied(polygon):
                save_polygon(path,video,polygon,w,h,None if background else index,append=append)
                self.refresh_area_status()
                self.status.set('面積・濃さの指定を保存しました。解析を実行すると反映されます。')
            title='背景だけを囲む：全時刻で糸・反射・器具が入らない場所' if background else f'面積用の糸の輪郭：フレーム{index}（中心線とは別です）'
            instructions=('糸の近くで、全時刻を通して糸・反射・器具が入らない背景を3点以上で囲んでください。\n'
                          '糸の付近と照明の似た場所を選びます。保存済みの糸の輪郭と重なる背景は使えません。') if background else (
                          '中心線ではなく、糸の外周を3点以上で囲んでください。ホイールで拡大できます。\n'
                          '境界が見えない箇所を想像で補わないでください。離れた断片は別の輪郭として追加します。\n'
                          +('これは断片の追加です。保存済みの輪郭を残して面積を合算します。' if append else '保存すると、この時刻の面積輪郭を置き換えます。'))
            PolygonROIEditor(self.window,frame,points,on_apply=applied,title=title,instructions=instructions,
                             apply_label='この背景を保存' if background else 'この面積輪郭を保存')
        except (ValueError,OSError) as exc:messagebox.showerror('面積・濃さの指定',str(exc))

    def remove_area_outline(self):
        if self.video is None or str(self.start['state'])=='disabled':return
        from area_density import load_annotations,annotation_path,write_annotations
        p=annotation_path(self.video,ROOT);data=load_annotations(p,self.video)
        data['frames'].pop(str(getattr(self,'display_frame_index',0)),None)
        write_annotations(p,data);self.refresh_area_status()

    def edit_polygon(self):
        if self.frame is None:
            messagebox.showinfo("動画を選択", "先に動画を選び、表示時刻の画像を表示してください。")
            return
        if str(self.start["state"]) == "disabled":
            messagebox.showinfo("解析中", "解析が終わってから範囲を変更してください。")
            return
        from polygon_roi_editor import PolygonROIEditor
        self.polygon_editor = PolygonROIEditor(self.window,self.frame,self.roi_polygon,self.apply_polygon)

    def apply_polygon(self, points):
        from roi_geometry import validate_polygon,polygon_bounds
        if self.frame is None:
            return
        height,width=self.frame.shape[:2]
        self.roi_polygon=validate_polygon(points,width,height)
        self.roi=polygon_bounds(self.roi_polygon)
        self.draw_roi()
        self.status.set("多角形の範囲を設定しました。別の時刻も表示し、糸が枠の内側に収まるか確認してください。")

    def polygon_arguments(self):
        return ["--roi-polygon",json.dumps(self.roi_polygon)] if self.roi_polygon else []

    def detect_at(self, seconds):
        import actomyosin_analyzer as analyzer
        cap = cv2.VideoCapture(str(self.video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0 or count <= 0 or not math.isfinite(seconds) or not 0 <= seconds <= (count-1)/fps:
                raise ValueError("動画内の時刻を指定してください。")
            frame, index, _ = analyzer.sample_frame(cap, seconds, fps, count)
            learning_arguments=self.learning_arguments()
            visibility_arguments=self.visibility_arguments()
            args = SimpleNamespace(background_size=31, polarity=self.polarity.get(), threshold=None,
                                   min_area=30, max_move_px=80, ambiguity_px=10,
                                   max_spur_length=12, max_hole_area=36, video=str(self.video),
                                   manual_traces=self.manual_trace_path(), roi_polygon=self.roi_polygon,
                                   learning_model=learning_arguments[1] if learning_arguments else None,model_threshold=None,
                                   no_reference_detection=not self.use_reference_detection.get(),
                                   visibility_min_contrast=float(visibility_arguments[1]))
            result = analyzer.measure_frame(frame, self.roi, args, None, index)
            from visibility_analysis import VisibilityTracker
            result = VisibilityTracker(args).apply(frame, self.roi, result)
            self.detection_frame = frame
            self.detection_index = index
            return result
        finally:
            cap.release()

    def check_detection(self):
        if self.video is None or self.roi is None:
            messagebox.showinfo("範囲を指定", "動画を選び、糸を囲んでください。")
            return
        try:
            seconds = float(self.baseline.get() or self.preview_sec.get())
            length, _, skel, status, _, info = self.detect_at(seconds)
            import actomyosin_analyzer as analyzer
            image = analyzer.measurement_overlay(self.detection_frame, self.roi, skel, info,
                                                 self.detection_index / self.video_fps(), status)
            h, w = image.shape[:2]
            dialog = tk.Toplevel(self.window)
            dialog.title("検出確認：赤い線が糸全体に沿うか確認")
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            scale = min(2.5, (self.window.winfo_screenwidth()-100)/w,
                        (self.window.winfo_screenheight()-220)/h)
            photo = ImageTk.PhotoImage(image.resize((round(w*scale), round(h*scale))))
            label = ttk.Label(dialog, image=photo)
            label.image = photo
            label.pack(padx=10, pady=10)
            message = f"{seconds:g}秒：{status}"
            if status == "ok":
                message += f" ／ 推定長さ {length:.1f} px"
            message += f"\n除去した小枝の画素数：{info.get('pruned_skeleton_pixels', 0)}"
            message += f"\n見えにくさの判定：{info.get('visibility_status', '未測定')}"
            if 'contrast_gray' in info:
                message += f" ／ 背景との明るさの差 {info['contrast_gray']:.1f}"
            message += '\nこの確認は1枚の画像内での判定です。時系列での追跡は解析実行後に確認してください。'
            message += '\n水色の丸＝見えにくさを調べる位置。赤線とともに糸に沿っているか確認してください。'
            if info.get("measurement_method") == "manual_polyline":
                message += "\n保存済みの手動補正を使用しています。"
            elif info.get('measurement_method')=='deep_learning':
                message += '\n学習モデルを使用しています。長さの精度は未検証です。'
            elif info.get('measurement_method')=='reference_guided_automatic':
                message += f"\n保存済みの{info.get('reference_time_s',0):.3f}秒の補正を参照し、現在の画像から検出した候補です。"
                if status!='ok':message+='\nこの候補は測定値として採用していません。橙色の線と両端を確認してください。'
            if info.get("manual_outside_polygon"):
                message += "\n注意：手動の赤線の一部が多角形の外です。長さは手動で描いた線全体を使用しています。"
            if info.get("near_roi_border"):
                message += "\n注意：糸が枠の端に近いため、余白を増やしてください。"
            message += "\nokでも、実際の糸の両端まで赤い線があるか確認してください。"
            ttk.Label(dialog, text=message, wraplength=600).pack(padx=10, pady=6)
            index = self.detection_index
            ttk.Button(dialog, text="この画像を手動でなぞる", command=lambda: self.open_manual_trace(index)).pack(pady=4)
            ttk.Button(dialog, text="閉じる", command=dialog.destroy).pack(pady=8)
        except Exception as exc:
            messagebox.showerror("検出を確認", str(exc))

    def video_fps(self):
        cap = cv2.VideoCapture(str(self.video))
        try:
            return cap.get(cv2.CAP_PROP_FPS)
        finally:
            cap.release()

    def manual_trace_path(self):
        from manual_traces import trace_file_for
        return trace_file_for(self.video, ROOT / "manual_corrections")

    def manual_arguments(self):
        path = self.manual_trace_path()
        return ["--manual-traces", str(path)] if path.exists() else []

    def open_manual_trace(self, index=None):
        if self.video is None:
            messagebox.showinfo("動画を選択", "先に動画を選んでください。")
            return
        if str(self.start["state"]) == "disabled":
            messagebox.showinfo("解析中", "解析の完了後に補正してください。保存済みの結果を更新するには再計算が必要です。")
            return
        try:
            import actomyosin_analyzer as analyzer
            from manual_trace_editor import TraceEditor
            cap = cv2.VideoCapture(str(self.video))
            try:
                fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if fps <= 0 or count < 1:
                    raise ValueError("動画を読み込めません。")
            finally:
                cap.release()
            targets = [("動画の先頭", 0), ("動画の最後", count-1)]
            try:
                baseline=float(self.baseline.get() or 0);interval=float(self.interval.get())
                if math.isfinite(interval) and interval>0 and math.isfinite(baseline) and 0<=baseline<=(count-1)/fps:
                    steps=int(((count-1)/fps-baseline)/interval)+1
                    if steps<=5000:
                        targets.extend(('解析対象',round((baseline+k*interval)*fps)) for k in range(steps))
            except ValueError:pass
            for label, variable in [("表示時刻", self.preview_sec), ("基準時刻", self.baseline)]:
                try:
                    seconds = float(variable.get())
                    if math.isfinite(seconds) and 0 <= seconds <= (count-1)/fps:
                        targets.append((label, round(seconds*fps)))
                except ValueError:
                    pass
            try:
                for seconds in self.get_addition_times():
                    before = analyzer.preceding_frame(seconds, fps, count)
                    if before >= 0:
                        targets.append((f"添加{seconds:g}秒の直前", before))
            except ValueError:
                pass
            if index is None:
                index = round(float(self.preview_sec.get())*fps)
            learning_arguments=self.learning_arguments()
            candidates_file=None
            if self.output and has_result_file(self.output,'reference_candidates.json'):
                from manual_traces import video_identity
                path=result_file(self.output,'reference_candidates.json')
                if json.loads(path.read_text(encoding='utf-8')).get('video')==video_identity(self.video):candidates_file=path
            self.trace_editor = TraceEditor(self.window, self.video, self.roi, self.manual_trace_path(),
                                            targets, initial_index=max(0, min(count-1, index)),
                                            polarity=self.polarity.get(), on_saved=self.manual_saved,
                                            roi_polygon=self.roi_polygon,
                                            learning_model=learning_arguments[1] if learning_arguments else None,
                                            candidates_file=candidates_file,analysis_interval=self.interval.get())
        except Exception as exc:
            messagebox.showerror("手動補正を開けません", str(exc))

    def manual_saved(self, index):
        self.status.set(f"フレーム{index}の補正を保存しました。「解析を実行」または「添加直前・最終だけ計算」で再計算してください。")

    def open_detection_candidates(self):
        if self.video is None:
            messagebox.showinfo('動画を選択','先に対象の動画を選んでください。');return
        if self.output is None or not has_result_file(self.output,'reference_candidates.json'):
            selected=filedialog.askopenfilename(title='解析が作成した「自動検出候補.json」を選択',initialdir=ROOT/'local_results',
                filetypes=[('自動検出候補','*.json')])
            if not selected:return
            candidate_output=Path(selected).parent
            if not has_result_file(candidate_output,'reference_candidates.json'):
                messagebox.showerror('自動検出候補','結果フォルダー内の自動検出候補ファイルを選んでください。');return
            self.output=candidate_output
        from manual_traces import video_identity,load_traces
        data=json.loads(result_file(self.output,'reference_candidates.json').read_text(encoding='utf-8'))
        if self.video is None or data.get('video')!=video_identity(self.video):
            messagebox.showerror('動画を確認','候補と現在の動画が一致しません。');return
        saved=load_traces(self.manual_trace_path(),self.video)['frames']
        keys=sorted((int(k) for k,v in data['frames'].items() if k not in saved and v.get('segments')),key=lambda k:(data['frames'][str(k)].get('accepted_automatically',False),k))
        if not keys:
            messagebox.showinfo('自動検出候補','開ける候補がありません。checksの画像や測定範囲を確認してください。');return
        self.open_manual_trace(keys[0])

    def open_labeler(self):
        try:
            from manual_training import preferred_project
            project=preferred_project(ROOT)
            if not (project/'project.json').exists() and self.video:
                from learning_data import prepare_project
                prepare_project([self.video],project)
            env=os.environ.copy();env['PYTHONPATH']=str(DEPS);env['PYTHONIOENCODING']='utf-8'
            subprocess.Popen([sys.executable,'-S',str(ROOT/'learning_labeler.py'),'--project',str(project)],env=env,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except Exception as exc:
            messagebox.showerror('教師データ画面を開けません',str(exc))

    def import_manual_learning(self):
        if self.manual_learning_busy:return
        if self.video is None:
            messagebox.showinfo('動画を選択','先に動画を選んでください。');return
        if str(self.start['state'])=='disabled':return
        self.manual_learning_busy=True;self.manual_learning_button.config(state='disabled')
        self.status.set('保存済みの手動補正から教師データを作っています。元の補正と教師データは変更しません。')
        video=self.video
        def worker():
            try:
                from manual_training import build_project
                self.manual_learning_events.put((True,build_project(ROOT,video)))
            except Exception as exc:self.manual_learning_events.put((False,str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def choose_latest_model(self):
        try:
            latest=ROOT/'learning_models/latest_model.json'
            if not latest.exists():
                messagebox.showinfo('まだ学習していません','「糸／背景を教える画面」で指定してから「学習する」を押してください。')
                return
            path=Path(json.loads(latest.read_text(encoding='utf-8'))['path'])
            if not path.is_file():raise ValueError('学習モデルが見つかりません。再度学習してください。')
            if self.learning_loading:return
            self.learning_loading=True
            self.status.set('学習モデルを読み込んでいます。初回は時間がかかる場合があります。')
            def warmup():
                try:
                    from filament_learning import cached_model
                    cached_model(path)
                    self.learning_events.put((True,str(path)))
                except Exception as exc:self.learning_events.put((False,str(exc)))
            threading.Thread(target=warmup,daemon=True).start()
        except (ValueError,OSError,KeyError) as exc:messagebox.showerror('学習モデルを確認',str(exc))

    def learning_arguments(self):
        if self.learning_loading:raise ValueError('学習モデルを読み込み中です。完了までお待ちください。')
        if not self.use_learning_model.get():return []
        path=Path(self.learning_model.get())
        if not path.is_file():raise ValueError('先に学習を行い、「最新の学習モデルを使う」でモデルを選んでください。')
        return ['--learning-model',str(path)]

    def worker(self, command, output):
        try:
            env = os.environ.copy()
            if DEPS.is_dir():
                env["PYTHONPATH"] = str(DEPS) + os.pathsep + env.get("PYTHONPATH", "")
            with (output / "analysis.log").open("w", encoding="utf-8") as log:
                self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                result = self.process.wait()
            self.events.put(result_message(output) if result == 0 else
                            (False, "解析できませんでした。結果フォルダー内の analysis.log を確認してください。"))
        except Exception as exc:
            self.events.put((False, str(exc)))

    def poll(self):
        try:
            ok,value=self.manual_learning_events.get_nowait();self.manual_learning_busy=False
            self.manual_learning_button.config(state='normal')
            if ok:
                project,summary=value
                self.status.set(f"手動補正{summary['imported_frames']}時点を教師データに取り込みました。開いた画面で緑の位置を確認し、学習してください。")
                self.open_labeler()
            else:
                self.status.set('手動補正の取り込みに失敗しました。')
                messagebox.showerror('手動補正を教師データにする',value)
        except queue.Empty:pass
        try:
            ok,value=self.learning_events.get_nowait();self.learning_loading=False
            if ok:
                self.learning_model.set(value);self.use_learning_model.set(True)
                self.status.set('学習モデルを選びました。「検出を拡大確認」で糸全体を検出できるか確認してください。')
                try:
                    report=json.loads((Path(value).parent/'training_report.json').read_text(encoding='utf-8'))
                    m=report['validation_labeled_pixels']
                    self.learning_quality.set(f"評価用の指定画素：糸IoU {m['filament_iou']*100:.1f}％。長さの精度は未検証です。")
                    if report.get('automatic_length_ready') is False:
                        self.learning_quality.set(self.learning_quality.get()+' 未補正時刻の補助確認でも、自動の長さ測定は失敗しています。下書きは確認して使用してください。')
                    if not report.get('recommended_for_preview',False):
                        self.use_learning_model.set(False)
                        self.status.set('このモデルは現在の評価基準を満たしていないため、自動検出を有効にしていません。')
                except (OSError,ValueError,KeyError,TypeError):
                    self.learning_quality.set('検証値を読み込めません。長さの精度は未検証です。')
            else:
                self.use_learning_model.set(False)
                self.status.set('学習モデルを読み込めませんでした。')
                messagebox.showerror('学習モデルを確認',value)
        except queue.Empty:pass
        try:
            ok, message = self.events.get_nowait()
            self.start.config(state="normal")
            self.status.set(message)
            if self.job_mode == "addition_summary":
                messagebox.showinfo("添加直前・最終の収縮率", message)
            elif not ok:
                messagebox.showerror("解析エラー", message)
        except queue.Empty:
            pass
        self.window.after(200, self.poll)

    def open_output(self):
        os.startfile(str(self.output or ROOT))

    def visibility_arguments(self):
        try:
            value = float(self.visibility_min_contrast.get())
        except ValueError:
            raise ValueError('明るさの差には0より大きく255以下の数値を入力してください。')
        if not math.isfinite(value) or not 0 < value <= 255:
            raise ValueError('明るさの差には0より大きく255以下の数値を入力してください。')
        return ['--visibility-min-contrast', str(value)]

    def open_graph(self, original):
        if self.output is None or not has_result_file(self.output, original):
            messagebox.showinfo('解析結果', '解析を実行するとグラフを保存します。過去の結果は結果フォルダーから開けます。')
            return
        os.startfile(str(result_file(self.output, original)))

    def close(self):
        if self.manual_learning_busy:
            messagebox.showinfo('教師データを準備中','取り込みの完了までお待ちください。');return
        if str(self.start["state"]) == "disabled":
            messagebox.showinfo("解析中", "解析の完了を待ってから閉じてください。")
            return
        self.window.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()
