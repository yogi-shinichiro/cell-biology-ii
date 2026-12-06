"""Local foreground/background teaching UI; no labels are invented automatically."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog,messagebox,ttk

ROOT=Path(__file__).resolve().parent
DEPS=ROOT/'tmp/python_deps'
if DEPS.is_dir():sys.path.insert(0,str(DEPS))
import cv2
import numpy as np
from PIL import Image,ImageTk
from learning_data import (load_project,prepare_project,read_image,read_labels,write_png,
                           labeled_samples,annotation_summary,readiness_message)
from output_naming import make_output_directory


class Labeler:
    def __init__(self,window,project=None):
        from manual_training import preferred_project
        self.window=window;self.project=Path(project) if project else preferred_project(ROOT)
        self.samples=load_project(self.project)['samples'];self.index=None
        self.dirty=False;self.history=[];self.last_point=None;self.busy=False;self.process=None
        self.mode=tk.IntVar(value=2);self.radius=tk.IntVar(value=2);self.selection=tk.StringVar()
        self.status=tk.StringVar(value='緑＝糸、青＝糸ではない。分からない場所は未指定のままで構いません。')
        self.readiness=tk.StringVar()
        window.title('糸／背景を教える — '+self.project.name)
        sw,sh=window.winfo_screenwidth(),window.winfo_screenheight()
        window.geometry(f'{min(1100,sw-60)}x{min(850,sh-80)}+20+20');window.minsize(600,430)
        top=ttk.Frame(window,padding=6);top.pack(fill='x')
        self.combo=ttk.Combobox(top,textvariable=self.selection,state='readonly',width=75)
        self.combo.pack(side='left',fill='x',expand=True)
        self.combo.bind('<<ComboboxSelected>>',lambda event:self.load(self.combo.current()))
        ttk.Button(top,text='動画を追加',command=self.add_videos).pack(side='left',padx=3)
        nav=ttk.Frame(window,padding=(6,0));nav.pack(fill='x')
        for text,command in [('前の画像',lambda:self.load(max(0,(self.index or 0)-1))),
                             ('次の画像',lambda:self.load(min(len(self.samples)-1,(self.index or 0)+1))),
                             ('次の未指定画像',self.next_unlabeled),('保存',self.save),('1つ戻す',self.undo),
                             ('保存済み指定を再読込',lambda:self.load(self.index if self.index is not None else 0))]:
            ttk.Button(nav,text=text,command=command).pack(side='left',padx=2)
        controls=ttk.Frame(window,padding=6);controls.pack(fill='x')
        for text,value in [('糸（緑）',2),('糸ではない（青）',1),('消しゴム',0)]:
            ttk.Radiobutton(controls,text=text,variable=self.mode,value=value).pack(side='left',padx=3)
        ttk.Label(controls,text='ブラシ半径(px)').pack(side='left')
        ttk.Spinbox(controls,from_=1,to=30,textvariable=self.radius,width=4).pack(side='left')
        ttk.Button(controls,text='＋拡大',command=lambda:self.zoom(1.25)).pack(side='left',padx=3)
        ttk.Button(controls,text='－縮小',command=lambda:self.zoom(.8)).pack(side='left')
        train=ttk.Frame(window,padding=(6,0));train.pack(fill='x')
        self.train_button=ttk.Button(train,text='指定したデータで学習する',command=self.start_training)
        self.train_button.pack(side='left',padx=3)
        ttk.Button(train,text='学習結果フォルダー',command=self.open_model_folder).pack(side='left',padx=3)
        ttk.Button(train,text='指定状況・不足を見る',command=self.show_readiness).pack(side='left',padx=3)
        ttk.Button(train,text='背景が足りない動画へ',command=self.goto_missing_background).pack(side='left',padx=3)
        ttk.Label(window,textvariable=self.readiness,padding=(6,2),wraplength=min(1000,sw-120)).pack(fill='x')
        ttk.Label(window,text='糸の内側を緑、反射・気泡・ピペット・糸のすぐ外側を青でクリック／なぞってください。\n'
                  '未指定の場所は透明で、背景として扱いません。最低4本以上の動画で両方を指定します。\n'
                  '右クリックは「糸ではない」。ホイールで拡大、中央ボタンやスクロールバーで移動できます。',
                  padding=6,wraplength=min(1000,sw-120)).pack(fill='x')
        ttk.Label(window,textvariable=self.status,padding=6,wraplength=min(1000,sw-120)).pack(fill='x')
        view=ttk.Frame(window);view.pack(fill='both',expand=True);view.rowconfigure(0,weight=1);view.columnconfigure(0,weight=1)
        self.canvas=tk.Canvas(view,bg='#333333',highlightthickness=0);self.canvas.grid(row=0,column=0,sticky='nsew')
        ys=ttk.Scrollbar(view,orient='vertical',command=self.canvas.yview);ys.grid(row=0,column=1,sticky='ns')
        xs=ttk.Scrollbar(view,orient='horizontal',command=self.canvas.xview);xs.grid(row=1,column=0,sticky='ew')
        self.canvas.configure(yscrollcommand=ys.set,xscrollcommand=xs.set)
        self.canvas.bind('<ButtonPress-1>',lambda e:self.press(e,int(self.mode.get())))
        self.canvas.bind('<B1-Motion>',self.paint);self.canvas.bind('<ButtonRelease-1>',self.release)
        self.canvas.bind('<ButtonPress-3>',lambda e:self.press(e,1))
        self.canvas.bind('<B3-Motion>',self.paint);self.canvas.bind('<ButtonRelease-3>',self.release)
        self.canvas.bind('<MouseWheel>',self.wheel)
        self.canvas.bind('<ButtonPress-2>',lambda e:self.canvas.scan_mark(e.x,e.y))
        self.canvas.bind('<B2-Motion>',lambda e:self.canvas.scan_dragto(e.x,e.y,gain=1))
        window.bind('<Control-s>',lambda e:self.save());window.bind('<Control-z>',lambda e:self.undo())
        window.protocol('WM_DELETE_WINDOW',self.close)
        self.refresh_choices()
        self.refresh_readiness()
        if self.samples:self.load(next((i for i,s in enumerate(self.samples) if s['name'].startswith('ATP800') and s['phase']=='先頭'),0))
        else:self.status.set('「動画を追加」で教材にする動画を選んでください。')
        window.after(500,self.poll)

    def refresh_choices(self):
        self.combo.configure(values=[f"{i+1}/{len(self.samples)}  {s['name']}  {s['phase']} {s['time_s']:.3f}秒"
                                      for i,s in enumerate(self.samples)])

    def can_leave(self):
        if self.busy:return False
        if self.dirty:
            answer=messagebox.askyesnocancel('未保存の指定','今の画像の指定を保存しますか？')
            if answer is None:return False
            if answer:return self.save()
        return True

    def load(self,index):
        if not self.samples or not self.can_leave():return
        sample=self.samples[index];self.index=index
        self.image=read_image(self.project/sample['image']);self.mask=read_labels(self.project,sample)
        self.loaded_mask=self.mask.copy()
        self.history=[];self.dirty=False;self.last_point=None;self.combo.current(index)
        h,w=self.mask.shape;self.scale=min((self.window.winfo_screenwidth()-140)/w,
                                          max(200,self.window.winfo_screenheight()-360)/h)
        self.render();self.canvas.xview_moveto(0);self.canvas.yview_moveto(0)

    def render(self):
        if self.index is None:return
        overlay=self.image.copy()
        for value,color in [(1,(255,100,0)),(2,(0,255,0))]:
            pixels=self.mask==value
            overlay[pixels]=(self.image[pixels]*.55+np.array(color)*.45).astype(np.uint8)
        h,w=self.mask.shape;dw,dh=max(1,round(w*self.scale)),max(1,round(h*self.scale));self.sx,self.sy=dw/w,dh/h
        self.photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(overlay,cv2.COLOR_BGR2RGB)).resize((dw,dh)))
        self.canvas.delete('all');self.canvas.create_image(0,0,image=self.photo,anchor='nw')
        self.canvas.configure(scrollregion=(0,0,dw,dh))
        fg=int(np.count_nonzero(self.mask==2));bg=int(np.count_nonzero(self.mask==1))
        self.status.set(f"{self.index+1}/{len(self.samples)}：糸 {fg}画素 ／ 糸ではない {bg}画素 ／ "
                        +('未保存' if self.dirty else '保存済み')+'。塗るのは確実に分かる場所だけで構いません。')

    def point(self,event):
        x,y=round(self.canvas.canvasx(event.x)/self.sx),round(self.canvas.canvasy(event.y)/self.sy)
        h,w=self.mask.shape
        return (x,y) if 0<=x<w and 0<=y<h else None

    def press(self,event,value):
        if self.busy or self.index is None:return
        p=self.point(event)
        if p is None:return
        try:radius=int(self.radius.get())
        except (ValueError,tk.TclError):return
        if not 1<=radius<=30:return
        self.history.append(self.mask.copy());self.history=self.history[-20:]
        self.stroke_radius=radius;self.stroke_value=value;self.last_point=p
        self.paint(event)

    def paint(self,event):
        if self.busy or self.last_point is None:return
        p=self.point(event)
        if p is None:return
        cv2.line(self.mask,self.last_point,p,self.stroke_value,2*self.stroke_radius+1)
        cv2.circle(self.mask,p,self.stroke_radius,self.stroke_value,-1)
        self.last_point=p;self.dirty=True;self.render()

    def release(self,event=None):self.last_point=None

    def undo(self):
        if not self.busy and self.history:
            self.mask=self.history.pop();self.dirty=True;self.render()

    def save(self):
        if self.index is None:return False
        try:
            # Merge only pixels changed in this editor, preserving saved additions
            # made externally after the image was opened.
            latest=read_labels(self.project,self.samples[self.index])
            changed=self.mask!=self.loaded_mask
            external=(latest!=self.loaded_mask)&~changed
            for previous in self.history:
                previous[external]=latest[external]
            latest[changed]=self.mask[changed]
            write_png(self.project/self.samples[self.index]['label'],latest)
            self.mask=latest;self.loaded_mask=latest.copy()
        except OSError as exc:messagebox.showerror('保存できません',str(exc));return False
        self.dirty=False;self.render();self.refresh_readiness();return True

    def refresh_readiness(self):
        summary=annotation_summary(labeled_samples(self.project))
        ready=sum(row['ready'] for row in summary)
        missing=[r['name'] for r in summary if r['filament_pixels']>=32 and r['background_pixels']<32]
        self.readiness.set(f'保存済み：両色そろった動画 {ready}/3本以上。'
                           +(f" 背景（青）が不足：{'、'.join(missing[:3])}" if missing else ''))
        return summary

    def show_readiness(self):
        messagebox.showinfo('保存済みの指定状況',readiness_message(self.refresh_readiness()))

    def goto_missing_background(self):
        if self.busy:return
        summary=self.refresh_readiness()
        groups={row['video_group'] for row in summary if row['filament_pixels']>=32 and row['background_pixels']<32}
        for step in range(1,len(self.samples)+1):
            i=((self.index or 0)+step)%len(self.samples)
            sample=self.samples[i]
            if sample['video_group'] in groups and np.any(read_labels(self.project,sample)==2):
                self.load(i);return
        messagebox.showinfo('背景の指定状況','保存済みの緑がある動画では、背景（青）が追加されています。ほかの動画も指定できます。')

    def zoom(self,factor):
        if self.index is not None:self.scale=min(10,max(.1,self.scale*factor));self.render()

    def wheel(self,event):
        if event.delta:self.zoom(1.2 if event.delta>0 else 1/1.2)
        return 'break'

    def next_unlabeled(self):
        if self.index is None:return
        for step in range(1,len(self.samples)+1):
            i=(self.index+step)%len(self.samples);mask=read_labels(self.project,self.samples[i])
            if min(np.count_nonzero(mask==1),np.count_nonzero(mask==2))<32:self.load(i);return
        messagebox.showinfo('指定状況','全画像で糸と背景が指定されています。必要に応じて確認・追加してください。')

    def add_videos(self):
        if not self.can_leave():return
        videos=filedialog.askopenfilenames(title='教材にする動画',filetypes=[('動画','*.mp4 *.avi *.mov')])
        if not videos:return
        self.status.set('先頭・中間・最後の画像を準備しています。');self.window.update_idletasks()
        project=prepare_project(videos,self.project);self.samples=project['samples'];self.refresh_choices();self.load(0)
        self.refresh_readiness()

    def start_training(self):
        if self.busy:return
        if self.dirty and not self.save():return
        try:
            # Validate without importing torch on the UI thread.
            from learning_data import labeled_samples,split_by_video
            samples=labeled_samples(self.project)
            split_by_video(samples)
            if sum(row['ready'] for row in annotation_summary(samples))<4:
                raise ValueError('学習用・調整用・評価用を動画ごとに分けるため、糸と背景を指定した動画が4本以上必要です。')
        except (ImportError,ValueError,OSError) as exc:
            messagebox.showinfo('学習の準備',str(exc));return
        self.model_dir=make_output_directory('糸識別モデル.pt',ROOT/'learning_models')
        self.log_path=self.model_dir/'training.log'
        env=os.environ.copy();env['PYTHONPATH']=str(DEPS);env['PYTHONIOENCODING']='utf-8'
        self.log_handle=self.log_path.open('w',encoding='utf-8')
        command=[sys.executable,'-S','-u',str(ROOT/'filament_learning.py'),'--project',str(self.project),'--output',str(self.model_dir)]
        self.process=subprocess.Popen(command,env=env,stdout=self.log_handle,stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.busy=True;self.train_button.config(state='disabled');self.status.set('学習中です。完了までお待ちください。')

    def poll(self):
        if self.busy and self.process:
            result=self.process.poll()
            if result is None:
                try:
                    text=self.log_path.read_text(encoding='utf-8',errors='replace').splitlines()
                    if text:self.status.set('学習中：'+text[-1])
                except OSError:pass
            else:
                self.log_handle.close();self.busy=False;self.train_button.config(state='normal')
                if result==0 and (self.model_dir/'model.pt').exists():
                    report=json.loads((self.model_dir/'training_report.json').read_text(encoding='utf-8'))
                    if not report.get('recommended_for_preview',False):
                        self.status.set('学習は終了しましたが、評価基準に届かないため使用モデルを更新していません。')
                        messagebox.showwarning('学習結果を確認','評価用の指定画素でIoU 50％・適合率70％に届きませんでした。\nモデルは保存しましたが、自動では採用していません。\n学習結果フォルダーのtraining_report.jsonを確認してください。\nこの基準を超えても、長さの精度を保証するものではありません。')
                        self.window.after(500,self.poll)
                        return
                    latest={'path':str((self.model_dir/'model.pt').resolve())}
                    (ROOT/'learning_models/latest_model.json').write_text(json.dumps(latest,ensure_ascii=False),encoding='utf-8')
                    self.status.set('学習終了。解析画面で「最新の学習モデルを使う」を押し、検出画像を確認してください。')
                    messagebox.showinfo('学習終了','学習・調整・評価の動画を分けて検証しました。\n解析画面で「最新の学習モデルを使う」を押してください。\n糸全体や長さの精度は、検出画像と手動測定で別に確認が必要です。')
                else:
                    self.status.set('学習に失敗しました。学習結果フォルダーのtraining.logを確認してください。')
                    messagebox.showerror('学習できませんでした',str(self.log_path))
        self.window.after(500,self.poll)

    def open_model_folder(self):
        folder=getattr(self,'model_dir',ROOT/'learning_models');folder.mkdir(exist_ok=True,parents=True);os.startfile(str(folder))

    def close(self):
        if self.busy:
            if not messagebox.askyesno('学習中','学習を中断して閉じますか？ 教師データは保存されています。'):return
            self.process.terminate();self.window.after(100,self.finish_close);return
        if self.can_leave():self.window.destroy()

    def finish_close(self):
        if self.process.poll() is None:self.window.after(100,self.finish_close);return
        self.log_handle.close();self.window.destroy()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--project');cli=parser.parse_args()
    root=tk.Tk();Labeler(root,cli.project);root.mainloop()
