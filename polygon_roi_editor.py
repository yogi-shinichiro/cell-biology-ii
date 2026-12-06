"""Clickable polygon selection with draggable vertices, zoom, and scrolling."""
import tkinter as tk
from tkinter import messagebox, ttk
from copy import deepcopy
import math

import cv2
from PIL import Image, ImageTk
from roi_geometry import validate_polygon


class PolygonROIEditor:
    def __init__(self, parent, frame, points=None, on_apply=None,title=None,instructions=None,apply_label=None):
        self.frame = frame.copy()
        self.height, self.width = frame.shape[:2]
        self.points = deepcopy(points or [])
        self.history = []
        self.drag_index = None
        self.on_apply = on_apply
        self.window = tk.Toplevel(parent)
        self.window.title(title or "多角形の範囲指定：糸を囲むように頂点をクリック")
        sw, sh = parent.winfo_screenwidth(), parent.winfo_screenheight()
        self.window.geometry(f"{min(1000, sw-70)}x{min(820, sh-90)}+30+30")
        self.window.minsize(520, 400)
        tools = ttk.Frame(self.window, padding=6)
        tools.pack(fill="x")
        for text, command in [("1つ戻す", self.undo), ("全消去", self.clear),
                               ("＋拡大", lambda: self.zoom(1.25)), ("－縮小", lambda: self.zoom(0.8)),
                               (apply_label or "この多角形を使う", self.apply)]:
            ttk.Button(tools, text=text, command=command).pack(side="left", padx=2)
        ttk.Label(self.window, text=instructions or ("糸を囲むように3点以上クリックしてください。最後と最初の点は自動でつながります。\n"
                  "頂点はドラッグで移動できます。反射を避け、動画の途中でも糸がはみ出さないよう余白を残してください。\n"
                  "ホイールで拡大縮小、スクロールバーまたは中央ボタンで移動します。"),
                  padding=6, wraplength=min(900,sw-130)).pack(fill="x")
        self.status = tk.StringVar()
        ttk.Label(self.window, textvariable=self.status, padding=6).pack(fill="x")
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
        self.canvas.bind("<ButtonRelease-1>", lambda event: setattr(self,"drag_index",None))
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<ButtonPress-2>", lambda event: self.canvas.scan_mark(event.x,event.y))
        self.canvas.bind("<B2-Motion>", lambda event: self.canvas.scan_dragto(event.x,event.y,gain=1))
        self.scale = min((sw-140)/self.width, max(200,sh-300)/self.height)
        self.render()

    def render(self):
        dw, dh = max(1,round(self.width*self.scale)), max(1,round(self.height*self.scale))
        self.sx, self.sy = dw/self.width, dh/self.height
        image = Image.fromarray(cv2.cvtColor(self.frame,cv2.COLOR_BGR2RGB)).resize((dw,dh))
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(0,0,image=self.photo,anchor="nw")
        self.canvas.configure(scrollregion=(0,0,dw,dh))
        self.draw_points()

    def draw_points(self):
        self.canvas.delete("polygon")
        coords = [v for x,y in self.points for v in (x*self.sx,y*self.sy)]
        if len(self.points)>=3:
            self.canvas.create_polygon(*coords,fill="",outline="lime",width=2,tags="polygon")
        elif len(self.points)==2:
            self.canvas.create_line(*coords,fill="lime",width=2,tags="polygon")
        for i,(x,y) in enumerate(self.points):
            x,y=x*self.sx,y*self.sy
            self.canvas.create_oval(x-4,y-4,x+4,y+4,fill="lime",outline="white",tags="polygon")
            self.canvas.create_text(x+10,y-10,text=str(i+1),fill="white",tags="polygon")
        self.status.set(f"{len(self.points)}頂点 ／ 指定できたら「この多角形を使う」を押してください。")

    def event_point(self,event):
        x,y=self.canvas.canvasx(event.x)/self.sx,self.canvas.canvasy(event.y)/self.sy
        return [x,y] if 0<=x<=self.width-1 and 0<=y<=self.height-1 else None

    def press(self,event):
        point=self.event_point(event)
        if point is None:
            return
        self.history.append(deepcopy(self.points))
        index=min(range(len(self.points)),key=lambda i:math.hypot((self.points[i][0]-point[0])*self.sx,
                  (self.points[i][1]-point[1])*self.sy),default=None)
        if index is not None and math.hypot((self.points[index][0]-point[0])*self.sx,
                                            (self.points[index][1]-point[1])*self.sy)<=8:
            self.drag_index=index
        else:
            self.points.append(point)
            self.drag_index=None
        self.draw_points()

    def drag(self,event):
        point=self.event_point(event)
        if point is not None and self.drag_index is not None:
            self.points[self.drag_index]=point
            self.draw_points()

    def undo(self):
        if self.history:
            self.points=self.history.pop()
            self.drag_index=None
            self.draw_points()

    def clear(self):
        self.history.append(deepcopy(self.points))
        self.points=[]
        self.drag_index=None
        self.draw_points()

    def zoom(self,factor):
        self.scale=min(8,max(0.1,self.scale*factor))
        self.render()

    def wheel(self,event):
        if event.delta:
            self.zoom(1.2 if event.delta>0 else 1/1.2)
        return "break"

    def apply(self):
        try:
            points=validate_polygon(self.points,self.width,self.height)
            if self.on_apply:
                self.on_apply(points)
        except (TypeError,ValueError,OSError) as exc:
            messagebox.showerror("多角形を確認",str(exc),parent=self.window)
            return
        self.window.destroy()
