"""Detachable viewer/controller for Ina's persistent virtual desktop."""
from __future__ import annotations

import argparse
import json
import os
import time
import tkinter as tk
from pathlib import Path

from config_layers import load_config
from ina_desktop.client import send_command, workspace_status
from ina_desktop.paths import viewer_lock_path
from ina_desktop.viewer_io import ViewerIO
import queue

try:
    import fcntl
except Exception:  # pragma: no cover
    fcntl = None


class WorkspaceViewer:
    def __init__(self, child: str) -> None:
        self.child = str(child)
        self.desktop = None
        self.io = ViewerIO(self.child)
        self._frame_pending = False
        self._closed = False
        self._next_frame = 0.0
        self._last_frame = None
        self.preview_size = (0,0)
        self.source_size = (1920, 1080)
        self.root = tk.Tk()
        self.root.title(f"Ina Virtual Desktop — {self.child}")
        self.root.geometry("1280x760")
        self.root.minsize(640, 420)
        toolbar = tk.Frame(self.root, bg="#151923")
        toolbar.pack(fill="x")
        tk.Button(toolbar, text="Tile windows", command=self.tile).pack(side="left", padx=4, pady=4)
        tk.Button(toolbar, text="Next window", command=self.next_window).pack(side="left", padx=4, pady=4)
        tk.Button(toolbar, text="Reconnect", command=self.reconnect).pack(side="left", padx=4, pady=4)
        tk.Button(toolbar, text="Check desktop", command=self.check_health).pack(side="left", padx=4, pady=4)
        tk.Button(toolbar, text="Refresh", command=self.refresh_now).pack(side="left", padx=4, pady=4)
        self.status_var = tk.StringVar(value="Connecting to Ina's workspace…")
        tk.Label(toolbar, textvariable=self.status_var, fg="#d8deef", bg="#151923").pack(side="left", padx=10)
        self.canvas = tk.Canvas(self.root, bg="#080a10", highlightthickness=0, takefocus=True)
        self.canvas.pack(fill="both", expand=True)
        self.image_id = self.canvas.create_image(0, 0, anchor="nw")
        self.photo = None
        self._last_motion = 0.0
        self._bind_input()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(50, self._poll)

    def _command(self, action, **fields):
        if not self.io.submit({"kind":"command","command":{"action":action,**fields}}):
            self.status_var.set("Input queue busy; controls were not replayed")
            # Replace queued work with a release request to avoid held buttons.
            while True:
                try:self.io.jobs.get_nowait()
                except queue.Empty:break
            self._frame_pending=False
            self.io.submit({"kind":"command","command":{"action":"release_inputs"}})

    def _poll(self):
        if self._closed:return
        for _ in range(20):
            try:
                result=self.io.frames.get_nowait() if not self.io.frames.empty() else self.io.results.get_nowait()
            except queue.Empty:break
            if result['kind']=='frame':
                self._frame_pending=False
                if result.get('ok'):
                    self._paint_frame(result)
                else:
                    self.status_var.set("No fresh frame: "+str(result.get('error','unavailable')))
                    self._next_frame=time.monotonic()+1
            elif not result.get('ok'):
                self.status_var.set("Control unavailable: "+str(result.get('error','no response')))
            elif result.get('display')=='responsive':
                self.status_var.set("Desktop service and display responded · app responsiveness unassessed")
        now=time.monotonic()
        if self._last_frame is not None and now-self._last_frame>2:
            self.status_var.set(f"Last frame {now-self._last_frame:.1f}s ago · waiting for display")
        if not self._frame_pending and now>=self._next_frame:self.refresh_now()
        self.root.after(50,self._poll)

    def _paint_frame(self,result):
        try:
            photo=tk.PhotoImage(data=result['ppm'],format='PPM')
            self.canvas.itemconfigure(self.image_id,image=photo)
            self.photo=photo
            self.source_size=result['source_size'];self.preview_size=result['preview_size']
            self._last_frame=time.monotonic()
            self.status_var.set(f"Frame received · {result['elapsed_ms']:.0f} ms · app responsiveness unassessed")
        except Exception as exc:
            self.status_var.set("Frame could not be displayed: "+type(exc).__name__)
            self._next_frame=time.monotonic()+1

    def reconnect(self):self._command('reconnect_display')
    def check_health(self):self._command('health')

    def _bind_input(self) -> None:
        self.canvas.bind("<Motion>", self._motion)
        self.canvas.bind("<ButtonPress>", self._button_press)
        self.canvas.bind("<ButtonRelease>", self._button_release)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<KeyPress>", self._key_press)
        self.canvas.bind("<KeyRelease>", self._key_release)

    def _coords(self,event):
        width,height=self.preview_size
        if width<=0 or height<=0 or not 0<=event.x<width or not 0<=event.y<height:return None
        return (min(self.source_size[0]-1,round(event.x*self.source_size[0]/width)),
                min(self.source_size[1]-1,round(event.y*self.source_size[1]/height)))
    def _motion(self,event):
        coords=self._coords(event)
        now=time.monotonic()
        if coords and now-self._last_motion>=.05:
            self._last_motion=now;self._command('mouse_move',x=coords[0],y=coords[1])
    def _button_press(self,event):
        coords=self._coords(event)
        if coords:
            self.canvas.focus_set();self._command('mouse_move',x=coords[0],y=coords[1]);self._command('mouse_button',button=event.num,pressed=True)
    def _button_release(self,event):self._command('mouse_button',button=event.num,pressed=False)
    def _wheel(self,event):
        button=4 if event.delta>0 else 5
        self._command('mouse_button',button=button,pressed=True);self._command('mouse_button',button=button,pressed=False)
    def _key_press(self,event):
        if event.keysym:self._command('key',keysym=event.keysym,pressed=True)
    def _key_release(self,event):
        if event.keysym:self._command('key',keysym=event.keysym,pressed=False)
    def tile(self):self._command('tile')
    def next_window(self):self._command('next_window')
    def refresh_now(self):
        if self._closed or self._frame_pending:return
        width=min(4096,max(1,self.canvas.winfo_width()));height=min(2160,max(1,self.canvas.winfo_height()))
        if self.io.submit({'kind':'frame','width':width,'height':height}):self._frame_pending=True
        self._next_frame=time.monotonic()+.25

    def close(self):
        self._command('release_inputs')
        self._closed=True
        self.io.close()
        self._close_deadline=time.monotonic()+2
        self._finish_close()

    def _finish_close(self):
        if not self.io.thread.is_alive() or time.monotonic()>=self._close_deadline:
            self.root.destroy()
        else:self.root.after(50,self._finish_close)

    def run(self) -> None:
        self.root.mainloop()


def _viewer_lock(child: str):
    path = viewer_lock_path(child)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8")
    if fcntl is not None:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child")
    args = parser.parse_args()
    cfg = load_config()
    child = str(args.child or cfg.get("current_child") or "Inazuma_Yagami")
    lock = _viewer_lock(child)
    if lock is None:
        return 0
    try:
        WorkspaceViewer(child).run()
        return 0
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
