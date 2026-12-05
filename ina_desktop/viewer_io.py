"""Single bounded I/O lane for the visible monitor. Never calls Tk from its worker."""
from __future__ import annotations
import queue,threading,time
from .client import workspace_status,send_command
from .worker import BoundedDesktop


class ViewerIO:
    def __init__(self,child):
        self.child=child;self.jobs=queue.Queue(maxsize=64);self.results=queue.Queue(maxsize=16);self.frames=queue.Queue(maxsize=1)
        self.stopped=threading.Event();self.capture=None;self.generation=None
        self.thread=threading.Thread(target=self._run,name='workspace-viewer-io',daemon=True);self.thread.start()
    def submit(self,job):
        try:self.jobs.put_nowait({**job,"queued_at":time.monotonic()});return True
        except queue.Full:return False
    def _result(self,value):
        target=self.frames if value.get("kind")=="frame" else self.results
        if target.full():
            try:target.get_nowait()
            except queue.Empty:pass
        target.put_nowait(value)
    def _run(self):
        try:
            while not self.stopped.is_set():
                try:job=self.jobs.get(timeout=.2)
                except queue.Empty:continue
                started=time.monotonic()
                try:
                    if job['kind']=='command':
                        command=job['command']
                        release=command.get('action')=='release_inputs' or (command.get('action') in {'key','mouse_button'} and command.get('pressed') is False)
                        if not release and time.monotonic()-job.get('queued_at',started)>.3:
                            self._result({'kind':'command','ok':False,'error':'stale control discarded; not replayed'});continue
                        result=send_command(self.child,job['command'],timeout=1.5)
                        self._result({'kind':'command',**result})
                        continue
                    status=workspace_status(self.child)
                    if not status.get('ready'):raise RuntimeError('workspace not ready')
                    generation=(status.get('display'),status.get('display_process_pid'),status.get('rebooted_at') or status.get('started_at'))
                    if self.capture is None or generation!=self.generation:
                        if self.capture:self.capture.close()
                        self.capture=BoundedDesktop(status['display']);self.generation=generation
                    frame=self.capture.capture(max_width=job['width'],max_height=job['height'])
                    self._result({'kind':'frame','ok':True,'ppm':frame.ppm(),'preview_size':(frame.width,frame.height),
                                  'source_size':self.capture.source_size,'elapsed_ms':round((time.monotonic()-started)*1000,2),
                                  'display':status['display'],'health':self.capture.last_health})
                except Exception as exc:
                    if self.capture:self.capture.close();self.capture=None
                    self._result({'kind':job['kind'],'ok':False,'error':str(exc),'elapsed_ms':round((time.monotonic()-started)*1000,2)})
        finally:
            if self.capture:self.capture.close()
            send_command(self.child,{'action':'release_inputs'},timeout=1.5)
    def close(self):
        self.stopped.set()
        # No join on the UI thread: a slow status-file read must not freeze Close.
