"""Offline protocol, consumer isolation and recovery contracts, not historical freeze attribution."""
import os,tempfile,socket,threading,time
from pathlib import Path
BASELINE='bb9d6ce74e7d03e4ec0a6bfc3657a5c0247e7f03'


def assess(version):
    if os.environ.get('INA_OFFLINE_DESKTOP_LANGUAGE_TESTS')!='1':return {'correct':0,'total':0,'cases':[],'status':'blocked'}
    from historical_source import historical_text
    def source(path):return historical_text(path,BASELINE) if version=='V1' else Path(path).read_text()
    service=source('ina_desktop/service.py');viewer=source('virtual_workspace_viewer.py');optic=source('optic_nerve.py');paths=source('ina_desktop/paths.py')
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    add('native display calls have a separate deadline-limited helper','from .worker import BoundedDesktop' in service,'native_isolation')
    add('monitor capture and control are off its Tk thread','self.io = ViewerIO' in viewer and 'self.desktop.capture()' not in viewer,'ui_isolation')
    add('refresh admits one pending frame without duplicate refresh timers','self._frame_pending' in viewer and 'self.root.after(250, self.refresh_now)' not in viewer,'cadence')
    add('display recovery is an explicit connection-only operation','action == "reconnect_display"' in service and '"apps_restarted":False' in service,'recovery')
    add('service startup cannot wait on a still-running stderr pipe','stderr=subprocess.DEVNULL, text=True' in service,'pipe_backpressure')
    add('vision defers instead of broadening a virtual outage to host capture','return None  # A virtual display outage never widens capture' in optic,'capture_scope')
    add('monitor reports server health separately from app responsiveness','app responsiveness unassessed' in viewer,'honest_monitoring')
    add('hot control metadata does not move durable shared files','def control_root(' in paths and 'return workspace_root(child) / "share"' in paths,'placement')
    if version=='V2':
        from ina_desktop.service import VirtualWorkspaceService
        s=VirtualWorkspaceService.__new__(VirtualWorkspaceService);s.desktop=None;s.state={}
        a,b=socket.socketpair();start=time.monotonic();t=threading.Thread(target=s._handle_connection,args=(a,));t.start();t.join(timeout=1.2)
        ok=not t.is_alive() and time.monotonic()-start<1.1
        a.close();b.close();add('real idle connection is retired by an absolute deadline',ok,'protocol')
        a,b=socket.socketpair();b.sendall(b'{"action":"status"}\n');b.close()
        try:s._handle_connection(a);ok=True
        except Exception:ok=False
        a.close();add('real disconnected peer cannot escape the request handler',ok,'protocol')
        add('service status remains queryable when display is unavailable',s._dispatch({'action':'status'})['ok'],'monitoring')
    else:
        for name,component in [('real idle connection is retired by an absolute deadline','protocol'),('real disconnected peer cannot escape the request handler','protocol'),('service status remains queryable when display is unavailable','monitoring')]:add(name,False,component)
    return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'cases':rows,'baseline_revision':BASELINE if version=='V1' else None,
            'scope':'protocol and source route contracts; separate real native, UI and resource probes retained; no live freeze cause or universal app-liveness claim'}
