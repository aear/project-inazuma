"""Source-only tests; native and adversarial fixtures require verified shutdown."""
import os,json,socket,time,threading,queue
from pathlib import Path
from types import SimpleNamespace as N
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_DESKTOP_LANGUAGE_TESTS')!='1':raise SkipTest('requires isolated verified-shutdown fixtures')
import pytest
from ina_desktop.service import VirtualWorkspaceService
from ina_desktop import client
from ina_desktop.viewer_io import ViewerIO
from virtual_workspace_viewer import WorkspaceViewer
from conversation_grounding import plan_conversation_reply
from benchmarks.benchmark_conversation_grounding import scene_for


def service(tmp_path):
    # Avoid invoking real workspace configuration or starting devices.
    s=VirtualWorkspaceService.__new__(VirtualWorkspaceService);s.desktop=None;s.state={'status':'running','ready':True};s.input_enabled=True
    return s


def test_status_remains_available_without_a_display(tmp_path):
    s=service(tmp_path);result=s._dispatch({'action':'status'})
    assert result['ok'] and result['display_health']['status']=='not_probed'


def test_idle_peer_has_an_absolute_deadline_and_cannot_own_service(tmp_path):
    s=service(tmp_path);a,b=socket.socketpair();started=time.monotonic()
    thread=threading.Thread(target=s._handle_connection,args=(a,));thread.start();thread.join(timeout=1.2)
    assert not thread.is_alive() and time.monotonic()-started<1.1
    assert json.loads(b.recv(4096))['ok'] is False
    a.close();b.close()


def test_disconnected_client_does_not_raise_out_of_service(tmp_path):
    s=service(tmp_path);a,b=socket.socketpair();b.sendall(b'{"action":"status"}\n');b.close()
    s._handle_connection(a);a.close()


def test_service_receive_budget_rejects_large_request_without_dispatch(tmp_path):
    class Connection:
        def __init__(self):self.left=140000;self.reply=None
        def settimeout(self,value):assert value<=.5
        def recv(self,size):n=min(size,self.left);self.left-=n;return b'x'*n
        def sendall(self,data):self.reply=json.loads(data)
    s=service(tmp_path);c=Connection();s._dispatch=lambda req:(_ for _ in ()).throw(AssertionError('not admitted'))
    s._handle_connection(c);assert not c.reply['ok']


def test_client_drip_response_cannot_extend_absolute_deadline(tmp_path,monkeypatch):
    path=tmp_path/'socket';server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(str(path));server.listen(1)
    def drip():
        conn,_=server.accept()
        with conn:
            conn.recv(4096)
            try:
                for b in b'{"ok":true}\n':conn.sendall(bytes([b]));time.sleep(.04)
            except OSError:pass
        server.close()
    thread=threading.Thread(target=drip,daemon=True);thread.start();monkeypatch.setattr(client,'socket_path',lambda child:path)
    started=time.monotonic();result=client.send_command('Fixture',{'action':'status'},timeout=.12)
    assert not result['ok'] and time.monotonic()-started<.35
    thread.join(timeout=1)


def test_frame_result_survives_a_burst_of_control_results():
    io=ViewerIO.__new__(ViewerIO);io.results=queue.Queue(maxsize=16);io.frames=queue.Queue(maxsize=1)
    io._result({'kind':'frame','ok':True,'ppm':b'frame'})
    for i in range(100):io._result({'kind':'command','ok':True})
    assert io.frames.get_nowait()['ppm']==b'frame'


def test_monitor_clicks_use_actual_preview_geometry_and_ignore_letterbox():
    viewer=WorkspaceViewer.__new__(WorkspaceViewer);viewer.preview_size=(400,200);viewer.source_size=(1920,960)
    assert viewer._coords(N(x=200,y=100))==(960,480)
    assert viewer._coords(N(x=500,y=100)) is None


def test_monitor_refresh_admits_one_pending_frame_and_no_extra_timer():
    viewer=WorkspaceViewer.__new__(WorkspaceViewer);viewer._closed=False;viewer._frame_pending=False;calls=[]
    viewer.io=N(submit=lambda job:calls.append(job) or True);viewer.canvas=N(winfo_width=lambda:1280,winfo_height=lambda:720)
    viewer.refresh_now();viewer.refresh_now();assert len(calls)==1 and viewer._frame_pending


def test_vision_display_failure_does_not_capture_host(monkeypatch):
    import optic_nerve as optic
    eye=optic.DesktopOpticNerve.__new__(optic.DesktopOpticNerve);eye.child='Fixture';eye._workspace_capture=None;eye.virtual_workspace_required=True
    eye._refresh_window_capture=lambda:(_ for _ in ()).throw(AssertionError('must not access host capture'))
    monkeypatch.setattr(optic,'workspace_status',lambda child:{'ready':True,'display':':177'})
    monkeypatch.setattr(optic,'X11Desktop',lambda display:(_ for _ in ()).throw(RuntimeError('unavailable')))
    assert eye.capture_frame() is None
    monkeypatch.setattr(optic,'workspace_status',lambda child:{})
    assert eye.capture_frame() is None


def test_location_polar_questions_keep_complete_noun_phrase():
    from language_intelligence import analyze_utterance
    for text,subject,theme in [('Is the silver compass under the table?','the silver compass','under the table'),('Was my blue notebook beside the lamp?','my blue notebook','beside the lamp')]:
        c=analyze_utterance(text)['clauses'][0]
        assert c['subject']==subject and c['arguments']['theme']==theme,(text,c)


def test_polite_location_projection_uses_only_attributed_source():
    text='Could you tell me where the silver compass is?'
    plan=plan_conversation_reply(text,scene_for(['The silver compass is under the table.'],text))
    assert plan['answer_candidate']=='You said that the silver compass is under the table.',plan
    assert plan['query']['question_projection']['source']==text
    assert not plan['truth_certified'] and plan['choice_required'] and plan['outward_text'] is None


def test_polite_projection_does_not_strip_negation_scope_or_grant_action():
    for text in ['Could you tell me where the compass is not?','Could you tell me where the compass is if it moves?','Could you tell me where the compass or lantern is?','Could you reboot now?']:
        p=plan_conversation_reply(text,scene_for(['The compass is under the table.'],text))
        assert p['answer_candidate'] is None and p['outward_text'] is None


def test_shift_is_released_if_a_shifted_key_cannot_be_injected():
    from ina_desktop.x11 import X11Desktop
    desktop=X11Desktop.__new__(X11Desktop);calls=[]
    def key(name,pressed):
        calls.append((name,pressed))
        if name=='A' and pressed:raise ValueError('fixture keyboard cannot map A')
    desktop.key=key
    with pytest.raises(ValueError):desktop.type_text('A')
    assert calls[-1]==('Shift_L',False)


def test_control_metadata_can_use_fast_storage_without_moving_shares(monkeypatch,tmp_path):
    import ina_desktop.paths as paths
    monkeypatch.setattr('storage_layout.fast_runtime_path',lambda *a,**kw:tmp_path/'fast/status.json')
    assert paths.status_path('Fixture')==tmp_path/'fast/status.json'
    monkeypatch.delenv('XDG_RUNTIME_DIR',raising=False)
    assert paths.socket_path('Fixture').parent != paths.control_root('Fixture')
    assert len(os.fsencode(paths.socket_path('Fixture'))) <= 100
    assert paths.share_root('Fixture')==Path('AI_Children/Fixture/memory/virtual_workspace/share')


def test_bad_frame_does_not_escape_tk_callback(monkeypatch):
    import virtual_workspace_viewer as viewer
    obj=WorkspaceViewer.__new__(WorkspaceViewer);messages=[];obj.status_var=N(set=messages.append)
    monkeypatch.setattr(viewer.tk,'PhotoImage',lambda **kw:(_ for _ in ()).throw(RuntimeError('fixture decode error')))
    obj._paint_frame({'ppm':b'bad'})
    assert 'could not be displayed' in messages[0]


def test_partial_native_pipe_reply_cannot_bypass_deadline():
    import subprocess,sys
    from ina_desktop.worker import BoundedDesktop,DisplayUnavailable
    desktop=BoundedDesktop.__new__(BoundedDesktop);desktop.timeout=.1;desktop._lock=threading.RLock();desktop.last_health={'completed_operations':0}
    desktop.process=subprocess.Popen([sys.executable,'-u','-c','import sys,time;sys.stdout.buffer.write(bytes([0,0,0,20])+b"abc");sys.stdout.buffer.flush();time.sleep(10)'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    os.set_blocking(desktop.process.stdin.fileno(),False);os.set_blocking(desktop.process.stdout.fileno(),False)
    started=time.monotonic()
    try:
        with pytest.raises(DisplayUnavailable):desktop.request('size')
        assert time.monotonic()-started<.5 and desktop.process is None
    finally:desktop.close()


def test_stale_controls_are_discarded_while_release_is_retained(monkeypatch):
    import ina_desktop.viewer_io as lane
    io=ViewerIO.__new__(ViewerIO);io.child='Fixture';io.jobs=queue.Queue(maxsize=64);io.results=queue.Queue(maxsize=16);io.frames=queue.Queue(maxsize=1);io.stopped=threading.Event();io.capture=None
    io.jobs.put({'kind':'command','queued_at':time.monotonic()-2,'command':{'action':'key','keysym':'a','pressed':True}})
    io.jobs.put({'kind':'command','queued_at':time.monotonic()-2,'command':{'action':'release_inputs'}})
    calls=[]
    def send(child,command,**kw):calls.append(command['action']);io.stopped.set();return {'ok':True}
    monkeypatch.setattr(lane,'send_command',send)
    io._run()
    assert calls==['release_inputs','release_inputs']
    assert 'stale control' in io.results.get_nowait()['error']
