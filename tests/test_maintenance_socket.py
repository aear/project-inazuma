"""Disposable IPC tests. Never mount live state for these boundary fixtures."""
import errno
import os
from pathlib import Path
import socket
import stat
import threading
from types import SimpleNamespace as N
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_DESKTOP_LANGUAGE_TESTS') != '1':
    raise SkipTest('verified shutdown and source-only room required')
import pytest
from ina_desktop import paths, client
from ina_desktop.ipc import acquire_lock, bind_control_socket, socket_identity, remove_socket
from ina_desktop.service import VirtualWorkspaceService


def runtime(monkeypatch,tmp_path):
    root=tmp_path/'runtime';root.mkdir(mode=0o700)
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(root))
    return root


def test_path_budget_uses_encoded_bytes_and_child_names_cannot_escape(monkeypatch,tmp_path):
    runtime(monkeypatch,tmp_path)
    names=['Fixture','different','../../elsewhere','長い名前'*1000]
    admitted=set()
    for name in names:
        path=paths.socket_path(name)
        assert len(os.fsencode(path))<=100
        assert path.parent.stat().st_mode & 0o777 == 0o700
        assert path==paths.socket_path(name)
        assert path not in admitted
        admitted.add(path)


def test_checkout_identity_is_separate_but_not_length_dependent(monkeypatch,tmp_path):
    runtime(monkeypatch,tmp_path)
    a=paths.socket_path('Fixture')
    monkeypatch.setattr(paths,'__file__',str(tmp_path/('deep'*80)/'ina_desktop/paths.py'))
    b=paths.socket_path('Fixture')
    assert a!=b and len(os.fsencode(b))<=100


def test_socket_stays_short_when_fast_status_path_is_deep(monkeypatch,tmp_path):
    runtime(monkeypatch,tmp_path)
    long=tmp_path/('storage'*35)/'status.json'
    monkeypatch.setattr('storage_layout.fast_runtime_path',lambda *a,**k:long)
    assert paths.status_path('Fixture')==long
    p=paths.socket_path('Fixture')
    server,identity=bind_control_socket(p)
    try:assert p.stat().st_mode & 0o777==0o600
    finally:server.close();remove_socket(p,identity)


def test_unsafe_runtime_and_symlinks_fail_closed(monkeypatch,tmp_path):
    root=runtime(monkeypatch,tmp_path);root.chmod(0o755)
    with pytest.raises(PermissionError):paths.socket_path('Fixture')
    root.chmod(0o700);alias=tmp_path/'alias';alias.symlink_to(root)
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(alias))
    with pytest.raises(PermissionError):paths.socket_path('Fixture')
    assert client.send_command('Fixture',{'action':'status'})['ok'] is False


def test_missing_or_excessively_long_runtime_uses_private_short_fallback(monkeypatch,tmp_path):
    monkeypatch.delenv('XDG_RUNTIME_DIR',raising=False)
    p=paths.socket_path('Fixture')
    assert str(p).startswith('/tmp/ina-desktop-') and len(os.fsencode(p))<=100
    deep=tmp_path/('r'*150);deep.mkdir(mode=0o700)
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(deep))
    assert paths.socket_path('Fixture')==p


def test_lock_content_is_not_truncated_by_duplicate_and_rejects_links(monkeypatch,tmp_path):
    runtime(monkeypatch,tmp_path);p=paths.lock_path('Fixture');a=acquire_lock(p)
    try:
        before=p.read_bytes();assert acquire_lock(p) is None and p.read_bytes()==before
        assert p.stat().st_mode & 0o777 == 0o600
    finally:a.close()
    p.unlink();target=tmp_path/'original';target.write_text('keep');p.symlink_to(target)
    with pytest.raises(OSError):acquire_lock(p)
    assert target.read_text()=='keep'
    p.unlink();p.hardlink_to(target)
    with pytest.raises(PermissionError):acquire_lock(p)


def test_endpoint_refuses_live_socket_regular_file_and_symlink(monkeypatch,tmp_path):
    runtime(monkeypatch,tmp_path);p=paths.socket_path('Fixture')
    server,identity=bind_control_socket(p)
    try:
        with pytest.raises(OSError) as e:bind_control_socket(p)
        assert e.value.errno==errno.EADDRINUSE and socket_identity(p)==identity
    finally:server.close();remove_socket(p,identity)
    p.write_text('keep')
    with pytest.raises(PermissionError):bind_control_socket(p)
    assert p.read_text()=='keep';p.unlink()
    target=tmp_path/'target';target.write_text('keep');p.symlink_to(target)
    with pytest.raises(PermissionError):bind_control_socket(p)
    assert target.read_text()=='keep'


def test_stale_socket_rebind_and_cleanup_only_remove_owned_endpoint(monkeypatch,tmp_path):
    runtime(monkeypatch,tmp_path);p=paths.socket_path('Fixture')
    old=socket.socket(socket.AF_UNIX);old.bind(str(p));old.close()
    server,identity=bind_control_socket(p)
    try:
        remove_socket(p,None);assert p.exists()
        remove_socket(p,(identity[0],identity[1]+1));assert p.exists()
    finally:server.close();remove_socket(p,identity)
    assert not p.exists()


def test_real_service_protocol_initial_health_and_connection_only_reconnect(monkeypatch,tmp_path):
    runtime(monkeypatch,tmp_path)
    s=VirtualWorkspaceService.__new__(VirtualWorkspaceService)
    s.child='Fixture';s.state={'ready':True,'status':'running'};s.stop_event=threading.Event();s.server=None
    s.input_enabled=True;s.xvfb=N(poll=lambda:None);s.display=':177';s.desktop=N(size=lambda:(640,480),last_health={},close=lambda:None)
    s._publish=lambda **kw:s.state.update(kw)
    connections=[]
    def factory(display):
        connections.append(display)
        return N(size=lambda:(640,480),last_health={},release_inputs=lambda:None,close=lambda:None)
    monkeypatch.setattr('ina_desktop.service.X11Desktop',factory)
    lock=acquire_lock(paths.lock_path(s.child));thread=threading.Thread(target=s._serve,daemon=True);thread.start()
    try:
        # Event instead of an arbitrary delay: readiness is the bound server.
        import time
        deadline=time.monotonic()+2
        while s.server is None and time.monotonic()<deadline:thread.join(.01)
        initial=client.send_command(s.child,{'action':'health'})
        reconnect=client.send_command(s.child,{'action':'reconnect_display'})
        again=client.send_command(s.child,{'action':'health'})
        assert initial['ok'] and reconnect['ok'] and again['ok'],(initial,reconnect,again)
        assert reconnect['apps_restarted'] is False and connections==[':177']
        assert acquire_lock(paths.lock_path(s.child)) is None
    finally:
        s.stop();thread.join(timeout=2)
        remove_socket(paths.socket_path(s.child),getattr(s,'_socket_identity',None));lock.close()
    assert not thread.is_alive()
