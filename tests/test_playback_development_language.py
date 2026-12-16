"""Disposable local media, explicit journal entries and public utterance fixtures."""
import os
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':raise SkipTest('shutdown-only isolated source fixtures')
import json,stat,wave
from pathlib import Path
from types import SimpleNamespace
import pytest
from ina_desktop.files import VirtualFileSystem,VirtualDrive
from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY as AUTH,InstructionAuthorityError,seal_code_command
from local_media_player import open_media,decoder_command,LocalMediaPlayer
from prospective_memory import ProspectiveMemory
from recorded_development import attach_recorded_development,compare_recorded_development
from continuity_manager import ContinuityManager
from conversation_surface import evaluation_request
def frame(text):
    from discourse_context import build_discourse_context
    return build_discourse_context(text,speaker={'id':'mira','name':'Mira'},addressee={'id':'ina','name':'Ina','is_self':True},self_identity={'id':'ina','name':'Ina','is_self':True})


def wav(root):
    path=root/'song.wav'
    with wave.open(str(path),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(8000);w.writeframes(b'\x00\x00'*800)
    return VirtualFileSystem((VirtualDrive('music','Music',root),))


def test_pinned_readonly_descriptor_and_header_validation(tmp_path):
    fs=wav(tmp_path);fd,suffix,identity=open_media(fs,'song.wav')
    try:
        assert suffix=='.wav' and identity['size_bytes']>12
        (tmp_path/'song.wav').rename(tmp_path/'moved.wav')
        (tmp_path/'song.wav').write_bytes(b'changed')
        assert os.pread(fd,4,0)==b'RIFF'
        with pytest.raises(OSError):os.write(fd,b'x')
    finally:os.close(fd)
    with pytest.raises(ValueError):open_media(fs,'song.wav')

@pytest.mark.parametrize('path',['../song.wav','/tmp/song.wav','song.m3u','a/../song.wav','https://example/song.mp4'])
def test_media_paths_cannot_expand_capabilities(path,tmp_path):
    with pytest.raises(ValueError):open_media(wav(tmp_path),path)


def test_all_path_components_reject_links(tmp_path):
    fs=wav(tmp_path);(tmp_path/'alias.wav').symlink_to(tmp_path/'song.wav')
    with pytest.raises(OSError):open_media(fs,'alias.wav')
    (tmp_path/'alias').symlink_to(tmp_path,target_is_directory=True)
    with pytest.raises(OSError):open_media(fs,'alias/song.wav')


def test_decoder_plan_isolated_and_cpu_first(monkeypatch):
    monkeypatch.setattr(Path,'lstat',lambda self:SimpleNamespace(st_mode=stat.S_IFSOCK,st_uid=os.getuid()))
    args=decoder_command(9,'.mp4',display=':93',pulse_socket='/runtime/pulse',seconds=12,start=3)
    assert '--unshare-all' in args and '--share-net' not in args and '--ro-bind-fd' in args
    assert args[args.index('-protocol_whitelist')+1]=='file'
    assert args[args.index('-format_whitelist')+1]=='mov,wav'
    assert args[args.index('-threads')+1]=='1' and '-autoexit' in args
    assert 'LP_NUM_THREADS' in args
    assert 'ina_media_private' in args and '/media/selected.mp4' in args
    assert not any('AI_Children' in arg for arg in args)
    for seconds in [0,901,True]:
        with pytest.raises(ValueError):decoder_command(9,'.wav',display=':93',pulse_socket='/runtime/pulse',seconds=seconds)
    with pytest.raises(ValueError):decoder_command(9,'.wav',display=':0',pulse_socket='/runtime/pulse',seconds=1)


def test_single_playback_stop_and_stale_timer_cannot_stop_new_choice(tmp_path,monkeypatch):
    import local_media_player as module
    calls=[]
    class Process:
        pid=999999
        done=False
        def poll(self):return 0 if self.done else None
        def wait(self,timeout):self.done=True;return 0
    monkeypatch.setattr(module,'decoder_command',lambda *a,**k:['/usr/bin/bwrap'])
    monkeypatch.setattr(module.subprocess,'Popen',lambda *a,**k:(calls.append((a,k)) or Process()))
    monkeypatch.setattr(module.os,'killpg',lambda *a:None)
    player=LocalMediaPlayer();player.audio=SimpleNamespace(root=None,start=lambda:Path('/unused'),stop=lambda:True);fs=wav(tmp_path)
    try:
        first=player.play(fs,'song.wav',display=':93',seconds=5)
        with pytest.raises(ValueError):player.play(fs,'song.wav',display=':93',seconds=5)
        player.stop();second=player.play(fs,'song.wav',display=':93',seconds=5)
        player.stop(generation=first['generation'])
        assert player.status()['active'] and second['generation']!=first['generation']
        assert not second['perception_confirmed'] and not second['automatic_continuation']
        assert calls[0][1]['start_new_session'] and calls[0][1]['pass_fds']
    finally:assert player.stop()['stopped']


def test_tool_authority_precedes_any_playback_rpc(tmp_path,monkeypatch):
    from personal_tool_runtime import execute_personal_tool_command
    import ina_desktop.client as client
    calls=[];monkeypatch.setattr(client,'send_command',lambda *a,**k:(calls.append(a) or {'ok':True}))
    for action in ['local_media_play','local_media_stop','local_media_status']:
        command={'action':action,'source':'ina_voluntary_choice','path':'song.wav','seconds':3}
        with pytest.raises(InstructionAuthorityError):execute_personal_tool_command(command,child='Fixture',project_root=tmp_path,config={})
        execute_personal_tool_command(seal_code_command(command,AUTH),child='Fixture',project_root=tmp_path,config={})
    assert len(calls)==3 and not (tmp_path/'AI_Children').exists()
    assert calls[0][1]=={'action':'local_media_play','path':'song.wav','seconds':3,'start':0}


def test_chosen_goals_and_tendencies_recover_without_private_text(tmp_path):
    memory=tmp_path/'memory';s=ProspectiveMemory(memory)
    goal=s.record(kind='goal',text='λ: revisit the melody',code_authority=AUTH)
    tendency=s.record(kind='reasoning_tendency',text='chosen approach, not a private chain',code_authority=AUTH)
    core=ContinuityManager('Fixture',memory_root=memory).load_minimum_boot_core()
    assert set(core['journal_recoverable_dimensions'])=={'active_goals','reasoning_tendencies'}
    assert 'private chain' not in json.dumps(core) and 'melody' not in json.dumps(core)
    assert s.read(tendency['id'],code_authority=AUTH)['record']['kind']=='reasoning_tendency'
    assert s.references(kind='reasoning_tendency')['records'][0]['id']==tendency['id']
    before=s.developmental_references()
    s.revise(goal['id'],expected_revision=1,state='completed',code_authority=AUTH)
    after=s.developmental_references();comparison=compare_recorded_development(before,after)
    assert comparison['dimensions']['active_goals']['retained_records']==1
    assert comparison['dimensions']['active_goals']['revised_records']==1
    assert comparison['dimensions']['active_goals']['previous_records_not_observed']==0
    assert not comparison['global_score_adjusted']
    core=ContinuityManager('Fixture',memory_root=memory).load_minimum_boot_core()
    assert core['journal_recoverable_dimensions']==['reasoning_tendencies']


def test_development_pages_bounded_and_consistent_snapshot(tmp_path):
    s=ProspectiveMemory(tmp_path/'memory')
    for i in range(12):s.record(kind='goal',text=str(i),state='completed' if i%2 else 'open',code_authority=AUTH)
    s.record(kind='reasoning_tendency',text='retain uncertainty',code_authority=AUTH)
    r=s.developmental_references(limit=3)
    assert len(r['dimensions']['active_goals']['records'])==3 and not r['dimensions']['active_goals']['complete']
    assert len(r['dimensions']['reasoning_tendencies']['records'])==1


def test_manager_records_journal_witness_without_inflating_fragment_score(tmp_path):
    m=tmp_path/'memory';s=ProspectiveMemory(m);s.record(kind='goal',text='fixture',code_authority=AUTH)
    manager=ContinuityManager('Fixture',memory_root=m)
    manager._fragment_paths=lambda:[]
    a=manager.run();b=manager.run()
    assert a['overall_continuity'] is None and b['overall_continuity'] is None
    assert b['recorded_development']['dimensions']['active_goals']['retained_records']==1
    disk=json.loads(manager.map_path.read_text());assert 'recorded_development' in disk

@pytest.mark.parametrize('text',["Did you like that song?","Have you listened to it?","Have you ever watched the video?",'What did you think of “River at Dawn”?',"Do you enjoy the melody?"])
def test_experience_and_preference_questions_do_not_invent_an_experience(text):
    from conversation_interpretation import interpret_utterance
    from conversation_grounding import plan_conversation_reply
    from benchmarks.benchmark_conversation_grounding import scene_for
    r=evaluation_request(text,frame(text));assert r,text
    assert r['owner_is_self'] and r['experience_available']=='not_assessed' and not r['opinion_inferred']
    a,b=r['topic_source_span'];assert text[a:b]==r['topic_surface']
    p=plan_conversation_reply(text,scene_for([],text),discourse=frame(text))
    assert p['clarification_candidate'] is None and p['answer_candidate'] is None
    assert interpret_utterance(text,discourse=frame(text))['evaluation_request']

@pytest.mark.parametrize('text',['Mira said "Did you like that song?"','"Have you listened to it?"','If you listened to it, did you like it?','Did she enjoy that song?', 'Did you like the song? And why?'])
def test_reporting_and_other_people_cannot_become_inas_experience(text):
    assert evaluation_request(text,frame(text)) is None


def test_restoration_after_fixture_primary_loss_preserves_both_chosen_channels(tmp_path):
    from continuity_recovery import create_capsule,restore_capsule
    import shutil
    memory=tmp_path/'primary/memory';s=ProspectiveMemory(memory)
    goal=s.record(kind='goal',text='λ: follow the unresolved harmony',code_authority=AUTH)
    tendency=s.record(kind='reasoning_tendency',text='retain competing explanations',code_authority=AUTH)
    s.revise(tendency['id'],expected_revision=1,state='deferred',code_authority=AUTH)
    from recorded_development import recovery_inventory
    capsule=create_capsule(recovery_inventory(memory)['artifacts'],tmp_path/'backup',quiescent=True)
    shutil.rmtree(tmp_path/'primary')
    restore_capsule(capsule['path'],tmp_path/'restored')
    restored=ProspectiveMemory(tmp_path/'restored/memory')
    assert restored.read(goal['id'],code_authority=AUTH)['record']['text']=='λ: follow the unresolved harmony'
    assert restored.read(tendency['id'],code_authority=AUTH)['record']['state']=='deferred'
    assert [r['revision'] for r in restored.read(tendency['id'],code_authority=AUTH)['history']]==[1,2]
    core=ContinuityManager('Fixture',memory_root=tmp_path/'restored/memory').load_minimum_boot_core()
    assert set(core['journal_recoverable_dimensions'])=={'active_goals','reasoning_tendencies'}


def test_dashboard_reports_both_journal_channels_without_text(tmp_path,monkeypatch):
    import monitoring_dashboard as dashboard
    memory=tmp_path/'memory';s=ProspectiveMemory(memory)
    s.record(kind='reasoning_tendency',text='do not expose chosen private wording',code_authority=AUTH)
    monkeypatch.setattr(dashboard,'_child_memory',lambda:memory)
    cards,rows=dashboard._continuity()
    row=next(row for row in rows if row[0]=='Recorded reasoning tendencies')
    assert '1 references' in row[1] and 'private wording' not in json.dumps(row)
    assert dict(cards)['Overall']=='unmeasured'


def test_decoder_diagnostic_is_bounded_and_stale_output_is_not_adopted():
    import io
    p=LocalMediaPlayer();p.generation='current'
    p._read_error(io.BytesIO(b'a'*20000),'old')
    assert p.decoder_error is None
    p._read_error(io.BytesIO(b'b'*20000),'current')
    assert p.decoder_error['truncated'] and len(p.decoder_error['text'])==8192
    assert p.decoder_error['instruction_authority']=='none'


def test_private_audio_configuration_has_no_hardware_or_user_service_fallback():
    from local_media_audio import CONFIG
    assert 'support.null-audio-sink' in CONFIG
    assert 'api.alsa' not in CONFIG and 'bluez' not in CONFIG
    source=Path('local_media_audio.py').read_text()
    assert "'--unshare-all'" in source and "'--clearenv'" in source
    assert '/run/user' not in source and '/dev/snd' not in source
    supervisor=Path('local_media_audio_supervisor.py').read_text()
    assert "'--profile','policy'" in supervisor


def test_service_playback_does_not_accept_a_caller_supplied_audio_server(tmp_path,monkeypatch):
    from ina_desktop.service import VirtualWorkspaceService
    import ina_desktop.service as service
    s=VirtualWorkspaceService.__new__(VirtualWorkspaceService);s.desktop=object();s.child='Fixture';s.display=':98'
    calls=[];s.media_player=SimpleNamespace(request_play=lambda *a,**k:(calls.append((a,k)) or {'active':True}))
    monkeypatch.setattr(service,'load_config',lambda:(_ for _ in ()).throw(AssertionError('configuration read on desktop thread')))
    r=s._dispatch({'action':'local_media_play','path':'song.wav','pulse_socket':'/run/user/1000/pulse/native'})
    assert r['ok'] and 'pulse_socket' not in calls[0][1]
    monkeypatch.setattr(service,'load_config',lambda:{'music_folder_path':str(tmp_path)})
    assert calls[0][0][0]().drives['music'].root==tmp_path


def test_stalled_preparation_cancels_without_blocking_control_or_replaying(tmp_path,monkeypatch):
    import threading,time
    import local_media_player as module
    entered=threading.Event();release=threading.Event();finished=threading.Event();calls=[]
    real=module.open_media
    def stalled(*args):
        entered.set();release.wait(1)
        try:return real(*args)
        finally:finished.set()
    monkeypatch.setattr(module,'open_media',stalled)
    monkeypatch.setattr(module.subprocess,'Popen',lambda *a,**k:calls.append(a))
    player=LocalMediaPlayer();fs=wav(tmp_path)
    started=time.monotonic();player.request_play(fs,'song.wav',display=':98',seconds=2)
    assert entered.wait(.2)
    assert player.stop()['cancel_requested'] and player.status()['pending']
    assert time.monotonic()-started<.3
    with pytest.raises(ValueError):player.request_play(fs,'song.wav',display=':98',seconds=2)
    release.set();assert finished.wait(.5)
    deadline=time.monotonic()+.5
    while player.status()['pending'] and time.monotonic()<deadline:time.sleep(.005)
    assert player.status()['state']=='cancelled' and not calls


def test_cancel_during_process_creation_never_grants_late_decoder(tmp_path,monkeypatch):
    import threading,time
    import local_media_player as module
    entered=threading.Event();release=threading.Event();saved=[]
    class Process:
        pid=999999;done=False
        def poll(self):return 0 if self.done else None
        def wait(self,timeout):self.done=True;return 0
    def spawn(args,**kwargs):
        gate=int(args[args.index('--gate')+1]);saved.append(os.dup(gate))
        entered.set();release.wait(1);return Process()
    monkeypatch.setattr(module,'decoder_command',lambda *a,**k:['/usr/bin/bwrap'])
    monkeypatch.setattr(module.subprocess,'Popen',spawn)
    monkeypatch.setattr(module.os,'killpg',lambda *a:None)
    p=LocalMediaPlayer();p.audio=SimpleNamespace(root=None,start=lambda:Path('/unused'),stop=lambda:True)
    p.request_play(wav(tmp_path),'song.wav',display=':98',seconds=2)
    assert entered.wait(.3);assert p.stop()['cancel_requested'];release.set()
    deadline=time.monotonic()+1
    while p.status()['pending'] and time.monotonic()<deadline:time.sleep(.005)
    assert p.status()['state']=='cancelled'
    try:assert os.read(saved[0],1)==b''
    finally:os.close(saved[0])


def test_worker_eof_gate_exits_without_executing_decoder():
    import subprocess,sys
    read,write=os.pipe();os.close(write)
    try:
        p=subprocess.run([sys.executable,'-I','local_media_worker.py','--gate',str(read),'3','/usr/bin/bwrap','--help'],pass_fds=(read,),capture_output=True,timeout=2)
        assert p.returncode==0 and not p.stdout and not p.stderr
    finally:os.close(read)


def test_worker_can_only_tighten_inherited_resource_limits(monkeypatch):
    import local_media_worker as worker
    calls=[]
    monkeypatch.setattr(worker.resource,'setrlimit',lambda kind,pair:calls.append(pair))
    infinity=worker.resource.RLIM_INFINITY
    for inherited,expected in [((1024,2048),(1024,2048)),((infinity,infinity),(4096,4096)),((512,infinity),(512,4096)),((0,0),(0,0))]:
        monkeypatch.setattr(worker.resource,'getrlimit',lambda kind:inherited)
        worker._tighten(worker.resource.RLIMIT_AS,4096)
        assert calls[-1]==expected
