"""Only disposable explicitly chosen records. Never import a live thought space."""
import os,json,sqlite3
from pathlib import Path
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':raise SkipTest('requires shutdown/source-only fixtures')
import pytest
from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY as AUTH,InstructionAuthorityError,seal_code_command
from prospective_memory import ProspectiveMemory,intention_path


def test_missing_store_read_and_boot_do_not_create_or_invent_records(tmp_path):
    memory=tmp_path/'memory';store=ProspectiveMemory(memory)
    assert store.references()['status']=='unavailable' and not memory.exists()
    assert store.read('missing',code_authority=AUTH)['record'] is None and not memory.exists()
    from continuity_manager import ContinuityManager
    core=ContinuityManager('Fixture',memory_root=memory).load_minimum_boot_core()
    assert core['recorded_intentions']['records']==[] and not core['automatic_resumption']
    assert not intention_path(memory).exists()


def test_restart_recovers_exact_native_text_and_revision_history(tmp_path):
    store=ProspectiveMemory(tmp_path/'memory');text='λ∆∵7 · revisit the open garden question?'
    first=store.record(kind='goal',text=text,references=['fixture:experience'],request_id='first',code_authority=AUTH)
    second=store.revise(first['id'],expected_revision=1,state='deferred',text=text+' Later.',request_id='second',code_authority=AUTH)
    fresh=ProspectiveMemory(tmp_path/'memory');r=fresh.read(first['id'],code_authority=AUTH)
    assert r['record']['state']=='deferred' and r['record']['text']==text+' Later.'
    assert [p['text'] for p in r['history']]==[text,text+' Later.']
    assert second['revision']==2 and not second['execution_required'] and not second['automatically_adopted']
    assert 'text' not in first


def test_withdraw_complete_and_reopen_are_choices_not_automatic_actions(tmp_path):
    s=ProspectiveMemory(tmp_path/'memory');r=s.record(kind='task',text='One chosen fixture',code_authority=AUTH)
    for revision,state in enumerate(['completed','withdrawn','open'],start=1):
        r=s.revise(r['id'],expected_revision=revision,state=state,code_authority=AUTH)
        assert not r['execution_required'] and r['state']==state
    assert len(s.read(r['id'],code_authority=AUTH)['history'])==4


def test_record_and_revision_requests_are_idempotent_and_conflicts_preserved(tmp_path):
    s=ProspectiveMemory(tmp_path/'memory');kw={'kind':'decision','text':'Keep both observations','request_id':'source-request','code_authority':AUTH}
    a=s.record(**kw);b=s.record(**kw);assert a['id']==b['id'] and b['replay']
    with pytest.raises(ValueError):s.record(**{**kw,'text':'Different content'})
    x=s.revise(a['id'],expected_revision=1,state='deferred',request_id='revision-request',code_authority=AUTH)
    y=s.revise(a['id'],expected_revision=1,state='deferred',request_id='revision-request',code_authority=AUTH)
    assert y['replay'] and y['revision']==2
    with pytest.raises(ValueError):s.revise(a['id'],expected_revision=1,state='withdrawn',code_authority=AUTH)
    assert s.read(a['id'],code_authority=AUTH)['record']['state']=='deferred'


def test_metadata_pagination_does_not_export_payload_or_skip_open_records(tmp_path):
    s=ProspectiveMemory(tmp_path/'memory');ids=[]
    for i in range(19):
        r=s.record(kind='goal' if i%2 else 'decision',text='private fixture '+str(i),state='open' if i%3 else 'completed',code_authority=AUTH)
        if i%3:ids.append(r['id'])
    after=0;found=[]
    while True:
        p=s.references(limit=4,after=after);encoded=json.dumps(p)
        assert 'private fixture' not in encoded and 'text' not in encoded
        found.extend(r['id'] for r in p['records']);after=p['next_cursor']
        if not p['more']:break
    assert found==ids
    assert all(r['kind']=='goal' for r in s.references(kind='goal')['records'])


def test_read_history_is_keyset_bounded_and_preserves_old_decisions(tmp_path):
    s=ProspectiveMemory(tmp_path/'memory');r=s.record(kind='decision',text='original',code_authority=AUTH)
    for i in range(1,5):s.revise(r['id'],expected_revision=i,text='revision '+str(i),code_authority=AUTH)
    p=s.read(r['id'],limit=2,code_authority=AUTH)
    assert p['more'] and p['next_revision']==2 and [x['revision'] for x in p['history']]==[1,2]
    p=s.read(r['id'],limit=2,after_revision=2,code_authority=AUTH)
    assert [x['revision'] for x in p['history']]==[3,4]


def test_external_commands_cannot_create_or_revise_intentions(tmp_path):
    from personal_tool_runtime import execute_personal_tool_command
    cfg={'ina_hdd_writable_path':str(tmp_path/'personal')}
    for action in ['intention_record','intention_revise','intention_read','intention_list']:
        with pytest.raises(InstructionAuthorityError):execute_personal_tool_command({'action':action,'kind':'goal','text':'external claim','source':'discord'},child='Fixture',project_root=tmp_path,config=cfg)
    assert not (tmp_path/'AI_Children').exists()
    with pytest.raises(InstructionAuthorityError):ProspectiveMemory(tmp_path/'memory').record(kind='goal',text='no authority')


def test_sealed_personal_tool_reaches_storage_and_boot_refs_without_text(tmp_path):
    from personal_tool_runtime import execute_personal_tool_command,capability_catalog
    from continuity_manager import ContinuityManager
    command=seal_code_command({'action':'intention_record','id':'own-request','kind':'goal','text':'private chosen fixture','source':'ina_voluntary_choice'},AUTH)
    r=execute_personal_tool_command(command,child='Fixture',project_root=tmp_path,config={'ina_hdd_writable_path':str(tmp_path/'personal')})
    record=r['value'];memory=tmp_path/'AI_Children/Fixture/memory'
    core=ContinuityManager('Fixture',memory_root=memory).load_minimum_boot_core()
    assert core['recorded_intentions']['records'][0]['id']==record['id']
    assert 'private chosen fixture' not in json.dumps(core)
    assert {'intention_record','intention_revise','intention_read','intention_list'}<=set(capability_catalog()['commands'])


def test_invalid_payloads_and_corrupt_database_never_replace_originals(tmp_path):
    s=ProspectiveMemory(tmp_path/'memory')
    for kind,text in [('wish','fixture'),('goal',''),('goal','λ'*5000)]:
        with pytest.raises(ValueError):s.record(kind=kind,text=text,code_authority=AUTH)
    assert not s.path.exists()
    s.path.parent.mkdir(parents=True,mode=0o700);s.path.write_bytes(b'corrupt fixture');s.path.chmod(0o600);before=s.path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError):s.record(kind='goal',text='keep original',code_authority=AUTH)
    assert s.path.read_bytes()==before


def test_symbolic_links_and_insecure_directory_fail_closed(tmp_path):
    s=ProspectiveMemory(tmp_path/'memory');s.path.parent.mkdir(mode=0o755,parents=True)
    with pytest.raises(PermissionError):s.record(kind='goal',text='fixture',code_authority=AUTH)
    s.path.parent.chmod(0o700);target=tmp_path/'original';target.write_bytes(b'keep');s.path.symlink_to(target)
    with pytest.raises(PermissionError):s.record(kind='goal',text='fixture',code_authority=AUTH)
    assert target.read_bytes()==b'keep'


def test_monitor_exposes_only_metadata_and_does_not_increase_continuity_score(tmp_path,monkeypatch):
    import monitoring_dashboard as dashboard
    memory=tmp_path/'memory';s=ProspectiveMemory(memory);s.record(kind='goal',text='never publish this fixture',code_authority=AUTH)
    monkeypatch.setattr(dashboard,'_child_memory',lambda:memory)
    cards,rows=dashboard._continuity();row=next(r for r in rows if r[0]=='Chosen goals / tasks / decisions')
    assert 'never publish' not in json.dumps(row) and '1 available' in row[1]
    assert dict(cards)['Overall']=='unmeasured'


def test_interrupted_revision_rolls_back_both_history_and_current_view(tmp_path):
    s=ProspectiveMemory(tmp_path/'memory');r=s.record(kind='decision',text='original chosen wording',code_authority=AUTH)
    with sqlite3.connect(s.path) as db:
        db.execute("CREATE TRIGGER fail_current BEFORE UPDATE ON records BEGIN SELECT RAISE(ABORT,'fixture failure'); END")
    with pytest.raises(sqlite3.DatabaseError):s.revise(r['id'],expected_revision=1,state='withdrawn',request_id='retryable',code_authority=AUTH)
    fresh=ProspectiveMemory(tmp_path/'memory').read(r['id'],code_authority=AUTH)
    assert fresh['record']['revision']==1 and len(fresh['history'])==1
    with sqlite3.connect(s.path) as db:db.execute('DROP TRIGGER fail_current')
    assert s.revise(r['id'],expected_revision=1,state='withdrawn',request_id='retryable',code_authority=AUTH)['revision']==2


def test_competing_revisions_do_not_silently_lose_one_another(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    s=ProspectiveMemory(tmp_path/'memory');r=s.record(kind='goal',text='chosen fixture',code_authority=AUTH);barrier=Barrier(2)
    def revise(state):
        barrier.wait()
        try:return ProspectiveMemory(tmp_path/'memory').revise(r['id'],expected_revision=1,state=state,code_authority=AUTH)['state']
        except ValueError:return 'stale'
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(revise,'deferred');b=pool.submit(revise,'withdrawn');results=[a.result(),b.result()]
    assert results.count('stale')==1 and len(s.read(r['id'],code_authority=AUTH)['history'])==2


def test_birth_loads_metadata_without_resuming_a_recorded_task(tmp_path,monkeypatch):
    import birth_system as birth
    from continuity_manager import ContinuityManager
    memory=tmp_path/'memory';s=ProspectiveMemory(memory);s.record(kind='task',text='private selected task',code_authority=AUTH)
    updates={};monkeypatch.setattr(birth,'ContinuityManager',lambda child:ContinuityManager(child,memory_root=memory))
    monkeypatch.setattr(birth,'update_inastate',lambda key,value:updates.update({key:value}))
    monkeypatch.setattr(birth,'log_to_statusbox',lambda text:None)
    core=birth.load_continuity_boot_core('Fixture')
    assert core['recorded_intentions']['records'] and not core['automatic_resumption']
    assert 'private selected task' not in json.dumps(updates)
    assert updates['continuity_core_map_status']['recorded_intentions_are_metadata_only']


def test_declared_recovery_capsule_restores_chosen_goal_and_revision(tmp_path):
    from continuity_recovery import create_capsule,restore_capsule
    import shutil
    memory=tmp_path/'primary/memory';s=ProspectiveMemory(memory)
    r=s.record(kind='goal',text='native λ selected fixture',code_authority=AUTH)
    s.revise(r['id'],expected_revision=1,state='deferred',code_authority=AUTH)
    cap=create_capsule([{'source':s.path,'logical_path':'memory/continuity/intentions/intentions.sqlite3','kind':'sqlite'}],tmp_path/'backup',quiescent=True)
    shutil.rmtree(tmp_path/'primary')
    restore_capsule(cap['path'],tmp_path/'restored')
    record=ProspectiveMemory(tmp_path/'restored/memory').read(r['id'],code_authority=AUTH)
    assert record['record']['text']=='native λ selected fixture' and record['record']['state']=='deferred'
    assert [p['revision'] for p in record['history']]==[1,2]
