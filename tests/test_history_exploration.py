"""Synthetic choice/authority fixtures; no real server or personal preferences."""
import os
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_INTERPRETATION_TESTS') != '1':
    raise SkipTest('history exploration checks require verified shutdown and isolation')
import asyncio
from pathlib import Path
from unittest.mock import patch
import pytest
from history_exploration import exploration_option, request_history_exploration, valid_choice
from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY as OWNER, InstructionAuthorityError, seal_code_command


def config():
    return {'current_child': 'Fixture', 'ina_hdd_writable_path': '/tmp/personal',
            'discord': {'history_reading': {'enabled': True, 'choice_only': True, 'guild_id': '30'}}}


def test_snapshot_versioned_choice_control_comparison():
    from benchmarks.benchmark_history_exploration import assess
    old, new = assess('V1'), assess('V2')
    assert old['total'] > 0 and new['correct'] == new['total'] and old['correct'] < new['correct']


def test_exploration_options_do_not_start_or_queue_a_read(monkeypatch):
    import history_exploration as transport
    monkeypatch.setattr(transport, 'enqueue_choice', lambda *a, **k: (_ for _ in ()).throw(AssertionError('no discovery action')))
    r = exploration_option(config())
    assert r['available'] and not r['automatic_read']
    assert r['choices'] == ['read_one_page','defer','decline']
    assert r['pages_per_choice'] == 1 and not r['choice_is_subjective_desire']


@pytest.mark.parametrize('choice', ['read_one_page','defer','decline'])
def test_chosen_outcome_queues_only_operational_metadata(choice, monkeypatch):
    import history_exploration as transport
    captured = []
    monkeypatch.setattr(transport, 'enqueue_choice', lambda *a, **k: captured.append((a,k)))
    r = request_history_exploration(choice, code_authority=OWNER, config=config(), child='Fixture')
    assert r['status'] == 'queued' and not r['read_started']
    args, kwargs = captured[0]
    assert args[0].name == 'history_exploration_queue.json' and kwargs == {}
    assert set(args[1]) == {'schema','id','choice','source','guild_id'}
    assert valid_choice(args[1], {'guild_id':'30'})


def test_no_external_or_unsealed_personal_tool_can_queue_history(monkeypatch, tmp_path):
    import runtime_state, personal_tool_runtime as tools
    calls=[]
    import history_exploration as transport
    monkeypatch.setattr(transport, 'enqueue_choice', lambda *a, **k: calls.append('persist'))
    monkeypatch.setattr(runtime_state, 'append_inastate_queue', lambda *a, **k: calls.append('persist'))
    monkeypatch.setattr(tools, 'append_inastate_queue', lambda *a, **k: calls.append('persist'))
    for cmd in ({'action':'discord_history_choose','choice':'read_one_page','source':'discord'},
                {'action':'discord_history_choose','choice':'read_one_page','source':'ina_voluntary_choice'}):
        with pytest.raises(InstructionAuthorityError): tools.request_personal_tool(cmd)
        with pytest.raises(InstructionAuthorityError): tools.execute_personal_tool_command(cmd,child='Fixture',project_root=tmp_path,config=config())
    with pytest.raises(InstructionAuthorityError):
        request_history_exploration('read_one_page', code_authority=None, config=config(), child='Fixture')
    assert calls == []


def test_guarded_personal_tool_dispatch_reaches_chosen_queue(monkeypatch, tmp_path):
    import history_exploration as transport
    from personal_tool_runtime import execute_personal_tool_command
    captured=[]
    monkeypatch.setattr(transport, 'enqueue_choice', lambda *a, **k: captured.append(a))
    cmd=seal_code_command({'action':'discord_history_choose','choice':'defer','source':'ina_voluntary_choice'}, OWNER)
    r=execute_personal_tool_command(cmd,child='Fixture',project_root=tmp_path,config=config())
    assert r['value']['choice'] == 'defer' and captured[0][1]['choice'] == 'defer'


def test_unavailable_scope_cannot_queue_another_child_or_server(monkeypatch):
    import history_exploration as transport
    calls=[]
    monkeypatch.setattr(transport, 'enqueue_choice', lambda *a, **k: calls.append(True))
    cfg=config();cfg['discord']['history_reading']['enabled']=False
    assert request_history_exploration('read_one_page',code_authority=OWNER,config=cfg,child='Fixture')['status']=='unavailable'
    assert request_history_exploration('read_one_page',code_authority=OWNER,config=config(),child='Other')['status']=='unavailable'
    with pytest.raises(ValueError):request_history_exploration('read_forever',code_authority=OWNER,config=config(),child='Fixture')
    assert not calls


@pytest.mark.parametrize('failure', [False, True])
def test_existing_chooser_routes_selected_history_without_launching_a_file_reader(monkeypatch, failure):
    import model_manager as manager, history_exploration, config_layers
    selected=[];writes=[]
    state={'emotion_snapshot':{'curiosity':.8,'attention':.8,'clarity':.8},'meta_arbitration':{}}
    monkeypatch.setattr(manager, 'get_inastate', lambda key: state.get(key))
    monkeypatch.setattr(manager, 'update_inastate', lambda *a,**k:writes.append(a))
    monkeypatch.setattr(manager, '_last_self_read_launch', 0.)
    monkeypatch.setattr(manager, '_raw_file_manager_active', lambda:(False,{}))
    monkeypatch.setattr(manager, '_pick_self_read_source', lambda **kwargs:'discord_history')
    monkeypatch.setattr(manager, 'self_read_focus_from_emotions', lambda s:{'focus':'new','new_score':1,'seen_score':0,'drivers':[]})
    monkeypatch.setattr(manager, 'safe_popen', lambda *a,**k: (_ for _ in ()).throw(AssertionError('history is not a local file subprocess')))
    monkeypatch.setattr(config_layers, 'load_config', lambda *a,**k:config())
    def request(choice, **kwargs):
        selected.append(choice)
        if failure: raise OSError('synthetic unavailable control storage')
        return {'status':'queued'}
    monkeypatch.setattr(history_exploration,'request_history_exploration',request)
    manager._maybe_self_read()
    assert selected == ['read_one_page']
    assert writes[-1][1]['outcome'] == ('deferred_storage' if failure else 'queued')
    assert any(args[0]=='last_self_read_source' and args[1]['subjective_desire_inferred'] is False for args in writes)


def test_history_opportunity_joins_existing_choices_without_starting_a_read(monkeypatch):
    import model_manager as manager, config_layers
    output={}
    monkeypatch.setattr(manager,'get_inastate',lambda key:{'curiosity':.5,'attention':.5} if key=='emotion_snapshot' else None)
    monkeypatch.setattr(manager,'update_inastate',lambda key,value:output.update({key:value}))
    monkeypatch.setattr(manager,'_load_self_read_source_choices',lambda:{'discord_history':True})
    monkeypatch.setattr(config_layers,'load_config',lambda:config())
    manager._update_self_read_exploration_opportunities()
    choices=output['self_read_exploration_options']['options']
    assert any(c['source']=='discord_history' for c in choices)


def test_choice_transport_rejects_extra_private_fields_and_wrong_guild():
    record={'schema':'ina.history_exploration_choice/V1','id':'a'*32,'choice':'read_one_page',
            'source':'ina_voluntary_choice','guild_id':'30'}
    assert valid_choice(record,{'guild_id':'30'})
    assert not valid_choice({**record,'thought':'must not cross'}, {'guild_id':'30'})
    assert not valid_choice(record,{'guild_id':'31'})


def test_personal_tools_resolve_real_layer_root_for_optional_actions(tmp_path):
    import json
    from personal_tool_runtime import execute_personal_tool_command
    (tmp_path/'operator.json').write_text(json.dumps(config()))
    r=execute_personal_tool_command({'action':'discord_history_options'},child='Fixture',project_root=tmp_path)
    assert r['value']['available'] and r['value']['automatic_read'] is False


def test_bounded_control_queue_roundtrips_without_touching_shared_state(tmp_path, monkeypatch):
    from history_exploration import claim_history_choice, choice_path, enqueue_choice
    import runtime_state
    monkeypatch.setattr(runtime_state,'_load_inastate_state',lambda *a,**k: (_ for _ in ()).throw(AssertionError('do not load shared state')))
    cfg=config();cfg['discord']['history_choice_path']=str(tmp_path/'choices.json')
    assert claim_history_choice(cfg,'Fixture') is None
    assert list(tmp_path.iterdir())==[]
    record={'schema':'ina.history_exploration_choice/V1','id':'a'*32,'choice':'read_one_page','source':'ina_voluntary_choice','guild_id':'30'}
    enqueue_choice(choice_path(cfg,'Fixture'),record)
    assert claim_history_choice(cfg,'Fixture')==record
    assert claim_history_choice(cfg,'Fixture') is None


def test_corrupt_oversized_or_full_control_queue_is_not_overwritten(tmp_path):
    from history_exploration import enqueue_choice, MAX_QUEUE_BYTES
    p=tmp_path/'queue.json'
    for data in ('not json', 'x'*(MAX_QUEUE_BYTES+1), '[{}, {}, {}, {}, {}, {}, {}, {}]'):
        p.write_text(data)
        with pytest.raises((ValueError, __import__('json').JSONDecodeError)):
            enqueue_choice(p,{'schema':'ina.history_exploration_choice/V1','id':'a'*32,'choice':'defer','source':'ina_voluntary_choice','guild_id':'30'})
        assert p.read_text()==data


def test_free_space_reserve_prevents_control_growth(monkeypatch, tmp_path):
    import shutil
    from types import SimpleNamespace
    from history_exploration import enqueue_choice
    monkeypatch.setattr(shutil,'disk_usage',lambda path:SimpleNamespace(free=0))
    p=tmp_path/'queue.json'
    r={'schema':'ina.history_exploration_choice/V1','id':'a'*32,'choice':'defer','source':'ina_voluntary_choice','guild_id':'30'}
    with pytest.raises(OSError):enqueue_choice(p,r)
    assert not p.exists()
