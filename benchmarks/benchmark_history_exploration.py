"""Offline before/after control-path comparison; no real history is consumed."""
import os
SNAPSHOT = '5b2aa71655f8c35bdef8e6612e735ca73f3675e8a0c2420e78ed6671fcba2921'


def bridge_fixture(source):
    import ast, asyncio, time
    from types import SimpleNamespace as NS
    state = {'pending_messages': 1000}
    policy = {'available': True, 'enabled': True, 'choice_only': True,
              'request_id': 'obsolete-startup-request', 'guild_id': '30'}
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'InaDiscordClient')
    names = {'_start_requested_history_read', '_start_language_review_if_ready', '_consume_history_exploration_choice'}
    shell = ast.parse('from __future__ import annotations\nclass Client: pass\n')
    shell.body[1].body = [n for n in cls.body if getattr(n, 'name', '') in names]
    def update(key, value): state[key] = value
    env = {'asyncio': asyncio, 'time': time, 'load_root_config': lambda: {},
           'load_access_policy': lambda config: policy,
           'get_inastate': lambda key: state, 'update_inastate': update,
           'get_language_review_policy': lambda: {'enabled': True, 'pressure_messages': 1, 'cooldown_seconds': 0}}
    exec(compile(ast.fix_missing_locations(shell), '<synthetic history controls>', 'exec'), env)
    c = env['Client'](); c.child = 'Fixture'; c._language_review_task = None; c.reads = []
    async def storage(function, *args, default=None, **kwargs): return function(*args, **kwargs)
    async def read(**kwargs): c.reads.append(kwargs); return {'status': 'complete', 'server_history': True}
    c._storage_call = storage; c._run_language_review = read
    return c, state, policy


def assess(version):
    from pathlib import Path
    import hashlib
    baseline_revision = 'snapshot_sha256:' + SNAPSHOT
    if os.environ.get('INA_OFFLINE_INTERPRETATION_TESTS') != '1':
        return {'correct': 0, 'total': 0, 'cases': [], 'status': 'blocked', 'baseline_revision': baseline_revision}
    if version == 'V1':
        path = os.environ.get('INA_HISTORY_EXPLORATION_BASELINE')
        if not path or not Path(path).is_file():
            return {'correct': 0, 'total': 0, 'cases': [], 'status': 'blocked',
                    'scope': 'pre-change installed source was uncommitted; supply the recorded matching source snapshot',
                    'baseline_revision': baseline_revision}
        data = Path(path).read_bytes()
        if len(data) > 1024*1024 or hashlib.sha256(data).hexdigest() != SNAPSHOT:
            raise ValueError('history exploration baseline hash mismatch')
        source = data.decode()
    else: source = Path('discord_bridge.py').read_text()
    import asyncio
    from unittest.mock import patch
    rows = []
    def add(name, ok, component): rows.append({'case': name, 'correct': bool(ok), 'component': component,
        'measurement_kind': 'capability_unavailable_before_feature' if version == 'V1' and component not in {'startup','agency'} else 'behavior'})
    async def checks():
        c, _, _ = bridge_fixture(source)
        await c._start_requested_history_read()
        if c._language_review_task: await c._language_review_task
        add('obsolete startup request does not assign a read', not c.reads, 'startup')
        c, _, _ = bridge_fixture(source)
        await c._start_language_review_if_ready()
        if c._language_review_task: await c._language_review_task
        add('message pressure does not assign server history', not c.reads, 'agency')
        for choice in ('read_one_page', 'defer', 'decline'):
            c, _, _ = bridge_fixture(source)
            if not hasattr(c, '_consume_history_exploration_choice'):
                add(choice + ' is reachable as a bounded choice', False, 'choice'); continue
            record = {'schema': 'ina.history_exploration_choice/V1', 'id': 'a'*32,
                      'source': 'ina_voluntary_choice', 'guild_id': '30', 'choice': choice}
            batches = [{'batch': [record]}, {'batch': []}]
            with patch('history_exploration.claim_history_choice', lambda *a, **k: (batches.pop(0)['batch'] or [None])[0]):
                await c._consume_history_exploration_choice()
                if c._language_review_task: await c._language_review_task
                await c._consume_history_exploration_choice()
            add(choice + ' is reachable as a bounded choice', len(c.reads) == (1 if choice == 'read_one_page' else 0), 'choice')
        c, _, _ = bridge_fixture(source)
        if hasattr(c, '_consume_history_exploration_choice'):
            bad = {'schema': 'ina.history_exploration_choice/V1', 'id': 'a'*32,
                   'source': 'discord', 'guild_id': '999', 'choice': 'read_one_page'}
            with patch('history_exploration.claim_history_choice', lambda *a, **k: bad):
                await c._consume_history_exploration_choice()
            rejected = not c.reads and c._language_review_task is None
        else: rejected = False
        add('external or wrong-guild request cannot dispatch', rejected, 'authority')
    asyncio.run(checks())
    if version == 'V2':
        from history_exploration import exploration_option, request_history_exploration
        from instruction_authority import InstructionAuthorityError
        config = {'current_child': 'Fixture', 'discord': {'history_reading': {'enabled': True, 'guild_id': '30'}}}
        option = exploration_option(config)
        options = option['choices'] == ['read_one_page', 'defer', 'decline'] and not option['automatic_read']
        try: request_history_exploration('read_one_page', config=config, child='Fixture', code_authority=None); rejected = False
        except InstructionAuthorityError: rejected = True
    else: options = rejected = False
    add('discovery exposes read defer decline without starting work', options, 'availability')
    add('own-code authority required before queueing', rejected, 'authority')
    if version == 'V2':
        import tempfile
        from history_exploration import enqueue_choice, claim_history_choice, choice_path
        with tempfile.TemporaryDirectory() as td:
            cfg = {'current_child':'Fixture','discord':{'history_choice_path':str(Path(td)/'queue.json')}}
            record = {'schema':'ina.history_exploration_choice/V1','id':'a'*32,
                      'choice':'defer','source':'ina_voluntary_choice','guild_id':'30'}
            path = choice_path(cfg,'Fixture')
            empty = claim_history_choice(cfg,'Fixture') is None and not list(Path(td).iterdir())
            enqueue_choice(path,record)
            roundtrip = claim_history_choice(cfg,'Fixture') == record and claim_history_choice(cfg,'Fixture') is None
            path.write_text('corrupt synthetic state')
            try: enqueue_choice(path,record); preserved=False
            except ValueError: preserved=path.read_text()=='corrupt synthetic state'
            path.unlink()
            for _ in range(8):enqueue_choice(path,record)
            before=path.read_bytes()
            try:enqueue_choice(path,record); bounded=False
            except ValueError:bounded=path.read_bytes()==before
        from instruction_authority import seal_code_command, InstructionAuthorityError
        try:seal_code_command({'action':'discord_history_choose','source':'discord'},None); authority=False
        except InstructionAuthorityError:authority=True
    else:
        empty=roundtrip=preserved=bounded=False
        from historical_source import historical_module
        old=historical_module('instruction_authority.py','1939580d71e6f97fe0f9df11f22786f6df891a9d')
        try:old.seal_code_command({'action':'discord_history_choose','source':'discord'},None);authority=False
        except old.InstructionAuthorityError:authority=True
    for name,ok,component in (
        ('empty dispatch requires no shared-state load or control-file write',empty,'idle_io'),
        ('bounded control mailbox roundtrips a chosen outcome once',roundtrip,'transport'),
        ('malformed control data is retained instead of overwritten',preserved,'integrity'),
        ('eight-request ceiling rejects overflow without losing prior choices',bounded,'resources'),
        ('personal-tool executable-action seal covers history choices',authority,'authority')):
        add(name,ok,component)
    return {'correct': sum(r['correct'] for r in rows), 'total': len(rows), 'cases': rows,
            'baseline_revision': baseline_revision if version == 'V1' else None,
            'scope': 'recorded installed source snapshot and synthetic dispatch; not subjective desire or live access'}
