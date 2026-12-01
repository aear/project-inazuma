"""Offline synthetic routes only: never connects or consumes real chat."""
import os
BASELINE = '1939580d71e6f97fe0f9df11f22786f6df891a9d'


def fixture(version='V2', *, state=None, messages=None, unavailable=False):
    import ast, asyncio, logging
    from pathlib import Path
    from datetime import timezone
    from types import SimpleNamespace as NS
    from discord_history import access_policy, read_server_history, metadata_allowed, text_allowed
    from historical_source import historical_text
    from discord_bridge import parse_symbolic_history_message
    source = historical_text('discord_bridge.py', BASELINE) if version == 'V1' else Path('discord_bridge.py').read_text()
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'InaDiscordClient')
    methods = [n for n in cls.body if getattr(n, 'name', '') in
               {'_ingest_message_history', '_text_recording_allowed', '_start_requested_history_read'}]
    shell = ast.parse('from __future__ import annotations\nclass Client: pass\n')
    shell.body[1].body = methods
    cfg = {'discord': {'history_reading': {'enabled': True, 'guild_id': '30',
                    'excluded_author_ids': ['2'], 'excluded_identity_tags': ['OptedOut'],
                    'request_id': 'synthetic-one-pass'}}}
    policy = access_policy(cfg, [{'user_id': '2', 'tags': ['OptedOut']}])
    if unavailable: policy['available'] = False
    captured = {'records': [], 'observations': [], 'alignments': [], 'queries': []}
    def review(observations, alignments, **kwargs):
        captured['observations'].extend(observations); captured['alignments'].extend(alignments)
        return {'pairs': []}
    def record(text, **kwargs):
        captured['records'].append((text, kwargs)); return 'synthetic-event-id'
    class Channel:
        def __init__(self, channel_id, records): self.id = channel_id; self.records = records
        def permissions_for(self, me): return NS(view_channel=True, read_message_history=True)
        async def history(self, **kwargs):
            captured['queries'].append((self.id, kwargs))
            after = int(getattr(kwargs.get('after'), 'id', 0))
            admitted = 0
            for message in self.records:
                if message.id <= after: continue
                if admitted >= kwargs['limit']: break
                admitted += 1
                yield message
    channels = [Channel(5, messages or []), Channel(6, [])]
    guild = NS(id=30, me=NS(id=99), text_channels=channels, threads=[])
    stored = dict(state or {})
    env = {'asyncio': asyncio, 'time': __import__('time'), 'timezone': timezone,
           'logger': logging.getLogger('synthetic_history_fixture'),
           'get_memory_guard_level': lambda: 'normal', 'get_inastate': lambda key: stored,
           'update_inastate': lambda key, value: stored.update(value),
           'load_root_config': lambda: cfg, 'load_access_policy': lambda config: policy,
           'metadata_allowed': metadata_allowed, 'text_allowed': text_allowed,
           'read_server_history': read_server_history, 'review_text_evidence': review,
           'build_text_symbol_links': lambda *a, **k: True, 'discord': NS(Object=lambda id: NS(id=id)),
           'SAKURA_USER_ID': 1, 'parse_symbolic_history_message': parse_symbolic_history_message}
    exec(compile(ast.fix_missing_locations(shell), '<synthetic extracted history>', 'exec'), env)
    client = env['Client'](); client.user = NS(id=99); client.child = 'SyntheticChild'
    client.text_channel = channels[0]; client.history_bridge = NS(log_conversation_turn=record)
    client.get_user = lambda uid: None
    async def no_user(uid): return None
    client.fetch_user = no_user
    client.get_guild = lambda gid: guild if gid == 30 else None
    async def storage(function, *args, default=None, **kwargs):
        return await asyncio.to_thread(function, *args, **kwargs)
    client._storage_call = storage
    client._language_review_task = None
    return client, captured, stored, policy, guild


def message(mid=11, uid=3, text='Where is the lantern?', **extra):
    from types import SimpleNamespace as NS
    from datetime import datetime, timezone
    values = dict(id=mid, author=NS(id=uid, bot=False, display_name='Synthetic'),
                  content=text, created_at=datetime.now(timezone.utc), reference=None,
                  webhook_id=None, message_snapshots=[])
    values.update(extra)
    return NS(**values)


def assess(version):
    if os.environ.get('INA_OFFLINE_HISTORY_TESTS') != '1':
        return {'correct': 0, 'total': 0, 'cases': [], 'status': 'blocked',
                'baseline_revision': BASELINE if version == 'V1' else None}
    import asyncio
    from types import SimpleNamespace as NS
    from discord_history import metadata_allowed, text_allowed, language_features, history_targets, access_policy
    rows = []
    def add(case, ok, component): rows.append({'case': case, 'correct': bool(ok), 'component': component})
    async def run():
        blocked = message(11, 2, 'synthetic-excluded-marker')
        allowed = message(12, 3, "We're here. <3")
        quoted = message(13, 3, '> synthetic-excluded-quote')
        replied = message(14, 3, 'synthetic-reply', reference=NS(resolved=blocked))
        c, captured, state, policy, guild = fixture(version, messages=[blocked, allowed, quoted, replied, message(15, 3, 'OptedOut: synthetic copied text')])
        result = await c._ingest_message_history(limit=10)
        texts = [r['text'] for r in captured['observations']]
        add('opted-out authors never reach word evidence', 'synthetic-excluded-marker' not in texts, 'consent')
        add('opted-out authors never reach conversation records',
            'synthetic-excluded-marker' not in [r[0] for r in captured['records']], 'retention')
        add('permitted original text remains available', allowed.content in texts, 'language')
        add('quoted relays are conservatively withheld', quoted.content not in texts, 'indirect_sources')
        add('replies to excluded authors are withheld', replied.content not in texts, 'indirect_sources')
        add('named attributions to excluded contacts are withheld', 'OptedOut: synthetic copied text' not in texts, 'indirect_sources')
        add('bounded diagnostics contain no excluded text', 'synthetic-excluded-marker' not in repr(result), 'privacy')
        add('original-source references accompany language surfaces',
            any(r[1]['entity_links'][0].get('language_surface', {}).get('meaning_certified') is False
                for r in captured['records']), 'provenance')
        c, captured, _, _, _ = fixture(version, state={'history_cursors': {'5': '10'}},
            messages=[message(i, 3, f'permitted-{i}') for i in range(1, 15)])
        await c._ingest_message_history(limit=2)
        add('paging resumes after the saved cursor', [r['text'] for r in captured['observations']] == ['permitted-11', 'permitted-12'], 'pagination')
        add('page has a finite request limit', all(q[1]['limit'] <= 100 for q in captured['queries']), 'resources')
        c, captured, _, _, _ = fixture(version, unavailable=True, messages=[allowed])
        result = await c._ingest_message_history(limit=2)
        add('missing consent policy admits no records', not captured['records'] and not captured['observations'], 'availability')
        add('missing consent policy defers instead of claiming completion', str(result['status']).startswith('deferred'), 'availability')
        c, captured, _, _, _ = fixture(version, messages=[allowed])
        async def unavailable_storage(function, *args, default=None, **kwargs): return default
        c._storage_call = unavailable_storage
        result = await c._ingest_message_history(limit=2)
        add('deferred storage never counts as retained language evidence', not captured['observations'] and result['new_messages'] == 0, 'resources')
    asyncio.run(run())
    current = version == 'V2'
    if current:
        _, _, _, policy, guild = fixture()
        a, pos, _ = history_targets(guild, {})
        guild.text_channels += [type(guild.text_channels[0])(7, []), type(guild.text_channels[0])(8, [])]
        a, pos, _ = history_targets(guild, {})
        b, _, _ = history_targets(guild, {'history_channel_position': pos})
        rotate = {c.id for c in a} != {c.id for c in b}
        policy = access_policy({'discord': {'history_reading': {'excluded_author_ids': ['2']}}},
                               [{'user_id': '4', 'tags': ['no training']}])
        tag_ok = policy['denied'] == frozenset({'2', '4'})
        unicode = "We're testing U.S.A. <3 — why?"
        features = language_features(unicode, reference='synthetic:1')
        chars = any(f['surface'] == "We're" for f in features['forms']) and features['meaning_certified'] is False
        no_authority = features['instruction_authority'] == 'none'
    else: rotate = tag_ok = chars = no_authority = False
    add('server channel position rotates across later channels', rotate, 'coverage')
    add('stable IDs and current social opt-outs both deny', tag_ok, 'consent')
    add('apostrophes and character forms survive as uncertain observations', chars, 'language')
    add('history language observations have no instruction authority', no_authority, 'authority')
    import ast
    from pathlib import Path
    from historical_source import historical_text
    source = historical_text('discord_bridge.py', BASELINE) if version == 'V1' else Path('discord_bridge.py').read_text()
    function = next(n for n in ast.parse(source).body if getattr(n, 'name', '') == 'format_history_review_result')
    env = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<synthetic history summary>', 'exec'), env)
    summary = env['format_history_review_result']({'status': 'complete', 'server_history': True, 'new_messages': 2})
    add('page report does not claim whole-server completion', 'bounded page' in summary, 'reporting')
    summary = env['format_history_review_result']({'status': 'deferred_consent_policy'})
    add('unavailable policy is reported as deferred', 'deferred' in summary and 'review complete' not in summary, 'reporting')
    return {'correct': sum(r['correct'] for r in rows), 'total': len(rows), 'cases': rows,
            'baseline_revision': BASELINE if version == 'V1' else None,
            'scope': 'synthetic imported/extracted routes; no live history, bot startup, delivery or learning-quality claim'}
