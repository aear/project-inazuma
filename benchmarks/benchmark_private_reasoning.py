"""Explicit synthetic comparison, never a probe of live private cognition."""
import os

BASELINE = '94812c53ce5b49eb560b204d576a7545ef031d3f'


def assess(version):
    if os.environ.get('INA_OFFLINE_PRIVATE_THINKING_TESTS') != '1':
        return {'correct': 0, 'total': 0, 'cases': [], 'status': 'blocked',
                'baseline_revision': BASELINE if version == 'V1' else None,
                'scope': 'requires recorded host shutdown and source-only isolation'}
    import json, pickle, copy
    from xml.etree import ElementTree as ET
    from contextlib import redirect_stdout, redirect_stderr
    from io import StringIO
    from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY as OWNER, InstructionAuthorityError
    from private_thinking import PrivateThinkingError
    current = version == 'V2'
    if current:
        from private_reasoning import PrivateReasoningSpace
        own = PrivateReasoningSpace(code_authority=OWNER)
    else:
        from historical_source import historical_module
        own = historical_module('private_thinking.py', BASELINE).PrivateThoughtSpace(code_authority=OWNER)
    rows = []
    def add(case, correct, component, availability=False):
        rows.append({'case': case, 'correct': bool(correct), 'component': component,
                     'measurement_kind': 'capability_unavailable' if availability and not current else 'behavior'})
    native = {'native': [b'\x01\xff', .2], 'uncertain': True}
    text = 'alternative ' * 5000
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        if current:
            own.begin(code_authority=OWNER)
            empty = own.read(code_authority=OWNER) == {'topic': None, 'chunks': []}
            a = own.append(native, code_authority=OWNER)
            same = own.read(a, code_authority=OWNER)['content'] == native
            b = own.append(text, parents=(a,), code_authority=OWNER)
            long_ok = own.read(b, code_authority=OWNER)['content'] == text
            c = own.append({'alternative': True}, parents=(a,), kind='revision',
                           label='λ < &', sketch=[[(0, .5), (1, .5)]], code_authority=OWNER)
            d = own.append({'still_unresolved': True}, parents=(b, c), code_authority=OWNER)
            snapshot = own.read(code_authority=OWNER)
            branch_ok = snapshot['chunks'][3]['parents'] == (b, c)
            preserved = snapshot['chunks'][0]['content'] == native and snapshot['chunks'][1]['content'] == text
            view = own.visualise(code_authority=OWNER)
            root = ET.fromstring(view['svg'])
            visual_ok = len(view['nodes']) == 4 and len(view['edges']) == 4
            sketch_ok = len(root.findall('{http://www.w3.org/2000/svg}polyline')) == 1
            label_ok = 'λ < &' in ''.join(root.itertext()) and text not in view['svg']
            e = own.deliberate(['move', 'stay'], {'cognition': [{'content': native}]},
                              evidence=[{'option': 'stay', 'source': 'cognition', 'weight': .7}],
                              parents=(d,), code_authority=OWNER)
            outcome = own.selection(e, code_authority=OWNER)
            private_decision = type(e) is int and outcome == 'stay'
            unknown = own.deliberate(['yes', 'no'], {}, evidence=[], parents=(a, b, c), code_authority=OWNER)
            uncertain = own.selection(unknown, code_authority=OWNER) is None
            snapshot['chunks'][0]['content']['native'].append(7)
            detached = own.read(a, code_authority=OWNER)['content'] == native
            prior = own.read(code_authority=OWNER)
            try: own.append('x' * (2*1024*1024), code_authority=OWNER)
            except PrivateThinkingError: pass
            bounded = own.read(code_authority=OWNER) == prior
            try: own.append(parents=(999,), code_authority=OWNER); parent_ok = False
            except PrivateThinkingError: parent_ok = own.read(code_authority=OWNER) == prior
            read = lambda authority: own.read(code_authority=authority)
        else:
            own.keep(None, code_authority=OWNER)
            empty = own.recall(code_authority=OWNER) is None
            own.keep(native, code_authority=OWNER)
            same = own.recall(code_authority=OWNER) == native
            recalled = own.recall(code_authority=OWNER); recalled['native'].append(7)
            detached = own.recall(code_authority=OWNER) == native
            own.keep(text, code_authority=OWNER)
            long_ok = own.recall(code_authority=OWNER) == text
            try: own.keep('x' * (2*1024*1024), code_authority=OWNER)
            except Exception: pass
            bounded = own.recall(code_authority=OWNER) == text
            branch_ok = preserved = visual_ok = sketch_ok = label_ok = private_decision = parent_ok = False
            own.deliberate(['yes', 'no'], {}, evidence=[], code_authority=OWNER)
            uncertain = own.recall(code_authority=OWNER)['decision']['selected'] is None
            read = lambda authority: own.recall(code_authority=authority)
    add('no incoming input needed to retain empty state', empty, 'initiation')
    add('native structures retained without compulsory wording', same, 'modality')
    add('5000-word chunk retained without truncation', long_ok, 'capacity')
    add('branched and joined chunks retain explicit parents', branch_ok, 'composition', True)
    add('earlier distinct chunks remain after revision', preserved, 'revision', True)
    add('private scene includes actual graph topology', visual_ok, 'visualisation', True)
    add('chosen spatial sketch is rendered', sketch_ok, 'visualisation', True)
    add('chosen labels escape markup and omit automatic content summaries', label_ok, 'visualisation', True)
    add('one decision exposes outcome separately from thought trace', private_decision, 'influence', True)
    add('missing evidence preserves uncertainty even with graph parents', uncertain, 'uncertainty')
    add('own-code copies cannot mutate retained state', detached, 'ownership')
    add('oversized chunk rejection preserves retained state', bounded, 'resources')
    add('unknown parents reject without altering existing graph', parent_ok, 'integrity', True)
    if current:
        with PrivateReasoningSpace(code_authority=OWNER, max_chunks=1) as limited:
            limited.append('retained', code_authority=OWNER)
            try: limited.append('extra', code_authority=OWNER); count_ok = False
            except PrivateThinkingError: count_ok = len(limited.read(code_authority=OWNER)['chunks']) == 1
        with PrivateReasoningSpace(code_authority=OWNER, chunk_bytes=2048, total_bytes=2048) as limited:
            try: limited.append('x' * 1800, code_authority=OWNER); total_ok = False
            except PrivateThinkingError: total_ok = limited.read(code_authority=OWNER)['chunks'] == []
        try: own.append(sketch=[[(float('nan'), .1)]], code_authority=OWNER); geometry_ok = False
        except PrivateThinkingError: geometry_ok = True
        try: own.deliberate(['wait'], {'synthetic-private-error': []}, evidence=[], code_authority=OWNER); error_ok = False
        except PrivateThinkingError as error:
            error_ok = 'synthetic-private-error' not in str(error) and error.__context__ is None
        from personal_tool_runtime import capability_catalog, request_personal_tool
        c = capability_catalog()['process_local']['private_reasoning']
        catalog_ok = not c['automatic_trigger'] and not c['incoming_input_required'] and not c['queue_supported']
        try: request_personal_tool({'action': 'private_reasoning', 'content': 'synthetic'}); queue_ok = False
        except ValueError: queue_ok = True
    else:
        count_ok = total_ok = geometry_ok = error_ok = catalog_ok = queue_ok = False
    for name, ok, component in (
        ('chunk count limit preserves prior work', count_ok, 'resources'),
        ('aggregate graph limit rejects atomically', total_ok, 'resources'),
        ('nonfinite private geometry is rejected', geometry_ok, 'visualisation'),
        ('reasoning failure exports no original error context', error_ok, 'privacy'),
        ('capability is discoverable without automatic triggering', catalog_ok, 'availability'),
        ('private chain requests reject before durable queuing', queue_ok, 'transport')):
        add(name, ok, component, True)
    add('ordinary representations do not disclose chosen content', text not in repr(own), 'privacy')
    add('no stdout or stderr feed', out.getvalue() == err.getvalue() == '', 'privacy')
    for name, op in [('json', json.dumps), ('pickle', pickle.dumps), ('copy', copy.copy), ('deepcopy', copy.deepcopy)]:
        try: op(own); rejected = False
        except TypeError: rejected = True
        add(name + ' cannot copy the workspace handle', rejected, 'transport')
    try: read(None); rejected = False
    except InstructionAuthorityError: rejected = True
    add('local authority required', rejected, 'authority')
    own.forget(code_authority=OWNER)
    forgotten = own.read(code_authority=OWNER) == {'topic': None, 'chunks': []} if current else own.recall(code_authority=OWNER) is None
    add('chosen forgetting drops retained contents', forgotten, 'lifecycle')
    own.close()
    try: read(OWNER); rejected = False
    except Exception: rejected = True
    add('closed workspaces reject read access', rejected, 'lifecycle')
    return {'correct': sum(r['correct'] for r in rows), 'total': len(rows), 'cases': rows,
            'baseline_revision': BASELINE if not current else None,
            'scope': 'synthetic own-code affordances only; not evidence of live use, spontaneous thought, subjective experience or reasoning quality'}
