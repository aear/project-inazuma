"""Synthetic offline fixtures only; never inspect Ina's actual private thoughts."""
import os
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_PRIVATE_THINKING_TESTS') != '1':
    raise SkipTest('private reasoning requires recorded complete shutdown and isolation')

import copy
import json
import pickle
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from xml.etree import ElementTree as ET
import pytest

from private_reasoning import PrivateReasoningSpace
from private_thinking import PrivateThinkingError
from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY as OWNER, InstructionAuthorityError


def space(**limits):
    return PrivateReasoningSpace(code_authority=OWNER, **limits)


def test_no_input_is_required_and_no_content_is_invented():
    with space() as own:
        assert own.begin(code_authority=OWNER) is None
        assert own.read(code_authority=OWNER) == {'topic': None, 'chunks': []}
        assert own.visualise(code_authority=OWNER)['nodes'] == []


@pytest.mark.parametrize('topic', ['speech', 'movement', 'memory maintenance', 'creative play',
                                 'wait', 'an unfamiliar possibility', None])
def test_any_chosen_domain_is_eligible_without_automatic_actions(topic, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with space() as own:
        own.begin(topic, code_authority=OWNER)
        a = own.append({'native': [b'\x00\xff', 2], 'unresolved': True}, code_authority=OWNER)
        assert own.read(a, code_authority=OWNER)['content']['unresolved'] is True
        assert list(tmp_path.iterdir()) == []


def test_branch_join_revision_and_disagreement_keep_distinct_chunks():
    with space() as own:
        root = own.append('possibility', code_authority=OWNER)
        left = own.append({'reading': 1}, parents=(root,), code_authority=OWNER)
        right = own.append({'reading': 2}, parents=(root,), code_authority=OWNER)
        join = own.append({'unresolved': True}, parents=(left, right), code_authority=OWNER)
        revised = own.append('alternative', parents=(join,), kind='revision', code_authority=OWNER)
        rows = own.read(code_authority=OWNER)['chunks']
        assert [r['id'] for r in rows] == [root, left, right, join, revised]
        assert rows[3]['parents'] == (left, right)
        assert rows[0]['content'] == 'possibility'
        assert not any('confidence' in r for r in rows)


def test_recalled_chunks_are_detached_copies():
    with space() as own:
        value = {'native': [1, 2]}
        a = own.append(value, code_authority=OWNER)
        value['native'].append(3)
        read = own.read(a, code_authority=OWNER)
        read['content']['native'].append(4)
        assert own.read(a, code_authority=OWNER)['content'] == {'native': [1, 2]}


def test_large_text_exceeds_thousand_words_without_truncation():
    text = 'possibility ' * 5000
    with space() as own:
        a = own.append(text, code_authority=OWNER)
        assert own.read(a, code_authority=OWNER)['content'] == text


def test_private_decision_can_change_a_local_choice_without_trace_disclosure():
    with space() as own:
        initial = own.append({'native': [2, 1]}, code_authority=OWNER)
        guidance = {'cognition': [{'content': own.read(initial, code_authority=OWNER)['content']}]}
        choice = own.deliberate(['speak', 'wait'], guidance,
            evidence=[{'option': 'wait', 'source': 'cognition', 'weight': .8}],
            parents=(initial,), code_authority=OWNER)
        outcome = own.selection(choice, code_authority=OWNER)
        actions = {'speak': 'would compose a candidate', 'wait': 'remain silent'}
        assert actions[outcome] == 'remain silent'
        assert type(outcome) is str and 'thoughts' not in outcome
        assert own.read(choice, code_authority=OWNER)['parents'] == (initial,)


def test_following_step_can_reuse_chosen_prior_content_without_making_it_evidence():
    with space() as own:
        a = own.append({'hypothesis': 'synthetic', 'confirmed': False}, code_authority=OWNER)
        previous = own.read(a, code_authority=OWNER)['content']
        b = own.deliberate(['act', 'defer'], {'cognition': [{'content': previous}]},
                          evidence=[], parents=(a,), code_authority=OWNER)
        assert own.selection(b, code_authority=OWNER) is None


def test_visual_scene_preserves_graph_and_sketch_without_inventing_labels():
    with space() as own:
        a = own.append('private-content-not-a-label', sketch=[[(0., 0.), (1., 1.)]],
                       code_authority=OWNER)
        b = own.append(b'\x01', parents=(a,), label='native λ < &', code_authority=OWNER)
        view = own.visualise(code_authority=OWNER)
        assert view['nodes'][0]['label'] == ''
        assert view['nodes'][1]['x'] > view['nodes'][0]['x']
        assert view['edges'] == [{'from': a, 'to': b}]
        assert 'private-content-not-a-label' not in view['svg']
        root = ET.fromstring(view['svg'])
        assert len(root.findall('{http://www.w3.org/2000/svg}polyline')) == 1
        assert 'native λ < &' in ''.join(root.itertext())
        view['nodes'][0]['sketch'][0].append((.5, .5))
        assert len(own.read(a, code_authority=OWNER)['sketch'][0]) == 2


def test_svg_labels_cannot_add_scripts_images_or_external_links():
    with space() as own:
        own.append(label='</text><script>bad</script><image href="https://example.invalid"/>',
                   code_authority=OWNER)
        root = ET.fromstring(own.visualise(code_authority=OWNER)['svg'])
        names = {n.tag.split('}')[-1] for n in root.iter()}
        assert names <= {'svg', 'rect', 'text', 'line', 'polyline', 'defs', 'clipPath'}
        assert all('href' not in n.attrib for n in root.iter())


@pytest.mark.parametrize('sketch', [ [[(float('nan'), 0)]], [[(float('inf'), 0)]],
                                    [[(-1, 0)]], [[(0, 2)]], [[(0,)]],
                                    [[(0, 0)] * 257], [[]] * 33 ])
def test_invalid_sketch_rejection_leaves_prior_work_untouched(sketch):
    with space() as own:
        a = own.append('retained', code_authority=OWNER)
        with pytest.raises(PrivateThinkingError):
            own.append('rejected', sketch=sketch, code_authority=OWNER)
        assert [r['id'] for r in own.read(code_authority=OWNER)['chunks']] == [a]


def test_chunk_total_and_count_limits_reject_atomically():
    with space(chunk_bytes=2048, total_bytes=6000, max_chunks=8) as own:
        a = own.append('ok', code_authority=OWNER)
        with pytest.raises(PrivateThinkingError): own.append('x' * 5000, code_authority=OWNER)
        before = own.read(code_authority=OWNER)
        with pytest.raises(PrivateThinkingError): own.begin('x' * 5000, code_authority=OWNER)
        assert own.read(code_authority=OWNER) == before
        failed = False
        for _ in range(8):
            try: own.append('x' * 500, code_authority=OWNER)
            except PrivateThinkingError: failed = True; break
        assert failed
        assert own.read(a, code_authority=OWNER)['content'] == 'ok'
    with space(max_chunks=1) as own:
        own.append('first', code_authority=OWNER)
        with pytest.raises(PrivateThinkingError): own.append('second', code_authority=OWNER)


def test_failed_decision_does_not_append_or_overwrite():
    with space() as own:
        own.append('prior', code_authority=OWNER)
        before = own.read(code_authority=OWNER)
        with pytest.raises(PrivateThinkingError):
            own.deliberate(['wait'], {'unsupported-source': []}, evidence=[], code_authority=OWNER)
        assert own.read(code_authority=OWNER) == before


def test_parent_and_decision_ids_are_validated_without_alias_after_forget():
    with space() as own:
        a = own.append(code_authority=OWNER)
        for parents in [(999,), (True,), (a, a), [a] * 17]:
            with pytest.raises(PrivateThinkingError): own.append(parents=parents, code_authority=OWNER)
        with pytest.raises(PrivateThinkingError): own.selection(a, code_authority=OWNER)
        with pytest.raises(PrivateThinkingError): own.read(True, code_authority=OWNER)
        own.forget(code_authority=OWNER)
        b = own.append(code_authority=OWNER)
        assert b != a
        with pytest.raises(PrivateThinkingError): own.append(parents=(a,), code_authority=OWNER)


def test_repeated_local_chunks_do_not_create_evidence_or_stronger_confidence():
    with space() as own:
        parents = tuple(own.append('same possibility', code_authority=OWNER) for _ in range(8))
        a = own.deliberate(['yes', 'no'], {}, evidence=[], parents=parents, code_authority=OWNER)
        assert own.selection(a, code_authority=OWNER) is None


def test_no_files_stdout_stderr_or_new_threads(tmp_path, monkeypatch):
    import threading
    monkeypatch.chdir(tmp_path)
    before = {t.ident for t in threading.enumerate()}
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err), space() as own:
        own.begin(code_authority=OWNER)
        own.append('synthetic-private', code_authority=OWNER)
        own.visualise(code_authority=OWNER)
    assert {t.ident for t in threading.enumerate()} == before
    assert list(tmp_path.iterdir()) == []
    assert out.getvalue() == err.getvalue() == ''


def test_local_authority_and_transport_boundaries():
    with pytest.raises(InstructionAuthorityError): PrivateReasoningSpace(code_authority=None)
    with space() as own:
        own.append('synthetic-private', code_authority=OWNER)
        assert repr(own) == '<PrivateReasoningSpace>'
        for op in (json.dumps, pickle.dumps, copy.copy, copy.deepcopy):
            with pytest.raises(TypeError): op(own)
        for op in (lambda: own.append('secret', code_authority=None),
                   lambda: own.read(code_authority=None), lambda: own.visualise(code_authority=None)):
            with pytest.raises(InstructionAuthorityError): op()


def test_failure_frames_drop_temporary_inputs_and_original_context():
    class Hostile:
        def __repr__(self): raise AssertionError('no object hooks')
        def __sizeof__(self): raise AssertionError('no object hooks')
    with space() as own:
        for op in (lambda: own.append({'synthetic-private-error-marker': Hostile()}, code_authority=OWNER),
                   lambda: own.begin('synthetic-private-error-marker' * 100000, code_authority=OWNER),
                   lambda: own.deliberate(['wait'], {'synthetic-private-error-marker': []},
                                         evidence=[], code_authority=OWNER),
                   lambda: own.append('synthetic-private-error-marker', code_authority=None)):
            try: op()
            except (PrivateThinkingError, InstructionAuthorityError) as error:
                assert error.__context__ is None and error.__cause__ is None
                assert 'synthetic-private-error-marker' not in str(error)
                trace = error.__traceback__
                while trace:
                    if trace.tb_frame.f_code.co_filename.endswith('/private_reasoning.py'):
                        assert 'synthetic-private-error-marker' not in repr(trace.tb_frame.f_locals)
                    trace = trace.tb_next
            else: raise AssertionError('operation should reject fixture')


def test_forget_and_close_release_all_private_graph_state():
    own = space()
    own.begin('topic', code_authority=OWNER)
    own.append('content', code_authority=OWNER)
    own.forget(code_authority=OWNER)
    assert own.read(code_authority=OWNER) == {'topic': None, 'chunks': []}
    own.close(); own.close()
    for op in (lambda: own.read(code_authority=OWNER),
               lambda: own.append('closed-private-marker', code_authority=OWNER),
               lambda: own.visualise(code_authority=OWNER)):
        with pytest.raises(PrivateThinkingError): op()


def test_factory_and_catalog_offer_entrypoint_without_queue_or_live_content(monkeypatch):
    import model_manager as manager
    import personal_tool_runtime as tools
    calls = []
    monkeypatch.setattr(tools, 'append_inastate_queue', lambda *a, **k: calls.append('write'))
    with manager.open_private_reasoning(code_authority=OWNER) as own:
        own.append('private-factory-marker', code_authority=OWNER)
    c = tools.capability_catalog()['process_local']['private_reasoning']
    assert c['incoming_input_required'] is False and c['automatic_trigger'] is False
    assert c['queue_supported'] is False and c['persistent'] is False
    assert 'private-factory-marker' not in repr(c)
    for action in ('private_reasoning', 'private_reasoning_visualise'):
        with pytest.raises(ValueError): tools.request_personal_tool({'action': action, 'content': 'private'})
    assert calls == []


@pytest.mark.parametrize('selected,other', [('λ:∇', 'say something'), ('defer', 'act'),
                                          ('revise a sketch', 'keep it'), ('answer', 'silence')])
def test_private_selection_is_driven_by_evidence_not_action_name(selected, other):
    with space() as own:
        a = own.deliberate([other, selected], {'instinct': [{'content': b'\x02\x04'}]},
                          evidence=[{'option': selected, 'source': 'instinct', 'weight': .9}],
                          code_authority=OWNER)
        assert own.selection(a, code_authority=OWNER) == selected
        assert own.read(a, code_authority=OWNER)['content']['thoughts'][0]['mode'] == 'non_linguistic'


def test_long_chain_stays_bounded_and_visual_edges_do_not_invent_nodes():
    with space(max_chunks=256) as own:
        parent = None
        for _ in range(256):
            parent = own.append(b'\x00', parents=() if parent is None else (parent,), code_authority=OWNER)
        with pytest.raises(PrivateThinkingError): own.append(code_authority=OWNER)
        scene = own.visualise(code_authority=OWNER)
        assert len(scene['nodes']) == 256 and len(scene['edges']) == 255
        assert all(e['from'] < e['to'] for e in scene['edges'])
        assert len(scene['svg']) < 100000


def test_xml_invalid_label_characters_do_not_break_view_or_alter_original_label():
    label = 'λ\x00\ud800\ufffe\uffff final'
    with space() as own:
        a = own.append(label=label, code_authority=OWNER)
        ET.fromstring(own.visualise(code_authority=OWNER)['svg'])
        assert own.read(a, code_authority=OWNER)['label'] == label


@pytest.mark.parametrize('limits', [{'chunk_bytes': 0}, {'chunk_bytes': True},
                                  {'chunk_bytes': 2*1024*1024}, {'total_bytes': 1},
                                  {'total_bytes': 17*1024*1024}, {'max_chunks': 0},
                                  {'max_chunks': 257}])
def test_constructor_rejects_invalid_capacity_without_starting_work(limits):
    with pytest.raises(ValueError): space(**limits)
