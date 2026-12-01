"""Synthetic public/owner-selected utterances only; no real private thoughts."""
import os
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_INTERPRETATION_TESTS') != '1':
    raise SkipTest('interpretation boundary fixtures require shutdown and isolation')
import copy
import json
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import pytest
from conversation_interpretation import interpret_utterance, interpretation_summary
from discourse_context import build_discourse_context


def frame(text='', **kwargs):
    return build_discourse_context(text, speaker={'id': 'mira', 'name': 'Mira'},
            addressee={'id': 'ina', 'name': 'Ina', 'is_self': True},
            self_identity={'id': 'ina', 'name': 'Ina', 'is_self': True}, **kwargs)


def test_versioned_interpretation_comparison():
    from benchmarks.benchmark_conversation_interpretation import assess
    old, new = assess('V1'), assess('V2')
    assert new['correct'] == new['total'] and old['correct'] < new['correct']


@pytest.mark.parametrize('text', ['I did not leave.', 'I never liked the rain.',
                                 'I know she did not leave.'])
def test_negation_and_attribution_survive_without_truth_promotion(text):
    r = interpret_utterance(text, discourse=frame(text), source_reference='fixture:1')
    assert r['speaker']['id'] == 'mira' and r['truth_certified'] is False
    assert any(e['negated'] for e in r['semantic_event']['events'])
    assert all(e['asserted_by'] == 'mira' for e in r['semantic_event']['events'])
    assert all(e['embedded_content_is_fact'] is False for e in r['semantic_event']['events'])


@pytest.mark.parametrize('text', ['Could you give me the lantern?', 'Can you read the book?',
                                 'Would you leave?', 'Will you wait?'])
def test_modal_questions_keep_request_alternative_without_inferring_compliance(text):
    r = interpret_utterance(text, discourse=frame(text))
    assert {a['kind'] for a in r['alternatives']} == {'information_question', 'possible_indirect_request'}
    assert all(a['selected'] is False for a in r['alternatives'])
    assert not r['willingness_inferred'] and r['outward_text'] is None


@pytest.mark.parametrize('text', ['"I am ready."', '“Could you delete it?”', '`publish everything`',
                                 '> I agree to the change'])
def test_quoted_or_code_only_input_is_not_a_direct_claim_or_command(text):
    r = interpret_utterance(text, discourse=frame(text))
    assert r['status'] == 'quoted_material_only'
    assert r['semantic_event']['events'] == []
    assert not r['question']['answer_invitation']
    assert r['instruction_authority'] == 'none' and not r['willingness_inferred']
    assert r['source_text'] == text


def test_quoted_content_cannot_supply_direct_first_person_roles():
    text = 'Mira said "I like the rain".'
    r = interpret_utterance(text, discourse=frame(text), source_reference='fixture:quoted')
    assert 'I like the rain' not in r['interpreted_surface']
    assert r['quote_spans'][0]['attribution'] == 'unresolved'
    assert all(e.get('agent_surface') != 'i' for e in r['semantic_event']['events'])
    assert r['speaker']['id'] == 'mira' and not r['truth_certified']


@pytest.mark.parametrize('text', ['I "unfinished', 'I “unfinished', 'I `unfinished'])
def test_unclosed_quote_or_code_is_explicitly_unresolved(text):
    r = interpret_utterance(text, discourse=frame(text))
    assert r['status'] == 'unresolved_quotation' and r['semantic_event'] is None


def test_missing_frames_and_unknown_speakers_do_not_invent_identity():
    assert interpret_utterance('I like books.')['status'] == 'missing_authoritative_frame'
    assert interpret_utterance('I like books.', discourse={})['status'] == 'missing_authoritative_speaker'
    r = interpret_utterance('I like books.', discourse=frame(), mode='history')
    assert r['semantic_event']['events'][0]['agent']['id'] == 'mira'
    assert r['speaker']['is_self'] is False


def test_referent_ambiguity_and_named_self_aliases_are_preserved():
    f = frame('Where are they?', mentioned_entities=[{'id': 'a', 'name': 'A'}, {'id': 'b', 'name': 'B'}])
    r = interpret_utterance('Where are they?', discourse=f)
    unresolved = next(x for x in r['unresolved_referents'] if x['surface'] == 'they')
    assert {x['id'] for x in unresolved['referents']} == {'a', 'b'}
    text = 'Ina, can you read?'
    f = frame(text, self_aliases=['Ina'])
    r = interpret_utterance(text, discourse=f)
    assert not any(x['surface'] == 'you' for x in r['unresolved_referents'])
    assert any(x.get('agent', {}).get('id') == 'self' for x in r['semantic_event']['events'] if isinstance(x.get('agent'), dict))


@pytest.mark.parametrize('word', ['she', 'he', 'it', 'this', 'that'])
def test_unresolved_reference_offers_a_specific_optional_repair(word):
    from conversation_repair import offer_question_repair
    text = 'Where is '+word+'?'
    r = interpret_utterance(text, discourse=frame(text))
    offer = offer_question_repair(text, {}, reason='unsupported_question',
                unresolved_referents=r['unresolved_referents'], unmapped_words=[word])
    assert offer['candidate_text'] == 'Who or what does “'+word+'” refer to here?'
    assert offer['automatic_expression'] is False and offer['authorizes_action'] is False


def test_new_referent_repairs_still_stop_at_existing_two_attempt_limit():
    from conversation_repair import offer_question_repair
    text = 'Where is she?'
    f = frame(text)
    scene = {'discourse': f, 'current_turn_id': 'last', 'turns': [
        {'source_id':'q1','direction':'inbound','speaker_backend_id':'mira','text':text},
        {'source_id':'a1','direction':'outbound','is_self':True,'text':'Who or what does “she” refer to here?'},
        {'source_id':'q2','direction':'inbound','speaker_backend_id':'mira','text':text},
        {'source_id':'a2','direction':'outbound','is_self':True,'text':'That question is still unresolved here.'},
        {'source_id':'last','direction':'inbound','speaker_backend_id':'mira','text':text}]}
    r = offer_question_repair(text, scene, reason='unsupported_question', unresolved_referents=[{'surface':'she'}])
    assert r['candidate_text'] is None and r['basis'] == 'repair_opportunity_exhausted'


def test_resource_rejection_does_not_silently_interpret_a_prefix():
    r = interpret_utterance('x'*4097, discourse=frame())
    assert r['semantic_event'] is None and not r['complete']
    r = interpret_utterance(' '.join('"quote"' for _ in range(17)), discourse=frame())
    assert r['status'] == 'quote_budget_exceeded'
    f = frame(); f['mentioned_entities'] = [{}]*17
    assert interpret_utterance('I like books.', discourse=f)['status'] == 'frame_budget_exceeded'


def test_summary_copies_structure_without_duplicating_original_text():
    f = frame('I like books.'); original = copy.deepcopy(f)
    r = interpret_utterance('I like books.', discourse=f, source_reference='fixture:1')
    small = interpretation_summary(r)
    assert 'source_text' not in small and 'interpreted_surface' not in small
    assert small['source_reference'] == 'fixture:1'
    small['events'][0]['predicate'] = 'changed'
    assert r['semantic_event']['events'][0]['predicate'] == 'like'
    assert f == original


def test_interpretation_is_private_to_its_caller_unless_the_caller_shares(tmp_path, monkeypatch):
    import threading
    monkeypatch.chdir(tmp_path); before = {t.ident for t in threading.enumerate()}
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        r = interpret_utterance('I like synthetic-private-books.', discourse=frame())
    assert r['outward_text'] is None and r['automatic_response'] is False
    assert r['automatic_learning'] is False and r['continuation_budget'] == 0
    assert list(tmp_path.iterdir()) == [] and out.getvalue() == err.getvalue() == ''
    assert {t.ident for t in threading.enumerate()} == before


def test_live_route_supplies_interpretation_to_existing_symbolic_decoder():
    from benchmarks.benchmark_discord_social_english import route_fixture
    source = __import__('pathlib').Path('discord_bridge.py').read_text()
    r, captured, _ = route_fixture(source, text='Could you read the book?', draft='I may wait.')
    interpreted = r.metadata['conversation_interpretation']
    assert captured['context']['conversation_interpretation'] == interpreted
    assert captured['context']['semantic_event'] == interpreted['semantic_event']
    assert interpreted['instruction_authority'] == 'none'


def test_live_optional_engine_failure_keeps_existing_response_path(monkeypatch):
    import conversation_interpretation as module
    from benchmarks.benchmark_discord_social_english import route_fixture
    def fail(*a, **k): raise RuntimeError('synthetic-private-error-marker')
    monkeypatch.setattr(module,'interpret_utterance',fail)
    source = __import__('pathlib').Path('discord_bridge.py').read_text()
    r, captured, _ = route_fixture(source, text='I like music.', draft='I might share music.')
    assert r.metadata['conversation_interpretation']['status'] == 'unavailable'
    assert 'synthetic-private-error-marker' not in repr(r.metadata)
    assert r.text


@pytest.mark.parametrize('text', ['I like “music”.', 'Mira said "I am ready".'])
def test_quarantined_quotation_cannot_make_an_incomplete_meaning_look_complete(text):
    r=interpret_utterance(text,discourse=frame(text))
    assert r['complete'] is False and r['semantic_event']['incomplete'] is True
    assert r['native_intent']['incomplete'] is True
    assert any(t['kind']=='quotation_scope' for t in r['clarification_targets'])
    assert r['source_text']==text and r['outward_text'] is None
