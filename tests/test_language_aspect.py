"""Synthetic transfer checks keep comprehension, expression and uncertainty separate."""
from language_intelligence import analyze_utterance
from semantic_event import build_semantic_event,build_native_intent
from english_composition import compose_selected_english
from expression_core import create_expression_intent
from conversation_grounding import plan_conversation_reply
from benchmarks.benchmark_conversation_grounding import scene_for


def intent():
    return create_expression_intent('fixture_selected_meaning',semantic_references=['fixture:witness'],provenance=['fixture:witness'],allowed_media=['text'])


def test_progressive_aspect_passes_from_analysis_to_native_grammar():
    a=analyze_utterance('The gardener was opening the gate.')['clauses'][0]
    assert (a['predicate'],a['aspect'],a['aspect_surface'],a['tense'])==('open','progressive','opening','past')
    native=build_native_intent(build_semantic_event('The gardener was opening the gate.'))
    assert {'construction':'aspect','value':'progressive','scope':'c0'} in native['grammar']
    assert native['events'][0]['aspect']=='progressive'


def test_plural_and_progressive_expression_keep_explicit_source_grammar():
    for source,expected in [('The gardener is opening the gate.','The gardener is opening the gate.'),('The visitors were reading the book.','The visitors were reading the book.'),('The visitors are near the lake.','The visitors are near the lake.'),('The visitor is not learning English.','The visitor is not learning english.')]:
        native=build_native_intent(build_semantic_event(source));result=compose_selected_english(native,intent())
        assert result['candidate_text']==expected,(source,result)
        assert result['outward_text'] is None and not result['automatic_learning']


def test_ongoing_action_does_not_answer_a_habitual_action_question():
    for s,q in [('The gardener is opening the gate.','What does the gardener open?'),('The gardener opens the gate.','What is the gardener opening?'),('The visitors were reading the book.','What did the visitors read?')]:
        plan=plan_conversation_reply(q,scene_for([s],q))
        assert plan['answer_candidate'] is None and plan['outward_text'] is None


def test_source_backed_progressive_answer_keeps_attribution_and_choice():
    s='The gardener is opening the gate.';q='What is the gardener opening?'
    p=plan_conversation_reply(q,scene_for([s],q))
    assert p['answer_candidate']=='You said that the gardener is opening the gate.',p
    assert p['choice_required'] and not p['truth_certified'] and p['outward_text'] is None


def test_copular_open_does_not_become_an_opening_action():
    for source in ['The gate is open.','The gate was not open.']:
        c=analyze_utterance(source)['clauses'][0]
        assert c['predicate']=='be' and c['arguments']['theme']=='open' and c['aspect']=='simple'


def test_unsupported_perfect_scope_is_preserved_without_a_simplified_candidate():
    native=build_native_intent(build_semantic_event('The gardener has opened the gate.'))
    assert native['events'][0]['aspect']=='perfect'
    p=compose_selected_english(native,intent())
    assert p['candidate_text'] is None and p['reason']=='unsupported_aspect'


def test_native_silence_and_refusal_choices_do_not_compose_english():
    native=build_native_intent(build_semantic_event('The visitors are reading the book.'))
    for choice in ['silence','abstain','native_only','clarify']:
        result=compose_selected_english(native,intent(),choice=choice)
        assert result['candidate_text'] is None and result['outward_text'] is None
