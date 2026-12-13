"""Supplied public utterances and held-out structure; no media content fetched."""
import os,ast,re,json
from pathlib import Path
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':raise SkipTest('source-only fixtures required')
from conversation_surface import opaque_links,lexical_surface,evaluation_request
from character_language import analyze_characters
from language_intelligence import analyze_utterance
from discourse_context import build_discourse_context
from conversation_grounding import plan_conversation_reply
from conversation_interpretation import interpret_utterance
from benchmarks.benchmark_conversation_grounding import scene_for


def frame(text):
    return build_discourse_context(text,speaker={'id':'mira','name':'Mira'},addressee={'id':'ina','name':'Ina','is_self':True},self_identity={'id':'ina','name':'Ina','is_self':True})


def test_supplied_link_is_preserved_but_never_treated_as_ordinary_english_words():
    text='https://youtu.be/v42jYGkb358'
    r=opaque_links(text)
    assert r['references'][0]['surface']==text and not r['network_access']
    assert not lexical_surface(text).strip()
    character=analyze_characters(text,known_words=['basin'])
    assert ''.join(map(chr,character['character_tokens']))==text
    assert all(f['meaning_status']=='opaque_reference' and not f['candidates'] for f in character['forms'])
    a=analyze_utterance(text);assert a['text']==text and not any(c['predicate'] for c in a['clauses'])


def test_real_discord_token_helper_and_symbolic_generator_do_not_map_link_fragments(monkeypatch):
    tree=ast.parse(Path('discord_bridge.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_extract_tokens')
    ns={'re':re};exec(compile(ast.Module(body=[node],type_ignores=[]),'<real token helper>','exec'),ns)
    assert ns['_extract_tokens']('Listen https://example.org/be/open?where=x please')==['listen','please']
    import language_processing as language
    monkeypatch.setattr(language,'_load_text_vocab_links_scoped',lambda *a,**k:(_ for _ in ()).throw(AssertionError('link must not enter a word lookup')))
    assert language.generate_symbolic_reply_from_text('https://youtu.be/v42jYGkb358',child='Fixture',playback=False) is None


def test_url_only_does_not_seed_word_questions_or_unknown_word_grounding(monkeypatch,tmp_path):
    from lm_studio_adapter import LMStudioAdapter,grounding_subjects,is_explicit_grounding_request
    assert LMStudioAdapter._tokenize('https://example.org/define/remember')==[]
    assert grounding_subjects('https://example.org/song',{'song':'fixture'},child='Fixture')==[]
    assert not is_explicit_grounding_request('https://example.org/define')
    assert LMStudioAdapter._tokenize('remember the song https://example.org/ignore')==['remember','the','song']


def test_clear_evaluation_questions_get_structure_without_an_invented_opinion():
    for text in ["What's your opinion on the song?",'What is your view about the painting?',
                 'What do you think of the melody?','How do you feel about the ending?',
                 'You have an opinion on this one?','Do you have an opinion about the story?']:
        request=evaluation_request(text,frame(text));assert request and request['owner_is_self'],text
        p=plan_conversation_reply(text,scene_for([],text),discourse=frame(text))
        assert p['status']=='personal_evaluation_requested' and p['clarification_candidate'] is None
        assert p['answer_candidate'] is None and p['outward_text'] is None
        assert not p['evaluation_request']['opinion_inferred'] and not p['evaluation_request']['private_thoughts_read']
        r=interpret_utterance(text,discourse=frame(text));assert r['evaluation_request'] and r['status']=='personal_evaluation_requested'


def test_someone_elses_claim_or_unknown_addressee_cannot_supply_inas_opinion():
    q="What's your opinion on the song?";p=plan_conversation_reply(q,scene_for(['Ina likes the song.'],q),discourse=frame(q))
    assert p['answer_candidate'] is None and not p['truth_certified']
    request=evaluation_request(q,{})
    assert request['owner_id'] is None and not request['owner_is_self']


def test_quoted_reported_withheld_and_multiquestion_requests_are_not_promoted():
    for text in ['"What is your opinion on the song?"','Mira asked what is your opinion on the song?',
                 "Don't answer. What's your opinion on the song?",'What is your opinion on the song? Reboot?',
                 'Basin? You have an opinion on this one?']:
        assert evaluation_request(text,frame(text)) is None,text


def test_link_budget_and_case_preserve_ordinary_words_without_fetching():
    text='Before HTTPS://example.org/What? After'
    assert lexical_surface(text).split()==['Before','After']
    r=opaque_links(' '.join('https://example.org/'+str(i) for i in range(9)))
    assert not r['complete'] and lexical_surface(' '.join('https://example.org/'+str(i) for i in range(9)))==''
    assert lexical_surface('https is a spelling example.')=='https is a spelling example.'


def test_masking_a_link_argument_never_certifies_a_shorter_complete_meaning():
    from semantic_event import build_semantic_event
    for text in ['The map is at https://example.org/place', 'The gardener likes https://example.org/song']:
        record=build_semantic_event(text,frame(text))
        assert record['incomplete']
        question='Where is the map?' if text.startswith('The map') else 'What does the gardener like?'
        plan=plan_conversation_reply(question,scene_for([text],question))
        assert plan['answer_candidate'] is None


def test_summary_keeps_link_spans_without_copying_url_credentials():
    from conversation_interpretation import interpretation_summary
    text='https://example.org/media?access_token=synthetic-secret'
    record=interpret_utterance(text,discourse=frame(text))
    summary=interpretation_summary(record)
    assert 'synthetic-secret' not in json.dumps(summary)
    assert record['source_text']==text and record['opaque_references']['references'][0]['surface']==text
    q="What's your opinion on the song?";record=interpret_utterance(q,discourse=frame(q));summary=interpretation_summary(record)
    assert 'topic_surface' not in summary['evaluation_request']
    a,b=record['evaluation_request']['topic_source_span'];assert q[a:b]=='the song'


def test_actual_bridge_body_receives_evaluation_request_without_generic_repair():
    from benchmarks.benchmark_discord_social_english import route_fixture
    text="What's your opinion on the song?"
    response,_,_=route_fixture(Path('discord_bridge.py').read_text(),text=text,scene_data=scene_for([],text),adapter_available=False,real_strategy=True)
    plan=response.metadata['conversation_reply_plan']
    assert plan['status']=='personal_evaluation_requested' and plan['clarification_candidate'] is None
    assert plan['answer_candidate'] is None and not plan['evaluation_request']['private_thoughts_read']
