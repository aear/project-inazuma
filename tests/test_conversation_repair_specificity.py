import os
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':
    raise SkipTest('repair boundary fixtures require verified full shutdown')
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as N
from conversation_repair import offer_question_repair
from conversation_grounding import plan_conversation_reply
from conversation_scene import ConversationSceneBuffer
from benchmarks.benchmark_discord_social_english import route_fixture
from benchmarks.benchmark_conversation_grounding import message,scene_for


def scene_with(priors,current='Why is that?',other=False):
    turns=[]
    for i,text in enumerate(priors):
        turns.extend([{'source_id':'u'+str(i),'direction':'inbound','is_self':False,'speaker_backend_id':'other' if other else 'mira','text':'Earlier question?'},
                      {'source_id':'a'+str(i),'direction':'outbound','is_self':True,'text':text}])
    turns.append({'source_id':'current','direction':'inbound','is_self':False,'speaker_backend_id':'mira','text':current})
    return {'current_turn_id':'current','turns':turns,'discourse':{'speaker':{'id':'mira'}}}


def test_targeted_word_requires_current_public_input_and_mapping_evidence():
    r=offer_question_repair('Why is the glimmer fading?',{},reason='unsupported_question',unmapped_words=['glimmer'])
    assert r['candidate_text']=='What does “glimmer” mean here?'
    assert r['unmapped_terms']==['glimmer'] and not r['authorizes_action']
    r=offer_question_repair('Why is it fading?',{},reason='unsupported_question',unmapped_words=['invented-word'])
    assert 'invented' not in r['candidate_text'] and not r['unmapped_terms']


def test_generic_public_reply_followup_does_not_guess_a_confusing_word():
    scene=scene_with(['English expression: Could you rephrase that question?\nNative: synthetic'])
    r=offer_question_repair('Which word is confusing you?',scene,reason='unsupported_question')
    assert 'did not identify a particular word' in r['candidate_text'] and not r['unmapped_terms']


def test_repair_budget_avoids_a_third_automatic_request():
    scene=scene_with(['Could you rephrase that question?','Could you ask one short who, what, or where question?'])
    r=offer_question_repair('Why is that?',scene,reason='unsupported_question')
    assert r['candidate_text'] is None and r['basis']=='repair_opportunity_exhausted'


def test_structural_repair_and_limitation_are_different_public_messages():
    first=offer_question_repair('Why is that?',{},reason='unsupported_question')
    second=offer_question_repair('Why is that?',scene_with([first['candidate_text']]),reason='unsupported_question')
    assert first['candidate_text']!=second['candidate_text']
    assert 'unresolved here' in second['candidate_text']


def test_other_participant_does_not_use_up_current_speakers_repair_budget():
    scene=scene_with(['Could you rephrase that question?','Could you ask one short who, what, or where question?'],other=True)
    r=offer_question_repair('Why is that?',scene,reason='unsupported_question')
    assert r['candidate_text'] is not None


def test_external_quotes_do_not_count_as_inas_own_repair():
    scene=scene_with([]);scene['turns'].insert(0,{'direction':'inbound','is_self':False,'speaker_backend_id':'mira','text':'Could you rephrase that question?'})
    assert offer_question_repair('Why is that?',scene,reason='unsupported_question')['candidate_text']


def test_readiness_and_upgrade_questions_never_authorize_action():
    for text in ['Continuity upgrade?','Would you like an upgrade?','Are you ready for shutdown?']:
        r=offer_question_repair(text,{},reason='unsupported_question')
        assert r['authorizes_action'] is False and r['willingness_inferred'] is False
        assert not any(word in (r['candidate_text'] or '').casefold() for word in ('i agree','i consent','i am ready'))


def test_quoted_and_withheld_questions_are_not_new_repair_invites():
    for text in ['"Why is that?"','Do not answer this question.','Morning, Ina. <3']:
        assert offer_question_repair(text,{},reason='unsupported_question')['candidate_text'] is None


def test_existing_choice_to_be_silent_or_native_still_wins():
    source=Path('discord_bridge.py').read_text()
    for value,mode in [({'strategy':'silence'},'english'),({'strategy':'native','native_text':'∘λ','meaning_references':['meaning:synthetic']},'native_only')]:
        r,_,_=route_fixture(source,text='Continuity upgrade?',real_strategy=True,adapter_available=False,preference=mode,state={'text_expression_intent':value})
        assert r.text is None if value['strategy']=='silence' else r.text=='∘λ'


def test_shared_live_examples_offer_no_fixed_rephrase_or_invented_self_report():
    for text in ['Learned anything interesting lately?',"What is interesting you in your reading?",'Was that for fun or because you are seeking improvements?','Continuity upgrade?']:
        scene=scene_for([],text);before=deepcopy(scene)
        p=plan_conversation_reply(text,scene)
        assert p['answer_candidate'] is None
        assert p['clarification_candidate']!='Could you rephrase that question?'
        assert scene==before


def test_real_scene_uses_own_reply_and_same_speaker_for_repair_context():
    b=ConversationSceneBuffer();first=message('u0','Why is that?');b.observe(first)
    own=message('a0','Could you rephrase that question?',speaker='Ina',is_self=True);b.observe(own)
    q=message('u1','Which word is confusing you?');scene=b.observe(q)
    r=offer_question_repair(q.text,scene,reason='unsupported_question')
    assert 'did not identify' in r['candidate_text']


def test_seeded_backend_history_retains_identity_without_making_claims():
    b=ConversationSceneBuffer();q=message('u2','Which word is confusing you?')
    b.ingest_context(q,[{'message_id':'old-q','author_id':'mira','author_name':'Mira','content':'Earlier question?','is_self':False},
                        {'message_id':'old-a','author_id':'ina','author_name':'Ina','content':'Could you rephrase that question?','is_self':True}])
    scene=b.observe(q)
    assert scene['turns'][0]['speaker_backend_id']=='mira' and scene['turns'][0]['seeded']
    assert 'did not identify' in offer_question_repair(q.text,scene,reason='unsupported_question')['candidate_text']
