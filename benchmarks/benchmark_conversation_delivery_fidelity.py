"""Public synthetic transport and lexical correspondence, not native meaning or preference."""
import os
from benchmarks.creative_fidelity_fixtures import BASELINE,render_fixture

def assess(version):
    if os.environ.get('INA_OFFLINE_CREATIVE_LANGUAGE_TESTS')!='1':
        return {'correct':0,'total':0,'cases':[],'status':'blocked'}
    if version=='V1':
        from historical_source import historical_module
        repair=historical_module('conversation_repair.py',BASELINE)
    else:import conversation_repair as repair
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    structure='Could you ask one short who, what, or where question?'
    flat='English expression: '+structure+' Native: λ Word-for-word: could you gnu one short got Emotion/sound signal: sym_emotion_36742'
    add('flattened own transport isolates English repair',repair._public_english(flat)==structure,'transport')
    add('native-first own transport also isolates English repair',repair._public_english('Native: λ Word-for-word: literal English expression: '+structure+' Emotion/sound signal: signal')==structure,'transport')
    def scene(duplicate=False,two=False):
        turns=[]
        for i in range(2 if two else 1):
            u={'source_id':'u'+str(i),'backend_message_id':str(i),'is_self':False,'direction':'inbound','speaker_backend_id':'mira','text':'What is fun?'}
            a={'source_id':'a'+str(i),'is_self':True,'direction':'outbound','text':flat}
            turns.extend([u,a])
            if duplicate:turns.extend([{**u,'source_id':'seed'+str(i)},dict(a)])
        return {'turns':turns,'current_turn_id':'now','discourse':{'speaker':{'id':'mira'}}}
    add('duplicate delivery counts one question opportunity',len(repair._recent_own_repairs(scene(True)))==1,'identity')
    add('two delivered repairs exhaust the repair opportunity',repair.offer_question_repair('What is fun?',scene(two=True),reason='unsupported_question_structure')['candidate_text'] is None,'repair_limit')
    s=scene();s['discourse']['speaker']['id']='other'
    add('another participant does not inherit repair exhaustion',repair._recent_own_repairs(s)==[],'participant')
    out,meta,ctx=render_fixture(version,'could you ask one short what','could you gnu one short got',indexes=list(range(6)))
    add('different literal words never certify a complete translation',meta['native_translation_complete'] is False,'gloss')
    add('retained divergent gloss is visible and English is intact','Word-for-word: could you gnu one short got' in out and 'differs from selected English' in out and 'English expression: could you ask one short what' in out,'gloss')
    add('selected renderer requests exact occurrence-preserving links',ctx.get('require_exact_word_mapping') is True and ctx.get('preserve_token_occurrences') is True,'alignment')
    out,meta,_=render_fixture(version,'calm here','calm here',indexes=[0,1])
    add('complete literal correspondence remains available',meta['native_translation_complete'] is True,'compatibility')
    out,meta,_=render_fixture(version,'GNU','gnu',indexes=[0])
    add('acronym and lower-case word are not certified equal',meta['native_translation_complete'] is False,'ambiguity')
    for mode in ('abstain','clarify','native_only'):
        out,meta,_=render_fixture(version,'calm here','calm here',mode=mode,indexes=[0,1])
        add('protected choice '+mode,('English expression:' not in out and (not out if mode!='native_only' else bool(out))),'choice')
    from benchmarks.creative_fidelity_fixtures import symbol_fixture
    decoded,calls=symbol_fixture(version)
    add('selected words preserve repeated occurrences',decoded['symbols']==['calm','calm'],'occurrences')
    add('unknown middle word cannot shift source alignment',decoded.get('symbol_source_indexes')==[0,2],'alignment')
    add('selected rendering does not guess a nearest word','nearest' not in calls and decoded['unknown']==['ask'],'uncertainty')
    add('selected rendering does not seed questions or change embedding state',not any(c in calls for c in ('seed','save','embedding_update')),'side_effects')
    return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'cases':rows,'baseline_revision':BASELINE if version=='V1' else None,
            'scope':'real source function replay with synthetic mappings; no learning, preference or production Discord validation'}
