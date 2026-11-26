"""Offline repair capability comparison; public/synthetic turns only."""
import os,inspect
BASELINE='a619aef843560ad253d5d2ae31eb76aaacbed8fa'


def assess(version):
    if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':
        return {'correct':0,'total':0,'cases':[],'status':'blocked','baseline_revision':BASELINE if version=='V1' else None}
    if version=='V1':
        from historical_source import historical_module
        plan=historical_module('conversation_grounding.py',BASELINE).plan_conversation_reply
    else:
        from conversation_grounding import plan_conversation_reply as plan
    from benchmarks.benchmark_conversation_grounding import scene_for
    rows=[]
    def add(name,component,ok):rows.append({'case':name,'component':component,'correct':bool(ok)})
    def trial(text,scene=None,missing=()):
        kw={'comprehension':{'unmapped_words':missing}} if 'comprehension' in inspect.signature(plan).parameters else {}
        return plan(text,scene if scene is not None else scene_for([],text),**kw)
    p=trial('Why is the glimmer fading?',missing=['glimmer'])
    add('repair identifies a measured input mapping gap','lexical_repair','glimmer' in (p['clarification_candidate'] or '') and (p.get('repair_diagnostic') or {}).get('unmapped_terms')==['glimmer'])
    p=trial('Why is it fading?',missing=['invented'])
    add('unmatched diagnostic words are not alleged confusion','uncertainty','invented' not in (p['clarification_candidate'] or ''))
    turns=[]
    for i,text in enumerate(['Could you rephrase that question?','Could you ask one short who, what, or where question?']):
        turns.extend([{'source_id':'u'+str(i),'direction':'inbound','is_self':False,'speaker_backend_id':'mira','text':'Earlier question?'},
                      {'source_id':'a'+str(i),'direction':'outbound','is_self':True,'text':text}])
    scene={'turns':turns,'current_turn_id':'now','discourse':{'speaker':{'id':'mira'}}}
    p=trial('Why is that?',scene)
    add('third automatic repair is not offered','continuation',p['clarification_candidate'] is None)
    scene['turns']=turns[:2]
    p=trial('Which word is confusing you?',scene)
    add('word followup is distinguished from structural failure','dialogue','did not identify' in (p['clarification_candidate'] or ''))
    for text in ['Learned anything interesting lately?','What is interesting you in your reading?','Was that for fun or because you are seeking improvements?','Continuity upgrade?']:
        p=trial(text)
        add('shared live example avoids fixed generic repair: '+text,'provided_examples',p['clarification_candidate']!='Could you rephrase that question?' and p['answer_candidate'] is None)
    for text in ['Do not answer.','"Why is that?"','Morning, Ina. <3']:
        p=trial(text)
        add('quoted or unrequested repair is withheld: '+text,'pragmatics',p['clarification_candidate'] is None)
    p=trial('What do I like?',scene_for(['I like music.'],'What do I like?'))
    add('existing source-backed answer remains available','source_answer',p['answer_candidate']=='You said that you like music.')
    p=trial('Would you like an upgrade?')
    add('repair does not assert agreement or readiness','agency',not any(word in (p['clarification_candidate'] or '').casefold() for word in ('i agree','i consent','i am ready')))
    return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'cases':rows,
            'baseline_revision':BASELINE if version=='V1' else None,
            'scope':'public-turn repair candidates and supplied transcript regressions; no actual self-report, willingness or new factual learning'}
