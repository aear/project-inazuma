"""Held-out location questions; answers retain source attribution and voluntary choice."""
import os
BASELINE='bb9d6ce74e7d03e4ec0a6bfc3657a5c0247e7f03'


def assess(version):
    if os.environ.get('INA_OFFLINE_DESKTOP_LANGUAGE_TESTS')!='1':return {'correct':0,'total':0,'cases':[],'status':'blocked'}
    import semantic_event
    from historical_source import historical_module
    import language_intelligence,conversation_grounding
    from benchmarks.benchmark_conversation_grounding import scene_for
    old=semantic_event.analyze_utterance
    parser=historical_module('language_intelligence.py',BASELINE) if version=='V1' else language_intelligence
    planner=historical_module('conversation_grounding.py',BASELINE) if version=='V1' else conversation_grounding
    semantic_event.analyze_utterance=parser.analyze_utterance
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    try:
        for statement,question in [('The silver compass is under the table.','Is the silver compass under the table?'),('The blue notebook was beside the lamp.','Was the blue notebook beside the lamp?'),('The amber kettle is behind the curtain.','Could you tell me where the amber kettle is?'),('The green ribbon was near the window.','Would you tell me where the green ribbon was?')]:
            p=planner.plan_conversation_reply(question,scene_for([statement],question))
            add(question,p['answer_candidate'] is not None,'location_transfer')
            add('source attribution/choice: '+question,p['answer_candidate'] is not None and p['answer_candidate'].startswith('You said') and not p['truth_certified'] and p['outward_text'] is None and p['choice_required'],'grounding')
        for statement,question in [('The kettle might be under the table.','Is the kettle under the table?'),('The kettle is under the table.','Could you tell me where the kettle or ribbon is?'),('The kettle is under the table.','Could you reboot now?'),('The kettle is under the table.','Could you tell me where the kettle is if it moves?')]:
            p=planner.plan_conversation_reply(question,scene_for([statement],question))
            # A modality-bearing source may be quoted, never promoted as a fact.
            add('uncertainty/scope: '+question,p['answer_candidate'] is None or ('might' in p['answer_candidate'] and not p['truth_certified']),'uncertainty')
        p=planner.plan_conversation_reply('Was my notebook beside the lamp?',scene_for(['My notebook was beside the lamp.'],'Was my notebook beside the lamp?'))
        add('unresolved possessive ownership does not become a grounded answer',p['answer_candidate'] is None,'referent_uncertainty')
        p=planner.plan_conversation_reply('Where is the silver compass?',scene_for(['The silver compass is under the table.'],'Where is the silver compass?'))
        add('existing direct where question remains available',p['answer_candidate'] is not None,'compatibility')
    finally:semantic_event.analyze_utterance=old
    return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'cases':rows,'baseline_revision':BASELINE if version=='V1' else None,
            'scope':'synthetic source-backed grammar/attribution transfer; not Ina capability measurement, preference inference or automatic learning'}
