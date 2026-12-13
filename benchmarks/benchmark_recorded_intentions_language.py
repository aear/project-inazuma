"""Explicit versioned checks; supplied utterances are regression evidence only."""
import ast,json,os,re,tempfile,time,tracemalloc
from pathlib import Path
BASELINE='dc91a5490bbcb6661bbde5f496f18bd629368529'


def _result(rows,version,scope,resources=None):
    return {'correct':sum(bool(r['correct']) for r in rows),'total':len(rows),'cases':rows,
            'baseline_revision':BASELINE if version=='V1' else None,'scope':scope,'resources':resources or {}}


def language(version):
    if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':return {'correct':0,'total':0,'status':'blocked'}
    from historical_source import historical_module,historical_text
    import conversation_grounding,conversation_interpretation,character_language,language_intelligence,lm_studio_adapter
    from benchmarks.benchmark_conversation_grounding import scene_for
    from discourse_context import build_discourse_context
    paths=['conversation_grounding.py','conversation_interpretation.py','character_language.py','language_intelligence.py','lm_studio_adapter.py']
    modules=[conversation_grounding,conversation_interpretation,character_language,language_intelligence,lm_studio_adapter]
    if version=='V1':modules=[historical_module(p,BASELINE) for p in paths]
    planner,interpreter,characters,parser,adapter=modules
    source=historical_text('discord_bridge.py',BASELINE) if version=='V1' else Path('discord_bridge.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='_extract_tokens')
    env={'re':re};exec(compile(ast.Module(body=[node],type_ignores=[]),'<real lexical entry>','exec'),env)
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    start=time.perf_counter();tracemalloc.start()
    for link in ['https://youtu.be/v42jYGkb358','https://example.org/open/remember?where=now']:
        add('Discord link is not lexical words: '+link,env['_extract_tokens'](link)==[],'lexical_boundary')
        add('adapter link is not lexical words: '+link,adapter.LMStudioAdapter._tokenize(link)==[],'lexical_boundary')
        r=characters.analyze_characters(link,known_words=['basin'])
        add('exact characters survive: '+link,''.join(map(chr,r['character_tokens']))==link,'source_preservation')
        add('URL is an opaque reference: '+link,bool(r.get('opaque_references',{}).get('references')),'reference_structure')
    for q in ["What's your opinion on the song?",'What is your view about the sculpture?',
              'What do you think of the melody?','You have an opinion on this one?']:
        frame=build_discourse_context(q,speaker={'id':'mira','name':'Mira'},addressee={'id':'ina','name':'Ina','is_self':True},self_identity={'id':'ina','name':'Ina','is_self':True})
        p=planner.plan_conversation_reply(q,scene_for(['Ina likes the song.'],q),discourse=frame)
        r=interpreter.interpret_utterance(q,discourse=frame)
        add(q+' recognised structurally',p['status']=='personal_evaluation_requested' and bool(r.get('evaluation_request')),'request_comprehension')
        add(q+' has no forced rephrase',p['clarification_candidate'] is None,'repair_quality')
        add(q+' invents no opinion',p['answer_candidate'] is None and p['outward_text'] is None and not p['truth_certified'],'expression_uncertainty')
    add('opaque argument is not a shorter complete meaning',parser.analyze_utterance('The map is at https://example.org/place')['incomplete'],'meaning_scope')
    for q in ['Where is the lantern?','What does the gardener like?']:
        statement='The lantern is under the table.' if q.startswith('Where') else 'The gardener likes music.'
        p=planner.plan_conversation_reply(q,scene_for([statement],q))
        add('existing attributed answer: '+q,p['answer_candidate'] is not None and not p['truth_certified'],'compatibility')
    _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return _result(rows,version,'Opaque links, request structure and voluntary source-backed expression; no media content or Ina proficiency assessed',{'component_pass_ms':(time.perf_counter()-start)*1000,'peak_traced_bytes':peak})


def intentions(version):
    if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':return {'correct':0,'total':0,'status':'blocked'}
    if version=='V1':
        from historical_source import historical_text
        catalog=historical_text('personal_tool_runtime.py',BASELINE)
        return {'correct':0,'total':0,'cases':[],'status':'not_available','baseline_revision':BASELINE,
                'scope':'Pinned catalog has no dedicated chosen-intention store/restore API; generic notes are not scored as failed intention records.'}
    from prospective_memory import ProspectiveMemory
    from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY as authority
    from continuity_manager import ContinuityManager
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    with tempfile.TemporaryDirectory(prefix='intentions-') as folder:
        root=Path(folder);memory=root/'memory';s=ProspectiveMemory(memory)
        add('reading absent journal does not create it',s.references()['status']=='unavailable' and not memory.exists(),'noninterference')
        start=time.perf_counter();tracemalloc.start()
        a=s.record(kind='goal',text='λ: revisit a chosen question',request_id='one',code_authority=authority)
        replay=s.record(kind='goal',text='λ: revisit a chosen question',request_id='one',code_authority=authority)
        add('retry records one chosen item',replay['replay'] and a['id']==replay['id'],'idempotency')
        b=s.revise(a['id'],expected_revision=1,state='deferred',request_id='two',code_authority=authority)
        fresh=ProspectiveMemory(memory);r=fresh.read(a['id'],code_authority=authority)
        add('restart retains exact original and revision',[x['revision'] for x in r['history']]==[1,2] and r['history'][0]['text']=='λ: revisit a chosen question','persistence')
        core=ContinuityManager('Fixture',memory_root=memory).load_minimum_boot_core()
        add('boot recovers reference without text',core['recorded_intentions']['records'][0]['id']==a['id'] and 'revisit a chosen' not in json.dumps(core),'boot')
        add('no automatic resumption or commitment',not core['automatic_resumption'] and not b['execution_required'],'agency')
        fresh.revise(a['id'],expected_revision=2,state='withdrawn',code_authority=authority)
        add('withdrawal retained and not offered as open',not fresh.references()['records'] and fresh.read(a['id'],code_authority=authority)['record']['state']=='withdrawn','agency')
        _,peak=tracemalloc.get_traced_memory();tracemalloc.stop();elapsed=(time.perf_counter()-start)*1000
        byte_total=0;admitted=0
        for p in memory.joinpath('continuity/intentions').iterdir():
            if p.is_file():admitted+=1;byte_total+=p.stat().st_size
    return _result(rows,version,'Disposable voluntary records and bounded boot references; no learned state or private thoughts read',{'fixture_ms':elapsed,'peak_traced_bytes':peak,'store_bytes':byte_total,'store_files_observed':admitted})


def monitor(version):
    if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':return {'correct':0,'total':0,'status':'blocked'}
    from historical_source import historical_module
    import monitoring_dashboard
    from prospective_memory import ProspectiveMemory
    from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY as authority
    from unittest.mock import patch
    dashboard=historical_module('monitoring_dashboard.py',BASELINE) if version=='V1' else monitoring_dashboard
    with tempfile.TemporaryDirectory(prefix='intent-monitor-') as folder:
        memory=Path(folder)/'memory';s=ProspectiveMemory(memory);s.record(kind='goal',text='unshared fixture wording',code_authority=authority)
        with patch.object(dashboard,'_child_memory',lambda:memory):cards,rows=dashboard._continuity()
        present=next((r for r in rows if r[0]=='Chosen goals / tasks / decisions'),None)
        cases=[{'case':'recorded-intention metadata visible','component':'discoverability','correct':bool(present)},
               {'case':'chosen wording not exported','component':'privacy','correct':'unshared fixture wording' not in json.dumps(rows)},
               {'case':'recording does not manufacture a score','component':'honesty','correct':dict(cards)['Overall']=='unmeasured'}]
    return _result(cases,version,'Operational UI metadata only; no goal payload or automatic task adoption')
