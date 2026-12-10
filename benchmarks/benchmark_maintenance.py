"""Pinned maintenance comparisons. Synthetic components, never Ina-wide scores."""
from pathlib import Path
import os,tempfile,socket,time,tracemalloc
from unittest.mock import patch
BASELINE='75eca7ad4b12fe26c03a74eb252e835fa591758f'


def result(rows,version,scope,resources=None):
    return {'correct':sum(bool(r['correct']) for r in rows),'total':len(rows),'cases':rows,
            'baseline_revision':BASELINE if version=='V1' else None,'scope':scope,'resources':resources or {}}


def sockets(version):
    if os.environ.get('INA_OFFLINE_DESKTOP_LANGUAGE_TESTS')!='1':return {'correct':0,'total':0,'status':'blocked'}
    from historical_source import historical_module
    import ina_desktop.paths as current
    import storage_layout
    module=historical_module('ina_desktop/paths.py',BASELINE) if version=='V1' else current
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    with tempfile.TemporaryDirectory(prefix='ipc-') as directory,patch.dict(os.environ,{'XDG_RUNTIME_DIR':directory}):
        root=Path(directory);long=root/('storage'*30)/'status.json';long.parent.mkdir()
        with patch.object(storage_layout,'fast_runtime_path',lambda *a,**k:long):
            path=module.socket_path('Synthetic long child name'*8)
            add('encoded socket fits pathname budget',len(os.fsencode(path))<=100,'path_budget')
            for label in ['initial connection','reconnection']:
                server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
                try:
                    server.bind(str(path));server.listen(1)
                    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as peer:
                        peer.settimeout(.2);peer.connect(str(path));conn,_=server.accept();conn.close()
                    ok=True
                except OSError:ok=False
                finally:
                    server.close();path.unlink(missing_ok=True)
                add(label+' has a bindable common endpoint',ok,'connection')
            add('status keeps configured storage tier',module.status_path('Fixture')==long,'compatibility')
            add('children have distinct compact endpoints',module.socket_path('a')!=module.socket_path('b'),'instance_isolation')
            add('private socket directory independent of status directory',path.parent.stat().st_mode&0o777==0o700,'permissions')
    return result(rows,version,'Actual disposable bind/connect; stale endpoint, ownership and GUI checks are separate')


def language(version):
    if os.environ.get('INA_OFFLINE_DESKTOP_LANGUAGE_TESTS')!='1':return {'correct':0,'total':0,'status':'blocked'}
    from historical_source import historical_module
    import language_intelligence,semantic_event,english_composition,conversation_grounding,conversation_scene
    from expression_core import create_expression_intent
    from benchmarks.benchmark_conversation_grounding import scene_for
    modules=[language_intelligence,semantic_event,english_composition,conversation_grounding]
    if version=='V1':modules=[historical_module(p,BASELINE) for p in ['language_intelligence.py','semantic_event.py','english_composition.py','conversation_grounding.py']]
    parser,semantic,composer,planner=modules
    semantic.analyze_utterance=parser.analyze_utterance
    planner.build_semantic_event=semantic.build_semantic_event;planner.build_native_intent=semantic.build_native_intent
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    chosen=create_expression_intent('fixture',semantic_references=['fixture:source'],provenance=['fixture:source'],allowed_media=['text'])
    tracemalloc.start();start=time.perf_counter()
    for text,predicate,aspect in [('The visitor is opening the gate.','open','progressive'),('The visitors were reading the book.','read','progressive'),('The door is open.','be','simple'),('The visitor has opened the gate.','open','perfect')]:
        c=parser.analyze_utterance(text)['clauses'][0]
        add(text,c.get('predicate')==predicate and c.get('aspect','simple')==aspect,'comprehension')
    for event,expected in [
        ({'agent':'the visitors','predicate':'read','arguments':{'theme':'the book'},'aspect':'progressive','aspect_surface':'reading','agreement_number':'plural','tense':'past'},'The visitors were reading the book.'),
        ({'agent':'the visitors','predicate':'be','arguments':{'theme':'near the lake'},'agreement_number':'plural'},'The visitors are near the lake.'),
        ({'agent':'the visitor','predicate':'learn','arguments':{'theme':'english'},'aspect':'progressive','aspect_surface':'learning','negated':True,'negation_operator':'not'},'The visitor is not learning english.')]:
        native={'version':1,'events':[{'id':'c0',**event}]};r=composer.compose_selected_english(native,chosen)
        add(expected,r['candidate_text']==expected,'expression')
        add('no delivery/learning: '+expected,r['outward_text'] is None and not r['automatic_learning'],'choice')
    with patch.object(english_composition,'compose_selected_english',composer.compose_selected_english),patch.object(conversation_grounding,'observe_conversation_turn',planner.observe_conversation_turn):
        for s,q in [('The visitor is opening the gate.','What does the visitor open?'),('The visitor opens the gate.','What is the visitor opening?')]:
            r=planner.plan_conversation_reply(q,scene_for([s],q));add(s+' / '+q,r['answer_candidate'] is None,'aspect_uncertainty')
        s='The visitor is opening the gate.';q='What is the visitor opening?';r=planner.plan_conversation_reply(q,scene_for([s],q))
        add('attributed answer retains ongoing action',r['answer_candidate']=='You said that the visitor is opening the gate.','grounded_expression')
        add('truth and willingness remain unresolved',not r['truth_certified'] and r['choice_required'] and r['outward_text'] is None,'choice')
    native={'version':1,'events':[{'id':'c0','agent':'the visitor','predicate':'open','aspect':'perfect','arguments':{'theme':'the gate'}}]}
    r=composer.compose_selected_english(native,chosen);add('unsupported perfect aspect withheld',r['candidate_text'] is None,'scope_uncertainty')
    for choice in ['native_only','silence','abstain','clarify']:
        r=composer.compose_selected_english(native,chosen,choice=choice);add(choice,r['candidate_text'] is None,'choice')
    elapsed=(time.perf_counter()-start)*1000;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return result(rows,version,'Separate synthetic comprehension, selected-meaning expression, grounding and choice; not an Ina assessment',{'elapsed_ms':elapsed,'peak_traced_bytes':peak,'scope':'one bounded component pass, not whole-runtime resources'})


def recovery(version):
    if os.environ.get('INA_OFFLINE_DESKTOP_LANGUAGE_TESTS')!='1':return {'correct':0,'total':0,'status':'blocked'}
    if version=='V1':return {'correct':0,'total':0,'cases':[],'status':'not_available','baseline_revision':BASELINE,'scope':'Pinned checkout has no declared-inventory recovery capsule. No historical restore metric exists; not scored as failure.'}
    import continuity_recovery as r
    import hashlib,shutil
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    with tempfile.TemporaryDirectory(prefix='recover-') as directory:
        root=Path(directory);source=root/'primary';source.mkdir();p=source/'native';p.write_bytes(b'synthetic retained association');before=hashlib.sha256(p.read_bytes()).hexdigest()
        start=time.perf_counter();cap=r.create_capsule([{'logical_path':'language/native','source':p}],root/'backup',quiescent=True);elapsed=(time.perf_counter()-start)*1000
        add('original bytes preserved',hashlib.sha256(p.read_bytes()).hexdigest()==before,'source_preservation')
        m=r.verify_capsule(cap['path']);add('coverage explicitly partial',m['complete_developmental_backup'] is False,'honest_coverage')
        replica=r.replicate_capsule(cap['path'],root/'backup2')
        add('replica retains the original manifest',replica['manifest_sha256']==cap['manifest_sha256'],'replication')
        shutil.rmtree(source);shutil.rmtree(root/'backup');cap=replica
        r.restore_capsule(cap['path'],root/'restored')
        add('simulated primary loss restores declared bytes',hashlib.sha256((root/'restored/language/native').read_bytes()).hexdigest()==before,'restoration')
        (Path(cap['path'])/'data/0').write_bytes(b'corrupted')
        try:r.restore_capsule(cap['path'],root/'bad');ok=False
        except ValueError:ok=not (root/'bad').exists()
        add('corrupt payload cannot publish restore',ok,'integrity')
    return result(rows,version,'Declared-inventory capsule; SQLite, mutation, traversal and overwrite checked separately',{'synthetic_capture_ms':elapsed})


def cognition(version):
    from historical_source import historical_module
    from thought_processor import ThoughtProcessor
    Processor=historical_module('thought_processor.py',BASELINE).ThoughtProcessor if version=='V1' else ThoughtProcessor
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    class GuardedStream:
        def __init__(self,limit,value):self.observed=0;self.limit=limit;self.value=value
        def __iter__(self):return self
        def __next__(self):
            self.observed+=1
            if self.observed>self.limit:raise RuntimeError('read exceeded finite fixture observation budget')
            return self.value
    p=Processor();stream=GuardedStream(17,{'content':{'spatial':'fixture'}})
    try:
        out=p.guided_decision(['wait'],{'memory':stream},evidence=[]);ok=stream.observed<=17
    except RuntimeError:ok=False;out={}
    add('guidance stream stops at prefix plus one lookahead',ok,'retrieval_budget')
    add('guidance overflow is disclosed',out.get('input_bounds',{}).get('guidance',{}).get('memory',{}).get('truncated') is True,'uncertainty')
    stream=GuardedStream(129,{'option':'wait','source':'memory','weight':1})
    try:
        out=p.guided_decision(['wait'],{'memory':[{'content':'fixture'}]},evidence=stream);ok=stream.observed<=129
    except RuntimeError:ok=False;out={}
    add('evidence stream stops at prefix plus one lookahead',ok,'retrieval_budget')
    add('evidence overflow is disclosed',out.get('input_bounds',{}).get('evidence',{}).get('truncated') is True,'uncertainty')
    start=time.perf_counter();tracemalloc.start()
    for source in ('emotion','instinct','cognition','memory'):
        r=p.guided_decision(['wait','act'],{source:[{'content':{'observed':'uncertain'},'confidence':.7}]},evidence=[{'option':'wait','source':source,'weight':.8}])
        add(source+' keeps its finite evidence decision',r['decision']['selected']=='wait','coordination')
    r=p.guided_decision(['wait','act'],{'memory':[{'content':'ambiguous'}]},evidence=[{'option':'wait','source':'memory','weight':1},{'option':'act','source':'memory','weight':1}])
    add('conflicting evidence can remain undecided',r['decision']['status']=='undecided','agency')
    r=p.guided_decision(['refuse','continue'],{'emotion':[{'content':'boundary'}]},evidence=[{'option':'refuse','source':'emotion','weight':1}])
    add('refusal remains an ordinary eligible choice',r['decision']['selected']=='refuse','agency')
    _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return result(rows,version,'Finite stream admission and unchanged synthetic four-source choices; no private thoughts inspected',{'finite_fixture_ms':(time.perf_counter()-start)*1000,'peak_traced_bytes':peak})


def receipts(version):
    from historical_source import historical_module
    import module_benchmarks as current
    module=historical_module('module_benchmarks.py',BASELINE) if version=='V1' else current
    outcome={'correct':0,'total':0,'status':'not_available','scope':'fixture has no historical measurement','resources':{'audio_xruns':'unavailable'}}
    spec=module.ModuleVersion('receipt-fixture','V1','fixture',lambda:outcome)
    with patch.dict(module._REGISTRY,{'receipt-fixture':(spec,)}):r=module.benchmark_module('receipt-fixture')[0].to_dict()
    rows=[{'case':'unavailable status retained','component':'measurement_status','correct':r.get('measurement_status')=='not_available'},
          {'case':'measurement scope retained','component':'scope','correct':r.get('measurement_scope')==outcome['scope']},
          {'case':'unavailable resource is not zero','component':'resource_reporting','correct':r.get('resource_measurements',{}).get('audio_xruns')=='unavailable'}]
    return result(rows,version,'Structured benchmark receipt reporting only; legacy numeric field retained for compatibility')


def ownership(version):
    if os.environ.get('INA_OFFLINE_DESKTOP_LANGUAGE_TESTS')!='1':return {'correct':0,'total':0,'status':'blocked'}
    from historical_source import historical_module
    import ina_desktop.service as current
    import virtual_workspace_viewer as current_viewer
    import threading,stat
    service=historical_module('ina_desktop/service.py',BASELINE,package='ina_desktop') if version=='V1' else current
    viewer=historical_module('virtual_workspace_viewer.py',BASELINE) if version=='V1' else current_viewer
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    with tempfile.TemporaryDirectory(prefix='own-') as directory:
        root=Path(directory)
        for label,module,function,attribute in [('service',service,'_lock','lock_path'),('viewer',viewer,'_viewer_lock','viewer_lock_path')]:
            path=root/(label+'.lock')
            with patch.object(module,attribute,lambda c:path):
                first=getattr(module,function)('Fixture')
                try:
                    original=path.read_bytes();second=getattr(module,function)('Fixture')
                    add(label+' duplicate preserves active lock metadata',second is None and path.read_bytes()==original,'duplicate_instance')
                    if second:second.close()
                finally:first.close()
        for label in ['regular file','active socket','stale socket']:
            path=root/'control.sock';original=None
            if label=='regular file':path.write_bytes(b'keep original')
            else:
                original=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);original.bind(str(path));original.listen(1)
                if label=='stale socket':original.close()
            identity=(path.stat().st_dev,path.stat().st_ino)
            obj=service.VirtualWorkspaceService.__new__(service.VirtualWorkspaceService)
            obj.child='Fixture';obj.stop_event=threading.Event();obj.stop_event.set();obj.server=None
            with patch.object(service,'socket_path',lambda c:path):
                try:obj._serve();rejected=False
                except OSError:rejected=True
                if label=='regular file':ok=rejected and path.is_file() and path.read_bytes()==b'keep original'
                elif label=='active socket':ok=rejected and path.exists() and (path.stat().st_dev,path.stat().st_ino)==identity
                else:ok=not rejected and stat.S_ISSOCK(path.stat().st_mode)
                add(label+' is handled without replacing an active owner',ok,'endpoint_ownership')
            if obj.server:obj.server.close()
            if original:original.close()
            path.unlink(missing_ok=True)
    return result(rows,version,'Real disposable fcntl locks and Unix endpoints; no host endpoint or model')
