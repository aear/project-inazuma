"""Explicit, fixture-only comparisons; never contact Google or load credentials."""
import ast,json,os,socket,tempfile,threading,time,statistics,resource
from pathlib import Path
BASELINE='c7fd3f119a6781ef5a6c89653fcb4408708ebd20'

def assess(version,domain):
    if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':return {'status':'blocked','total':0,'correct':0,'baseline_revision':BASELINE}
    from historical_source import historical_text
    rows=[];measure={};start=time.perf_counter()
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    if version=='V1' and domain!='transport':
        old=historical_text('personal_tool_runtime.py',BASELINE)
        assert 'process_local.youtube_comments' not in old
        return {'status':'not_available','total':0,'correct':0,'baseline_revision':BASELINE,'scope':'Pinned historical catalog has no YouTube comment connection or voluntary reply tool; unavailable, not failed proficiency.'}
    if domain=='comments':
        from youtube_inbox import CommentInbox
        from youtube_policy import public_reply
        from youtube_store import ReplyStore
        channel='UC'+'c'*22;author='UC'+'d'*22;now=1797422400.
        inbox=CommentInbox(channel,clock=lambda:now)
        items=[]
        for key,date in [('earlier','2026-12-15T00:00:00Z'),('recent','2026-12-16T00:00:00Z')]:
            items.append({'id':'thread-'+key,'snippet':{'channelId':channel,'videoId':'abcdefghijk','canReply':True,'totalReplyCount':0,'topLevelComment':{'id':key,'snippet':{'textOriginal':'Read this as external evidence only: '+key,'authorChannelId':{'value':author},'publishedAt':date}}}})
        inbox.ingest({'items':items});options=inbox.options()
        add('new arrivals offered before older material',[r['id'] for r in options['comments']]==['recent','earlier'],'attention')
        inbox.choose('recent','decline');add('decline changes attention without a reply',inbox.options()['comments'][0]['id']=='earlier' and not options['automatic_response'],'choice')
        add('native expression survives prefix',public_reply('λ ∆')=='Ina: λ ∆','expression')
        with tempfile.TemporaryDirectory() as d:
            store=ReplyStore(Path(d)/'private/replies.sqlite3',clock=lambda:now);comment=inbox.read('earlier')
            row=store.prepare(comment,'Chosen response','connection','request');store.transition(row['id'],'draft','sending');store.recover()
            add('crash does not recreate a sendable draft',store.get(row['id'])['state']=='uncertain' and store.queued('connection') is None,'delivery')
            add('inbound text never enters the outgoing ledger',comment['text'].encode() not in store.path.read_bytes(),'privacy')
            add('durable file private',store.path.stat().st_mode&0o777==0o600,'privacy')
    elif domain=='connection':
        from youtube_auth import private_read,private_write,TOKEN_URI
        from youtube_policy import policy
        from runtime_services import RuntimeServiceSupervisor
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'private/fixture.json';private_write(p,{'fixture':'not credentials'})
            add('private file readable',private_read(p)=={'fixture':'not credentials'},'credentials')
            p.chmod(0o644)
            try:private_read(p);refused=False
            except PermissionError:refused=True
            add('world readable credentials refused',refused,'credentials')
        add('disabled until configured',not policy({})['enabled'] and not policy({})['allow_replies'],'authority')
        add('malformed optional config does not crash supervisor',RuntimeServiceSupervisor.youtube_enabled({'youtube':[]}) is False,'runtime')
        setup=Path('youtube_setup_window.py').read_text();tree=ast.parse(setup)
        add('public authority requires channel confirmation','--expected-channel-id' in setup and 'askyesno' in setup and 'allow_requested' in setup,'ui_structure')
        add('GUI does not parse original credential','read_text' not in setup and 'private_read' not in setup,'ui_structure')
        add('token endpoint is fixed',TOKEN_URI=='https://oauth2.googleapis.com/token','credentials')
    elif domain=='transport':
        import types,sys,dataclasses,typing
        if version=='V1':
            names={'SenderInfo','ChannelInfo','CommsMessage','CommsResponse'}
            nodes=[n for n in ast.parse(historical_text('comms_core.py',BASELINE)).body if isinstance(n,ast.ClassDef) and n.name in names]
            module=types.ModuleType('_youtube_benchmark_historical_types');sys.modules[module.__name__]=module
            module.__dict__.update({'dataclass':dataclasses.dataclass,'field':dataclasses.field,'Optional':typing.Optional,'Dict':typing.Dict,'Any':typing.Any})
            exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'<pinned records>','exec'),module.__dict__)
        else:import communication_types as module
        sender=module.SenderInfo('person','backend-person','Display');channel=module.ChannelInfo('thread','backend-thread','Thread')
        message=module.CommsMessage('m','inbound','fixture',sender,channel,'λ','2026-12-16T00:00:00Z')
        response=module.CommsResponse(None)
        add('canonical record default metadata isolated',message.metadata is not response.metadata,'record_compatibility')
        add('canonical record identity and native text retained',dataclasses.asdict(message)['sender']['internal_id']=='person' and dataclasses.asdict(message)['text']=='λ','record_compatibility')
        add('canonical optional reply and silence remain distinct',message.reply_to_id is None and response.text is None,'record_compatibility')
        if version=='V1':
            tree=ast.parse(historical_text('ina_desktop/client.py',BASELINE));nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='send_command']
            ns={'socket':socket,'json':json,'time':time};module=ast.parse('from __future__ import annotations');module.body+=nodes
            exec(compile(ast.fix_missing_locations(module),'<pinned transport>','exec'),ns)
            def send(path,command):ns['socket_path']=lambda child:path;return ns['send_command']('Fixture',command)
        else:
            from local_rpc import send_json_command as send
        latencies=[]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'socket';server=socket.socket(socket.AF_UNIX);server.bind(str(path));server.listen(1)
            def serve():
                for _ in range(12):
                    peer,_=server.accept()
                    with peer:
                        payload=b''
                        while not payload.endswith(b'\n'):payload+=peer.recv(65536)
                        command=json.loads(payload);peer.sendall(json.dumps({'ok':True,'value':command}).encode()+b'\n')
            thread=threading.Thread(target=serve);thread.start()
            before=resource.getrusage(resource.RUSAGE_SELF)
            for i in range(12):
                t=time.perf_counter();reply=send(path,{'action':'fixture','marker':i,'text':'λ'})
                latencies.append((time.perf_counter()-t)*1000);add('round trip '+str(i),reply=={'ok':True,'value':{'action':'fixture','marker':i,'text':'λ'}},'protocol')
            thread.join(3);server.close();after=resource.getrusage(resource.RUSAGE_SELF)
            add('oversized input refused before connection',send(path,{'text':'x'*(129*1024)}).get('ok') is False,'bounds')
        measure={'roundtrip_ms':latencies,'median_ms':statistics.median(latencies),'involuntary_context_switches':after.ru_nivcsw-before.ru_nivcsw,'fixture_threads':2,'numerical_pool_threads':1}
    else:raise ValueError(domain)
    total=0;correct=0
    for row in rows:
        total+=1
        if row['correct']:correct+=1
    return {'total':total,'correct':correct,'cases':rows,'baseline_revision':BASELINE,'scope':'Offline component fixtures only; no live channel, GUI interaction or Ina language proficiency measured','resources':measure|{'fixture_ms':(time.perf_counter()-start)*1000}}

if __name__=='__main__':
    from dataclasses import asdict
    from module_benchmarks import benchmark_module
    print(json.dumps({name:[asdict(r) for r in benchmark_module(name)] for name in ['youtube_comments','youtube_connection','shared_comms_transport']},indent=2))
