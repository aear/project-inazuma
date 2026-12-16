"""Versioned component evidence; not a proficiency, identity or preference score."""
import os,tempfile,time,tracemalloc,wave,json
from pathlib import Path
BASELINE='c7fd3f119a6781ef5a6c89653fcb4408708ebd20'


def result(rows,version,scope,resources=None):
    total=0;correct=0
    for row in rows:
        total+=1
        if row['correct']:correct+=1
    return {'total':total,'correct':correct,'cases':rows,'baseline_revision':BASELINE if version=='V1' else None,
            'scope':scope,'resources':resources or {}}


def language(version):
    if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':return {'status':'blocked','total':0,'correct':0}
    if version=='V1':
        from historical_source import historical_module
        parse=historical_module('conversation_surface.py',BASELINE).evaluation_request
    else:
        from conversation_surface import evaluation_request as parse
    from discourse_context import build_discourse_context
    rows=[];start=time.perf_counter();tracemalloc.start()
    positives=["What is your view about the painting?","How do you feel about the melody?",
        "Do you enjoy that sculpture?","Did you like the rhythm?","Have you heard that recording?",
        "Have you ever read the essay?","Did you watch the film?","What did you think of “Glass Tide”?",
        "What's your opinion on 'River and Stone'?","Have you listened to it?"]
    negatives=['Mira said "Did you like the rhythm?"','"Have you read the essay?"',
        'If you watched the film, did you enjoy it?','Did he enjoy that sculpture?',
        'Did you like the rhythm? Why?','Have you heard the song unless you were asleep?']
    for text in positives+negatives:
        frame=build_discourse_context(text,speaker={'id':'mira'},addressee={'id':'ina','is_self':True},self_identity={'id':'ina','is_self':True})
        record=parse(text,frame);positive=text in positives
        rows.append({'case':text,'component':'direct_request' if positive else 'scope','correct':(record is not None)==positive})
        if record is not None:
            a,b=record['topic_source_span']
            rows.append({'case':'source span: '+text,'component':'provenance','correct':text[a:b]==record['topic_surface']})
            rows.append({'case':'no invented view: '+text,'component':'uncertainty','correct':not record['opinion_inferred'] and not record['automatic_expression']})
    _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return result(rows,version,'Direct question structure, quoted labels, scope and uncertainty; no media understanding or Ina responses assessed',{'fixture_ms':(time.perf_counter()-start)*1000,'peak_traced_bytes':peak})


def development(version):
    if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':return {'status':'blocked','total':0,'correct':0}
    if version=='V1':
        from historical_source import historical_module
        cls=historical_module('prospective_memory.py',BASELINE).ProspectiveMemory
    else:
        from prospective_memory import ProspectiveMemory as cls
    from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY as AUTH
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    start=time.perf_counter();tracemalloc.start()
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory);store=cls(root/'memory')
        goal=store.record(kind='goal',text='λ: chosen return point',code_authority=AUTH)
        add('existing goal text remains retrievable',cls(root/'memory').read(goal['id'],code_authority=AUTH)['record']['text']=='λ: chosen return point','compatibility')
        metadata=store.references()
        add('existing metadata lookup excludes goal text','chosen return' not in json.dumps(metadata),'privacy_compatibility')
        add('existing receipt never resumes goal',goal['execution_required'] is False,'choice_compatibility')
        try:tendency=store.record(kind='reasoning_tendency',text='retain two possible explanations',code_authority=AUTH)
        except ValueError:tendency=None
        add('explicit reasoning tendency can be recorded',tendency is not None,'tendency_record')
        if hasattr(store,'developmental_references'):
            from recorded_development import compare_recorded_development,attach_recorded_development
            before=store.developmental_references()
            store.revise(goal['id'],expected_revision=1,state='completed',code_authority=AUTH)
            current=store.developmental_references()
            comparison=compare_recorded_development(before,current)
            add('completion retained as a revision',comparison['dimensions']['active_goals']['revised_records']==1 and comparison['dimensions']['active_goals']['previous_records_not_observed']==0,'continuity')
            add('boot metadata contains no text','explanations' not in json.dumps(current) and 'chosen return' not in json.dumps(current),'privacy')
            from recorded_development import recovery_inventory
            add('journal is declared for explicit recovery',recovery_inventory(root/'memory')['artifacts'][0]['kind']=='sqlite','recovery_inventory')
            add('no score inflation',comparison['global_score_adjusted'] is False,'measurement')
            core=attach_recorded_development({'missing_dimensions':['active_goals','reasoning_tendencies']},current)
            add('only active tendency enters recoverable boot references',core['journal_recoverable_dimensions']==['reasoning_tendencies'] and not core['automatic_resumption'],'boot')
            for i in range(12):store.record(kind='task',text='fixture '+str(i),code_authority=AUTH)
            page=store.developmental_references(limit=2)
            add('bounded separate pages avoid goal starvation',len(page['dimensions']['active_goals']['records'])<=4 and not page['dimensions']['active_goals']['complete'] and len(page['dimensions']['reasoning_tendencies']['records'])==1,'bounds')
            import monitoring_dashboard as dashboard
            prior=dashboard._child_memory
            try:
                dashboard._child_memory=lambda:root/'memory'
                cards,display_rows=dashboard._continuity()
            finally:dashboard._child_memory=prior
            row=next(r for r in display_rows if r[0]=='Recorded reasoning tendencies')
            add('monitor reports journal metadata without text','1 references' in row[1] and 'explanations' not in json.dumps(row),'monitor')

    _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return result(rows,version,'Explicit chosen records and structural recovery metadata only; private chains and behavioral continuity excluded',{'fixture_ms':(time.perf_counter()-start)*1000,'peak_traced_bytes':peak})


def playback(version):
    if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':return {'status':'blocked','total':0,'correct':0}
    if version=='V1':
        from historical_source import historical_text
        assert '"local_media_play"' not in historical_text('personal_tool_runtime.py',BASELINE)
        return {'status':'not_available','correct':0,'total':0,'baseline_revision':BASELINE,'scope':'Pinned catalog provides filename discovery but no chosen local player; media discovery is not scored as failed playback.'}
    from local_media_player import open_media,LocalMediaPlayer
    from local_media_audio import CONFIG
    from ina_desktop.files import VirtualFileSystem,VirtualDrive
    from ina_desktop.service import workspace_control_api_payload
    from personal_tool_runtime import capability_catalog
    from instruction_authority import seal_code_command,InstructionAuthorityError
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory);source=root/'sample.wav'
        with wave.open(str(source),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(8000);w.writeframes(b'\x00\x00'*800)
        fs=VirtualFileSystem((VirtualDrive('music','Music',root),))
        fd,suffix,identity=open_media(fs,'sample.wav')
        try:add('read-only pinned local WAV',suffix=='.wav' and os.pread(fd,4,0)==b'RIFF','source')
        finally:os.close(fd)
        try:open_media(fs,'../sample.wav')
        except ValueError:denied=True
        else:denied=False
        add('parent traversal rejected',denied,'scope')
        try:seal_code_command({'action':'local_media_play','source':'discord','path':'sample.wav'},None)
        except InstructionAuthorityError:denied=True
        else:denied=False
        add('external title cannot command playback',denied,'authority')
        catalog=capability_catalog()['commands'];api=workspace_control_api_payload()['commands']
        add('chosen playback stop and status discoverable',all(a in catalog for a in ['local_media_play','local_media_stop','local_media_status']) and any(a['action']=='local_media_stop' for a in api),'discovery')
        add('audio core has only virtual sink factory','support.null-audio-sink' in CONFIG and 'api.alsa' not in CONFIG and 'bluez' not in CONFIG,'routing')
        status=LocalMediaPlayer().status()
        add('no automatic perception or continuation',not status['perception_confirmed'] and not status['automatic_continuation'] and not status['active'],'choice')
        import threading
        from unittest.mock import patch
        import local_media_worker as limits
        inherited=[]
        with patch.object(limits.resource,'getrlimit',lambda kind:(1024,2048)),patch.object(limits.resource,'setrlimit',lambda kind,pair:inherited.append(pair)):
            limits._tighten(limits.resource.RLIMIT_AS,4096)
        add('inherited tighter limits are never raised',inherited==[(1024,2048)],'resource_policy')
        import local_media_player as player_module
        entered=threading.Event();release=threading.Event();original=player_module.open_media
        def delayed(*args):
            entered.set();release.wait(1);return original(*args)
        player=LocalMediaPlayer()
        with patch.object(player_module,'open_media',delayed):
            before=time.perf_counter();player.request_play(fs,'sample.wav',display=':98',seconds=1)
            admitted=entered.wait(.3);cancel=player.stop();latency=(time.perf_counter()-before)*1000
            release.set();deadline=time.monotonic()+1
            while player.status()['pending'] and time.monotonic()<deadline:time.sleep(.005)
            add('stalled source leaves stop responsive and cannot replay',admitted and cancel.get('cancel_requested') and player.status()['state']=='cancelled' and latency<300,'responsiveness')

    return result(rows,version,'Synthetic file/authority/API contracts only; actual decode/frame/audio and interference retained as separate host measurements')
