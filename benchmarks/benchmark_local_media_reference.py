"""Bounded filename capability probes, not media understanding or preference tests."""
import os,tempfile,time,tracemalloc
from pathlib import Path
BASELINE='dc91a5490bbcb6661bbde5f496f18bd629368529'

def assess(version):
    if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':
        return {'status':'blocked','correct':0,'total':0,'scope':'shutdown-only source fixtures'}
    if version=='V1':
        from historical_source import historical_text
        source=historical_text('personal_tool_runtime.py',BASELINE)
        assert '"local_media_options"' not in source
        return {'status':'not_available','correct':0,'total':0,'baseline_revision':BASELINE,
                'scope':'Pinned historical catalog has no title-matching command; existing file browsing is not scored as a failed matcher.'}
    from local_media_reference import local_media_options
    from ina_desktop.files import VirtualFileSystem,VirtualDrive
    from instruction_authority import seal_code_command,LOCAL_VOLUNTARY_CODE_AUTHORITY as AUTH,InstructionAuthorityError
    from personal_tool_runtime import execute_personal_tool_command,capability_catalog
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    start=time.perf_counter();tracemalloc.start()
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory);music=root/'music';music.mkdir();album=music/'River & Glass - At Dawn';album.mkdir()
        for name in ['River & Glass — At Dawn.mp4','River & Glass — At Dawn.WAV','River & Glass — At Dawn (remix).wav','Unrelated.mp4']:(album/name).write_bytes(b'fixture not decoded')
        fs=VirtualFileSystem((VirtualDrive('music','Music',music),))
        r=local_media_options(fs,'Ina Sings: River & Glass — At Dawn',source_url='https://youtu.be/fixture')
        exact=[m for m in r['matches'] if m['evidence']=='normalized_title_equal']
        add('cross-format exact names retained',len(exact)==2 and {m['media_kind'] for m in exact}=={'audio','video'},'matching')
        add('version qualifier retained as partial evidence',any('remix' in m['path'] and m['evidence']=='partial_title_overlap' for m in r['matches']),'ambiguity')
        add('unrelated name excluded',not any('Unrelated' in m['path'] for m in r['matches']),'matching')
        add('title provenance not certified',r['title_source'].startswith('caller supplied') and all(not m['identity_verified'] for m in r['matches']),'provenance')
        add('no playback or adoption',not r['playback_started'] and not r['automatic_selection'] and 'decline' in r['choices'],'choice')
        add('lookup missing song stays offline',local_media_options(fs,'Other missing song')['matches']==[] and not r['network_accessed'],'noninterference')
        (music/'River & Glass - At Dawn.wav').write_bytes(b'duplicate')
        add('duplicate filename identities not collapsed',len([m for m in local_media_options(fs,'River Glass At Dawn')['matches'] if m['evidence']=='normalized_title_equal'])==3,'ambiguity')
        for i in range(300):(music/('extra'+str(i)+'.txt')).touch()
        p=local_media_options(fs,'River Glass At Dawn')
        add('bounded prefix and disclosure',p['inspected_entries']<=512 and not p['listed_pages_complete'] and not p['coverage_complete'],'bounds')
        try:execute_personal_tool_command({'action':'local_media_options','title':'River Glass At Dawn'},child='Fixture',project_root=root,config={})
        except InstructionAuthorityError:denied=True
        else:denied=False
        add('external command lacks voluntary authority',denied,'authority')
        personal=root/'untouched'
        c=seal_code_command({'action':'local_media_options','source':'ina_voluntary_choice','title':'River Glass At Dawn'},AUTH)
        execute_personal_tool_command(c,child='Fixture',project_root=root,config={'music_folder_path':str(music),'ina_hdd_writable_path':str(personal)})
        add('chosen lookup leaves personal store absent',not personal.exists(),'noninterference')
        add('catalog makes choice discoverable',capability_catalog()['commands']['local_media_options']['automatic_trigger'] is False,'discovery')
    _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    correct=0;total=0
    for row in rows:
        total+=1
        if row['correct']:correct+=1
    return {'status':'measured','correct':correct,'total':total,'cases':rows,
        'scope':'synthetic local title matching, ambiguity, voluntary dispatch and bounds; no playback, live cognition or language comprehension measured',
        'resources':{'fixture_pass_ms':(time.perf_counter()-start)*1000,'peak_traced_bytes':peak}}
