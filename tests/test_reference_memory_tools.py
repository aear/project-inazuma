"""Synthetic boundary checks only, under verified shutdown."""
import os,json,sqlite3,ast,typing,hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_REFERENCE_MEMORY_TESTS')!='1':raise SkipTest('requires isolated reference/memory fixtures')
import pytest
from PIL import Image
from ina_desktop.files import VirtualDrive,VirtualFileSystem,configured_drives
from drawing_reference import reference_options,load_references,public_reference_rows,reference_filesystem
from memory_index import ensure_memory_index_db
from memory_maintenance_tools import review_consolidation_page,trial_lossless_pack
from personal_tool_runtime import execute_personal_tool_command,capability_catalog
from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY,seal_code_command,InstructionAuthorityError


def fixture(tmp_path,rows=9):
    root=tmp_path/'project';source=root/'AI_Children/Fixture/memory/memory_map.json';source.parent.mkdir(parents=True)
    data={f'f{i:03}':{'tier':'short','filename':f'frag_{i}.json','size_bytes':100,'tags':['art' if i%2 else 'music']} for i in range(rows)}
    source.write_text(json.dumps(data));db=source.with_suffix('.sqlite');ensure_memory_index_db(source,db)
    return root,source,db


def store_class(root,version='V2',calls=None):
    """Execute actual class source with a synthetic storage locator only."""
    import typing,datetime
    if version=='V1':
        from historical_source import historical_text
        source=historical_text('memory_graph.py','8592c90ce5f46c1180975477250223af7eef2bc2')
    else:source=Path('memory_graph.py').read_text()
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='_MemoryIndexStore')
    load=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='_load_memory_index')
    calls=calls if calls is not None else []
    json_proxy=SimpleNamespace(load=lambda handle:calls.append('whole_json_load') or json.load(handle),loads=json.loads)
    env={**vars(typing),'Path':Path,'sqlite3':sqlite3,'json':json_proxy,'datetime':datetime.datetime,'timezone':datetime.timezone,
         '_memory_index_db_path':lambda child:root/'AI_Children'/child/'memory/memory_map.sqlite',
         '_safe_float':lambda v,default=0:float(v or default),
         '_persist_memory_index_db':lambda *a,**k:calls.append('rebuild')}
    exec(compile(ast.Module(body=[cls,load],type_ignores=[]),'actual_store_source','exec'),env)
    return env,calls


def test_reference_images_are_read_only_bounded_and_do_not_change_art(tmp_path):
    folder=tmp_path/'media';folder.mkdir();p=folder/'cover.png';Image.new('RGB',(1600,900),'red').save(p)
    original=p.read_bytes();fs=VirtualFileSystem((VirtualDrive('music','music',folder),))
    refs=load_references(fs,[{'drive':'music','path':'cover.png'}])
    assert refs[0]['image'].width==360 and abs(refs[0]['image'].height-202.5)<=.5
    assert refs[0]['source_size']==[1600,900]
    assert 'image' not in public_reference_rows(refs)[0]
    assert p.read_bytes()==original
    assert not reference_options(fs)['automatic_selection']
    assert not reference_options(fs)['automatic_training']
    Image.new('RGB',(8,8)).save(tmp_path/'outside.png')
    with pytest.raises(PermissionError):load_references(fs,[{'drive':'music','path':'../outside.png'}])
    with pytest.raises(ValueError):load_references(fs,[{'drive':'music','path':'cover.png'}]*5)


def test_reference_selection_is_atomic_on_bad_image_and_symlink(tmp_path):
    folder=tmp_path/'media';folder.mkdir();Image.new('RGB',(12,12),'blue').save(folder/'ok.png');(folder/'bad.png').write_bytes(b'not an image')
    (folder/'link.png').symlink_to(folder/'ok.png');fs=VirtualFileSystem((VirtualDrive('music','music',folder),))
    with pytest.raises(Exception):load_references(fs,[{'drive':'music','path':'ok.png'},{'drive':'music','path':'bad.png'}])
    with pytest.raises(PermissionError):load_references(fs,[{'drive':'music','path':'link.png'}])
    assert len(list(folder.iterdir()))==3


def test_image_drive_and_catalogue_labels_are_attributed(tmp_path):
    collection=tmp_path/'Reference Images/Met';collection.mkdir(parents=True);Image.new('RGB',(12,12)).save(collection/'one.jpg')
    (collection/'collection.json').write_text(json.dumps({'items':[{'file':'one.jpg','title':'Museum title','artistDisplayName':'Artist','rights':'CC0','labels_source':'museum'}]}))
    fs=reference_filesystem({},'Fixture',project_root=tmp_path);row=reference_options(fs,'images','Met')['entries'][0]
    assert row['catalogue_metadata']['title']=='Museum title'
    assert row['catalogue_metadata']['source']=='museum catalogue; not exhaustive visual ground truth'
    assert not fs.drives['images'].writable


def test_directory_listing_stops_before_materializing_flat_folder(tmp_path,monkeypatch):
    import ina_desktop.files as files
    consumed=[]
    class Entry:
        name='one.jpg'
        def is_symlink(self):return False
        def is_dir(self,**kw):return False
        def is_file(self,**kw):return True
        def stat(self,**kw):return SimpleNamespace(st_size=1)
    class Entries:
        def __enter__(self):return self
        def __exit__(self,*a):return False
        def __iter__(self):return self
        def __next__(self):consumed.append(1);return Entry()
    fs=VirtualFileSystem((VirtualDrive('music','music',tmp_path),))
    monkeypatch.setattr(files.os,'scandir',lambda *a:Entries())
    result=fs.list_bounded('music',limit=12)
    assert len(consumed)==13 and result['inspected']==12 and not result['complete']
    assert len(result['entries'])==12


def test_consolidation_pages_resume_without_replaying_prefix_or_opening_fragments(tmp_path):
    root,source,db=fixture(tmp_path);original_source=source.read_bytes();original_db=db.read_bytes();ids=[];cursor=None
    while True:
        result=review_consolidation_page('Fixture',root,{},cursor=cursor,limit=3)
        assert result['status']=='reviewed' and not result['payloads_read'] and not result['moves_memory']
        for row in result['rows']:
            assert row['frag_id'] not in ids;ids.append(row['frag_id'])
        cursor=result['cursor']
        if result['complete']:break
    assert ids==[f'f{i:03}' for i in range(9)]
    assert source.read_bytes()==original_source and db.read_bytes()==original_db
    assert not (source.parent/'fragments').exists()
    assert not result['automatic_trigger']


def test_missing_unknown_or_replaced_review_index_defers_without_scan(tmp_path):
    root,source,db=fixture(tmp_path)
    assert review_consolidation_page('Fixture',root,{},location='/etc/private')['status']=='unavailable'
    page=review_consolidation_page('Fixture',root,{},limit=2);cursor=page['cursor'];cursor['index_identity']='stale'
    assert review_consolidation_page('Fixture',root,{},cursor=cursor)['status']=='inspect_again'
    with pytest.raises(ValueError):review_consolidation_page('Fixture',root,{},limit=1000000)
    with sqlite3.connect(db) as conn:conn.execute("UPDATE meta SET value='unsupported' WHERE key='schema_version'")
    assert review_consolidation_page('Fixture',root,{})['status']=='unsupported_schema'


def test_review_uses_active_configured_fast_index_when_enabled(tmp_path):
    root,source,db=fixture(tmp_path);fast=tmp_path/'fast';fast.mkdir();(fast/'memory_map.sqlite').write_bytes(db.read_bytes())
    cfg={'storage_layout':{'fast_runtime_enabled':True,'fast_index_root':str(fast)}}
    result=review_consolidation_page('Fixture',root,cfg)
    assert result['status']=='reviewed' and result['location']=='fast_index_root'


def test_lossless_trial_verifies_original_bytes_and_removes_scratch(tmp_path):
    personal=tmp_path/'personal';scratch=tmp_path/'scratch';scratch.mkdir()
    result=trial_lossless_pack(personal,fixture_root=scratch,storage='fixture')
    assert result['status']=='verified' and not result['live_memory_accessed']
    assert result['metrics']['traces_verified']==128
    assert result['metrics']['packed_files_observed']==1
    assert not result['originals_retired'] and not result['live_cutover_available']
    assert list(scratch.iterdir())==[]


def test_tools_require_voluntary_authority_and_do_not_invent_choice(tmp_path):
    root,source,db=fixture(tmp_path);cfg={'ina_hdd_writable_path':str(tmp_path/'personal')}
    action='memory_consolidation_review'
    with pytest.raises(InstructionAuthorityError):execute_personal_tool_command({'action':action},child='Fixture',project_root=root,config=cfg)
    command=seal_code_command({'action':action,'source':'ina_voluntary_choice'},LOCAL_VOLUNTARY_CODE_AUTHORITY)
    result=execute_personal_tool_command(command,child='Fixture',project_root=root,config=cfg)['value']
    assert result['status']=='reviewed' and not result['moves_memory']
    assert {'memory_consolidation_review','memory_pack_trial','image_reference_options'}<=set(capability_catalog()['commands'])


def test_current_index_schemas_are_read_only_and_do_not_trigger_whole_json_load(tmp_path,monkeypatch):
    root,source,db=fixture(tmp_path);calls=[]
    env,calls=store_class(root,calls=calls);monkeypatch.chdir(root)
    original=db.read_bytes();store=env['_MemoryIndexStore']('Fixture')
    assert store and store.get('f000')['filename']=='frag_0.json'
    assert store._count is None
    assert len(store)==9
    with pytest.raises(sqlite3.OperationalError):store.conn.execute('DELETE FROM fragments')
    store.close();assert calls==[] and db.read_bytes()==original


def test_runtime_missing_or_stale_index_never_rebuilds_or_falls_back_to_json(tmp_path,monkeypatch):
    root,source,db=fixture(tmp_path);env,calls=store_class(root);monkeypatch.chdir(root)
    source.write_text(source.read_text()+' ')
    store=env['_MemoryIndexStore']('Fixture')
    assert store.conn is None and store.unavailable_reason=='index_refresh_requires_chosen_maintenance'
    assert env['_load_memory_index']('Fixture')=={}
    assert calls==[]
    db.unlink();assert env['_load_memory_index']('Fixture')=={} and not db.exists()


def test_paint_reference_commands_preserve_canvas_and_clear_selected_set(tmp_path):
    import paint_window as pw
    folder=tmp_path/'media';folder.mkdir();Image.new('RGB',(20,20),'orange').save(folder/'one.png')
    fs=VirtualFileSystem((VirtualDrive('music','music',folder),))
    w=pw.PaintWindow.__new__(pw.PaintWindow);w.image=Image.new('RGBA',(900,600));w.dirty=False
    before=w.image.tobytes();shown=[];events=[]
    w._reference_filesystem=lambda:fs;w._show_references=lambda refs:shown.extend(refs)
    w._publish_canvas_state=lambda event,**kw:events.append(event)
    result=w._process_api_command({'action':'reference_set','items':[{'drive':'music','path':'one.png'}]})
    assert result['status']=='ok' and len(shown)==1 and result['canvas_changed'] is False
    assert w.image.tobytes()==before and not w.dirty
    previous=w.reference_rows
    result=w._process_api_command({'action':'reference_set','items':[{'drive':'music','path':'missing.png'}]})
    assert result['status']=='error' and w.reference_rows==previous
    result=w._process_api_command({'action':'reference_clear'})
    assert result['status']=='ok' and w.reference_rows==[] and not w.dirty


def test_explorer_marks_incomplete_listing_without_loading_the_rest(tmp_path):
    import ina_file_explorer as explorer
    w=explorer.InaFileExplorer.__new__(explorer.InaFileExplorer);w.current_folder=Path();w.current_drive='images';labels=[]
    w.fs=SimpleNamespace(list_bounded=lambda *a:{'entries':[],'complete':False},drives={'images':SimpleNamespace(label='Images',writable=False)})
    w.listbox=SimpleNamespace(delete=lambda *a:None,insert=lambda *a:None);w.path_var=SimpleNamespace(set=lambda value:labels.append(value))
    w.refresh();assert 'partial listing' in labels[0]


def test_all_new_queued_choices_reject_external_instruction_sources(tmp_path):
    for action in ('memory_consolidation_review','memory_pack_trial','image_reference_options'):
        with pytest.raises(InstructionAuthorityError):seal_code_command({'action':action,'source':'discord'},LOCAL_VOLUNTARY_CODE_AUTHORITY)
        with pytest.raises(InstructionAuthorityError):execute_personal_tool_command({'action':action,'source':'ina_voluntary_choice'},child='Fixture',project_root=tmp_path,config={})
