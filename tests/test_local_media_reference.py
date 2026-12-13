import os
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':raise SkipTest('isolated shutdown-only fixtures')
import pytest
from pathlib import Path
from local_media_reference import local_media_options,title_key
from ina_desktop.files import VirtualFileSystem,VirtualDrive
from instruction_authority import seal_code_command,LOCAL_VOLUNTARY_CODE_AUTHORITY as AUTH,InstructionAuthorityError

TITLE='Ina Sings: Musashi VS Aurelius — The Way and The Throne'

def fixture(root):
    album=root/'Musashi Vs Aurelius - The Way and The Throne';album.mkdir()
    for suffix in ['mp4','wav']:(album/('MUSASHI VS AURELIUS — THE WAY AND THE THRONE.'+suffix)).write_bytes(b'not decoded')
    (album/'MUSASHI VS AURELIUS — THE WAY AND THE THRONE (live).mp4').write_bytes(b'live')
    return VirtualFileSystem((VirtualDrive('music','Music',root),))

def test_pairs_versions_and_provenance(tmp_path):
    fs=fixture(tmp_path);r=local_media_options(fs,TITLE,source_url='https://youtu.be/fixture')
    equal=[m for m in r['matches'] if m['evidence']=='normalized_title_equal']
    assert {m['media_kind'] for m in equal}=={'audio','video'}
    assert len(equal)==2 and len(r['matches'])==3
    assert r['matches'][-1]['identity_verified'] is False
    assert 'live' in next(m['path'] for m in r['matches'] if m['evidence']=='partial_title_overlap')
    assert r['source_url']=='https://youtu.be/fixture' and 'caller supplied' in r['title_source']
    assert not r['automatic_selection'] and not r['playback_started'] and not r['network_accessed']
    assert not r['coverage_complete']

def test_directory_budget_disclosed(tmp_path):
    fs=fixture(tmp_path)
    for i in range(300):(tmp_path/('extra'+str(i)+'.txt')).touch()
    r=local_media_options(fs,TITLE)
    assert not r['listed_pages_complete'] and r['inspected_entries']<=512
    assert r['pages'][0]['inspected']==256

def test_no_content_reads_or_automatic_network_fallback(tmp_path):
    fs=fixture(tmp_path)
    fs.read=lambda *a,**k:(_ for _ in ()).throw(AssertionError('content read'))
    r=local_media_options(fs,'Unrelated missing song',source_url='https://youtu.be/fixture')
    assert r['matches']==[] and not r['network_accessed']

def test_containment_and_symlinks(tmp_path):
    root=tmp_path/'music';root.mkdir();fs=fixture(root)
    (root/'outside.mp4').symlink_to(tmp_path/'external.mp4')
    assert all('outside' not in m['path'] for m in local_media_options(fs,TITLE)['matches'])
    with pytest.raises(PermissionError):local_media_options(fs,TITLE,directory='../')
    (root/'alias').symlink_to(root/'Musashi Vs Aurelius - The Way and The Throne',target_is_directory=True)
    with pytest.raises(PermissionError):local_media_options(fs,TITLE,directory='alias')

@pytest.mark.parametrize('title',[None,'','?', 'a'*513])
def test_invalid_titles(title,tmp_path):
    fs=VirtualFileSystem((VirtualDrive('music','Music',tmp_path),))
    with pytest.raises(ValueError):local_media_options(fs,title)

def test_duplicate_titles_retained(tmp_path):
    fs=fixture(tmp_path)
    (tmp_path/'Musashi vs Aurelius - The Way and the Throne.wav').write_bytes(b'other')
    r=local_media_options(fs,TITLE)
    assert len([m for m in r['matches'] if m['evidence']=='normalized_title_equal'])==3
    assert not r['automatic_selection']

def test_process_local_choice_required_before_filesystem(tmp_path,monkeypatch):
    from personal_tool_runtime import execute_personal_tool_command,capability_catalog
    import personal_tool_runtime as runtime
    def forbidden(*a,**k):raise AssertionError('filesystem constructed before authority')
    monkeypatch.setattr(runtime,'VirtualFileSystem',forbidden)
    with pytest.raises(InstructionAuthorityError):execute_personal_tool_command({'action':'local_media_options','title':TITLE},child='Fixture',project_root=tmp_path,config={})
    assert 'local_media_options' in capability_catalog()['commands']

def test_sealed_lookup_does_not_create_personal_storage(tmp_path):
    from personal_tool_runtime import execute_personal_tool_command
    music=tmp_path/'music';music.mkdir();fixture(music)
    personal=tmp_path/'not-created'
    c=seal_code_command({'action':'local_media_options','source':'ina_voluntary_choice','title':TITLE},AUTH)
    r=execute_personal_tool_command(c,child='Fixture',project_root=tmp_path,config={'music_folder_path':str(music),'ina_hdd_writable_path':str(personal)})
    assert r['value']['matches'] and not personal.exists()

@pytest.mark.parametrize('url',['file:///tmp/a','javascript:alert(1)','https://example/a b','x'*2049])
def test_invalid_source_urls_are_not_opened(url,tmp_path):
    fs=VirtualFileSystem((VirtualDrive('music','Music',tmp_path),))
    with pytest.raises(ValueError):local_media_options(fs,'Song',source_url=url)

def test_only_four_exact_child_folders_are_inspected(tmp_path):
    for name in ['Song!','Song.','Song?','Song-','Song_','Song:']:
        folder=tmp_path/name;folder.mkdir();(folder/'Song.wav').write_bytes(b'fixture')
    fs=VirtualFileSystem((VirtualDrive('music','Music',tmp_path),))
    r=local_media_options(fs,'Song')
    assert len(r['pages'])==5 and not r['listed_pages_complete']
    assert len(r['matches'])==4 and r['inspected_entries']==10

def test_missing_music_drive_reports_unavailable_not_remote(tmp_path):
    fs=VirtualFileSystem(())
    with pytest.raises(ValueError):local_media_options(fs,'Song')
