"""Recovery uses only disposable sources; no model startup or live state."""
import hashlib,json,os,shutil,sqlite3
from pathlib import Path
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_DESKTOP_LANGUAGE_TESTS')!='1':raise SkipTest('requires verified shutdown/source-only room')
import pytest
import continuity_recovery as recovery


def fixture(tmp_path):
    source=tmp_path/'primary';source.mkdir()
    records={'identity/identity.json':b'{"name":"Fixture","witness":"a"}',
             'emotion/baseline.json':b'{"calm":0.31,"alert":0.18}',
             'language/associations.json':b'{"lambda":"independent invented fixture"}'}
    artifacts=[]
    for name,data in records.items():
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        artifacts.append({'logical_path':name,'source':p})
    return source,records,artifacts


def test_declared_snapshot_and_complete_primary_loss_restore_preserve_bytes(tmp_path):
    source,records,artifacts=fixture(tmp_path)
    result=recovery.create_capsule(artifacts,tmp_path/'backup',quiescent=True,omissions=['unlisted stores excluded'])
    payload=recovery.verify_capsule(result['path'])
    assert payload['scope']=='explicit_inventory_only' and not payload['complete_developmental_backup']
    for name,data in records.items():assert (source/name).read_bytes()==data
    shutil.rmtree(source) # Simulated total primary loss, not hardware fault injection.
    restored=tmp_path/'restored'
    recovery.restore_capsule(result['path'],restored)
    for name,data in records.items():assert (restored/name).read_bytes()==data
    assert all((restored/name).stat().st_mode&0o777==0o600 for name in records)


def test_sqlite_capture_includes_committed_wal_without_checkpointing_original(tmp_path):
    path=tmp_path/'source.sqlite';db=sqlite3.connect(path)
    try:
        db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA wal_autocheckpoint=0')
        db.execute('CREATE TABLE witnesses(id TEXT, value TEXT)');db.execute('INSERT INTO witnesses VALUES (?,?)',('source-1','native fixture'));db.commit()
        wal=Path(str(path)+'-wal');before=hashlib.sha256(wal.read_bytes()).hexdigest()
        result=recovery.create_capsule([{'logical_path':'witness.sqlite','source':path,'kind':'sqlite'}],tmp_path/'backup',quiescent=True)
        assert hashlib.sha256(wal.read_bytes()).hexdigest()==before
        recovery.restore_capsule(result['path'],tmp_path/'restore')
        with sqlite3.connect(tmp_path/'restore/witness.sqlite') as copy:
            assert copy.execute('SELECT * FROM witnesses').fetchone()==('source-1','native fixture')
            assert copy.execute('PRAGMA quick_check').fetchone()==('ok',)
    finally:db.close()


def test_partial_source_failure_or_corrupt_backup_never_publishes_restore(tmp_path):
    source,records,artifacts=fixture(tmp_path)
    result=recovery.create_capsule(artifacts,tmp_path/'backup',quiescent=True)
    data=Path(result['path'])/'data/0';data.write_bytes(b'corrupt')
    with pytest.raises(ValueError):recovery.restore_capsule(result['path'],tmp_path/'restore')
    assert not (tmp_path/'restore').exists()
    data.unlink()
    with pytest.raises(OSError):recovery.verify_capsule(result['path'])


def test_shutdown_and_budget_limits_are_explicit_and_preserve_sources(tmp_path):
    source,records,artifacts=fixture(tmp_path)
    with pytest.raises(ValueError):recovery.create_capsule(artifacts,tmp_path/'backup')
    with pytest.raises(ValueError):recovery.create_capsule(artifacts,tmp_path/'backup',quiescent=True,max_bytes=1)
    with pytest.raises(ValueError):recovery.create_capsule(artifacts,tmp_path/'backup',quiescent=True,max_files=1)
    assert not list((tmp_path/'backup').glob('capsule-*'))
    for name,data in records.items():assert (source/name).read_bytes()==data


def test_unstable_source_does_not_publish_mixed_snapshot(tmp_path,monkeypatch):
    source,records,artifacts=fixture(tmp_path);original=recovery._hash;changed=[]
    def hook(path,deadline):
        result=original(path,deadline)
        if path==artifacts[-1]['source'] and not changed:
            artifacts[0]['source'].write_bytes(b'new unrelated generation');changed.append(True)
        return result
    monkeypatch.setattr(recovery,'_hash',hook)
    with pytest.raises(ValueError):recovery.create_capsule(artifacts,tmp_path/'backup',quiescent=True)
    assert not list((tmp_path/'backup').glob('capsule-*'))
    assert not list((tmp_path/'backup').glob('.partial-*'))


def test_unsafe_paths_duplicates_and_symlinks_are_rejected(tmp_path):
    source,records,artifacts=fixture(tmp_path)
    for name in ['/absolute','../escape','a/../../escape','a//b','a/./b']:
        with pytest.raises(ValueError):recovery.create_capsule([{**artifacts[0],'logical_path':name}],tmp_path/'backup',quiescent=True)
    with pytest.raises(ValueError):recovery.create_capsule([artifacts[0],artifacts[0]],tmp_path/'backup',quiescent=True)
    link=tmp_path/'link';link.symlink_to(artifacts[0]['source'])
    with pytest.raises(ValueError):recovery.create_capsule([{'source':link,'logical_path':'safe'}],tmp_path/'backup',quiescent=True)


def test_existing_live_destination_is_never_overwritten(tmp_path):
    source,records,artifacts=fixture(tmp_path)
    result=recovery.create_capsule(artifacts,tmp_path/'backup',quiescent=True)
    with pytest.raises(FileExistsError):recovery.restore_capsule(result['path'],source)
    for name,data in records.items():assert (source/name).read_bytes()==data


def test_capsule_symlink_substitution_and_manifest_traversal_fail_closed(tmp_path):
    source,records,artifacts=fixture(tmp_path)
    result=recovery.create_capsule(artifacts,tmp_path/'backup',quiescent=True);cap=Path(result['path'])
    original=cap/'data/0';data=original.read_bytes();original.unlink();original.symlink_to(artifacts[0]['source'])
    with pytest.raises(ValueError):recovery.verify_capsule(cap)
    original.unlink();original.write_bytes(data)
    manifest=cap/'manifest.json';d=json.loads(manifest.read_text());d['artifacts'][0]['logical_path']='../escape';manifest.write_text(json.dumps(d))
    with pytest.raises(ValueError):recovery.restore_capsule(cap,tmp_path/'restore')
    assert not (tmp_path/'escape').exists()


def test_replica_survives_loss_of_primary_and_first_backup(tmp_path):
    source,records,artifacts=fixture(tmp_path)
    first=recovery.create_capsule(artifacts,tmp_path/'backup',quiescent=True)
    second=recovery.replicate_capsule(first['path'],tmp_path/'independent-fixture')
    assert second['manifest_sha256']==first['manifest_sha256']
    shutil.rmtree(source);shutil.rmtree(tmp_path/'backup')
    recovery.restore_capsule(second['path'],tmp_path/'restored')
    for name,data in records.items():assert (tmp_path/'restored'/name).read_bytes()==data
