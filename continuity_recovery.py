"""Explicit offline recovery capsules; never a boot loader or automatic backup.

The operator supplies a finite file inventory and verifies complete shutdown.
A capsule preserves those files only. It is not a complete developmental backup
or evidence of subjective continuity. No recursive discovery, learned-state edit,
retention/deletion policy, or runtime capability is provided here.
"""
from __future__ import annotations
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import stat
import tempfile
import time
import uuid

SCHEMA = 'ina.recovery_capsule/V1'
CHUNK = 1024 * 1024
MAX_MANIFEST = 2 * 1024 * 1024


def _logical(value):
    if not isinstance(value,str) or not 1<=len(value)<=512 or '\\' in value or '\x00' in value:
        raise ValueError('invalid logical recovery path')
    p=PurePosixPath(value)
    if p.is_absolute() or any(v in {'','..','.'} for v in value.split('/')):
        raise ValueError('unsafe logical recovery path')
    return value


def _signature(path):
    s=path.stat(follow_symlinks=False)
    if not stat.S_ISREG(s.st_mode):raise ValueError('recovery sources must be explicit regular files')
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def _tick(deadline):
    if time.monotonic()>deadline:raise TimeoutError('recovery capsule time budget exhausted')


def _hash(path,deadline):
    h=hashlib.sha256();n=0
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as stream:
        while True:
            _tick(deadline);part=stream.read(CHUNK)
            if not part:break
            n+=len(part);h.update(part)
    return n,h.hexdigest()


def _copy_bytes(source,target,deadline,limit,*,durable=True):
    """One bounded byte-copy primitive; never follow a final source symlink."""
    fd=os.open(source,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as src, Path(target).open('xb') as dst:
        os.chmod(target,0o600);written=0
        while True:
            _tick(deadline);part=src.read(CHUNK)
            if not part:break
            written+=len(part)
            if written>limit:raise ValueError('recovery byte budget or source growth')
            dst.write(part)
        dst.flush()
        if durable:os.fsync(dst.fileno())
    return written


def _sync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)


def _private_directory(path):
    path.mkdir(mode=0o700,exist_ok=True)
    s=path.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid!=os.getuid() or stat.S_IMODE(s.st_mode)!=0o700:
        raise PermissionError('recovery directory must be private and owned by this user')


def _sqlite_copy(source,target,deadline,max_bytes):
    # Even SQLite mode=ro may write shared-memory bookkeeping. Copy the closed
    # main/WAL/journal bytes first and let SQLite recover only that private copy.
    scratch=Path(tempfile.mkdtemp(prefix='.sqlite-',dir=target.parent))
    try:
        copied=0
        for suffix in ('','-wal','-journal'):
            original=Path(str(source)+suffix)
            try:
                copied+=_copy_bytes(original,scratch/('source.sqlite'+suffix),deadline,max_bytes-copied,durable=False)
            except FileNotFoundError:
                if suffix:continue
                raise
        with closing(sqlite3.connect(scratch/'source.sqlite',timeout=.2)) as src, closing(sqlite3.connect(target)) as dst:
            pages=src.execute('PRAGMA page_count').fetchone()[0]
            size=src.execute('PRAGMA page_size').fetchone()[0]
            if pages*size>max_bytes:raise ValueError('SQLite recovery size budget')
            def progress(status,remaining,total):
                _tick(deadline)
                if total*size>max_bytes:raise ValueError('SQLite recovery size budget')
            src.backup(dst,pages=64,progress=progress,sleep=.01)
            if dst.execute('PRAGMA quick_check').fetchone()!=('ok',):
                raise ValueError('SQLite recovery integrity check failed')
        os.chmod(target,0o600)
        with target.open('rb') as f:os.fsync(f.fileno())
    finally:
        shutil.rmtree(scratch,ignore_errors=True)


def create_capsule(artifacts,destination,*,quiescent=False,max_files=512,
                   max_bytes=4*1024**3,max_seconds=180,omissions=()):
    """Publish one complete *declared inventory* by same-filesystem rename.

    quiescent is a required caller assertion, not a process-stop mechanism.
    Signatures detect observed changes, not malicious writers or media firmware
    lies. Manifest hashes detect accidental corruption, not authenticated origin.
    """
    if quiescent is not True:raise ValueError('complete shutdown must be independently verified')
    if not 1<=max_files<=4096 or not 1<=max_bytes<=64*1024**3 or not 0<max_seconds<=1800:
        raise ValueError('invalid recovery budget')
    destination=Path(destination);_private_directory(destination)
    deadline=time.monotonic()+max_seconds;inventory=[];logical=set();total=0
    for artifact in artifacts:
        _tick(deadline)
        if len(inventory)>=max_files:raise ValueError('recovery file budget')
        name=_logical(artifact['logical_path'])
        if name in logical:raise ValueError('duplicate recovery path')
        logical.add(name);source=Path(artifact['source']);sig=_signature(source)
        kind=artifact.get('kind','file')
        if kind not in {'file','sqlite'}:raise ValueError('unsupported recovery kind')
        total+=sig[2]
        if total>max_bytes:raise ValueError('recovery byte budget')
        companions={}
        if kind=='sqlite':
            for suffix in ('-wal','-journal'):
                p=Path(str(source)+suffix)
                try:companions[suffix]=_signature(p)
                except FileNotFoundError:companions[suffix]=None
        inventory.append((name,source,sig,kind,companions))
    if not inventory:raise ValueError('empty recovery inventory')
    if shutil.disk_usage(destination).free<total*3+256*1024**2:
        raise OSError('insufficient recovery free-space reserve')
    stage=Path(tempfile.mkdtemp(prefix='.partial-',dir=destination));os.chmod(stage,0o700)
    entries=[];observed_bytes=0;published=False
    try:
        (stage/'data').mkdir(mode=0o700)
        for index,(name,source,sig,kind,companions) in enumerate(inventory):
            _tick(deadline);target=stage/'data'/str(index)
            if _signature(source)!=sig:raise ValueError('source changed before recovery capture')
            if kind=='sqlite':_sqlite_copy(source,target,deadline,max_bytes-observed_bytes)
            else:
                _copy_bytes(source,target,deadline,sig[2])
            size,digest=_hash(target,deadline);observed_bytes+=size
            if observed_bytes>max_bytes:raise ValueError('recovery byte budget')
            if kind=='file':
                source_size,source_hash=_hash(source,deadline)
                if (source_size,source_hash)!=(size,digest):raise ValueError('recovery readback mismatch')
            entries.append({'logical_path':name,'payload':'data/'+str(index),'kind':kind,
                            'bytes':size,'sha256':digest,'source_mtime_ns':sig[3]})
        # Check every original again after all reads: no mixed observed versions.
        for name,source,sig,kind,companions in inventory:
            if _signature(source)!=sig:raise ValueError('source changed during recovery capture')
            for suffix,old in companions.items():
                try:new=_signature(Path(str(source)+suffix))
                except FileNotFoundError:new=None
                if new!=old:raise ValueError('SQLite companion changed during recovery capture')
        manifest={'schema':SCHEMA,'scope':'explicit_inventory_only','complete_developmental_backup':False,
                  'quiescence':'caller_verified_shutdown','artifacts':entries,'omissions':list(omissions),
                  'authentication':'not_authenticated','source_payloads_interpreted':False}
        raw=json.dumps(manifest,sort_keys=True,ensure_ascii=True,indent=2).encode()
        if len(raw)>MAX_MANIFEST:raise ValueError('recovery manifest budget')
        with (stage/'manifest.json').open('xb') as f:
            os.chmod(stage/'manifest.json',0o600);f.write(raw);f.flush();os.fsync(f.fileno())
        # Readback before publication uses the same public validation path.
        verify_capsule(stage,max_bytes=max_bytes,max_seconds=max(.01,deadline-time.monotonic()))
        _sync_dir(stage/'data');_sync_dir(stage)
        final=destination/('capsule-'+uuid.uuid4().hex)
        os.rename(stage,final);published=True;_sync_dir(destination)
        return {'path':str(final),'artifacts_observed':len(entries),'bytes_verified':observed_bytes,
                'manifest_sha256':hashlib.sha256(raw).hexdigest(),'scope':'explicit_inventory_only'}
    finally:
        if not published:shutil.rmtree(stage,ignore_errors=True)


def verify_capsule(capsule,*,max_bytes=4*1024**3,max_seconds=180):
    capsule=Path(capsule);deadline=time.monotonic()+max_seconds
    if capsule.is_symlink() or not capsule.is_dir():raise ValueError('unsafe recovery capsule')
    manifest=capsule/'manifest.json'
    if _signature(manifest)[2]>MAX_MANIFEST:raise ValueError('recovery manifest budget')
    with manifest.open('rb') as f:payload=json.loads(f.read(MAX_MANIFEST+1))
    if not isinstance(payload,dict) or payload.get('schema')!=SCHEMA:raise ValueError('unsupported recovery schema')
    entries=payload.get('artifacts')
    if not isinstance(entries,list) or not 1<=len(entries)<=4096:raise ValueError('invalid recovery inventory')
    names=set();paths=set();total=0
    for row in entries:
        _tick(deadline)
        if not isinstance(row,dict):raise ValueError('invalid recovery entry')
        name=_logical(row.get('logical_path'));rel=_logical(row.get('payload'))
        if name in names or rel in paths or not rel.startswith('data/') or rel.count('/')!=1:
            raise ValueError('duplicate or unsafe recovery entry')
        names.add(name);paths.add(rel)
        source=capsule/rel
        if (capsule/'data').is_symlink():raise ValueError('unsafe recovery payload directory')
        size=_signature(source)[2];total+=size
        if total>max_bytes:raise ValueError('recovery byte budget')
        n,digest=_hash(source,deadline)
        if type(row.get('bytes')) is not int or n!=row['bytes'] or digest!=row.get('sha256'):
            raise ValueError('recovery hash mismatch')
        if row.get('kind') not in {'file','sqlite'}:raise ValueError('unsupported recovery kind')
    return payload


def restore_capsule(capsule,destination,*,max_bytes=4*1024**3,max_seconds=180):
    """Restore to an absent directory only; never merge into an existing child."""
    capsule=Path(capsule);destination=Path(destination)
    if destination.exists() or destination.is_symlink():raise FileExistsError('restore destination must not exist')
    deadline=time.monotonic()+max_seconds
    payload=verify_capsule(capsule,max_bytes=max_bytes,max_seconds=max_seconds)
    # Parent must already exist. All children are created under a fresh 0700 root.
    stage=Path(tempfile.mkdtemp(prefix='.restore-',dir=destination.parent));os.chmod(stage,0o700)
    published=False
    try:
        for row in payload['artifacts']:
            _tick(deadline);target=stage/row['logical_path'];target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            _copy_bytes(capsule/row['payload'],target,deadline,row['bytes'])
            size,digest=_hash(target,deadline)
            if (size,digest)!=(row['bytes'],row['sha256']):raise ValueError('restore readback mismatch')
        # mkdir is exclusive; a concurrent creator cannot be silently replaced.
        directories={stage}
        for row in payload['artifacts']:
            parent=(stage/row['logical_path']).parent
            while parent!=stage:
                directories.add(parent);parent=parent.parent
        for directory in sorted(directories,key=lambda p:len(p.parts),reverse=True):_sync_dir(directory)
        destination.mkdir(mode=0o700)
        try:os.rename(stage,destination)
        except BaseException:destination.rmdir();raise
        published=True;_sync_dir(destination.parent)
        return {'path':str(destination),'artifacts_restored':len(payload['artifacts']),
                'scope':'explicit_inventory_only','live_state_changed':False}
    finally:
        if not published:shutil.rmtree(stage,ignore_errors=True)


def replicate_capsule(capsule,destination,*,max_bytes=4*1024**3,max_seconds=300):
    """Copy a verified immutable inventory to another explicitly chosen location.

    Physical independence and shutdown remain operator responsibilities. Never
    delete an older copy, original source, or partial copy outside our own stage.
    """
    capsule=Path(capsule);destination=Path(destination);deadline=time.monotonic()+max_seconds
    manifest=verify_capsule(capsule,max_bytes=max_bytes,max_seconds=max_seconds)
    _private_directory(destination)
    total=0
    for row in manifest['artifacts']:total+=row['bytes']
    if shutil.disk_usage(destination).free<total+256*1024**2:raise OSError('insufficient recovery free-space reserve')
    stage=Path(tempfile.mkdtemp(prefix='.partial-',dir=destination));os.chmod(stage,0o700);published=False
    try:
        (stage/'data').mkdir(mode=0o700)
        for row in manifest['artifacts']:
            _copy_bytes(capsule/row['payload'],stage/row['payload'],deadline,row['bytes'])
        _copy_bytes(capsule/'manifest.json',stage/'manifest.json',deadline,MAX_MANIFEST)
        copied=verify_capsule(stage,max_bytes=max_bytes,max_seconds=max(.01,deadline-time.monotonic()))
        if copied!=manifest:raise ValueError('recovery manifest changed during replication')
        _sync_dir(stage/'data');_sync_dir(stage)
        final=destination/('capsule-'+uuid.uuid4().hex);os.rename(stage,final);published=True;_sync_dir(destination)
        size,digest=_hash(final/'manifest.json',deadline)
        return {'path':str(final),'manifest_sha256':digest,'bytes_verified':total,'scope':'explicit_inventory_only'}
    finally:
        if not published:shutil.rmtree(stage,ignore_errors=True)
