"""Voluntarily recorded intentions, not inferred wishes or executable commands.

Append-only revisions with a bounded indexed current view. Ordinary reads never
create storage. Boot receives references only; content requires chosen retrieval.
No thought capture, deadlines, reward, automatic adoption or resumption.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib,json,os,sqlite3,stat,uuid
from pathlib import Path
from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY,InstructionAuthorityError

APPLICATION_ID=0x494E4150
VERSION=1
KINDS={'goal','task','decision','reasoning_tendency'}
STATES={'open','deferred','completed','withdrawn'}
MAX_TEXT_BYTES=8192
MAX_PAGES=16384 # 64 MiB with 4096-byte pages; no automatic pruning.


def _authority(value):
    if value is not LOCAL_VOLUNTARY_CODE_AUTHORITY:
        raise InstructionAuthorityError('recorded intentions require voluntary local-code authority')


def _text(value):
    if not isinstance(value,str) or not value.strip() or len(value.encode('utf-8'))>MAX_TEXT_BYTES or '\x00' in value:
        raise ValueError('intention text must be nonempty bounded UTF-8')
    return value # Preserve native symbols, punctuation and exact chosen wording.


def _references(values):
    if not isinstance(values,(list,tuple)) or len(values)>16:raise ValueError('select at most 16 references')
    out=[]
    for value in values:
        if not isinstance(value,str) or not 1<=len(value.encode('utf-8'))<=256 or '\x00' in value:raise ValueError('invalid intention reference')
        if value not in out:out.append(value)
    return out


def _id(value):
    if not isinstance(value,str) or not 1<=len(value)<=160 or not all(c.isalnum() or c in '_-:.' for c in value):
        raise ValueError('invalid intention identifier')
    return value


def _label(value,choices):
    if not isinstance(value,str) or value not in choices:raise ValueError('unsupported intention kind or state')
    return value


def _decode(value):
    if len(value.encode('utf-8'))>16384:raise ValueError('intention record exceeds read budget')
    data=json.loads(value)
    if not isinstance(data,dict):raise ValueError('invalid intention record')
    return data


def _json(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def intention_path(memory_root):
    return Path(memory_root)/'continuity'/'intentions'/'intentions.sqlite3'


class ProspectiveMemory:
    def __init__(self,memory_root):self.path=intention_path(memory_root)

    @contextmanager
    def _connect(self,*,write=False):
        if not write and not self.path.exists():
            if self.path.is_symlink():raise ValueError('unavailable intention store link')
            yield None;return
        new=False
        if write:
            self.path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
            info=self.path.parent.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o700:
                raise PermissionError('intention directory must be private and owned by this user')
            try:
                fd=os.open(self.path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600);os.close(fd);new=True
            except FileExistsError:pass
        info=self.path.lstat()
        if info.st_size>MAX_PAGES*4096 or not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o600 or info.st_nlink!=1:
            raise PermissionError('unsafe intention store')
        connection=sqlite3.connect(self.path.absolute().as_uri()+('?mode=rw' if write else '?mode=ro'),uri=True,timeout=.2,isolation_level=None)
        try:
            connection.execute('PRAGMA busy_timeout=200')
            if new:
                connection.execute('PRAGMA page_size=4096');connection.execute('PRAGMA journal_mode=DELETE')
            elif (connection.execute('PRAGMA application_id').fetchone()[0]!=APPLICATION_ID
                  or connection.execute('PRAGMA user_version').fetchone()[0]!=VERSION
                  or connection.execute('PRAGMA page_size').fetchone()[0]!=4096):
                raise ValueError('unrecognized intention store; original preserved')
            if write:
                connection.execute('PRAGMA synchronous=FULL');connection.execute(f'PRAGMA max_page_count={MAX_PAGES}')
                connection.execute('BEGIN IMMEDIATE')
                if new:
                    connection.execute('CREATE TABLE records(seq INTEGER PRIMARY KEY AUTOINCREMENT,id TEXT NOT NULL UNIQUE,kind TEXT NOT NULL,state TEXT NOT NULL,revision INTEGER NOT NULL,payload TEXT NOT NULL)')
                    connection.execute('CREATE INDEX records_state_seq ON records(state,seq)')
                    connection.execute('CREATE INDEX records_state_kind_seq ON records(state,kind,seq)')
                    connection.execute('CREATE TABLE revisions(record_id TEXT NOT NULL,revision INTEGER NOT NULL,request_id TEXT NOT NULL UNIQUE,request_hash TEXT NOT NULL,payload TEXT NOT NULL,PRIMARY KEY(record_id,revision))')
                    connection.execute(f'PRAGMA application_id={APPLICATION_ID}');connection.execute(f'PRAGMA user_version={VERSION}')
            yield connection
            if write:connection.commit()
        except BaseException:
            if write:connection.rollback()
            raise
        finally:connection.close()

    @staticmethod
    def _receipt(payload,*,replay=False):
        return {k:payload[k] for k in ('id','revision','kind','state','created_at','updated_at')}|{
            'replay':replay,'automatically_adopted':False,'execution_required':False,'outward_text':None}

    @staticmethod
    def _replayed(db,request_id,digest):
        row=db.execute('SELECT substr(request_hash,1,65),substr(payload,1,16385) FROM revisions WHERE request_id=?',(request_id,)).fetchone()
        if row:
            if row[0]!=digest:raise ValueError('conflicting intention request replay')
            return ProspectiveMemory._receipt(_decode(row[1]),replay=True)
        return None

    def record(self,*,kind,text,state='open',references=(),request_id=None,code_authority=None):
        _authority(code_authority);kind=_label(kind,KINDS);text=_text(text);state=_label(state,STATES);references=_references(references)
        request_id=_id(request_id or uuid.uuid4().hex)
        digest=hashlib.sha256(_json({'operation':'record','kind':kind,'text':text,'state':state,'references':references}).encode()).hexdigest()
        with self._connect(write=True) as db:
            replay=self._replayed(db,request_id,digest)
            if replay:return replay
            now=datetime.now(timezone.utc).isoformat();identifier=uuid.uuid4().hex
            payload={'id':identifier,'kind':kind,'text':text,'state':state,'references':references,'revision':1,
                     'created_at':now,'updated_at':now,'provenance':'ina_voluntary_choice','requires_execution':False}
            encoded=_json(payload)
            db.execute('INSERT INTO records(id,kind,state,revision,payload) VALUES(?,?,?,?,?)',(identifier,kind,state,1,encoded))
            db.execute('INSERT INTO revisions VALUES(?,?,?,?,?)',(identifier,1,request_id,digest,encoded))
        return self._receipt(payload)

    def revise(self,identifier,*,expected_revision,text=None,state=None,references=None,request_id=None,code_authority=None):
        _authority(code_authority);identifier=_id(identifier)
        if type(expected_revision) is not int or expected_revision<1:raise ValueError('select the observed intention revision')
        if text is None and state is None and references is None:raise ValueError('select a revision to record')
        if text is not None:text=_text(text)
        if state is not None:state=_label(state,STATES)
        if references is not None:references=_references(references)
        request_id=_id(request_id or uuid.uuid4().hex)
        digest=hashlib.sha256(_json({'operation':'revise','id':identifier,'expected_revision':expected_revision,'text':text,'state':state,'references':references}).encode()).hexdigest()
        if not self.path.exists():raise KeyError('intention record unavailable')
        with self._connect(write=True) as db:
            replay=self._replayed(db,request_id,digest)
            if replay:return replay
            row=db.execute('SELECT CAST(revision AS INTEGER),substr(payload,1,16385) FROM records WHERE id=?',(identifier,)).fetchone()
            if row is None:raise KeyError('intention record unavailable')
            if row[0]!=expected_revision:raise ValueError('intention changed; retrieve its current revision')
            old=_decode(row[1]);payload={**old,'revision':old['revision']+1,'updated_at':datetime.now(timezone.utc).isoformat()}
            if text is not None:payload['text']=text
            if state is not None:payload['state']=state
            if references is not None:payload['references']=references
            encoded=_json(payload)
            db.execute('INSERT INTO revisions VALUES(?,?,?,?,?)',(identifier,payload['revision'],request_id,digest,encoded))
            db.execute('UPDATE records SET state=?,revision=?,payload=? WHERE id=?',(payload['state'],payload['revision'],encoded,identifier))
        return self._receipt(payload)

    def read(self,identifier,*,after_revision=0,limit=8,code_authority=None):
        _authority(code_authority);identifier=_id(identifier)
        if type(limit) is not int or not 1<=limit<=16 or type(after_revision) is not int or after_revision<0:raise ValueError('invalid intention history page')
        with self._connect() as db:
            if db is None:return {'status':'unavailable','record':None,'history':[]}
            row=db.execute('SELECT substr(payload,1,16385) FROM records WHERE id=?',(identifier,)).fetchone()
            if row is None:return {'status':'unavailable','record':None,'history':[]}
            rows=db.execute('SELECT substr(payload,1,16385) FROM revisions WHERE record_id=? AND revision>? ORDER BY revision LIMIT ?',(identifier,after_revision,limit+1)).fetchall()
            page=[_decode(r[0]) for r in rows[:limit]]
            return {'status':'available','record':_decode(row[0]),'history':page,'more':len(rows)>limit,
                    'next_revision':page[-1]['revision'] if page else after_revision,'execution_required':False,'outward_text':None}

    def references(self,*,states=('open','deferred'),kind=None,after=0,limit=8):
        """Read bounded metadata only; no payload column or directory traversal."""
        if not isinstance(states,(list,tuple)) or not 1<=len(states)<=4:raise ValueError('select intention states')
        states=[_label(s,STATES) for s in states]
        if kind is not None:_label(kind,KINDS)
        if type(after) is not int or after<0 or type(limit) is not int or not 1<=limit<=16:raise ValueError('invalid intention reference page')
        with self._connect() as db:
            if db is None:return {'status':'unavailable','records':[],'more':False,'next_cursor':after,'execution_required':False}
            rows=[]
            for selected_state in dict.fromkeys(states):
                query='SELECT seq,substr(id,1,161),substr(kind,1,32),substr(state,1,16),CAST(revision AS INTEGER) FROM records WHERE state=? AND seq>?'
                args=[selected_state,after]
                if kind is not None:query+=' AND kind=?';args.append(kind)
                query+=' ORDER BY seq LIMIT ?';args.append(limit+1)
                rows.extend(db.execute(query,args).fetchall())
            rows.sort(key=lambda r:r[0]);page=rows[:limit]
            for row in page:
                _id(row[1]);_label(row[2],KINDS);_label(row[3],STATES)
                if row[4]<1:raise ValueError('invalid intention revision')
            return {'status':'available','records':[{'id':r[1],'kind':r[2],'state':r[3],'revision':r[4]} for r in page],
                    'more':len(rows)>limit,'next_cursor':page[-1][0] if page else after,'execution_required':False,
                    'coverage':'bounded_metadata_page; not a completeness or reasoning-tendency score'}


    def developmental_references(self, *, limit=8):
        """One consistent metadata-only transaction across goals and tendencies.

        Includes closed records so deliberate completion is not mistaken for loss.
        Chosen text and private thought traces are never queried here.
        """
        if type(limit) is not int or not 1<=limit<=16:raise ValueError('developmental reference page budget')
        result={'schema':'ina.recorded_development/V1','status':'unavailable','dimensions':{},
                'metadata_only':True,'automatic_resumption':False,'behavioral_continuity':'not_assessed'}
        kinds={'active_goals':('goal','task'),'reasoning_tendencies':('reasoning_tendency',)}
        with self._connect() as db:
            if db is None:return result
            db.execute('BEGIN')
            for dimension,selected in kinds.items():
                records=[];complete=True
                for kind in selected:
                    rows=[]
                    for state in sorted(STATES):
                        rows.extend(db.execute('SELECT seq,substr(id,1,161),substr(kind,1,32),substr(state,1,16),CAST(revision AS INTEGER) FROM records WHERE state=? AND kind=? ORDER BY seq LIMIT ?', (state,kind,limit+1)).fetchall())
                    rows.sort(key=lambda row:row[0])
                    if len(rows)>limit:complete=False
                    for row in rows[:limit]:
                        _id(row[1]);_label(row[2],KINDS);_label(row[3],STATES)
                        if row[4]<1:raise ValueError('invalid developmental record revision')
                        records.append({'id':row[1],'kind':row[2],'state':row[3],'revision':row[4]})
                result['dimensions'][dimension]={'records':records,'complete':complete,
                    'scope':'bounded metadata prefix by kind, including closed records'}
            db.rollback()
        result['status']='available'
        return result
