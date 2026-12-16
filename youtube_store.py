"""Bounded private reply ledger. Inbound comment bodies are never stored here."""
from contextlib import contextmanager
from pathlib import Path
import os,sqlite3,stat,json,time,uuid,hashlib
from youtube_policy import public_reply


class ReplyStore:
    def __init__(self,path,*,clock=time.time):self.path=Path(path);self.clock=clock
    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        parent=self.path.parent.lstat()
        if not stat.S_ISDIR(parent.st_mode) or parent.st_uid!=os.getuid() or stat.S_IMODE(parent.st_mode)!=0o700:raise PermissionError('private YouTube ledger directory required')
        new=False
        try:fd=os.open(self.path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600);os.close(fd);new=True
        except FileExistsError:pass
        info=self.path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o600 or info.st_nlink!=1 or info.st_size>16*1024**2:
            raise PermissionError('unsafe YouTube ledger')
        db=sqlite3.connect(self.path,timeout=.2,isolation_level=None)
        try:
            if not new and (db.execute('PRAGMA application_id').fetchone()[0]!=0x494E4159 or db.execute('PRAGMA user_version').fetchone()[0]!=1):raise ValueError('unrecognised YouTube ledger; original preserved')
            db.execute('PRAGMA busy_timeout=200');db.execute('PRAGMA journal_mode=DELETE');db.execute('PRAGMA synchronous=FULL');db.execute('PRAGMA max_page_count=4096');db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS drafts(id TEXT PRIMARY KEY,request_id TEXT UNIQUE NOT NULL,request_hash TEXT NOT NULL,comment_id TEXT UNIQUE NOT NULL,source TEXT NOT NULL,body TEXT NOT NULL,connection_id TEXT NOT NULL,state TEXT NOT NULL,revision INTEGER NOT NULL,created REAL NOT NULL,remote_id TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY,id TEXT NOT NULL,state TEXT NOT NULL,created REAL NOT NULL,details TEXT NOT NULL)')
            db.execute('CREATE INDEX IF NOT EXISTS drafts_state_created ON drafts(state,created)')
            if new:db.execute('PRAGMA application_id=1229865305');db.execute('PRAGMA user_version=1')
            yield db;db.commit()
        except BaseException:db.rollback();raise
        finally:db.close()
    def expire(self):
        with self.connect() as db:
            db.execute('DELETE FROM events WHERE created<?',(self.clock()-7*86400,));db.execute('DELETE FROM drafts WHERE created<?',(self.clock()-7*86400,))
    def _event(self,db,key,state,details=None):db.execute('INSERT INTO events(id,state,created,details) VALUES(?,?,?,?)',(key,state,self.clock(),json.dumps(details or {})))
    def _row(self,row):
        if row is None:raise KeyError('reply draft unavailable')
        keys=('id','comment_id','source','body','connection_id','state','revision','created','remote_id')
        data=dict(zip(keys,row))
        if data['created']<self.clock()-7*86400:raise KeyError('expired reply draft; read comment again')
        data['source']=json.loads(data['source']);return data
    def get(self,key):
        with self.connect() as db:return self._row(db.execute('SELECT id,comment_id,source,body,connection_id,state,revision,created,remote_id FROM drafts WHERE id=?',(key,)).fetchone())
    def prepare(self,comment,text,connection_id,request_id):
        if type(request_id) is not str or not 1<=len(request_id)<=160:raise ValueError('stable request identifier required')
        body=public_reply(text);source={k:comment[k] for k in ['id','thread_id','parent_id','video_id','channel_id','fingerprint']}
        digest=hashlib.sha256(json.dumps([source,body,connection_id],sort_keys=True).encode()).hexdigest()
        with self.connect() as db:
            prior=db.execute('SELECT id,request_hash FROM drafts WHERE request_id=?',(request_id,)).fetchone()
            if prior:
                if prior[1]!=digest:raise ValueError('conflicting preparation retry')
                key=prior[0]
            else:
                same=db.execute('SELECT id,request_hash FROM drafts WHERE comment_id=?',(comment['id'],)).fetchone()
                if same:
                    if same[1]!=digest:raise ValueError('a draft already exists for this comment; inspect and revise it')
                    existing=self._row(db.execute('SELECT id,comment_id,source,body,connection_id,state,revision,created,remote_id FROM drafts WHERE id=?',(same[0],)).fetchone())
                    if existing['body']!=body or existing['source']!=source:raise ValueError('draft was revised; inspect its current revision')
                    return existing
                observed=0
                for _ in db.execute('SELECT id FROM drafts LIMIT 513'):observed+=1
                if observed>=512:raise ValueError('reply ledger capacity reached')
                key=uuid.uuid4().hex
                db.execute('INSERT INTO drafts VALUES(?,?,?,?,?,?,?,?,?,?,?)',(key,request_id,digest,comment['id'],json.dumps(source),body,connection_id,'draft',1,self.clock(),None));self._event(db,key,'draft')
        return self.get(key)
    def revise(self,key,text,revision,*,comment):
        if type(revision) is not int or revision<1:raise ValueError('select the current integer draft revision')
        body=public_reply(text)
        with self.connect() as db:
            row=db.execute('SELECT state,revision FROM drafts WHERE id=?',(key,)).fetchone()
            if row is None or row[0] not in {'draft','blocked'} or row[1]!=revision:raise ValueError('only current unsent draft can be revised')
            source={k:comment[k] for k in ['id','thread_id','parent_id','video_id','channel_id','fingerprint']}
            current=db.execute('SELECT comment_id FROM drafts WHERE id=?',(key,)).fetchone()[0]
            if current!=comment['id']:raise ValueError('cannot retarget a draft')
            db.execute("UPDATE drafts SET body=?,source=?,state='draft',revision=revision+1 WHERE id=?",(body,json.dumps(source),key));self._event(db,key,'revised')
        return self.get(key)
    def transition(self,key,old,new,*,remote_id=None):
        with self.connect() as db:
            updated=db.execute('UPDATE drafts SET state=?,remote_id=? WHERE id=? AND state=?',(new,remote_id,key,old)).rowcount
            if updated!=1:raise ValueError('reply state changed; inspect before continuing')
            self._event(db,key,new)
        return self.get(key)
    def queued(self,connection_id):
        with self.connect() as db:
            row=db.execute('SELECT id,comment_id,source,body,connection_id,state,revision,created,remote_id FROM drafts WHERE state=? AND connection_id=? ORDER BY created LIMIT 1',('queued',connection_id)).fetchone()
            return self._row(row) if row else None
    def completed(self):
        with self.connect() as db:return [r[0] for r in db.execute("SELECT comment_id FROM drafts WHERE state IN ('queued','sending','sent','uncertain') LIMIT 512")]
    def sent_today(self):
        day=int(self.clock()//86400)*86400;observed=0
        with self.connect() as db:
            for _ in db.execute("SELECT id FROM events WHERE state='sending' AND created>=? LIMIT 513",(day,)):observed+=1
        return observed
    def recover(self):
        with self.connect() as db:
            for key, in db.execute("SELECT id FROM drafts WHERE state='sending' LIMIT 512").fetchall():
                db.execute("UPDATE drafts SET state='uncertain' WHERE id=?",(key,));self._event(db,key,'uncertain',{'reason':'interrupted_send'})

    def own_posts(self):
        with self.connect() as db:return [r[0] for r in db.execute("SELECT remote_id FROM drafts WHERE state='sent' AND remote_id IS NOT NULL LIMIT 512")]

    def own_post(self,remote_id):
        with self.connect() as db:
            row=db.execute("SELECT body FROM drafts WHERE state='sent' AND remote_id=? LIMIT 1",(remote_id,)).fetchone()
            return row[0] if row else None
