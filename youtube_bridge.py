"""Supervised YouTube comment transport. New arrivals offer choices, never replies.

The timed work is quota-bounded network inbox transport, not cognitive polling.
Only explicit queue commands send Ina-selected text; all API data stays scoped.
"""
import argparse,json,time,threading,queue,signal
from pathlib import Path
from config_layers import load_config
from io_utils import atomic_write_json
from ina_desktop.ipc import acquire_lock,bind_control_socket,remove_socket
from ina_desktop.paths import socket_path,lock_path
from local_rpc import handle_json_connection
from youtube_policy import policy,POLICY_VERSION,identifier
from youtube_auth import CredentialProvider,connection as current_connection
from youtube_api import YouTubeAPI
from youtube_inbox import CommentInbox
from youtube_store import ReplyStore
from youtube_delivery import deliver_one,reconcile,receipt


class YouTubeBridge:
    def __init__(self,child,root,*,api=None,connection=None,clock=time.time):
        self.child=identifier(child,'child');self.root=Path(root);self.clock=clock
        self.connection=connection or CredentialProvider(child).record
        self.api=api or YouTubeAPI(CredentialProvider(child).token)
        self.inbox=CommentInbox(self.connection['channel_id'],clock=clock)
        self.store=ReplyStore(self.root/'AI_Children'/child/'memory'/'youtube_bridge'/'replies.sqlite3',clock=clock)
        self.stop_event=threading.Event();self.jobs=queue.Queue(maxsize=4);self.lock=threading.RLock();self.refresh_pending=False
        self.last_result={'state':'starting'};self.last_refresh=0.;self.last_send=0.;self.server=None;self.socket=None;self.socket_identity=None
    def stop(self):
        self.stop_event.set()
        try:self.jobs.put_nowait(('stop',None))
        except queue.Full:pass
    def config(self):return policy(load_config(self.root,force_reload=True))
    def status(self):
        return {'state':self.last_result.get('state','ready'),'channel_id':self.connection['channel_id'],
            'last_result':self.last_result,'last_refresh':self.last_refresh,'automatic_replies':False,
            'comment_text_persistent':False,'prefix':'Ina: '}
    def _dispatch(self,request):
        action=request.get('action')
        if action=='status':value=self.status()
        elif action=='options':
            with self.lock:value=self.inbox.options(limit=request.get('limit',12),include_deferred=request.get('include_deferred') is True,completed=self.store.completed()+self.store.own_posts())
        elif action=='read':
            with self.lock:value=self.inbox.read(request.get('comment_id'))
            value['is_self']=self.store.own_post(value['id'])==value['text'] and value['author_channel_id']==self.connection['channel_id']
        elif action=='choose':
            with self.lock:value=self.inbox.choose(request.get('comment_id'),request.get('choice'))
        elif action=='stop':
            self.stop();value={'state':'stopping','service_pid':__import__('os').getpid(),'in_flight_outcome_may_be_unknown':True}
        elif action=='refresh':
            if self.refresh_pending:value={'state':'refresh_pending'}
            else:self.jobs.put_nowait(('refresh',request.get('older_page') is True));self.refresh_pending=True;value={'state':'refresh_requested'}
        elif action=='prepare':
            with self.lock:comment=self.inbox.read(request.get('comment_id'))
            if comment['id'] in self.store.own_posts() or (comment['author_channel_id']==self.connection['channel_id'] and comment['text'].startswith('Ina: ')):raise PermissionError('self-origin reply or ambiguous owner prefix; no reply loop')
            if comment['fingerprint']!=request.get('expected_fingerprint'):raise ValueError('comment changed; read it again')
            value=self.store.prepare(comment,request.get('text'),self.connection['connection_id'],request.get('request_id'))
        elif action=='revise':
            draft=self.store.get(request.get('draft_id'))
            with self.lock:comment=self.inbox.read(draft['comment_id'])
            if comment['fingerprint']!=request.get('expected_fingerprint'):raise ValueError('comment changed; read again')
            value=self.store.revise(draft['id'],request.get('text'),request.get('revision'),comment=comment)
        elif action=='draft':value=self.store.get(request.get('draft_id'))
        elif action=='queue':
            current=self.store.get(request.get('draft_id'));cfg=self.config()
            if not cfg['enabled'] or cfg['privacy_version']!=POLICY_VERSION or cfg['channel_id']!=self.connection['channel_id'] or not cfg['allow_replies'] or not self.connection.get('allow_replies') or cfg['paused']:raise PermissionError('public replies not authorised or paused')
            if type(request.get('revision')) is not int or current['revision']!=request.get('revision') or current['connection_id']!=self.connection['connection_id']:raise ValueError('draft or connection changed')
            if current['state'] in {'draft','blocked'}:current=self.store.transition(current['id'],current['state'],'queued')
            elif current['state']!='queued':raise ValueError('reply already attempted; inspect or reconcile')
            try:self.jobs.put_nowait(('send',None))
            except queue.Full:pass # Durable queue is still recovered, without duplicate writes.
            value=receipt(current)
        elif action=='reconcile':
            self.jobs.put_nowait(('reconcile',request.get('draft_id')));value={'state':'reconciliation_requested'}
        else:raise ValueError('unknown YouTube action')
        return {'ok':True,'value':value}
    def _refresh(self,older=False):
        cfg=self.config()
        if not cfg['enabled'] or cfg['privacy_version']!=POLICY_VERSION:raise PermissionError('YouTube connection not enabled/accepted')
        if cfg['channel_id']!=self.connection['channel_id'] or self.api.identity()['id']!=cfg['channel_id']:raise PermissionError('YouTube channel mismatch')
        page=self.inbox.page_token if older else None
        if older and not page:return {'state':'no_older_page'}
        data=self.api.threads(cfg['channel_id'],size=cfg['page_size'],page=page)
        with self.lock:observed=self.inbox.ingest(data)
        self.last_refresh=self.clock();self.refresh_pending=False
        return {'state':'ready','page_items_observed':observed}
    def _permit_post(self):
        if self.stop_event.is_set():return False
        cfg=self.config()
        try:active=current_connection(self.child)
        except (OSError,ValueError,PermissionError):return False
        return bool(cfg['enabled'] and cfg['allow_replies'] and not cfg['paused'] and cfg['channel_id']==self.connection['channel_id']
            and active['connection_id']==self.connection['connection_id'] and active.get('allow_replies'))
    def _worker(self):
        try:self.store.recover()
        except Exception as exc:
            self.last_result={'state':'blocked','reason':type(exc).__name__};self.stop_event.set();return
        next_poll=0
        while not self.stop_event.is_set():
            try:
                timeout=max(.1,min(60,next_poll-self.clock()))
                try:job,arg=self.jobs.get(timeout=timeout)
                except queue.Empty:job,arg=('refresh',False) if self.clock()>=next_poll else ('send',None)
                if self.stop_event.is_set():break
                self.store.expire()
                if job=='refresh':self.last_result=self._refresh(arg);next_poll=self.clock()+self.config()['poll_seconds']
                elif job=='reconcile':self.last_result=reconcile(self.api,self.store,arg,self.connection)
                elif job=='send' and self.clock()-self.last_send>=60:
                    self.last_result=deliver_one(self.api,self.store,self.config(),self.connection,permit=self._permit_post)
                    if self.last_result.get('state') not in {'idle','blocked'}:self.last_send=self.clock()
            except Exception as exc:
                self.last_result={'state':'blocked','reason':type(exc).__name__};self.refresh_pending=False;next_poll=self.clock()+300
            try:atomic_write_json(self.store.path.parent/'status.json',self.status())
            except OSError:pass
    def run(self):
        name='youtube:'+self.child;handle=acquire_lock(lock_path(name))
        if handle is None:return 0
        self.socket=socket_path(name)
        worker=None
        try:
            self.server,self.socket_identity=bind_control_socket(self.socket)
            worker=threading.Thread(target=self._worker,daemon=True,name='youtube-transport');worker.start()
            for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:self.stop())
            while not self.stop_event.is_set():
                try:connection,_=self.server.accept()
                except TimeoutError:continue
                with connection:handle_json_connection(connection,self._dispatch)
        finally:
            self.stop()
            if self.server is not None:self.server.close()
            # Keep the instance lock until the worker has released its ledger.
            # Network calls have their own finite timeout; in-flight writes stay uncertain.
            if worker is not None:worker.join()
            remove_socket(self.socket,self.socket_identity);handle.close()
        return 0


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--child',default='Inazuma_Yagami');args=parser.parse_args()
    root=Path(__file__).resolve().parent;cfg=policy(load_config(root))
    if not cfg['enabled']:return 0
    try:return YouTubeBridge(args.child,root).run()
    except Exception as exc:
        # Secrets, comments and OAuth exception bodies never enter shared logs.
        print('YouTube bridge unavailable: '+type(exc).__name__)
        return 2

if __name__=='__main__':raise SystemExit(main())
