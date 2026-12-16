"""Local Google Desktop OAuth connection. No API key, passwords or token logging."""
from pathlib import Path
import os,json,stat,tempfile,uuid,argparse,sys
from youtube_policy import SCOPE,POLICY_VERSION,connection_path,identifier
TOKEN_URI='https://oauth2.googleapis.com/token'
AUTH_URIS={'https://accounts.google.com/o/oauth2/auth','https://accounts.google.com/o/oauth2/v2/auth'}


def private_read(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        info=os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o600 or info.st_nlink!=1 or info.st_size>65536:
            raise PermissionError('OAuth connection must be one private owned file')
        with os.fdopen(fd,'r') as source:fd=None;data=json.load(source)
        if not isinstance(data,dict):raise ValueError('invalid OAuth connection')
        return data
    finally:
        if fd is not None:os.close(fd)


def private_write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    info=path.parent.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o700:raise PermissionError('private OAuth directory required')
    if path.exists():private_read(path)
    fd,tmp=tempfile.mkstemp(prefix='.oauth-',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as stream:json.dump(data,stream);stream.flush();os.fsync(stream.fileno())
        os.chmod(tmp,0o600);os.replace(tmp,path)
        directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:
        if Path(tmp).exists():Path(tmp).unlink()


def connection(child):
    data=private_read(connection_path(child))
    if data.get('privacy_version')!=POLICY_VERSION:raise PermissionError('YouTube privacy/authorization acceptance required')
    identifier(data.get('channel_id'),'channel')
    if not data.get('connection_id'):raise ValueError('connection identity missing')
    credentials=data.get('credentials')
    if not isinstance(credentials,dict) or credentials.get('token_uri')!=TOKEN_URI:raise PermissionError('fixed Google token endpoint required')
    if credentials.get('scopes')!=[SCOPE]:raise PermissionError('YouTube comment scope required')
    return data


class CredentialProvider:
    def __init__(self,child):self.child=child;self.record=connection(child)
    def token(self):
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
        current=connection(self.child)
        if current['connection_id']!=self.record['connection_id']:raise PermissionError('connection changed; reopen bridge')
        credentials=Credentials.from_authorized_user_info(current['credentials'],scopes=[SCOPE])
        if not credentials.valid:
            request=Request()
            credentials.refresh(lambda *a,**kw:request(*a,**{**kw,'timeout':5}))
            data=json.loads(credentials.to_json());data['token_uri']=TOKEN_URI;data['scopes']=[SCOPE]
            latest=connection(self.child)
            if latest['connection_id']!=self.record['connection_id']:raise PermissionError('connection changed during refresh')
            latest['credentials']=data;private_write(connection_path(self.child),latest)
        return credentials.token


def authorize(client_path,child,*,allow_replies=False,expected_channel_id=None):
    from google_auth_oauthlib.flow import InstalledAppFlow
    from youtube_api import YouTubeAPI
    if allow_replies:identifier(expected_channel_id,'channel')
    client_path=Path(client_path)
    # The original client JSON is read only by this explicit connection helper.
    # Never copy it to state, diagnostics, learning stores or the source tree.
    data=private_read(client_path);installed=data.get('installed')
    if not isinstance(installed,dict) or installed.get('auth_uri') not in AUTH_URIS or installed.get('token_uri')!=TOKEN_URI:
        raise ValueError('Google Desktop OAuth client JSON required; an API key cannot post replies')
    flow=InstalledAppFlow.from_client_config({'installed':installed},scopes=[SCOPE],autogenerate_code_verifier=True)
    credentials=flow.run_local_server(host='127.0.0.1',port=0,open_browser=True,timeout_seconds=180,
        authorization_prompt_message='Complete the Google authorisation in your browser.',success_message='Ina YouTube authorisation complete. You can close this tab.',access_type='offline',prompt='consent')
    if not credentials.refresh_token:raise ValueError('offline authorisation was not granted')
    api=YouTubeAPI(lambda:credentials.token);channel=api.identity()
    if allow_replies and channel['id']!=expected_channel_id:raise PermissionError('authorised channel differs from the approved channel')
    record={'privacy_version':POLICY_VERSION,'connection_id':uuid.uuid4().hex,'channel_id':channel['id'],'channel_title':channel['title'],
        'allow_replies':bool(allow_replies),'credentials':json.loads(credentials.to_json())}
    record['credentials']['token_uri']=TOKEN_URI;record['credentials']['scopes']=[SCOPE]
    private_write(connection_path(child),record)
    return {'channel_id':channel['id'],'channel_title':channel['title'],'allow_replies':bool(allow_replies),'credential_path':str(connection_path(child))}


def save_operator_connection(root,result):
    from io_utils import atomic_write_json,load_json_dict
    root=Path(root);path=root/'config.operator.json';data=load_json_dict(path)
    raw=data.get('youtube') or {};raw=raw if isinstance(raw,dict) else {}
    data['youtube']={**raw,'enabled':True,'allow_replies':result['allow_replies'],'paused':False,
        'channel_id':result['channel_id'],'privacy_version':POLICY_VERSION}
    atomic_write_json(path,data,indent=2)
    from config_layers import load_config
    effective=load_config(root,force_reload=True).get('youtube') or {}
    if effective.get('channel_id')!=result['channel_id'] or effective.get('enabled') is not True:
        raise ValueError('a stronger configuration layer shadows YouTube connection settings')


def enable_replies(child,expected_channel_id,root):
    identifier(expected_channel_id,'channel')
    active=connection(child);provider=CredentialProvider(child)
    from youtube_api import YouTubeAPI
    identity=YouTubeAPI(provider.token).identity()
    if identity['id']!=expected_channel_id or active['channel_id']!=expected_channel_id:raise PermissionError('channel differs from the one approved')
    latest=connection(child)
    if latest['connection_id']!=active['connection_id']:raise PermissionError('connection changed during approval')
    latest['allow_replies']=True
    from datetime import datetime,timezone
    latest['posting_authorized_at']=datetime.now(timezone.utc).isoformat()
    private_write(connection_path(child),latest)
    result={'channel_id':identity['id'],'channel_title':identity['title'],'allow_replies':True}
    save_operator_connection(root,result)
    return result


def disconnect(child,root):
    """Explicitly revoke this OAuth connection and clear its local bridge cache.

    This never deletes public YouTube comments or another memory subsystem.
    An already accepted remote reply may still exist; no write is retried.
    """
    import time
    from local_rpc import send_json_command
    from ina_desktop.paths import socket_path,lock_path
    from ina_desktop.ipc import acquire_lock
    from io_utils import atomic_write_json,load_json_dict
    identifier(child,'child');root=Path(root)
    operator=root/'config.operator.json';settings=load_json_dict(operator)
    settings['youtube']={**(settings.get('youtube') or {}),'enabled':False,'allow_replies':False,'paused':True}
    atomic_write_json(operator,settings,indent=2)
    send_json_command(socket_path('youtube:'+child),{'action':'stop'},timeout=1)
    deadline=time.monotonic()+8;handle=None
    while time.monotonic()<deadline:
        handle=acquire_lock(lock_path('youtube:'+child))
        if handle is not None:break
        time.sleep(.1)
    if handle is None:raise RuntimeError('bridge still owns its data; wait for shutdown before clearing')
    try:
        path=connection_path(child)
        try:record=private_read(path)
        except FileNotFoundError:record=None
        revoked=False
        if record:
            from external_access import ExternalPolicy,ExternalSession
            from urllib.parse import urlencode
            token=(record.get('credentials') or {}).get('refresh_token')
            if token:
                session=ExternalSession(ExternalPolicy('ina_youtube_revoke',('oauth2.googleapis.com',),max_response_bytes=65536,timeout_seconds=5,allowed_methods=('POST',)))
                session.request('POST','https://oauth2.googleapis.com/revoke',headers={'Content-Type':'application/x-www-form-urlencoded'},body=urlencode({'token':token}).encode())
                revoked=True
            path.unlink()
        folder=root/'AI_Children'/child/'memory'/'youtube_bridge'
        for name in ['replies.sqlite3','replies.sqlite3-journal','replies.sqlite3-wal','replies.sqlite3-shm','status.json']:
            target=folder/name
            if target.is_symlink():raise PermissionError('unexpected bridge data link')
            target.unlink(missing_ok=True)
        return {'disconnected':True,'google_access_revoked':revoked,'local_bridge_data_cleared':True,'public_comments_deleted':False,'in_flight_reply_outcome_may_be_unknown':True}
    finally:handle.close()


def main():
    p=argparse.ArgumentParser(description='Connect Ina to your YouTube channel with Google Desktop OAuth.')
    p.add_argument('--enable-replies',action='store_true');p.add_argument('--expected-channel-id');p.add_argument('--disconnect',action='store_true');p.add_argument('--accept-privacy',action='store_true');p.add_argument('--client-json');p.add_argument('--child',default='Inazuma_Yagami');p.add_argument('--allow-replies',action='store_true')
    args=p.parse_args();identifier(args.child,'child')
    if args.enable_replies:
        print(json.dumps(enable_replies(args.child,args.expected_channel_id,Path(__file__).resolve().parent)));return
    if args.disconnect:
        print(json.dumps(disconnect(args.child,Path(__file__).resolve().parent)));return
    if not args.client_json:raise ValueError('choose a Google Desktop OAuth client JSON file')
    if not args.accept_privacy:raise PermissionError('read and accept the documented YouTube terms/privacy using --accept-privacy')
    print('YouTube API Services: https://www.youtube.com/t/terms; Google privacy: https://policies.google.com/privacy')
    print('Comment text stays in temporary working memory. Private reply drafts/targets expire within seven days. No automatic long-term comment training.')
    print('Choosing --allow-replies authorises Ina-chosen public comment replies on the connected channel, each prefixed Ina: .')
    result=authorize(args.client_json,args.child,allow_replies=args.allow_replies,expected_channel_id=args.expected_channel_id)
    save_operator_connection(Path(__file__).resolve().parent,result)
    print(json.dumps(result))

if __name__=='__main__':
    try:main()
    except Exception as exc:print('YouTube connection failed: '+type(exc).__name__,file=sys.stderr);raise SystemExit(1)
