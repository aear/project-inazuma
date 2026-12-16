import os
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':raise SkipTest('isolated fixtures only')
import json,stat
from pathlib import Path
import pytest
import youtube_auth as auth
from youtube_policy import SCOPE,POLICY_VERSION,connection_path
CHANNEL='UC'+'a'*22

def client(tmp_path):
    p=tmp_path/'private/client.json'
    auth.private_write(p,{'installed':{'client_id':'fixture.apps.googleusercontent.com','client_secret':'fixture-not-a-real-secret','auth_uri':next(iter(auth.AUTH_URIS)),'token_uri':auth.TOKEN_URI,'redirect_uris':['http://localhost']}})
    return p

def test_private_client_permissions_links_and_no_copy(tmp_path):
    p=client(tmp_path);assert auth.private_read(p)['installed']['client_id'].startswith('fixture')
    p.chmod(0o644)
    with pytest.raises(PermissionError):auth.private_read(p)
    p.chmod(0o600);link=p.parent/'link';link.symlink_to(p)
    with pytest.raises(OSError):auth.private_read(link)
    hard=p.parent/'hard';os.link(p,hard)
    with pytest.raises(PermissionError):auth.private_read(p)

def test_real_sdk_builds_pkce_without_network(tmp_path):
    from google_auth_oauthlib.flow import InstalledAppFlow
    flow=InstalledAppFlow.from_client_config(auth.private_read(client(tmp_path)),scopes=[SCOPE],autogenerate_code_verifier=True)
    flow.redirect_uri='http://127.0.0.1:12345/'
    url,state=flow.authorization_url(access_type='offline')
    from urllib.parse import urlparse,parse_qs
    parsed=urlparse(url);q=parse_qs(parsed.query)
    assert parsed.hostname=='accounts.google.com' and q['code_challenge_method']==['S256'] and state
    assert 'fixture-not-a-real-secret' not in url

def test_explicit_authorize_uses_loopback_pkce_and_private_token_only(tmp_path,monkeypatch):
    from google_auth_oauthlib.flow import InstalledAppFlow
    import youtube_api
    monkeypatch.setenv('XDG_CONFIG_HOME',str(tmp_path/'config'))
    calls={}
    class Credentials:
        refresh_token='fixture-refresh';token='fixture-access'
        def to_json(self):return json.dumps({'token':self.token,'refresh_token':self.refresh_token,'client_id':'fixture','client_secret':'fixture-secret'})
    class Flow:
        def run_local_server(self,**kw):calls['loopback']=kw;return Credentials()
    def create(data,**kw):calls['flow']=kw;return Flow()
    monkeypatch.setattr(InstalledAppFlow,'from_client_config',create)
    monkeypatch.setattr(youtube_api,'YouTubeAPI',lambda token:type('API',(),{'identity':lambda self:{'id':CHANNEL,'title':'Fixture'}})())
    original=client(tmp_path);before=original.read_bytes()
    result=auth.authorize(original,'Fixture')
    assert result['allow_replies'] is False and calls['flow']['autogenerate_code_verifier'] is True
    assert calls['loopback']['host']=='127.0.0.1' and calls['loopback']['port']==0
    assert 'fixture-refresh' not in json.dumps(result) and 'fixture-secret' not in json.dumps(result)
    assert original.read_bytes()==before and stat.S_IMODE(connection_path('Fixture').stat().st_mode)==0o600
    assert auth.connection('Fixture')['credentials']['scopes']==[SCOPE]
    with pytest.raises(PermissionError):auth.authorize(original,'Fixture',allow_replies=True,expected_channel_id='UC'+'b'*22)
    assert auth.connection('Fixture')['allow_replies'] is False

def test_untrusted_oauth_endpoint_rejected_before_flow(tmp_path):
    p=client(tmp_path);data=auth.private_read(p);data['installed']['token_uri']='https://example.com/token';auth.private_write(p,data)
    with pytest.raises(ValueError):auth.authorize(p,'Fixture')

def test_final_cancellation_has_no_mutation(tmp_path):
    from tests.test_youtube_bridge import queued,API,config,CONNECTION
    from youtube_delivery import deliver_one
    store,d=queued(tmp_path);api=API()
    result=deliver_one(api,store,config(),CONNECTION,permit=lambda:False)
    assert result['state']=='blocked' and not result['post_attempted'] and api.posts==[]

def test_revised_draft_new_request_cannot_claim_old_text(tmp_path):
    from tests.test_youtube_bridge import comment,CONNECTION
    from youtube_store import ReplyStore
    store=ReplyStore(tmp_path/'ledger/db');row=store.prepare(comment(),'first',CONNECTION['connection_id'],'one')
    store.revise(row['id'],'second',1,comment=comment())
    with pytest.raises(ValueError):store.prepare(comment(),'first',CONNECTION['connection_id'],'two')

def test_channel_approval_and_disconnect_are_scoped(tmp_path,monkeypatch):
    import youtube_api,external_access,local_rpc
    import ina_desktop.paths as paths
    import ina_desktop.ipc as ipc
    monkeypatch.setenv('XDG_CONFIG_HOME',str(tmp_path/'config'))
    record={'channel_id':CHANNEL,'connection_id':'fixture','allow_replies':False,'privacy_version':POLICY_VERSION,'credentials':{'token_uri':auth.TOKEN_URI,'scopes':[SCOPE],'refresh_token':'fixture-refresh'}}
    auth.private_write(connection_path('Fixture'),record)
    monkeypatch.setattr(auth,'CredentialProvider',lambda child:type('Provider',(),{'token':lambda self:'fixture-access'})())
    monkeypatch.setattr(youtube_api,'YouTubeAPI',lambda token:type('API',(),{'identity':lambda self:{'id':CHANNEL,'title':'Fixture'}})())
    saved=[];monkeypatch.setattr(auth,'save_operator_connection',lambda root,result:saved.append(result))
    with pytest.raises(PermissionError):auth.enable_replies('Fixture','UC'+'b'*22,tmp_path)
    assert auth.connection('Fixture')['allow_replies'] is False and saved==[]
    assert auth.enable_replies('Fixture',CHANNEL,tmp_path)['allow_replies'] is True
    assert auth.connection('Fixture')['allow_replies'] is True and saved
    folder=tmp_path/'AI_Children/Fixture/memory/youtube_bridge';folder.mkdir(parents=True)
    (folder/'status.json').write_text('{}');journal=folder.parent/'journal.txt';journal.write_text('untouched fixture')
    monkeypatch.setattr(local_rpc,'send_json_command',lambda *a,**kw:{'ok':True})
    monkeypatch.setattr(paths,'socket_path',lambda child:tmp_path/'socket')
    monkeypatch.setattr(paths,'lock_path',lambda child:tmp_path/'lock')
    class Handle:
        def close(self):pass
    monkeypatch.setattr(ipc,'acquire_lock',lambda path:Handle())
    class Session:
        def __init__(self,policy):pass
        def request(self,method,url,**kw):
            assert method=='POST' and url=='https://oauth2.googleapis.com/revoke'
            return {'body':b''}
    monkeypatch.setattr(external_access,'ExternalSession',Session)
    result=auth.disconnect('Fixture',tmp_path)
    assert result['google_access_revoked'] and not connection_path('Fixture').exists()
    assert journal.read_text()=='untouched fixture' and not (folder/'status.json').exists()
    assert json.loads((tmp_path/'config.operator.json').read_text())['youtube']['allow_replies'] is False
