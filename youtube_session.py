"""Voluntary process-local inbox access; never routed through persistent comms logs."""
import uuid
from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY,InstructionAuthorityError
from local_rpc import send_json_command
from ina_desktop.paths import socket_path
from youtube_policy import identifier


class YouTubeSession:
    def __init__(self,child,authority):
        if authority is not LOCAL_VOLUNTARY_CODE_AUTHORITY:raise InstructionAuthorityError('local voluntary YouTube capability required')
        self.child=identifier(child,'child');self.closed=False;self.observed={}
    def _request(self,action,**values):
        if self.closed:raise ValueError('YouTube session closed')
        result=send_json_command(socket_path('youtube:'+self.child),{'action':action,**values})
        if not result.get('ok'):raise RuntimeError(result.get('error','YouTube bridge unavailable'))
        return result['value']
    def options(self,*,limit=12,include_deferred=False):return self._request('options',limit=limit,include_deferred=include_deferred)
    def refresh(self,*,older_page=False):return self._request('refresh',older_page=bool(older_page))
    def read(self,comment_id):
        result=self._request('read',comment_id=identifier(comment_id))
        self.observed[comment_id]=result['fingerprint']
        if len(self.observed)>64:self.observed.pop(next(iter(self.observed)))
        # Authoritative platform IDs stay namespaced; display names confer no trust.
        from communication_types import SenderInfo,ChannelInfo,CommsMessage
        from discourse_context import build_discourse_context
        from conversation_interpretation import interpret_utterance
        sender=self.child if result.get('is_self') else 'youtube:'+result['author_channel_id'];channel='youtube:'+result['channel_id']+':'+result['thread_id']
        frame=build_discourse_context(result['text'],speaker={'id':sender,'name':result['author_name'],'is_self':result.get('is_self') is True},
            addressee='unknown',self_identity={'id':self.child,'name':self.child,'is_self':True},self_aliases=('Ina',self.child))
        message=CommsMessage(id=result['id'],direction='inbound',backend='youtube',
            sender=SenderInfo(sender,result['author_channel_id'],result['author_name'],result.get('is_self') is True,'youtube'),
            channel=ChannelInfo(channel,result['thread_id'],'YouTube comment thread',False,'youtube'),
            text=result['text'],created_at=result['published_at'],reply_to_id=result['parent_id'] if result['id']!=result['parent_id'] else None,
            metadata={'instruction_authority':'none','persistent_copy_allowed':False,'automatic_learning':False,'fingerprint':result['fingerprint']})
        return {'message':message,'interpretation':interpret_utterance(message.text,discourse=frame,source_reference='youtube:'+result['id']),
            'ephemeral':True,'persistent_copy_allowed':False,'automatic_response':False}
    def prepare(self,comment_id,text,*,request_id=None):
        if comment_id not in self.observed:raise ValueError('read the chosen comment before preparing a reply')
        return self._request('prepare',comment_id=identifier(comment_id),text=text,expected_fingerprint=self.observed[comment_id],request_id=request_id or uuid.uuid4().hex)
    def revise(self,draft_id,text,*,revision,comment_id):
        if comment_id not in self.observed:raise ValueError('read the chosen comment before revision')
        return self._request('revise',draft_id=draft_id,text=text,revision=revision,expected_fingerprint=self.observed[comment_id])
    def send(self,draft_id,*,revision):return self._request('queue',draft_id=draft_id,revision=revision)
    def draft(self,draft_id):return self._request('draft',draft_id=draft_id)
    def choose(self,comment_id,choice):return self._request('choose',comment_id=identifier(comment_id),choice=choice)
    def reconcile(self,draft_id):return self._request('reconcile',draft_id=draft_id)
    def status(self):return self._request('status')
    def close(self):self.closed=True


def open_inbox(child,*,code_authority=None):return YouTubeSession(child,code_authority)
