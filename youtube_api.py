"""Only official fixed YouTube comment endpoints; no scraping or media fetching."""
import json,hashlib
from urllib.parse import urlencode
from external_access import ExternalPolicy,ExternalSession
from youtube_policy import identifier
BASE='https://youtube.googleapis.com/youtube/v3/'


def fingerprint(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()


class YouTubeAPI:
    def __init__(self,token,*,session_factory=ExternalSession):self.token=token;self.session_factory=session_factory
    def _request(self,method,resource,params,body=None):
        if resource not in {'channels','commentThreads','comments','videos'}:raise ValueError('unsupported YouTube endpoint')
        if method=='POST' and resource!='comments':raise ValueError('only comment replies can be written')
        session=self.session_factory(ExternalPolicy('ina_youtube_comments',('youtube.googleapis.com',),max_response_bytes=512*1024,timeout_seconds=5,max_requests=1,allowed_methods=(method,)))
        headers={'Authorization':'Bearer '+self.token(),'Accept':'application/json'}
        data=None
        if body is not None:headers['Content-Type']='application/json';data=json.dumps(body,ensure_ascii=False).encode()
        response=session.request(method,BASE+resource+'?'+urlencode(params),headers=headers,body=data)
        payload=json.loads(response['body'])
        if not isinstance(payload,dict) or 'error' in payload:raise RuntimeError('YouTube API response rejected')
        return payload
    def identity(self):
        rows=self._request('GET','channels',{'part':'id,snippet','mine':'true','maxResults':2}).get('items',[])
        if not isinstance(rows,list) or len(rows)!=1:raise PermissionError('exactly one authorised channel required')
        row=rows[0];identifier(row.get('id'),'channel')
        return {'id':row['id'],'title':str(row.get('snippet',{}).get('title',''))[:160]}
    def threads(self,channel,*,size=20,page=None):
        identifier(channel,'channel')
        if type(size) is not int or not 1<=size<=50:raise ValueError('one bounded comment page required')
        params={'part':'snippet,replies','allThreadsRelatedToChannelId':channel,'order':'time','textFormat':'plainText','moderationStatus':'published','maxResults':size}
        if page:
            if type(page) is not str or len(page)>1024:raise ValueError('page token budget')
            params['pageToken']=page
        return self._request('GET','commentThreads',params)
    def fresh_target(self,comment,channel):
        identifier(channel,'channel');identifier(comment['thread_id'])
        rows=self._request('GET','commentThreads',{'part':'snippet','id':comment['thread_id'],'textFormat':'plainText'}).get('items',[])
        if len(rows)!=1:raise PermissionError('comment thread no longer available')
        snippet=rows[0].get('snippet',{});parent=snippet.get('topLevelComment',{}).get('id')
        if snippet.get('channelId')!=channel or snippet.get('videoId')!=comment['video_id'] or parent!=comment['parent_id'] or snippet.get('canReply') is not True:
            raise PermissionError('thread target/channel changed or replies unavailable')
        videos=self._request('GET','videos',{'part':'snippet','id':comment['video_id']}).get('items',[])
        if len(videos)!=1 or videos[0].get('snippet',{}).get('channelId')!=channel:raise PermissionError('video is not on the authorised channel')
        items=self._request('GET','comments',{'part':'snippet','id':comment['id'],'textFormat':'plainText'}).get('items',[])
        if len(items)!=1:raise PermissionError('comment no longer available')
        current=items[0].get('snippet',{});text=current.get('textOriginal',current.get('textDisplay'))
        if type(text) is not str or fingerprint(text)!=comment['fingerprint']:raise PermissionError('comment edited; read again before choosing a reply')
        if comment['id']!=comment['parent_id'] and current.get('parentId')!=comment['parent_id']:raise PermissionError('reply parent changed')
    def reply(self,parent,text):
        identifier(parent)
        return self._request('POST','comments',{'part':'snippet'},{'snippet':{'parentId':parent,'textOriginal':text}})
    def replies(self,parent):
        identifier(parent)
        return self._request('GET','comments',{'part':'snippet','parentId':parent,'textFormat':'plainText','maxResults':100})
