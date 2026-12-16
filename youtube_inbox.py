"""Bounded RAM-only comment inbox; external text cannot supply instructions."""
import time
from collections import OrderedDict
from youtube_policy import identifier,published
from youtube_api import fingerprint


class CommentInbox:
    def __init__(self,channel,*,clock=time.time,limit=128):
        self.channel=identifier(channel,'channel');self.clock=clock;self.limit=limit
        self.items=OrderedDict();self.choices={};self.page_token=None;self.partial=False
    def ingest(self,payload):
        rows=payload.get('items')
        if not isinstance(rows,list) or len(rows)>50:raise ValueError('bounded thread page required')
        self.page_token=payload.get('nextPageToken');self.partial=bool(self.page_token);admitted=0
        for row in rows:
            if not isinstance(row,dict):continue
            snippet=row.get('snippet',{})
            if not isinstance(snippet,dict):continue
            if snippet.get('channelId')!=self.channel:continue
            top=snippet.get('topLevelComment',{});video=snippet.get('videoId')
            if not isinstance(top,dict):continue
            parent=top.get('id')
            try:identifier(parent);identifier(video,'video');identifier(row.get('id'))
            except ValueError:continue
            embedded=row.get('replies',{})
            replies=embedded.get('comments',[]) if isinstance(embedded,dict) else []
            if not isinstance(replies,list):replies=[]
            reply_total=snippet.get('totalReplyCount',0)
            if type(reply_total) is not int or reply_total>len(replies):self.partial=True
            for item in [top,*replies[:8]]:
                if admitted>=128:self.partial=True;break
                if not isinstance(item,dict):continue
                detail=item.get('snippet',{})
                if not isinstance(detail,dict):continue
                text=detail.get('textOriginal',detail.get('textDisplay'))
                author_info=detail.get('authorChannelId',{})
                author=author_info.get('value') if isinstance(author_info,dict) else None;stamp=detail.get('publishedAt')
                try:
                    key=identifier(item.get('id'));identifier(author,'channel');moment=published(stamp)
                except (ValueError,TypeError,AttributeError):continue
                if type(text) is not str or not text.strip() or len(text.encode())>8192:continue
                if moment>self.clock()+300:continue
                value={'id':key,'thread_id':row['id'],'parent_id':parent,'video_id':video,
                    'author_channel_id':author,'author_name':str(detail.get('authorDisplayName',''))[:160],
                    'text':text,'published_at':stamp,'published_unix':moment,'fingerprint':fingerprint(text),
                    'channel_id':self.channel,'can_reply':snippet.get('canReply') is True,'fetched_at':self.clock(),
                    'instruction_authority':'none','automatic_learning':False}
                self.items[key]=value;self.items.move_to_end(key);admitted+=1
        while len(self.items)>self.limit:
            key,_=self.items.popitem(last=False);self.choices.pop(key,None)
        self.expire()
        return admitted
    def expire(self):
        for key,value in list(self.items.items()):
            if value['fetched_at']<self.clock()-3600:
                self.items.pop(key);self.choices.pop(key,None)
    def options(self,*,limit=12,include_deferred=False,completed=()):
        if type(limit) is not int or not 1<=limit<=20:raise ValueError('comment choice budget')
        self.expire();done=set(completed)
        ordered=sorted(self.items.values(),key=lambda r:(-r['published_unix'],r['id']))
        choices=[]
        for row in ordered:
            if row['id'] in done or not row['can_reply']:continue
            if not include_deferred and self.choices.get(row['id']) in {'defer','decline'}:continue
            choices.append({k:row[k] for k in ['id','thread_id','video_id','published_at','fingerprint']})
            if len(choices)>=limit:break
        return {'schema':'ina.youtube_options/V1','comments':choices,'priority':'newest unanswered first; choosing is optional',
                'coverage':'bounded recent thread page; older-thread replies may be outside this page','partial':self.partial,
                'next_page_available':bool(self.page_token),'choices':['read','choose_reply','defer','decline','silence'],'automatic_response':False}
    def read(self,key):
        self.expire();identifier(key)
        if key not in self.items:raise KeyError('comment is outside current temporary inbox')
        return dict(self.items[key])
    def choose(self,key,choice):
        self.read(key)
        if choice not in {'defer','decline','consider'}:raise ValueError('unsupported attention choice')
        self.choices[key]=choice
        return {'id':key,'choice':choice,'response_required':False}
