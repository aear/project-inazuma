"""One bounded, explicit reply attempt; uncertain POST outcomes never auto-retry."""
from youtube_policy import PREFIX


def receipt(draft):return {k:draft[k] for k in ('id','state','revision')}


def deliver_one(api,store,config,connection,*,permit=lambda:True):
    draft=store.queued(connection['connection_id'])
    if draft is None:return {'state':'idle'}
    try:
        if not config['enabled'] or not config['allow_replies'] or not connection.get('allow_replies') or config['paused']:
            raise PermissionError('posting not authorised')
        if config['channel_id']!=connection['channel_id']:raise PermissionError('configured channel does not match connection')
        if store.sent_today()>=config['daily_reply_limit']:raise PermissionError('daily reply budget reached')
        if api.identity()['id']!=connection['channel_id']:raise PermissionError('authenticated channel changed')
        api.fresh_target(draft['source'],connection['channel_id'])
        remote=api.replies(draft['source']['parent_id'])
        if remote.get('nextPageToken'):raise PermissionError('reply page incomplete; duplicate check unresolved')
        for item in remote.get('items',[]):
            snippet=item.get('snippet',{})
            if snippet.get('authorChannelId',{}).get('value')==connection['channel_id'] and snippet.get('textOriginal')==draft['body']:
                return receipt(store.transition(draft['id'],'queued','sent',remote_id=item['id']))|{'reconciled_before_send':True}
    except Exception as exc:
        return receipt(store.transition(draft['id'],'queued','blocked'))|{'reason':type(exc).__name__,'post_attempted':False}
    if not permit():return receipt(store.transition(draft['id'],'queued','blocked'))|{'reason':'posting_paused','post_attempted':False}
    store.transition(draft['id'],'queued','sending') # Durable before any mutating request.
    try:
        response=api.reply(draft['source']['parent_id'],draft['body'])
        snippet=response.get('snippet',{})
        if (not isinstance(response.get('id'),str) or snippet.get('parentId')!=draft['source']['parent_id']
                or snippet.get('authorChannelId',{}).get('value')!=connection['channel_id']
                or snippet.get('textOriginal')!=draft['body']):raise ValueError('reply receipt not verified')
    except Exception as exc:
        return receipt(store.transition(draft['id'],'sending','uncertain'))|{'reason':type(exc).__name__,'automatic_retry':False}
    return receipt(store.transition(draft['id'],'sending','sent',remote_id=response['id']))


def reconcile(api,store,key,connection):
    draft=store.get(key)
    if draft['state']!='uncertain' or draft['connection_id']!=connection['connection_id']:raise ValueError('choose an uncertain reply on this connection')
    if api.identity()['id']!=connection['channel_id']:raise PermissionError('channel changed')
    data=api.replies(draft['source']['parent_id']);matches=[]
    for item in data.get('items',[]):
        snippet=item.get('snippet',{})
        if snippet.get('authorChannelId',{}).get('value')==connection['channel_id'] and snippet.get('textOriginal')==draft['body']:
            matches.append(item['id'])
    if len(matches)==1:return receipt(store.transition(key,'uncertain','sent',remote_id=matches[0]))|{'reconciled':True}
    return receipt(draft)|{'reconciled':False,'absence_proven':False,'automatic_retry':False}
