"""Explicit operator scope for Ina's optional YouTube comment bridge."""
import re
from pathlib import Path
from datetime import datetime,timezone
SCOPE='https://www.googleapis.com/auth/youtube.force-ssl'
PREFIX='Ina: '
POLICY_VERSION='ina.youtube_privacy/V1'
TERMS='https://www.youtube.com/t/terms'
PRIVACY='https://policies.google.com/privacy'


def identifier(value,kind='comment'):
    patterns={'channel':r'UC[A-Za-z0-9_-]{22}','video':r'[A-Za-z0-9_-]{11}','comment':r'[A-Za-z0-9_.-]{1,160}','child':r'[A-Za-z0-9_-]{1,80}'}
    if type(value) is not str or not re.fullmatch(patterns[kind],value):raise ValueError('invalid '+kind+' identifier')
    return value


def policy(config):
    raw=config.get('youtube') or {};raw=raw if isinstance(raw,dict) else {}
    def number(name,default,lo,hi):
        value=raw.get(name,default)
        if type(value) is not int or not lo<=value<=hi:raise ValueError('invalid youtube '+name)
        return value
    channel=raw.get('channel_id') or ''
    if channel:identifier(channel,'channel')
    return {'enabled':raw.get('enabled') is True,'allow_replies':raw.get('allow_replies') is True,
        'channel_id':channel,'poll_seconds':number('poll_seconds',300,300,3600),
        'page_size':number('page_size',20,1,50),'daily_reply_limit':number('daily_reply_limit',20,1,50),
        'retention_days':number('retention_days',7,7,7),'prefix':PREFIX,
        'privacy_version':raw.get('privacy_version'),'paused':raw.get('paused') is True}


def public_reply(text):
    if type(text) is not str or not text.strip() or '\x00' in text:raise ValueError('choose nonempty reply text')
    body=text if text.startswith(PREFIX) else PREFIX+text
    if len(body)>2000 or len(body.encode())>8192:raise ValueError('reply exceeds chosen public text budget; revise it')
    return body


def connection_path(child):
    import os
    identifier(child,'child')
    root=Path(os.environ.get('XDG_CONFIG_HOME') or Path.home()/'.config')
    if not root.is_absolute():raise ValueError('absolute configuration directory required')
    return root/'project-inazuma'/'youtube'/child/'connection.json'


def published(value):
    if type(value) is not str or len(value)>64:raise ValueError('comment timestamp missing')
    moment=datetime.fromisoformat(value.replace('Z','+00:00'))
    if moment.tzinfo is None:raise ValueError('timezone required')
    return moment.astimezone(timezone.utc).timestamp()
