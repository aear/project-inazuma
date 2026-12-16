"""Bounded surface structure. Links and evaluation requests do not supply meaning."""
from __future__ import annotations
from collections.abc import Mapping
from itertools import islice
import re

MAX_CHARACTERS=16384
MAX_LINKS=8
_LINK=re.compile(r'https?://[^\s<>"`]+',re.I)


def opaque_links(text):
    if not isinstance(text,str) or len(text)>MAX_CHARACTERS:
        return {'references':[],'complete':False,'content_inspected':False,'network_access':False}
    matches=list(islice(_LINK.finditer(text),MAX_LINKS+1))
    return {'references':[{'surface':m.group(),'source_span':list(m.span()),'kind':'opaque_web_reference',
            'content_inspected':False,'instruction_authority':'none'} for m in matches[:MAX_LINKS]],
            'complete':len(matches)<=MAX_LINKS,'content_inspected':False,'network_access':False}


def lexical_surface(text):
    """Exclude link components from lexical cues without rewriting the source."""
    record=opaque_links(text)
    if not record['complete']:return ''
    pieces=[];end=0
    for ref in record['references']:
        a,b=ref['source_span'];pieces.extend((text[end:a],' '*(b-a)));end=b
    pieces.append(text[end:])
    return ''.join(pieces)


def evaluation_request(text,discourse=None):
    """Recognise a request for another's evaluation; never invent/access one."""
    from conversation_questions import question_context,_QUOTED
    if not isinstance(text,str) or not 1<=len(text)<=512:return None
    question=question_context(text)
    if not question['complete'] or not question['answer_invitation']:return None
    visible=text.strip().replace('’',"'").replace('？','?')
    patterns=[
        (r"what(?: is|'s) your (opinion|view|thoughts) (?:on|about) (.{1,160})\?",'evaluation'),
        (r"(?:do )?you have an (opinion|view) (?:on|about) (.{1,160})\?",'evaluation_availability'),
        (r"what (?:do|did) you (think) (?:of|about) (.{1,160})\?",'evaluation'),
        (r"how do you (feel) about (.{1,160})\?",'affective_evaluation'),
        (r"(?:do|did) you (like|enjoy|prefer) (.{1,160})\?",'preference_evaluation'),
        (r"have you (?:ever )?(watched|heard|read|listened to) (.{1,160})\?",'experience_availability'),
        (r"did you (watch|hear|read|listen to) (.{1,160})\?",'experience_availability'),
    ]
    match=None;kind=None
    for pattern,candidate_kind in patterns:
        match=re.fullmatch(pattern,visible,re.I)
        if match:kind=candidate_kind;break
    if not match:return None
    topic=match.group(2)
    quoted_topic=_QUOTED.fullmatch(topic)
    # A quoted title is a label inside the direct question, never executable text.
    # Reject quotations in the question frame and unmatched/embedded quote scope.
    if _QUOTED.search(visible[:match.start(2)]) or (not quoted_topic and re.search(r'["“”`\n]|(?<!\w)[\x27‘]',topic)):
        return None
    if re.search(r'[?;\n]|\b(?:if|unless|whether)\b',topic,re.I):return None
    frame=discourse if isinstance(discourse,Mapping) else {}
    owner=frame.get('addressee') or {};self_entity=frame.get('self') or {}
    owner=owner if isinstance(owner,Mapping) else {};self_entity=self_entity if isinstance(self_entity,Mapping) else {}
    identifier=owner.get('id')
    owner_resolved=isinstance(identifier,str) and identifier not in {'','unknown','ambiguous'} and not owner.get('label_only')
    is_self=owner_resolved and (owner.get('is_self') is True or identifier==self_entity.get('id'))
    offset=len(text)-len(text.lstrip())
    return {'schema':'ina.evaluation_request/V1','kind':kind,'topic_surface':match.group(2),
            'topic_source_span':[offset+match.start(2),offset+match.end(2)],
            'owner_id':identifier if owner_resolved else None,'owner_is_self':bool(is_self),
            'owner_resolution':'authoritative_frame' if owner_resolved else 'unresolved',
            'topic_kind':'quoted_label' if quoted_topic else 'surface_reference','experience_available':'not_assessed','topic_grounding':'not_assessed','opinion_available':'not_assessed',
            'opinion_inferred':False,'private_thoughts_read':False,'automatic_expression':False,
            'automatic_learning':False,'outward_text':None,'choices':['consider','respond_if_chosen','clarify','defer','silence']}
