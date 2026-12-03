"""Bounded repair offers from public input/turns, never private thoughts.

Missing mappings, unsupported structure and lack of evidence are different
limitations. A repair offers no agreement, knowledge or readiness certificate.
"""
from __future__ import annotations
from collections.abc import Mapping
import re

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?",re.UNICODE)
_SKIP = {'he','she','they','them','him','her','his','its','their','a','an','the','i','you','ya','your','me','my','we','it','is','are','was','be',
         'to','of','in','and','or','that','this','what','who','where','when','why','how',
         'which','word','words','could','would','can','do','does','did'}
_GENERIC = 'Could you rephrase that question?'
_STRUCTURE = 'Could you ask one short who, what, or where question?'
_LIMIT = 'That question is still unresolved here.'
_WORD_REPORT = 'That clarification did not identify a particular word; the question structure is still unresolved.'
_CHANGE = 'What change are you proposing?'


def _public_english(text):
    if not isinstance(text,str) or len(text)>4096:return ''
    line=text.splitlines()[0].strip() if text.splitlines() else ''
    if text.startswith(('English expression: ', 'Native: ')):
        english=re.search(r'(?:^|\s)English expression:\s*',text)
        if not english:return line
        line=text[english.end():].splitlines()[0].strip()
        # Scene text may have collapsed transport newlines into spaces.
        # Only trusted own replies reach this parser; keep literal layers separate.
        line=re.split(r'\s+(?:Native|Word-for-word|Emotion/sound signal):',line,maxsplit=1)[0].strip()
    return line


def _is_repair(text):
    return (text in {_GENERIC,_STRUCTURE,_LIMIT,_WORD_REPORT,_CHANGE,
                     'Could you give me more context for that question?'}
            or bool(re.fullmatch(r'Who or what does “[^”\n]{1,32}” refer to here\?', text))
            or bool(re.fullmatch(r"(?:What does|Could you use) “[^”\n]{1,40}” (?:mean here\?|in one short example\?)",text)))


def _recent_own_repairs(scene):
    if not isinstance(scene,Mapping):return []
    turns=scene.get('turns') or []
    if not isinstance(turns,(list,tuple)) or len(turns)>12:return []
    frame=scene.get('discourse')
    speaker=frame.get('speaker') if isinstance(frame,Mapping) else {}
    speaker=speaker if isinstance(speaker,Mapping) else {}
    current_id=speaker.get('id');current=scene.get('current_turn_id')
    repairs=[];total=0;pending=None;seen_questions=set()
    for turn in reversed(turns):
        if not isinstance(turn,Mapping):continue
        text=turn.get('text');total+=len(text) if isinstance(text,str) else 0
        if total>6000:return []
        if turn.get('source_id')==current:continue
        if turn.get('is_self') and turn.get('direction')=='outbound':
            line=_public_english(text)
            if not _is_repair(line):break
            if pending is None:pending=line
        elif turn.get('direction')=='inbound' and not turn.get('is_self'):
            identity=turn.get('speaker_backend_id')
            if not current_id or not identity or str(identity)!=str(current_id):break
            if pending is not None:
                key=turn.get('backend_message_id') or turn.get('source_id')
                key=str(key) if isinstance(key,(str,int)) and not isinstance(key,bool) else None
                if not key or key not in seen_questions:
                    repairs.append(pending)
                    if key:seen_questions.add(key)
                pending=None
    return repairs


def offer_question_repair(text, scene, *, reason, unmapped_words=(), unresolved_referents=()):
    """Return a candidate/diagnostic only; never send, learn, or authorize."""
    result={'schema':'ina.conversation_repair/V1','candidate_text':None,
            'basis':reason,'unmapped_terms':[],'automatic_expression':False,
            'automatic_learning':False,'authorizes_action':False,
            'willingness_inferred':False,'scope':'public_input_and_recent_own_replies'}
    if not isinstance(text,str) or not 1<=len(text)<=512:return result
    from conversation_questions import question_context
    q=question_context(text)
    if not q['complete'] or not q['answer_invitation']:return result
    prior=_recent_own_repairs(scene)
    # No repeated chain of automatic requests; independent answers and explicit
    # native/silence choices remain the owning chooser's responsibility.
    if len(prior)>=2:return {**result,'basis':'repair_opportunity_exhausted'}
    visible_words={m.group().casefold().replace('’',"'"):m.group() for m in _WORD.finditer(text)}
    missing=[]
    if isinstance(unmapped_words,(list,tuple)):
        for item in unmapped_words[:16]:
            key=item.casefold().replace('’',"'") if isinstance(item,str) else ''
            if key in visible_words and key not in _SKIP and len(key)<=32 and key not in missing:missing.append(key)
    result['unmapped_terms']=[visible_words[k] for k in missing[:2]]
    if prior and re.search(r'\b(?:which|what)\s+word\b',text,re.I):
        named=re.search(r'“([^”]{1,40})”',prior[0])
        candidate=('Could you use “'+named.group(1)+'” in one short example?') if named else _WORD_REPORT
        basis='public_repair_followup'
    elif missing:
        word=visible_words[missing[0]]
        candidate='What does “'+word+'” mean here?'
        if candidate in prior:candidate='Could you use “'+word+'” in one short example?'
        basis='unmapped_or_unconfirmed_input_word'
    elif (not prior and isinstance(unresolved_referents, (list, tuple))
          and any(isinstance(r, Mapping) and isinstance(r.get('surface'), str)
                  and r['surface'].casefold() in visible_words
                  and r['surface'].casefold() in {'you','your','he','she','it','they','them','this','that','her','him','his','its','their'}
                  for r in unresolved_referents[:16])):
        ref = next(r['surface'] for r in unresolved_referents[:16]
                   if isinstance(r, Mapping) and isinstance(r.get('surface'), str)
                   and r['surface'].casefold() in visible_words
                   and r['surface'].casefold() in {'you','your','he','she','it','they','them','this','that','her','him','his','its','their'})
        candidate='Who or what does “'+ref+'” refer to here?';basis='unresolved_input_referent'
    elif re.search(r'\b(?:upgrade|change|improve|shutdown|reboot)\b',text,re.I):
        candidate=_CHANGE;basis='proposed_change_needs_specification'
    elif prior:
        candidate=_LIMIT;basis='unsupported_answer_after_repair'
    elif reason=='missing_conversational_evidence':
        candidate='Could you give me more context for that question?';basis=reason
    else:
        candidate=_STRUCTURE;basis='unsupported_question_structure'
    if candidate in prior:return {**result,'basis':'repeated_repair_withheld'}
    return {**result,'candidate_text':candidate,'basis':basis}
