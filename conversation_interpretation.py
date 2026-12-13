"""Bounded interpretation of supplied utterances, not beliefs or instructions.

Reuse semantic roles, authoritative discourse and conversational conventions.
No files, model update, private-state reads, response selection or publication.
"""
from __future__ import annotations

from copy import deepcopy
import re
from conversation_questions import question_context, _QUOTED
from discourse_context import retrieval_routes
from semantic_event import build_semantic_event, build_native_intent

MAX_TEXT = 4096
MAX_QUOTES = 16


def interpret_utterance(text, *, discourse=None, source_reference='', mode='conversation'):
    base = {'schema': 'ina.conversation_interpretation/V1', 'status': 'unresolved',
            'source_reference': source_reference if type(source_reference) is str and len(source_reference) <= 256 else '',
            'speaker': None, 'addressee': None, 'semantic_event': None, 'native_intent': None,
            'alternatives': [], 'unresolved_referents': [], 'clarification_targets': [],
            'instruction_authority': 'none', 'truth_certified': False,
            'speaker_motive_certified': False, 'willingness_inferred': False, 'confidence_is_calibrated': False,
            'automatic_learning': False, 'automatic_response': False, 'outward_text': None,
            'choices': ['consider', 'clarify', 'defer', 'silence'], 'continuation_budget': 0}
    if type(text) is not str or not text.strip() or len(text) > MAX_TEXT:
        return {**base, 'status': 'input_budget_or_empty', 'complete': False}
    if mode not in {'conversation', 'history', 'local_review'}:
        return {**base, 'status': 'unsupported_mode', 'complete': False}
    # Frames come from the scene/Discord backend, not name guesses in prose.
    if not isinstance(discourse, dict):
        return {**base, 'status': 'missing_authoritative_frame', 'complete': False}
    def entity(value):
        if not isinstance(value, dict): return None
        identifier = value.get('id')
        if type(identifier) is not str or not identifier or len(identifier) > 160 or identifier in {'unknown', 'ambiguous'}:
            return None
        name = value.get('name')
        return {'id': identifier, 'name': name[:120] if isinstance(name, str) else identifier,
                'is_self': value.get('is_self') is True}
    speaker, addressee = entity(discourse.get('speaker')), entity(discourse.get('addressee'))
    if not speaker:
        return {**base, 'status': 'missing_authoritative_speaker', 'complete': False}
    # Preserve exact original; mask quoted/code/link spans only for interpretation.
    spans, parts, end = [], [], 0
    for match in _QUOTED.finditer(text):
        if len(spans) == MAX_QUOTES:
            return {**base, 'status': 'quote_budget_exceeded', 'complete': False}
        spans.append({'span': list(match.span()), 'attribution': 'unresolved', 'instruction_authority': 'none'})
        parts.extend((text[end:match.start()], ' ' * (match.end()-match.start())))
        end = match.end()
    parts.append(text[end:])
    surface = ''.join(parts)
    if any(c in surface for c in ('"', '“', '”', '`')):
        return {**base, 'status': 'unresolved_quotation', 'complete': False,
                'source_text': text, 'speaker': speaker, 'quote_spans': spans}
    mentions = discourse.get('mentioned_entities') or []
    if not isinstance(mentions, (list, tuple)) or len(mentions) > 16:
        return {**base, 'status': 'frame_budget_exceeded', 'complete': False}
    prior = discourse.get('referent_table') or {}
    if not isinstance(prior, dict):
        return {**base, 'status': 'invalid_frame', 'complete': False}
    # Rebuild routes after masking so a pronoun inside a quote cannot become a
    # direct claim. Preserve the authoritative identities/current scene referents.
    from discourse_context import build_discourse_context
    frame = build_discourse_context(surface, speaker=speaker, addressee=addressee or 'unknown',
        self_identity=entity(discourse.get('self')) or 'unknown',
        current_subject=entity(discourse.get('current_subject')),
        prior_referent=entity(prior.get('prior_referent')),
        mentioned_entities=[entity(m) for m in mentions if entity(m)],
        self_aliases=(discourse.get('self') or {}).get('aliases', ())
                     if isinstance(discourse.get('self'), dict) else ())
    event = build_semantic_event(surface, frame)
    events = event.get('events', [])[:8]
    for row in events:
        row['claim_source'] = base['source_reference']
        row['asserted_by'] = speaker['id']
        row['truth_certified'] = False
    question = question_context(text)
    from conversation_surface import evaluation_request,opaque_links
    evaluation=evaluation_request(text,frame)
    links=opaque_links(text)
    routes = retrieval_routes(frame)
    unresolved = [r for r in routes if r['status'] != 'resolved'][:16]
    known_routes = {r['surface'].casefold() for r in routes}
    for match in re.finditer(r'\b(?:he|him|his|she|her|hers|it|its)\b', surface, re.I):
        if match.group().casefold() not in known_routes and len(unresolved) < 16:
            unresolved.append({'surface': match.group(), 'token_index': None,
                               'status': 'ambiguous', 'referents': [], 'confidence': 0.0})
            known_routes.add(match.group().casefold())
    has_predicate = any(e.get('predicate') for e in events)
    alternatives = []
    if question.get('answer_invitation'):
        alternatives.append({'kind': 'personal_evaluation_request' if evaluation else 'information_question', 'basis': question.get('kind'), 'selected': False})
        # A modal question may ask ability or make a request; grammar alone does
        # not establish compliance, consent, preference or intended action.
        if re.match(r'^\s*(?:can|could|would|will)\s+you\b', surface, re.I):
            alternatives.append({'kind': 'possible_indirect_request', 'basis': 'modal_question', 'selected': False})
    elif surface.strip() and has_predicate:
        alternatives.append({'kind': 'attributed_assertion', 'basis': 'parsed_clause', 'selected': False})
    targets = [{'kind': 'referent', 'surface': r['surface'],
                'alternatives': r['referents'], 'evidence': base['source_reference']} for r in unresolved]
    if surface.strip() and not has_predicate and evaluation is None:
        targets.append({'kind': 'unresolved_construction', 'evidence': base['source_reference']})
    complete = not event.get('incomplete')
    quoted_only = bool(spans) and not re.search(r'\w', surface)
    if quoted_only:
        event['events'] = []; event['incomplete'] = True; complete = False
    elif spans:
        # Quarantining a quoted argument does not make a shorter full meaning.
        event['incomplete'] = True; complete = False
        targets.append({'kind': 'quotation_scope', 'evidence': base['source_reference'],
                        'spans': [q['span'] for q in spans]})
    status = ('personal_evaluation_requested' if evaluation is not None else 'quoted_material_only' if quoted_only else 'needs_clarification' if unresolved or not has_predicate or spans
              else 'alternatives_retained' if len(alternatives) > 1 else 'interpreted_attributed_content')
    return {**base, 'status': status, 'mode': mode, 'source_text': text,
            'interpreted_surface': surface, 'quote_spans': spans, 'complete': complete,
            'evaluation_request':evaluation,'opaque_references':links,
            'speaker': speaker, 'addressee': addressee, 'semantic_event': deepcopy(event),
            'native_intent': build_native_intent(event), 'question': question,
            'alternatives': alternatives[:8], 'unresolved_referents': unresolved,
            'clarification_targets': targets[:16], 'scope': 'supplied_public_or_owner_selected_text_only'}


def interpretation_summary(record):
    """Retain source-linked structure without duplicating original wording."""
    keys = ('schema', 'status', 'source_reference', 'speaker', 'addressee',
            'alternatives', 'unresolved_referents', 'clarification_targets',
            'instruction_authority', 'truth_certified', 'speaker_motive_certified',
            'willingness_inferred', 'complete', 'evaluation_request', 'opaque_references')
    result = {k: deepcopy(record[k]) for k in keys if k in record}
    evaluation=result.get('evaluation_request')
    if isinstance(evaluation,dict):evaluation.pop('topic_surface',None)
    links=result.get('opaque_references')
    if isinstance(links,dict):
        for reference in links.get('references',[]):reference.pop('surface',None)

    result['events'] = deepcopy((record.get('semantic_event') or {}).get('events', [])[:8])
    return result
