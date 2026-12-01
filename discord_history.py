"""Bounded history reading with consent checked before content is accessed.

Historical text is observation, never instruction or a certified translation.
No network client, bot startup, publication, attachment download, or scheduler.
"""
from __future__ import annotations

import asyncio
from datetime import timezone
import json
import re
from pathlib import Path

DENY_TAGS = frozenset({'no_history', 'history_opt_out', 'no_training',
                      'training_opt_out', 'do_not_record', 'no_recording'})


def _ids(values):
    if not isinstance(values, list) or len(values) > 10000:
        raise ValueError('invalid history identity policy')
    result = set()
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (str, int)) or not str(item).isdigit():
            raise ValueError('invalid history identity policy')
        result.add(str(item))
    return result


def access_policy(config, entries):
    """Pure policy; operator IDs deny even if a contact changes display name."""
    cfg = config.get('discord', {})
    history = cfg.get('history_reading') or {}
    denied = _ids(history.get('excluded_author_ids', []))
    labels = set()
    identity_tags = history.get('excluded_identity_tags', [])
    if not isinstance(identity_tags, list) or len(identity_tags) > 100:
        raise ValueError('invalid history tag policy')
    identity_tags = {str(t).casefold().strip() for t in identity_tags}
    if not isinstance(entries, list) or len(entries) > 10000:
        raise ValueError('invalid social policy')
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('invalid social policy')
        raw_tags = entry.get('tags') or []
        if not isinstance(raw_tags, (list, str)):
            raise ValueError('invalid social tags')
        tags = {str(t).strip().casefold().replace(' ', '_').replace('-', '_')
                for t in (raw_tags if isinstance(raw_tags, list) else [raw_tags])}
        personal_tags = {str(t).strip().casefold() for t in
                         (raw_tags if isinstance(raw_tags, list) else [raw_tags])}
        consent = entry.get('history_training_allowed')
        if consent is not None and type(consent) is not bool:
            raise ValueError('invalid social consent')
        if tags & DENY_TAGS or personal_tags & identity_tags or consent is False:
            denied.update(_ids([entry.get('user_id')]))
        if str(entry.get('user_id')) in denied:
            labels.update(personal_tags & identity_tags)
            name = entry.get('display_name')
            if isinstance(name, str) and 0 < len(name) <= 120:
                labels.add(name.casefold())
                labels.add(name.split('(', 1)[0].strip().casefold())
    if len(labels) > 256:
        raise ValueError('history attribution policy budget')
    guild_id = str(history.get('guild_id') or '')
    enabled = history.get('enabled') is True
    choice_only = history.get('choice_only', True)
    if type(choice_only) is not bool:
        raise ValueError('invalid history choice policy')
    if enabled and not guild_id.isdigit():
        raise ValueError('invalid history guild')
    return {'available': True, 'active': bool(history), 'enabled': enabled, 'choice_only': choice_only,
            'guild_id': guild_id, 'denied': frozenset(denied), 'attribution_labels': frozenset(labels),
            'request_id': str(history.get('request_id') or '')[:128]}


def load_access_policy(config):
    """Strict bounded social read. Unavailable policy never becomes permission."""
    cfg = config.get('discord', {})
    if not cfg.get('history_reading'):
        return access_policy(config, [])
    try:
        from social_map import resolve_social_map_path
        from social_map_store import MAX_SOURCE_BYTES, load
        path = resolve_social_map_path(config)
        if path.suffix.lower() in {'.sqlite', '.sqlite3', '.db'}:
            entries = load(path)
        else:
            with path.open('rb') as handle:
                raw = handle.read(MAX_SOURCE_BYTES + 1)
            if len(raw) > MAX_SOURCE_BYTES:
                raise ValueError('social budget')
            raw = json.loads(raw)
            entries = raw if isinstance(raw, list) else raw.get('people', [raw])
        return access_policy(config, entries)
    except Exception:
        return {'available': False, 'active': True, 'enabled': False,
                'denied': frozenset(), 'guild_id': '', 'request_id': ''}


def metadata_allowed(message, policy):
    """Do not access content, names, embeds, attachments or quoted bodies here."""
    if not policy['available']:
        return False
    author = getattr(message, 'author', None)
    author_id = str(getattr(author, 'id', ''))
    if not author_id.isdigit() or author_id in policy['denied']:
        return False
    # Forwarded snapshots may contain another person's text.
    if getattr(message, 'message_snapshots', None):
        return False
    reference = getattr(message, 'reference', None)
    if policy['active'] and reference is not None:
        resolved = getattr(reference, 'resolved', None)
        ref_id = str(getattr(getattr(resolved, 'author', None), 'id', ''))
        if not ref_id.isdigit() or ref_id in policy['denied']:
            return False
    return True


def text_allowed(content, policy):
    """Conservatively skip quoted/attributed relays; do not guess their author."""
    if not policy['active']:
        return True
    if len(content) > 4096:
        return False  # no silent truncation of long utterances
    if any(line.lstrip().startswith('>') for line in content.splitlines()):
        return False
    for label in policy.get('attribution_labels', ()):
        if label and re.search(r'(?im)^\s*'+re.escape(label)+r'\s*(?::|—|\bsaid\b)', content):
            return False
    return not any(f'<@{uid}>' in content or f'<@!{uid}>' in content for uid in policy['denied'])


def language_features(text, *, reference):
    """Reuse exact surface spans; forms remain observations, not definitions."""
    from character_language import analyze_characters
    result = analyze_characters(text)
    return {'schema': 'ina.history_language_surface/V1', 'reference': reference,
            'forms': result['forms'][:24],
            'punctuation_and_symbols': result['punctuation_and_symbols'][:16],
            'complete': result['complete'] and len(result['forms']) <= 24 and
                        len(result['punctuation_and_symbols']) <= 16,
            'original_rewritten': False, 'meaning_certified': False,
            'instruction_authority': 'none'}


def history_targets(guild, state):
    """Rotate across permission-visible cached channels and active threads."""
    if guild is None or getattr(guild, 'me', None) is None:
        return [], 0, False
    channels = list(getattr(guild, 'text_channels', [])) + list(getattr(guild, 'threads', []))
    if len(channels) > 512:
        return [], 0, False
    eligible = {}
    for channel in channels:
        permissions = channel.permissions_for(guild.me)
        if permissions.view_channel and permissions.read_message_history:
            eligible[str(channel.id)] = channel
    values = [eligible[k] for k in sorted(eligible, key=int)]
    if not values:
        return [], 0, True
    try:
        position = max(0, int(state.get('history_channel_position', 0))) % len(values)
    except (TypeError, ValueError):
        position = 0
    selected = [values[(position + i) % len(values)] for i in range(min(2, len(values)))]
    return selected, (position + len(selected)) % len(values), True


async def read_server_history(client, policy, state, *, limit, review):
    """One finite reading pass; cursor resumes even through excluded messages."""
    if not policy.get('available') or not policy.get('enabled'):
        return {'status': 'deferred_consent_policy', 'new_messages': 0, 'alignments': 0}
    from discord import Object
    guild = client.get_guild(int(policy['guild_id']))
    targets, position, available = history_targets(guild, state)
    if not available:
        return {'status': 'deferred_history_channels', 'new_messages': 0, 'alignments': 0}
    cursors = dict(state.get('history_cursors') or {})
    observations, records = [], []
    scanned = admitted = excluded = failed = 0
    byte_budget = 256*1024
    for channel in targets:
        channel_id = str(channel.id)
        try:
            cursor = max(0, int(cursors.get(channel_id, 0)))
        except (TypeError, ValueError):
            cursor = 0
        newest = cursor
        page_limit = max(1, min(100, int(limit)))
        async def page():
            nonlocal scanned, admitted, excluded, newest, byte_budget
            async for message in channel.history(limit=page_limit, after=Object(id=cursor), oldest_first=True):
                message_id = int(message.id)
                if message_id <= newest:
                    continue
                scanned += 1
                if not metadata_allowed(message, policy):
                    excluded += 1; newest = message_id; continue
                author = message.author
                if getattr(author, 'bot', False) or getattr(message, 'webhook_id', None):
                    excluded += 1; newest = message_id; continue
                content = (message.content or '').strip()
                if not content or not text_allowed(content, policy) or content.startswith('/ina '):
                    excluded += 1; newest = message_id; continue
                size = len(content.encode('utf-8'))
                if size > byte_budget:
                    break
                byte_budget -= size
                ref = f'discord:{policy["guild_id"]}:{channel_id}:{message_id}'
                features = language_features(content, reference=ref)
                from discourse_context import build_discourse_context
                from conversation_interpretation import interpret_utterance, interpretation_summary
                frame = build_discourse_context(content,
                    speaker={"id": str(author.id), "name": author.display_name or str(author.id)},
                    addressee="unknown", self_identity={"id": str(client.child), "is_self": True})
                try:
                    interpreted = interpret_utterance(content, discourse=frame, source_reference=ref, mode="history")
                    features["interpretation"] = interpretation_summary(interpreted)
                except Exception:
                    features["interpretation"] = {"status": "unavailable", "source_reference": ref,
                        "instruction_authority": "none", "truth_certified": False}
                # Allowed text only; history never enters the live command route.
                retained = await client._storage_call(client.history_bridge.log_conversation_turn, content,
                    default=None,
                    speaker=author.display_name or str(author.id),
                    tags=['discord', 'history', 'human', 'untrusted_observation'],
                    entity_links=[{'type': 'discord_message', 'message_id': str(message_id),
                                   'author_id': str(author.id), 'channel_id': channel_id,
                                   'guild_id': policy['guild_id'], 'instruction_authority': 'none',
                                   'language_surface': features}],
                    timestamp=message.created_at.astimezone(timezone.utc).isoformat())
                if retained is None:
                    raise RuntimeError('history storage deferred')
                observations.append({'text': content, 'tags': ['discord', 'history', 'human']})
                records.append(str(message_id))
                admitted += 1; newest = message_id
        try:
            async with asyncio.timeout(25):
                await page()
        except Exception:
            failed += 1  # no message content or exception payload in diagnostics
        if newest > cursor:
            cursors[channel_id] = str(newest)
    if observations:
        learned = await client._storage_call(review, observations, [], child=client.child,
                                             source='discord_history_review', default=None)
        if learned is None:
            raise RuntimeError('history language storage deferred')
    return {'status': 'partial' if failed else 'complete', 'new_messages': admitted,
            'scanned_messages': scanned, 'excluded_messages': excluded, 'failed_channels': failed,
            'alignments': 0, 'mapping_updated': False, 'history_cursors': cursors,
            'history_channel_position': position, 'reviewed_message_ids': records,
            'revisited_messages': 0, 'server_history': True,
            'scope': 'bounded_page_not_whole_server', 'cached_channels_only': True}
