"""Chosen, bounded history outcomes; never store deliberation or infer desire."""
from __future__ import annotations

from uuid import uuid4
import json
from pathlib import Path
from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY, InstructionAuthorityError

QUEUE_LIMIT = 8
MAX_QUEUE_BYTES = 16*1024
FREE_SPACE_RESERVE = 16*1024*1024
CHOICES = ('read_one_page', 'defer', 'decline')


def choice_path(config, child):
    from discord_runtime import discord_runtime_path
    if type(child) is not str or child in {'', '.', '..'} or '/' in child or '\\' in child:
        raise ValueError('one child path component required')
    if str(config.get('current_child') or child) != str(child):
        raise ValueError('history choice belongs to the active child')
    return discord_runtime_path('history_choice_path', child=str(child), config=config,
                                fallback_name='history_exploration_queue.json')


def _read_queue(path):
    path = Path(path)
    if path.is_symlink(): raise ValueError('history control queue must be a regular file')
    try:
        with path.open('rb') as handle: data = handle.read(MAX_QUEUE_BYTES+1)
    except FileNotFoundError: return []
    if len(data) > MAX_QUEUE_BYTES: raise ValueError('history control queue byte budget')
    rows = json.loads(data)
    if not isinstance(rows, list) or len(rows) > QUEUE_LIMIT or not all(isinstance(r, dict) for r in rows):
        raise ValueError('invalid bounded history control queue')
    return rows


def _reserve(path):
    from shutil import disk_usage
    if disk_usage(Path(path).parent).free < FREE_SPACE_RESERVE + MAX_QUEUE_BYTES:
        raise OSError('history control free-space reserve')


def enqueue_choice(path, record):
    """Reuse atomic I/O; reject overflow rather than discard pending choices."""
    from io_utils import file_lock, atomic_write_json
    if not isinstance(record, dict) or not valid_choice(record, {'guild_id': record.get('guild_id')}):
        raise ValueError('invalid history control record')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    _reserve(path)
    with file_lock(path.with_suffix('.lock')):
        rows = _read_queue(path)
        if len(rows) >= QUEUE_LIMIT: raise ValueError('history control queue full')
        rows.append(record)
        if len(json.dumps(rows, ensure_ascii=False).encode()) > MAX_QUEUE_BYTES:
            raise ValueError('history control queue byte budget')
        atomic_write_json(path, rows, indent=None)


def claim_history_choice(config, child):
    """An empty dispatcher opportunity never loads the large shared inastate."""
    from io_utils import file_lock, atomic_write_json
    path = choice_path(config, child)
    if not _read_queue(path): return None
    _reserve(path)
    with file_lock(path.with_suffix('.lock')):
        rows = _read_queue(path)
        if not rows: return None
        first = rows.pop(0)
        atomic_write_json(path, rows, indent=None)
        return first


def exploration_option(config):
    history = config.get('discord', {}).get('history_reading') or {}
    guild = str(history.get('guild_id') or '')
    return {'schema': 'ina.history_exploration_option/V1', 'source': 'discord_history',
            'available': history.get('enabled') is True and guild.isdigit(),
            'choices': list(CHOICES), 'action': 'discord_history_choose',
            'pages_per_choice': 1, 'automatic_read': False,
            'consent_rechecked_on_read': True, 'choice_is_subjective_desire': False}


def request_history_exploration(choice, *, code_authority, config, child):
    """Own-code action boundary; only a minimal outcome crosses to the bridge."""
    if code_authority is not LOCAL_VOLUNTARY_CODE_AUTHORITY:
        raise InstructionAuthorityError('history exploration requires local voluntary code authority')
    if type(choice) is not str or choice not in CHOICES:
        raise ValueError('unknown history exploration choice')
    option = exploration_option(config)
    if not option['available'] or str(config.get('current_child') or child) != str(child):
        return {'status': 'unavailable', 'read_started': False}
    payload = {'schema': 'ina.history_exploration_choice/V1', 'id': uuid4().hex,
               'choice': choice, 'source': 'ina_voluntary_choice',
               'guild_id': str(config['discord']['history_reading']['guild_id'])}
    enqueue_choice(choice_path(config, child), payload)
    return {'status': 'queued', 'choice': choice, 'read_started': False, 'id': payload['id']}


def valid_choice(record, policy):
    """Validate local operational transport; not cross-process cryptographic proof.

    Authority was checked before enqueueing. Local control files and trusted
    own code remain the existing filesystem trust boundary, as for other actions.
    Historical text is never used as a request object.
    """
    return (isinstance(record, dict)
            and set(record) == {'schema', 'id', 'choice', 'source', 'guild_id'}
            and record.get('schema') == 'ina.history_exploration_choice/V1'
            and record.get('source') == 'ina_voluntary_choice'
            and type(record.get('id')) is str and len(record['id']) == 32
            and all(c in '0123456789abcdef' for c in record['id'])
            and record.get('choice') in CHOICES
            and record.get('guild_id') == policy.get('guild_id'))
