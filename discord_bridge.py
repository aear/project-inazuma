# discord_bridge.py

from __future__ import annotations

import json
import logging
import ast
import io
import math
import os
import re
import time
import wave
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional
import asyncio
import difflib
try:
    import fcntl  # type: ignore
except Exception:
    fcntl = None  # type: ignore

try:
    import discord
except ModuleNotFoundError as exc:
    if exc.name == "audioop":
        raise RuntimeError(
            "Python 3.13 removed the stdlib audioop module. Install dependencies from "
            "requirements.txt so audioop-lts is available for Discord voice support."
        ) from exc
    if exc.name == "discord":
        raise RuntimeError(
            "Discord support is not installed. Run `python -m pip install -r requirements.txt` "
            "to install py-cord[voice] and its voice dependencies."
        ) from exc
    raise

from discord_history import load_access_policy, metadata_allowed, text_allowed, read_server_history
from comms_core import CommsCore, CommsResponse, load_secret
from communicative_meaning import (
    build_conversation_examples, build_expression_cognition_event,
    interpret_communicative_meaning,
)
from experience_cognition import plan_experience_cognition
from conversation_scene import scene_with_memory_consideration
from discord_english_support import discord_english_support
from discord_storage_worker import BoundedDiscordStorage
from backend_discord import (
    make_sender_info_from_discord,
    make_channel_info_from_discord,
    register_discord_backend,
)
from social_map import (
    get_owner_user_id,
    load_social_map,
    is_owner_friend,
    is_high_trust,
    get_high_trust_contacts,
    record_dm_attempt,
    update_social_entry,
)
from language_processing import (
    build_dual_symbolic_message,
    generate_symbolic_reply_from_text,
    load_generated_symbols,
    score_text_mirroring,
    select_symbolic_message_text,
)
from simple_image_fallback import ImageFallbackError, extract_image_features
from vector_math import cosine_similarity as visual_cosine_similarity
from visual_token_learning import observe_image as observe_visual_tokens
from visual_token_learning import observe_words as observe_visual_words
from live_experience_bridge import LiveExperienceBridge
from gui_hook import log_to_statusbox
from runtime_state import get_inastate, seed_self_question, update_inastate
from text_memory import (
    build_text_symbol_links,
    review_text_evidence,
)
from io_pressure import pressure_signal
from music_delivery import ensure_opus_sidecar
from discord_runtime import (
    discord_runtime_path,
    load_root_config as load_layered_root_config,
    resolve_discord_token,
    typed_outbox_path,
    typed_outbox_history_path,
    typed_outbox_archive_path,
)
from voice_identity import observe_discord_voice, pcm_s16le_signature, recognition_candidates
from discord_voice_receive import InaDiscordVoiceReceiver
from voice_cognition_trace import record_voice_cognition
from discord_retention import BoundedIdSet, compact_jsonl_tail, prune_buffer_files, tail_jsonl_entries
from outbox_event_store import record_configured_event
try:
    from lm_studio_adapter import LMStudioAdapter
except Exception:
    LMStudioAdapter = None  # type: ignore
try:
    from PIL import Image
except Exception:
    Image = None  # type: ignore
try:
    import numpy as np
except Exception:
    np = None  # type: ignore
try:
    from transformers.fractal_multidimensional_transformers import FractalTransformer
except Exception:
    FractalTransformer = None  # type: ignore
try:
    from fragment_limits import get_memory_guard_level, should_accept_fragment  # type: ignore
except Exception:
    def get_memory_guard_level():  # type: ignore[redefinition]
        return "unknown"

    def should_accept_fragment(*args, **kwargs):  # type: ignore[redefinition]
        return True, "limits_unavailable"

# ---------------------------------------------------------------------------
# Basic logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("discord_bridge")
CONFIG_PATH = Path("config.json")
_CHAT_ADAPTER = None
IMAGE_ATTACHMENT_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
IMAGE_ATTACHMENT_MIME_MAP = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
}
DEFAULT_IMAGE_ATTACHMENT_MAX_BYTES = 25 * 1024 * 1024
DEFAULT_IMAGE_ATTACHMENT_MAX_COUNT = 4
DEFAULT_SONG_ATTACHMENT_MAX_BYTES = 25 * 1024 * 1024
AUDIO_ATTACHMENT_EXTENSIONS = {".wav", ".mp3", ".ogg", ".opus", ".flac", ".m4a", ".aac"}
DEFAULT_DISCORD_SEND_INTERVAL_SECONDS = 0.35
DEFAULT_DISCORD_RATE_LIMIT_PADDING_SECONDS = 0.25
DEFAULT_DISCORD_SEND_RETRIES = 3
DEFAULT_MAX_REPLY_SYMBOLS = 24  # attention ceiling, not a sentence target
DISCORD_MESSAGE_CHAR_LIMIT = 2000

_DISCORD_BRIDGE_LOCK_HANDLE = None


def split_discord_message(text: str, limit: int = DISCORD_MESSAGE_CHAR_LIMIT) -> list[str]:
    """Split only for transport, preferring paragraph and sentence boundaries."""
    payload = "" if text is None else str(text)
    try:
        bounded_limit = max(1, min(DISCORD_MESSAGE_CHAR_LIMIT, int(limit)))
    except (TypeError, ValueError):
        bounded_limit = DISCORD_MESSAGE_CHAR_LIMIT
    if len(payload) <= bounded_limit:
        return [payload]

    chunks = []
    remaining = payload
    while len(remaining) > bounded_limit:
        window = remaining[: bounded_limit + 1]
        useful_floor = max(1, bounded_limit // 3)
        cut = 0

        paragraph_break = window.rfind("\n\n", 0, bounded_limit + 1)
        if paragraph_break >= useful_floor:
            cut = paragraph_break + 2
        if not cut:
            line_break = window.rfind("\n", 0, bounded_limit + 1)
            if line_break >= useful_floor:
                cut = line_break + 1
        if not cut:
            sentence_breaks = [
                match.end()
                for match in re.finditer(r"""[.!?](?:["')\]]*)\s+""", window)
                if match.end() <= bounded_limit
            ]
            if sentence_breaks and sentence_breaks[-1] >= useful_floor:
                cut = sentence_breaks[-1]
        if not cut:
            whitespace = max(
                window.rfind(" ", 0, bounded_limit + 1),
                window.rfind("\t", 0, bounded_limit + 1),
            )
            if whitespace > 0:
                cut = whitespace + 1
        if not cut:
            cut = bounded_limit

        chunk = remaining[:cut]
        if not chunk:
            chunk = remaining[:bounded_limit]
            cut = bounded_limit
        chunks.append(chunk)
        remaining = remaining[cut:]

    if remaining:
        chunks.append(remaining)
    return chunks


def _acquire_single_instance_lock() -> bool:
    if fcntl is None:
        return True
    child = get_current_child()
    lock_path = Path("AI_Children") / child / "memory" / "discord_bridge.lock"
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open("w", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return False
        handle.write(str(os.getpid()))
        handle.flush()
    except Exception:
        logger.exception("Failed to acquire discord bridge lock at %s", lock_path)
        return True
    global _DISCORD_BRIDGE_LOCK_HANDLE
    _DISCORD_BRIDGE_LOCK_HANDLE = handle
    return True


def _load_discord_sinks():
    """
    Attempt to import Discord voice sinks, falling back to the legacy
    discord.ext.voice_recv extension if present. Emits a targeted warning with
    install guidance if neither is available.
    """
    version = getattr(discord, "__version__", "unknown")
    try:
        from discord import sinks as discord_sinks  # type: ignore
        return discord_sinks
    except Exception as first_exc:
        try:
            from discord.ext import voice_recv as voice_sinks  # type: ignore
        except Exception as exc:
            logger.warning(
                "discord voice receive modules not available (discord.py %s); voice capture disabled. "
                "Install py-cord[voice] (or discord-ext-voice-recv) to enable discord.sinks. import errors: %s / %s",
                version,
                first_exc,
                exc,
            )
            return None
        logger.info(
            "Loaded discord voice sinks from discord.ext.voice_recv extension (discord.py %s).",
            version,
        )
        return voice_sinks


sinks = _load_discord_sinks()


def log_discord_voice_capabilities():
    """Emit a one-time info log about discord voice support to aid debugging."""
    version = getattr(discord, "__version__", "unknown")
    sink_path = getattr(sinks, "__file__", None) if sinks else None
    has_start_recording = hasattr(getattr(discord, "VoiceClient", None), "start_recording")
    logger.info(
        "Discord voice capabilities: version=%s sinks=%s start_recording=%s sink_path=%s",
        version,
        bool(sinks),
        has_start_recording,
        sink_path,
    )


def _install_voice_debug_hooks():
    """
    Add lightweight logging on voice state/server updates to track session/token details.
    """
    try:
        vc_cls = discord.VoiceClient
    except Exception:
        return
    if getattr(vc_cls, "_ina_voice_hooks", False):
        return

    vc_cls._ina_voice_hooks = True

    orig_vs = vc_cls.on_voice_state_update
    orig_vserv = vc_cls.on_voice_server_update

    async def wrapped_vs(self, data, *args, **kwargs):
        logger.info(
            "Voice state update: session_id=%s channel_id=%s handshaking=%s reconnecting=%s",
            data.get("session_id"),
            data.get("channel_id"),
            getattr(self, "_handshaking", None),
            getattr(self, "_potentially_reconnecting", None),
        )
        return await orig_vs(self, data, *args, **kwargs)

    async def wrapped_vserv(self, data, *args, **kwargs):
        logger.info(
            "Voice server update: token_present=%s endpoint=%s guild_id=%s",
            bool(data.get("token")),
            data.get("endpoint"),
            data.get("guild_id"),
        )
        return await orig_vserv(self, data, *args, **kwargs)

    vc_cls.on_voice_state_update = wrapped_vs  # type: ignore
    vc_cls.on_voice_server_update = wrapped_vserv  # type: ignore


def _install_pycord_opus_resilience(packet_decoder_cls=None, opus_error_cls=None):
    """Keep one corrupt decrypted Opus packet from killing the receive router."""
    if packet_decoder_cls is None or opus_error_cls is None:
        try:
            from discord.opus import OpusError, PacketDecoder
        except (ImportError, AttributeError):
            return False
        packet_decoder_cls = PacketDecoder
        opus_error_cls = OpusError
    if getattr(packet_decoder_cls, "_ina_corrupt_packet_guard", False):
        return True
    original = packet_decoder_cls.pop_data

    def guarded_pop_data(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        except opus_error_cls as exc:
            message = str(exc).casefold()
            code = getattr(exc, "code", None)
            # libopus OPUS_BAD_ARG (-1) and OPUS_INVALID_PACKET (-4) are
            # packet-local here: both originate inside Decoder.decode for one
            # decrypted RTP payload. Decoder state/allocation errors remain fatal.
            if code not in {-1, -4} and not any(
                marker in message for marker in ("corrupted stream", "invalid argument")
            ):
                raise
            now = time.monotonic()
            count = int(getattr(packet_decoder_cls, "_ina_corrupt_packet_count", 0)) + 1
            packet_decoder_cls._ina_corrupt_packet_count = count
            reasons = dict(getattr(packet_decoder_cls, "_ina_dropped_packet_reasons", {}))
            reason = "invalid_argument" if code == -1 or "invalid argument" in message else "corrupted_stream"
            reasons[reason] = int(reasons.get(reason, 0)) + 1
            packet_decoder_cls._ina_dropped_packet_reasons = reasons
            last_report = float(getattr(packet_decoder_cls, "_ina_corrupt_packet_report", 0.0) or 0.0)
            if now - last_report >= 30.0:
                packet_decoder_cls._ina_corrupt_packet_report = now
                logger.warning(
                    "Skipped malformed Discord Opus packet without restarting capture "
                    "(bounded_count=%d, reasons=%s).",
                    count, reasons,
                )
            return None

    packet_decoder_cls.pop_data = guarded_pop_data
    packet_decoder_cls._ina_corrupt_packet_guard = True
    # Pycord logs two INFO lines for every rejected packet before raising.
    # Our bounded aggregate above retains the useful evidence without flooding
    # Ina's GUI or journal.
    logging.getLogger("discord.opus").setLevel(logging.WARNING)
    return True


def load_root_config() -> dict:
    """Return the cached compatibility base plus owned config layers."""
    return load_layered_root_config(CONFIG_PATH)


def get_discord_config() -> dict:
    """Return the effective Discord policy block, or an empty dict."""
    cfg = load_root_config()
    section = cfg.get("discord") if isinstance(cfg, dict) else None
    return section if isinstance(section, dict) else {}


def get_language_review_policy() -> dict:
    """Return bounded, event-driven Discord language review settings."""
    raw = get_discord_config().get("language_review") or {}
    raw = raw if isinstance(raw, dict) else {}

    def positive_int(key: str, default: int, minimum: int = 1) -> int:
        try:
            return max(minimum, int(raw.get(key, default)))
        except (TypeError, ValueError):
            return default

    def nonnegative_float(key: str, default: float) -> float:
        try:
            return max(0.0, float(raw.get(key, default)))
        except (TypeError, ValueError):
            return default

    return {
        "enabled": raw.get("enabled", True) is not False,
        "pressure_messages": positive_int("pressure_messages", 24, 4),
        "history_limit": positive_int("history_limit", 75, 10),
        "mapping_batch": positive_int("mapping_batch", 160, 1),
        "revisit_mappings": positive_int("revisit_mappings", 24, 1),
        "cooldown_seconds": nonnegative_float("cooldown_seconds", 900.0),
    }


_NATIVE_HISTORY_LINE = re.compile(r"(?im)^\s*Native:\s*(.+?)\s*$")
_ENGLISH_HISTORY_LINE = re.compile(
    r"(?im)^\s*(?:Human guess|Word-for-word|English|Translation):\s*(.+?)\s*$"
)


def parse_symbolic_history_message(text: str) -> dict:
    """Pair each Native line only with its following human-gloss line."""
    pairs = []
    rejections = []
    pending_native = None
    for line_number, line in enumerate(str(text or "").splitlines(), start=1):
        native_match = _NATIVE_HISTORY_LINE.match(line)
        if native_match:
            if pending_native is not None:
                rejections.append(
                    {
                        "reason": "orphan_native",
                        "line": pending_native["line"],
                    }
                )
            pending_native = {
                "text": native_match.group(1).strip(),
                "line": line_number,
            }
            continue

        english_match = _ENGLISH_HISTORY_LINE.match(line)
        if not english_match:
            continue
        if pending_native is None:
            rejections.append(
                {
                    "reason": "orphan_human_guess",
                    "line": line_number,
                }
            )
            continue
        english_text = english_match.group(1).strip()
        if pending_native["text"] and english_text:
            pairs.append((pending_native["text"], english_text))
        pending_native = None

    if pending_native is not None:
        rejections.append(
            {
                "reason": "orphan_native",
                "line": pending_native["line"],
            }
        )
    rejection_counts = {}
    for rejection in rejections:
        reason = rejection["reason"]
        rejection_counts[reason] = int(rejection_counts.get(reason, 0)) + 1
    return {
        "pairs": pairs,
        "rejections": rejections,
        "rejection_counts": rejection_counts,
    }


def extract_symbolic_history_alignments(text: str) -> list[tuple[str, str]]:
    """Extract safely paired labelled native/English lines."""
    return parse_symbolic_history_message(text)["pairs"]


def format_history_review_result(result: dict) -> str:
    """Summarize reviewed work without making an empty unseen count look idle."""
    payload = result if isinstance(result, dict) else {}
    if str(payload.get("status", "")).startswith("deferred"):
        return "History review deferred; access, consent policy, or resources are unavailable. No completed read is claimed."
    if payload.get("server_history"):
        return (
            "Server history page finished: "
            f"{int(payload.get('new_messages', 0) or 0)} admitted, "
            f"{int(payload.get('excluded_messages', 0) or 0)} skipped, "
            f"{int(payload.get('failed_channels', 0) or 0)} channel failures. "
            "Saved position retained; this is a bounded page, not the whole server."
        )
    message = (
        "History review complete: "
        f"{int(payload.get('revisited_messages', 0) or 0)} revisited, "
        f"{int(payload.get('new_messages', 0) or 0)} unseen, "
        f"{int(payload.get('alignment_candidates', 0) or 0)} candidates reconsidered, "
        f"{int(payload.get('alignments', 0) or 0)} mapping changes."
    )
    rejections = payload.get("alignment_rejection_counts")
    if isinstance(rejections, dict) and rejections:
        detail = ", ".join(
            f"{reason}: {int(count or 0)}" for reason, count in sorted(rejections.items())
        )
        message += f" Rejections: {detail}."
    return message


def get_voice_io_config() -> dict:
    """
    Return voice input settings with sensible defaults.
    """
    cfg = load_root_config()
    child = cfg.get("current_child", "Inazuma_Yagami") if isinstance(cfg, dict) else "Inazuma_Yagami"
    discord_cfg = cfg.get("discord") if isinstance(cfg, dict) else None
    voice_cfg = discord_cfg if isinstance(discord_cfg, dict) else {}
    return {
        "voice_label": voice_cfg.get("voice_label", "discord_voice"),
        "voice_pipe_path": voice_cfg.get("voice_pipe_path"),
        "voice_buffer_dir": voice_cfg.get("voice_buffer_dir")
        or str(Path("AI_Children") / child / "memory" / "discord_voice"),
        "voice_chunk_seconds": max(5, int(voice_cfg.get("voice_chunk_seconds", 15) or 15)),
        "voice_receive_backend": str(voice_cfg.get("voice_receive_backend", "ina") or "ina").strip().lower(),
        "voice_receive_reorder_packets": max(2, min(32, int(voice_cfg.get("voice_receive_reorder_packets", 8) or 8))),
        "voice_receive_max_speakers": max(1, min(32, int(voice_cfg.get("voice_receive_max_speakers", 16) or 16))),
        "voice_receive_max_pcm_bytes_per_speaker": max(
            192_000,
            int(voice_cfg.get("voice_receive_max_pcm_bytes_per_speaker", 8 * 1024 * 1024) or 8 * 1024 * 1024),
        ),
    }


def _coerce_nonnegative_float(value, default: float) -> float:
    try:
        parsed = float(value)
    except Exception:
        return default
    return parsed if parsed >= 0.0 else default


def _coerce_positive_int(value, default: int) -> int:
    try:
        parsed = int(value)
    except Exception:
        return default
    return parsed if parsed > 0 else default


def infer_message_edit(original: str, edited: str) -> dict:
    """Return an inspectable, non-psychological inference about an edit."""
    before = original or ""
    after = edited or ""
    before_words, after_words = before.split(), after.split()
    matcher = difflib.SequenceMatcher(a=before_words, b=after_words)
    added, removed = [], []
    for opcode, i1, i2, j1, j2 in matcher.get_opcodes():
        if opcode in {"insert", "replace"}:
            added.extend(after_words[j1:j2])
        if opcode in {"delete", "replace"}:
            removed.extend(before_words[i1:i2])
    if not before.strip() and after.strip():
        likely_reason = "added_missing_content"
    elif before.strip() and not after.strip():
        likely_reason = "removed_content"
    elif added and not removed:
        likely_reason = "expanded_or_clarified"
    elif removed and not added:
        likely_reason = "shortened_or_retracted"
    elif before.casefold() == after.casefold():
        likely_reason = "capitalization_or_formatting"
    elif re.sub(r"\W+", "", before).casefold() == re.sub(r"\W+", "", after).casefold():
        likely_reason = "punctuation_or_formatting"
    else:
        likely_reason = "reworded_or_corrected"
    return {
        "original": before, "edited": after,
        "added_words": added[:32], "removed_words": removed[:32],
        "similarity": round(matcher.ratio(), 4),
        "likely_reason": likely_reason,
        "inference_kind": "surface_change_heuristic",
    }


def get_outbox_policy() -> dict:
    cfg = get_discord_config()
    policy = cfg.get("outbox_policy") if isinstance(cfg, dict) else None
    defaults = {
        "max_burst": 5,
        "max_age_minutes": 5.0,
        "archive_path": None,
        "flush_burst": 24,
        "flush_stale_mode": "drop",
        "min_send_interval_seconds": DEFAULT_DISCORD_SEND_INTERVAL_SECONDS,
        "rate_limit_padding_seconds": DEFAULT_DISCORD_RATE_LIMIT_PADDING_SECONDS,
        "max_send_retries": DEFAULT_DISCORD_SEND_RETRIES,
        "history_seen_limit": 10_000,
        "history_compact_bytes": 64 * 1024 * 1024,
        "history_keep_lines": 10_000,
        "history_tail_bytes": 8 * 1024 * 1024,
        "history_compact_on_start": False,
        "voice_buffer_max_files": 256,
        "voice_buffer_max_bytes": 512 * 1024 * 1024,
        "voice_buffer_max_age_hours": 24.0,
    }
    if not isinstance(policy, dict):
        return defaults
    result = defaults.copy()
    if policy.get("max_burst") is not None:
        try:
            result["max_burst"] = max(0, int(policy["max_burst"]))
        except Exception:
            logger.warning("Invalid discord.outbox_policy.max_burst value; using default %s", defaults["max_burst"])
    if policy.get("flush_burst") is not None:
        try:
            result["flush_burst"] = max(1, int(policy["flush_burst"]))
        except Exception:
            logger.warning("Invalid discord.outbox_policy.flush_burst value; using default %s", defaults["flush_burst"])
    if policy.get("max_age_minutes") is not None:
        try:
            result["max_age_minutes"] = max(0.0, float(policy["max_age_minutes"]))
        except Exception:
            logger.warning(
                "Invalid discord.outbox_policy.max_age_minutes; using default %s", defaults["max_age_minutes"]
            )
    stale_mode = str(policy.get("flush_stale_mode") or defaults["flush_stale_mode"]).strip().lower() or defaults["flush_stale_mode"]
    result["flush_stale_mode"] = stale_mode if stale_mode in {"drop", "archive"} else defaults["flush_stale_mode"]
    interval_raw = policy.get("min_send_interval_seconds", policy.get("send_interval_seconds"))
    if interval_raw is not None:
        result["min_send_interval_seconds"] = _coerce_nonnegative_float(
            interval_raw,
            defaults["min_send_interval_seconds"],
        )
    padding_raw = policy.get("rate_limit_padding_seconds")
    if padding_raw is not None:
        result["rate_limit_padding_seconds"] = _coerce_nonnegative_float(
            padding_raw,
            defaults["rate_limit_padding_seconds"],
        )
    retry_raw = policy.get("max_send_retries")
    if retry_raw is not None:
        result["max_send_retries"] = _coerce_positive_int(
            retry_raw,
            defaults["max_send_retries"],
        )
    for key in ("history_seen_limit", "history_compact_bytes", "history_keep_lines", "history_tail_bytes", "voice_buffer_max_files", "voice_buffer_max_bytes"):
        if policy.get(key) is not None:
            result[key] = _coerce_positive_int(policy[key], defaults[key])
    if policy.get("voice_buffer_max_age_hours") is not None:
        result["voice_buffer_max_age_hours"] = _coerce_nonnegative_float(
            policy["voice_buffer_max_age_hours"], defaults["voice_buffer_max_age_hours"]
        )
    result["history_compact_on_start"] = bool(policy.get("history_compact_on_start", defaults["history_compact_on_start"]))
    archive_path = policy.get("archive_path")
    if archive_path:
        result["archive_path"] = str(archive_path)
    return result


def get_current_child() -> str:
    cfg = load_root_config()
    return cfg.get("current_child", "Inazuma_Yagami") if isinstance(cfg, dict) else "Inazuma_Yagami"


def _resolve_adjusted_urge_level(state: object) -> float:
    if not isinstance(state, dict):
        return 0.0
    try:
        base = float(state.get("level", 0.0))
    except Exception:
        base = 0.0
    try:
        adjusted = float(state.get("adjusted_level", base))
    except Exception:
        adjusted = base
    return max(0.0, min(1.0, adjusted))


def _emotion_values_from_state(state: object) -> dict[str, float]:
    if not isinstance(state, dict):
        return {}
    snapshot = state.get("emotion_snapshot")
    values = snapshot.get("values") if isinstance(snapshot, dict) else None
    if not isinstance(values, dict):
        return {}
    cleaned = {}
    for key, raw_value in values.items():
        name = str(key or "").strip()
        if not name or name.startswith("_"):
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            cleaned[name] = max(-1.0, min(1.0, value))
    return cleaned


def format_emotion_signal(state: object, max_items: Optional[int] = None) -> Optional[dict]:
    """Render a bounded, inspectable subset of Ina's current emotion sliders."""
    values = _emotion_values_from_state(state)
    if not values:
        return None
    intent = state.get("text_expression_intent") if isinstance(state, dict) else None
    intent = intent if isinstance(intent, dict) else {}
    requested = max_items if max_items is not None else intent.get("max_emotion_sliders")
    if requested is None and isinstance(state, dict):
        requested = state.get("emotion_signal_limit", 6)
    try:
        limit = max(1, min(24, int(requested or 6)))
    except (TypeError, ValueError):
        limit = 6
    ranked = sorted(values.items(), key=lambda item: (-abs(item[1]), item[0]))
    selected = ranked[:limit]

    def level(value: float) -> str:
        if value >= 0.67:
            return "very high"
        if value >= 0.25:
            return "raised"
        if value > -0.25:
            return "near neutral"
        if value > -0.67:
            return "low"
        return "very low"

    details = "; ".join(
        f"{name} {level(value)} ({value:+.2f})"
        for name, value in selected
    )
    return {
        "text": f"State signal ({len(selected)}/{len(values)} sliders): {details}",
        "sliders": {name: round(value, 4) for name, value in selected},
        "shown": len(selected),
        "available": len(values),
    }


def format_code_pointer_signal(
    state: object,
    *,
    repo_root: Optional[Path] = None,
    max_items: Optional[int] = None,
) -> Optional[dict]:
    """Validate and render bounded module/function pointers without code contents."""
    if not isinstance(state, dict):
        return None
    intent = state.get("text_expression_intent")
    intent = intent if isinstance(intent, dict) else {}
    raw_pointers = intent.get("pointers")
    if raw_pointers is None:
        raw_pointers = state.get("code_pointer_signal")
    if isinstance(raw_pointers, (str, dict)):
        raw_pointers = [raw_pointers]
    if not isinstance(raw_pointers, list) or not raw_pointers:
        return None
    requested = max_items if max_items is not None else intent.get("max_code_pointers", 4)
    try:
        limit = max(1, min(8, int(requested or 4)))
    except (TypeError, ValueError):
        limit = 4
    root = (repo_root or Path(".")).resolve()
    accepted = []
    rejections = []
    seen = set()

    for raw in raw_pointers[: limit * 3]:
        module = ""
        functions = []
        if isinstance(raw, str):
            module, separator, function_text = raw.strip().partition(":")
            if separator:
                functions = [part.strip() for part in function_text.split(",") if part.strip()]
        elif isinstance(raw, dict):
            module = str(raw.get("module") or raw.get("file") or raw.get("path") or "").strip()
            raw_functions = raw.get("functions", raw.get("function"))
            if isinstance(raw_functions, str):
                functions = [part.strip() for part in raw_functions.split(",") if part.strip()]
            elif isinstance(raw_functions, list):
                functions = [str(part).strip() for part in raw_functions if str(part).strip()]
        module = module.replace("\\", "/")
        module_parts = Path(module).parts
        if Path(module).is_absolute() or ".." in module_parts:
            rejections.append({"pointer": str(raw), "reason": "outside_repository"})
            continue
        if module.startswith("./"):
            module = module[2:]
        if not module or not module.endswith(".py") or module.startswith("AI_Children/"):
            rejections.append({"pointer": str(raw), "reason": "invalid_module"})
            continue
        path = (root / module).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            rejections.append({"pointer": str(raw), "reason": "outside_repository"})
            continue
        if not path.is_file():
            rejections.append({"pointer": str(raw), "reason": "module_not_found"})
            continue
        valid_functions = []
        if functions:
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
                available_functions = {
                    node.name
                    for node in ast.walk(tree)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
            except Exception:
                rejections.append({"pointer": str(raw), "reason": "module_unreadable"})
                continue
            missing = [name for name in functions if name not in available_functions]
            valid_functions = [name for name in functions if name in available_functions]
            for name in missing:
                rejections.append({
                    "pointer": f"{module}:{name}",
                    "reason": "function_not_found",
                })
            if not valid_functions:
                continue
        key = (module, tuple(valid_functions))
        if key in seen:
            continue
        seen.add(key)
        accepted.append({"module": module, "functions": valid_functions})
        if len(accepted) >= limit:
            break
    if not accepted:
        return None
    rendered = []
    for pointer in accepted:
        functions = pointer["functions"]
        rendered.append(
            pointer["module"] + (f" → {', '.join(functions)}" if functions else "")
        )
    return {
        "text": "Code pointer: " + "; ".join(rendered),
        "pointers": accepted,
        "rejections": rejections,
    }


def choose_text_expression_strategy(
    state: object,
    *,
    mapped_count: int,
    token_count: int,
    adapter_available: bool,
    expression_drive: float,
    emotion_available: bool,
    code_pointer_available: bool,
    song_available: bool = False,
    conversation_scene: object = None,
    incoming_text: str = "",
    language_preference: object = "auto",
    name_context: object = None,
    clarification_available: bool = False,
) -> dict:
    """Choose response, deliberate mirroring, a fallback signal, or silence."""
    state = state if isinstance(state, dict) else {}
    emotion_values = _emotion_values_from_state(state)

    def unit(name: str, default: float = 0.0) -> float:
        try:
            value = float(emotion_values.get(name, default))
        except (TypeError, ValueError):
            value = default
        return max(0.0, min(1.0, (value + 1.0) / 2.0))

    try:
        boredom = max(0.0, min(1.0, float(state.get("emotion_boredom", 0.0) or 0.0)))
    except (TypeError, ValueError):
        boredom = 0.0
    try:
        playfulness = max(0.0, min(1.0, float(state.get("emotion_playfulness_level", 0.0) or 0.0)))
    except (TypeError, ValueError):
        playfulness = 0.0
    drive = max(0.0, min(1.0, float(expression_drive or 0.0)))
    tokens = max(0, int(token_count or 0))
    mapped = max(0, int(mapped_count or 0))
    coverage = min(1.0, mapped / max(1, tokens))
    mirror_evaluation = score_text_mirroring(
        state,
        mapping_coverage=coverage,
        expression_drive=drive,
    )
    previous_streak = int(mirror_evaluation["previous_mirror_streak"])
    scene = conversation_scene if isinstance(conversation_scene, dict) else {}
    scene_signals = scene.get("signals") if isinstance(scene.get("signals"), dict) else {}
    has_prior_context = bool(scene_signals.get("has_prior_context"))
    reply_expected = bool(scene_signals.get("reply_expected"))
    continuity_count = len(scene_signals.get("continuity_terms") or [])
    relevant_memory_count = len(scene.get("memory_references") or [])
    scene_response_bonus = (
        (0.12 if reply_expected else 0.0)
        + (0.04 if has_prior_context else 0.0)
        + min(0.06, 0.02 * continuity_count)
        + min(0.06, 0.03 * relevant_memory_count)
    )

    from response_language_policy import emotion_response_context, prefers_english
    from conversation_questions import question_context
    question = question_context(incoming_text)
    emotion_context = emotion_response_context(incoming_text, state)
    english_bonus = 0.08 if prefers_english(language_preference) and adapter_available else 0.0
    from response_passes import native_expression_candidate, response_passes, language_mode
    native_candidate = native_expression_candidate(state)
    if language_mode(language_preference) in {"english_only", "assessed_choice"}: native_candidate = None
    scores = {
        "native": 0.46 + 0.14 * drive if native_candidate else None,
        "respond": question["response_bonus"] + english_bonus + 0.55 + 0.10 * unit("complexity") + 0.08 * unit("connection") + 0.07 * unit("interest") + scene_response_bonus
        if adapter_available else None,
        "mirror": mirror_evaluation["score"] + question["mirror_adjustment"] if mapped and coverage >= 0.6 else None,
        "emotion": (
            0.12 + 0.20 * unit("intensity") + 0.18 * (1.0 - unit("clarity"))
            + 0.10 * unit("stress") + 0.08 * unit("isolation")
            + (0.65 if emotion_context["direct_check_in"] else 0.0)
        ) if emotion_available and emotion_context["eligible"] else None,
        "code_pointer": 0.14 + 0.12 * unit("curiosity") + 0.08 * unit("clarity")
        if code_pointer_available else None,
        "song": (
            0.12 + 0.16 * unit("connection") + 0.14 * unit("interest")
            + 0.12 * playfulness + 0.08 * unit("intensity")
        ) if song_available else None,
        "clarify": 0.34 if clarification_available else None,
        "silence": max(0.0, 0.06 + 0.18 * (1.0 - drive) + 0.10 * unit("isolation") + 0.10 * (1.0 - unit("connection")) - (0.08 if reply_expected else 0.0)),
    }
    available = {name: score for name, score in scores.items() if score is not None}
    raw_intent = state.get("text_expression_intent")
    intent_payload = raw_intent if isinstance(raw_intent, dict) else {}
    requested = intent_payload.get("strategy") or intent_payload.get("mode") or raw_intent
    aliases = {
        "reply": "respond", "original": "respond", "practice": "mirror",
        "mimic": "mirror", "state": "emotion", "feelings": "emotion",
        "module": "code_pointer", "modules": "code_pointer", "code": "code_pointer",
        "music": "song", "track": "song",
        "quiet": "silence", "defer": "silence", "abstain": "silence",
        "clarification": "clarify", "native_only": "native",
    }
    normalized_request = str(requested or "").strip().lower()
    requested = aliases.get(normalized_request, normalized_request)
    if requested in available:
        strategy = requested
        reason = "explicit_intent"
    else:
        name_context = name_context if isinstance(name_context, dict) else {}
        if name_context.get("direct_self_address") or name_context.get("self_name_statement"):
            # Echoing a greeting/name correction is not evidence of answering it.
            # Deliberate mirroring above still remains an available choice.
            available.pop("mirror", None)
        strategy = max(available, key=lambda name: (available[name], name))
        reason = "internal_state_scores"
    passes = response_passes({"strategy": strategy, "reason": reason, "scores": scores},
        state=state, preference=language_preference, emotion_eligible=emotion_context["eligible"])
    strategy = passes["strategy"]
    if passes["reason"] == "bounded_response_passes": reason = passes["reason"]
    return {
        "response_passes": passes,
        "strategy": strategy,
        "automatic_mirror_excluded": "mirror" not in available and scores["mirror"] is not None,
        "reason": reason,
        "requested_strategy": requested or None,
        "intent_available": requested in available if requested else None,
        "scores": {name: round(score, 4) if score is not None else None for name, score in scores.items()},
        "question_context": question,
        "emotion_context": emotion_context,
        "english_response_bonus": english_bonus,
        "mapping_coverage": round(coverage, 4),
        "mapped_count": mapped,
        "token_count": tokens,
        "mirror_streak": previous_streak + 1 if strategy == "mirror" else 0,
        "signals": {
            "expression_drive": round(drive, 4), "boredom": round(boredom, 4),
            "playfulness": round(playfulness, 4), "curiosity": round(unit("curiosity"), 4),
            "novelty": round(unit("novelty"), 4), "familiarity": round(unit("familiarity"), 4),
            "scene_id": scene.get("scene_id"),
            "scene_turn_count": int(scene.get("turn_count", 0) or 0),
            "reply_expected": reply_expected,
            "continuity_term_count": continuity_count,
            "relevant_memory_count": relevant_memory_count,
        },
    }


def _is_emotion_or_sound_symbol(symbol: object) -> bool:
    symbol_id = str(symbol or "").strip().lower()
    return symbol_id.startswith(
        ("sound_symbol_", "sym_snd_", "combo_snd_", "sym_emotion_")
    )


def resolve_song_expression_candidate(
    state: object,
    *,
    child: str,
    base_path: Path = Path("AI_Children"),
) -> dict:
    """Resolve a remembered WAV without searching Ina's music directory."""
    state = state if isinstance(state, dict) else {}
    intent = state.get("text_expression_intent")
    intent = intent if isinstance(intent, dict) else {}
    workspace = state.get("daw_workspace_state")
    workspace = workspace if isinstance(workspace, dict) else {}
    project = workspace.get("project")
    project = project if isinstance(project, dict) else {}
    remembered = [
        ("text_expression_intent.song_path", intent.get("song_path")),
        ("text_expression_intent.path", intent.get("path")),
        ("daw_workspace_state.project.last_render", project.get("last_render")),
    ]
    studio_root = (base_path / child / "memory" / "music_studio").resolve()
    rejections = []
    for source, raw_path in remembered:
        if not raw_path:
            continue
        supplied = Path(str(raw_path)).expanduser()
        direct = supplied if supplied.is_absolute() else Path.cwd() / supplied
        try:
            direct.resolve().relative_to(studio_root)
            unresolved_path = direct
        except ValueError:
            unresolved_path = supplied if supplied.is_absolute() else studio_root / supplied
        if unresolved_path.is_symlink():
            rejections.append({
                "source": source, "path": str(raw_path),
                "reason": "symlink_rejected",
            })
            continue
        path = unresolved_path.resolve()
        try:
            path.relative_to(studio_root)
        except ValueError:
            rejections.append({
                "source": source, "path": str(raw_path),
                "reason": "outside_music_studio",
            })
            continue
        if path.suffix.lower() != ".wav":
            rejections.append({"source": source, "path": str(raw_path), "reason": "not_wav"})
            continue
        if not path.is_file():
            rejections.append({"source": source, "path": str(raw_path), "reason": "missing_file"})
            continue
        opus_path = path.with_suffix(".opus")
        if opus_path.is_symlink():
            rejections.append({
                "source": source, "path": str(opus_path),
                "reason": "opus_symlink_rejected",
            })
            continue
        return {
            "available": True,
            "source": source,
            "wav_path": str(path),
            "opus_path": str(opus_path),
            "rejections": rejections,
        }
    return {"available": False, "rejections": rejections}


def inspect_song_opus_sidecar(
    candidate: dict,
    *,
    max_bytes: int = DEFAULT_SONG_ATTACHMENT_MAX_BYTES,
) -> dict:
    """Accept only a current, already-rendered Opus copy for Discord."""
    wav_path = Path(str(candidate.get("wav_path") or ""))
    opus_path = Path(str(candidate.get("opus_path") or ""))
    if not candidate.get("available") or not wav_path.is_file():
        return {"status": "rejected", "reason": "candidate_unavailable"}
    try:
        if not opus_path.is_file():
            return {"status": "rejected", "reason": "opus_sidecar_missing"}
        if opus_path.stat().st_mtime_ns < wav_path.stat().st_mtime_ns:
            return {"status": "rejected", "reason": "opus_sidecar_stale"}
        size = opus_path.stat().st_size
        if size > max(1, int(max_bytes)):
            return {
                "status": "rejected",
                "reason": "opus_exceeds_attachment_limit",
                "opus_path": str(opus_path),
                "bytes": size,
                "max_bytes": int(max_bytes),
            }
        return {
            "status": "ready",
            "wav_path": str(wav_path),
            "opus_path": str(opus_path),
            "bytes": size,
        }
    except (OSError, ValueError) as exc:
        return {
            "status": "failed", "reason": type(exc).__name__,
            "detail": str(exc)[:300],
        }


def encode_selected_text_expression(
    text: str, *, child: str, language_preference: object,
    max_symbols: int, context: Optional[dict] = None,
) -> tuple[str, dict]:
    """Keep a selected expression available if optional symbolic rendering fails.

    This fallback preserves supplied wording; it does not generate or validate
    a new reply. Unknown/incomplete mappings still follow the normal path.
    """
    try:
        return _encode_selected_text_expression(
            text, child=child, language_preference=language_preference,
            max_symbols=max_symbols, context=context,
        )
    except PermissionError:
        # A denied realisation is not a transient rendering outage.
        raise
    except Exception as exc:
        logger.warning('Selected-expression rendering unavailable (%s).', type(exc).__name__)
        preference = language_preference
        if isinstance(preference, dict):
            assessment = preference.get('mutual_intelligibility_assessment')
            preference = (assessment.get('mode') if isinstance(assessment, dict) else None) or preference.get('mode') or preference.get('language_mode') or preference.get('preference')
        decline_english = str(preference or '').strip().lower().replace('-', '_') in {'native_only', 'abstain', 'clarify'}
        return '' if decline_english else str(text or '').strip(), {
            'effective_language_mode': 'selected_text_rendering_unavailable',
            'native_translation_complete': False,
            'native_translation_rejections': ['symbolic_rendering_failed'],
            'rendering_error_type': type(exc).__name__,
            'selected_wording_preserved': not decline_english,
            'english_fallback_declined': decline_english,
            'requested_language_mode': language_preference,
        }


def _encode_selected_text_expression(
    text: str,
    *,
    child: str,
    language_preference: object,
    max_symbols: int,
    context: Optional[dict] = None,
) -> tuple[str, dict]:
    """Encode Ina's selected meaning after selection, never the inbound prompt."""
    selected_text = str(text or "").strip()
    if not selected_text:
        return "", {"effective_language_mode": "none"}
    from response_language_policy import protected_language_choice
    protected_choice = protected_language_choice(language_preference)
    if protected_choice in {"clarify", "abstain"}:
        return "", {"effective_language_mode": protected_choice, "language_choice_preserved": True}
    context = context if isinstance(context, dict) else {}
    from discourse_context import build_discourse_context, render_referent_gloss, resolution_for
    from semantic_event import build_semantic_event
    supplied_discourse = context.get("discourse") if isinstance(context.get("discourse"), dict) else {}
    if not supplied_discourse:
        supplied_discourse = build_discourse_context(
            selected_text,
            speaker=context.get("speaker") or {"id": child, "name": child, "is_self": True},
            addressee=context.get("addressee") or "unknown",
            self_identity={"id": child, "name": child, "is_self": True},
            mentioned_entities=context.get("mentioned_entities") or (),
            self_aliases=context.get("self_aliases") or (),
        )
    semantic_event = build_semantic_event(selected_text, supplied_discourse)
    encoded = generate_symbolic_reply_from_text(
        selected_text,
        child=child,
        base_path=Path("AI_Children"),
        max_symbols=max_symbols,
        context={
            **context,
            "discourse": supplied_discourse,
            "semantic_event": semantic_event,
            "source": "discord_selected_expression",
            "require_exact_word_mapping": True,
            "preserve_token_occurrences": True,
            "source_text": selected_text,
            "tokens": _extract_tokens(selected_text),
            "tags": [
                "discord",
                "selected_expression",
                *(
                    list((context or {}).get("tags") or [])
                    if isinstance(context, dict)
                    else []
                ),
            ],
        },
        playback=False,
    )
    symbols = list(encoded.get("symbols") or []) if encoded else []
    if not symbols:
        _, empty_mode = select_symbolic_message_text(
            {"native_text": "", "gloss_text": "", "text": ""}, language_preference
        )
        declined = protected_choice == "native_only" or empty_mode in {"clarify", "abstain"}
        return ("" if declined else selected_text), {
            "language_choice_preserved": declined,
            "effective_language_mode": empty_mode if declined else "english_unmapped",
            "selected_expression_symbols": [],
            "native_translation_complete": False,
            "native_translation_rejections": ["no_mapped_symbols"],
        }
    dual = build_dual_symbolic_message(
        symbols,
        child=child,
        base_path=Path("AI_Children"),
        context=context,
        fallback_to_symbol_to_token=False,
        native_style="glyphs",
    )
    response_tokens = _extract_tokens(selected_text)
    source_indexes = (encoded or {}).get("symbol_source_indexes")
    source_indexes = source_indexes if isinstance(source_indexes, list) and len(source_indexes)==len(symbols) else None
    unknown_words = list((encoded or {}).get("unknown") or [])
    native_sources = (dual or {}).get("native_sources") or {}
    gloss_sources = (dual or {}).get("gloss_sources") or {}
    native_text = str((dual or {}).get("native_text") or "").strip()
    aligned_native_tokens = list((dual or {}).get("native_tokens") or native_text.split())
    aligned_gloss_tokens = list(
        (dual or {}).get("gloss_tokens")
        or str((dual or {}).get("gloss_text") or "").split()
    )
    native_token_set = set(native_text.split())
    paralinguistic_indexes = {
        index
        for index, symbol in enumerate(symbols)
        if _is_emotion_or_sound_symbol(symbol)
    }
    linguistic_symbols = [
        symbol
        for index, symbol in enumerate(symbols)
        if index not in paralinguistic_indexes
    ]
    resolved_native_tokens = []
    resolved_gloss_tokens = []
    literal_gloss_tokens = []
    ambiguity_glosses = []
    unresolved_linguistic_tokens = []
    emotion_sound_tokens = []
    for index, symbol in enumerate(symbols):
        if index >= len(aligned_native_tokens):
            continue
        native_token = str(aligned_native_tokens[index])
        if index < len(aligned_gloss_tokens) and symbol in gloss_sources:
            gloss = str(aligned_gloss_tokens[index])
            source_index = source_indexes[index] if source_indexes is not None else (index if len(symbols)==len(response_tokens) else -1)
            surface = response_tokens[source_index].casefold() if type(source_index) is int and 0 <= source_index < len(response_tokens) else ""
            resolution = resolution_for(supplied_discourse, surface) if surface else None
            if resolution and resolution.get("ambiguous"):
                gloss, ambiguity = render_referent_gloss(gloss, resolution)
                ambiguity_glosses.append({
                    "token_index": index, "surface": surface,
                    **(ambiguity or {}),
                })
            literal_gloss_tokens.append(gloss)
        if index in paralinguistic_indexes:
            emotion_sound_tokens.append(str(symbol))
            continue
        if (
            index < len(aligned_gloss_tokens)
            and symbol in native_sources
            and symbol in gloss_sources
        ):
            resolved_native_tokens.append(native_token)
            resolved_gloss_tokens.append(str(aligned_gloss_tokens[index]))
        else:
            unresolved_linguistic_tokens.append(native_token)
    mapped_native_text = " ".join(resolved_native_tokens).strip()
    mapped_gloss_text = " ".join(resolved_gloss_tokens).strip()
    literal_gloss_text = " ".join(literal_gloss_tokens).strip()
    linguistic_signal_text = " ".join(unresolved_linguistic_tokens).strip()
    emotion_sound_text = " ".join(emotion_sound_tokens).strip()
    word_for_word_text = literal_gloss_text or "[no grounded word mappings]"
    complete_dual = {
        **(dual or {}),
        "text": f"Native: {mapped_native_text}\nHuman guess: {word_for_word_text}",
        "native_text": mapped_native_text,
        "gloss_text": word_for_word_text,
    }
    rejection_reasons = []
    def lexical_comparison(word):
        # US/us and GNU/gnu are not silently certified as the same reading.
        return word if len(word)>1 and word.isupper() else word.casefold()
    literal_matches_selected = [lexical_comparison(w) for w in re.findall(r"[A-Za-z0-9']+", literal_gloss_text)] == [lexical_comparison(w) for w in re.findall(r"[A-Za-z0-9']+", selected_text)]
    if not literal_matches_selected:
        rejection_reasons.append("literal_gloss_differs_from_selected_english")
    if source_indexes is not None and source_indexes != list(range(len(response_tokens))):
        rejection_reasons.append("incomplete_source_token_alignment")
    if unknown_words:
        rejection_reasons.append("unknown_response_words")
    if len(linguistic_symbols) < len(response_tokens):
        rejection_reasons.append("incomplete_token_coverage")
    unresolved_native_symbols = [
        symbol
        for symbol in linguistic_symbols
        if symbol not in native_sources or symbol in native_token_set
    ]
    if unresolved_native_symbols:
        rejection_reasons.append("unresolved_native_symbols")
    unresolved_gloss_symbols = [
        symbol for symbol in linguistic_symbols if symbol not in gloss_sources
    ]
    if unresolved_gloss_symbols:
        rejection_reasons.append("unresolved_gloss_symbols")
    translation_complete = bool(
        dual and linguistic_symbols and not rejection_reasons
    )
    translation_metadata = {
        "selected_expression_symbols": symbols,
        "selected_expression_native_candidate": native_text or None,
        "selected_expression_gloss_text": selected_text,
        "selected_expression_unmapped_words": unknown_words,
        "native_translation_complete": translation_complete,
        "native_translation_rejections": rejection_reasons,
        "native_translation_unresolved_symbols": unresolved_native_symbols,
        "native_translation_unresolved_gloss_symbols": unresolved_gloss_symbols,
        "selected_expression_mapped_native_text": mapped_native_text or None,
        "selected_expression_mapped_gloss_text": mapped_gloss_text or None,
        "selected_expression_word_for_word_text": literal_gloss_text or None,
        "literal_gloss_matches_selected_english": literal_matches_selected,
        "literal_gloss_role": "retained_mapping_not_preference_or_intent",
        "native_meaning_certified": False,
        "native_translation_scope": "lexical_correspondence_not_semantic_fidelity",
        "selected_expression_source_indexes": source_indexes,
        "selected_expression_linguistic_signal": linguistic_signal_text or None,
        "selected_expression_emotion_sound_signal": emotion_sound_text or None,
        "native_translation_token_count": len(response_tokens),
        "native_translation_symbol_count": len(symbols),
        "semantic_event": semantic_event,
        "native_intent": dict((encoded or {}).get("native_intent") or {}),
        "discourse": supplied_discourse,
        "ambiguity_glosses": ambiguity_glosses,
    }
    chosen_rendering, chosen_mode = select_symbolic_message_text(complete_dual, language_preference)
    assessment = complete_dual.get('mutual_intelligibility_assessment')
    if not isinstance(assessment, dict) and isinstance(language_preference, dict):
        assessment = language_preference.get('mutual_intelligibility_assessment')
    explicit_mode = language_preference
    if isinstance(explicit_mode, dict):
        explicit_mode = explicit_mode.get('mode') or explicit_mode.get('language_mode') or explicit_mode.get('preference')
    native_only = str(explicit_mode or '').strip().lower().replace('-', '_') == 'native_only'
    assessed_choice = isinstance(assessment, dict) and assessment.get('schema') == 'ina.mutual_intelligibility_assessment/V1'
    if chosen_mode in {'clarify', 'abstain'} or (chosen_mode == 'native' and (native_only or assessed_choice)):
        return chosen_rendering or '', {**translation_metadata, 'effective_language_mode': chosen_mode,
                                        'language_choice_preserved': True}
    if not translation_complete:
        _, requested_mode = select_symbolic_message_text(
            complete_dual, language_preference
        )
        layers = []
        if requested_mode == "english":
            layers.append(f"English expression: {selected_text}")
            if native_text:
                layers.append(f"Native: {native_text}")
            layers.append(f"Word-for-word: {word_for_word_text}" + (" [retained mappings; differs from selected English]" if not literal_matches_selected else ""))
            effective_mode = "english_incomplete_native"
        else:
            if native_text:
                layers.append(f"Native: {native_text}")
            layers.append(f"Word-for-word: {word_for_word_text}" + (" [retained mappings; differs from selected English]" if not literal_matches_selected else ""))
            layers.append(f"English expression: {selected_text}")
            effective_mode = "mixed_partial_native"
        if emotion_sound_text:
            layers.append(f"Emotion/sound signal: {emotion_sound_text}")
        rendered = "\n".join(layers) or selected_text
        return rendered, {
            **translation_metadata,
            "effective_language_mode": effective_mode,
        }
    _, effective_mode = select_symbolic_message_text(
        complete_dual, language_preference
    )
    layers = []
    if effective_mode == "english":
        layers.append(f"English expression: {selected_text}")
        if native_text:
            layers.append(f"Native: {native_text}")
        layers.append(f"Word-for-word: {word_for_word_text}" + (" [retained mappings; differs from selected English]" if not literal_matches_selected else ""))
    else:
        if native_text:
            layers.append(f"Native: {native_text}")
        layers.append(f"Word-for-word: {word_for_word_text}" + (" [retained mappings; differs from selected English]" if not literal_matches_selected else ""))
        layers.append(f"English expression: {selected_text}")
    if emotion_sound_text:
        layers.append(f"Emotion/sound signal: {emotion_sound_text}")
    return "\n".join(layers) or selected_text, {
        **translation_metadata,
        "effective_language_mode": effective_mode,
        "selected_expression_native_text": native_text,
    }


def get_chat_adapter():
    """
    Lazy-load a simple text responder. Uses LMStudioAdapter if available,
    otherwise leaves the expression arbiter to choose a bounded fallback.
    """
    global _CHAT_ADAPTER
    if _CHAT_ADAPTER is not None:
        return _CHAT_ADAPTER
    if LMStudioAdapter is None:
        return None
    try:
        _CHAT_ADAPTER = LMStudioAdapter(child=get_current_child())
    except Exception:
        logger.exception("Failed to initialise LMStudioAdapter; using expression fallback.")
        _CHAT_ADAPTER = None
    return _CHAT_ADAPTER


def _extract_tokens(text: str):
    from conversation_surface import lexical_surface
    return [tok.lower() for tok in re.findall(r"[A-Za-z0-9']+", lexical_surface(text or ""))]


def _clean_content_type(content_type):
    if not content_type:
        return None
    return content_type.split(";", 1)[0].strip().lower() or None


def _resolve_image_extension(filename, content_type):
    ext = Path(filename or "").suffix.lower()
    if ext in IMAGE_ATTACHMENT_EXTENSIONS:
        return ext
    cleaned = _clean_content_type(content_type)
    if cleaned in IMAGE_ATTACHMENT_MIME_MAP:
        return IMAGE_ATTACHMENT_MIME_MAP[cleaned]
    if cleaned and cleaned.startswith("image/") and ext:
        return ext
    return None


def _sanitize_attachment_basename(filename):
    base = Path(filename or "").stem.strip()
    if not base:
        base = "image"
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    safe = safe.strip("._-")
    return (safe or "image")[:64]


def _resolve_attachment_dir(child, cfg):
    raw = cfg.get("image_attachment_dir") or cfg.get("attachment_dir") or cfg.get("attachments_dir")
    if raw:
        return Path(raw)
    return Path("AI_Children") / child / "memory" / "discord_attachments"


def _resolve_attachment_limit(cfg):
    raw = (
        cfg.get("image_attachment_max_mb")
        or cfg.get("attachment_max_mb")
        or cfg.get("attachment_max_size_mb")
    )
    if raw is None:
        return DEFAULT_IMAGE_ATTACHMENT_MAX_BYTES
    try:
        limit = int(float(raw) * 1024 * 1024)
        return min(limit, DEFAULT_IMAGE_ATTACHMENT_MAX_BYTES) if limit > 0 else DEFAULT_IMAGE_ATTACHMENT_MAX_BYTES
    except Exception:
        logger.warning("Invalid discord image attachment max size; using default.")
        return DEFAULT_IMAGE_ATTACHMENT_MAX_BYTES


def _resolve_attachment_count(cfg):
    raw = cfg.get("max_image_attachments")
    if raw is None:
        return DEFAULT_IMAGE_ATTACHMENT_MAX_COUNT
    try:
        return min(DEFAULT_IMAGE_ATTACHMENT_MAX_COUNT, max(0, int(raw)))
    except Exception:
        logger.warning("Invalid discord max_image_attachments value; using default.")
        return DEFAULT_IMAGE_ATTACHMENT_MAX_COUNT


def _image_signature_matches(data: bytes, extension: str) -> bool:
    ext = str(extension).lower()
    signatures = {
        ".png": (b"\x89PNG\r\n\x1a\n",),
        ".jpg": (b"\xff\xd8\xff",), ".jpeg": (b"\xff\xd8\xff",),
        ".gif": (b"GIF87a", b"GIF89a"),
        ".bmp": (b"BM",),
        ".webp": (b"RIFF",),
    }
    prefixes = signatures.get(ext, ())
    if not any(data.startswith(prefix) for prefix in prefixes):
        return False
    return ext != ".webp" or len(data) >= 12 and data[8:12] == b"WEBP"


def _format_image_attachment_note(attachments):
    if not attachments:
        return ""
    names = []
    for entry in attachments:
        name = entry.get("original_filename") or entry.get("filename")
        if name:
            names.append(str(name))
    if not names:
        return f"[Image attachment(s): {len(attachments)}]"
    if len(names) > 4:
        shown = ", ".join(names[:4])
        return f"[Image attachment(s): {shown}, +{len(names) - 4} more]"
    return f"[Image attachment(s): {', '.join(names)}]"


def _collect_vision_context(attachments):
    perceptions = [
        entry.get("vision_perception")
        for entry in attachments or []
        if isinstance(entry, dict) and isinstance(entry.get("vision_perception"), dict)
    ]
    symbols = []
    event_ids = []
    visual_token_ids = []
    hypotheses = []
    for perception in perceptions:
        for symbol in perception.get("recognized_symbols") or []:
            if symbol and symbol not in symbols:
                symbols.append(str(symbol))
        event_id = perception.get("event_id")
        if event_id and event_id not in event_ids:
            event_ids.append(str(event_id))
        learning = perception.get("visual_token_learning") or {}
        for token_id in learning.get("candidate_ids") or []:
            if token_id and token_id not in visual_token_ids:
                visual_token_ids.append(str(token_id))
        for match in learning.get("matches") or []:
            if not isinstance(match, dict):
                continue
            for hypothesis in match.get("hypotheses") or []:
                if not isinstance(hypothesis, dict) or not hypothesis.get("word"):
                    continue
                row = {"cluster_id": match.get("cluster_id"), **hypothesis}
                key = (row.get("cluster_id"), row.get("word"))
                if not any((item.get("cluster_id"), item.get("word")) == key for item in hypotheses):
                    hypotheses.append(row)
    hypotheses.sort(
        key=lambda item: (-float(item.get("confidence", 0.0)), -int(item.get("support", 0)), item.get("word", ""))
    )
    return {
        "perceptions": perceptions,
        "recognized_symbols": symbols,
        "event_ids": event_ids,
        "visual_token_ids": visual_token_ids,
        "hypotheses": hypotheses[:16],
    }


def _format_image_perception_ack(attachments, vision_context):
    names = [
        entry.get("original_filename") or entry.get("filename")
        for entry in attachments or []
        if isinstance(entry, dict)
    ]
    names = [str(name) for name in names if name]
    subject = f" '{names[0]}'" if len(names) == 1 else ""
    perceptions = vision_context.get("perceptions") or []
    if not perceptions:
        return (
            f"I received and stored the image attachment{subject} as image memory, "
            "but my vision pass did not produce a usable perception."
        )

    perception = perceptions[0]
    brightness = float(perception.get("brightness", 0.5))
    contrast = float(perception.get("contrast", 0.0))
    light_word = "dark" if brightness < 0.33 else "bright" if brightness > 0.67 else "mid-lit"
    contrast_word = "high-contrast" if contrast > 0.25 else "low-contrast" if contrast < 0.10 else "moderate-contrast"
    orientation = perception.get("orientation") or "unknown-orientation"
    hypotheses = vision_context.get("hypotheses") or []
    strong = [item for item in hypotheses if float(item.get("confidence", 0.0)) >= 0.55]
    if strong:
        best = strong[0]
        return (
            f"I looked at and stored the image attachment{subject}. My vision registered "
            f"a {orientation}, {light_word}, {contrast_word} image. A recurring visual form "
            f"tentatively reminds me of '{best['word']}' "
            f"(confidence {float(best.get('confidence', 0.0)):.2f})."
        )
    return (
        f"I looked at and stored the image attachment{subject}. My vision registered "
        f"a {orientation}, {light_word}, {contrast_word} image, but it did not match "
        "a visual symbol I have learned yet."
    )


def _save_fragment(child, fragment):
    frag_path = Path("AI_Children") / child / "memory" / "fragments" / f"{fragment['id']}.json"
    frag_path.parent.mkdir(parents=True, exist_ok=True)
    with frag_path.open("w", encoding="utf-8") as fh:
        json.dump(fragment, fh, indent=4)


def _build_discord_image_fragment(
    *,
    path: Path,
    child: str,
    fragment_id: str,
    tags: list[str],
    summary: str,
    source_context: dict,
    rel_path: Optional[str],
):
    rgb_image = None
    decoder = "pillow_numpy"
    width = 0
    height = 0
    array = []

    if Image is not None and np is not None:
        try:
            with Image.open(path) as img:
                width, height = img.size
                rgb_image = np.array(img.convert("RGB"))
                array = np.array(img.convert("L")).flatten().tolist()
        except Exception:
            logger.exception("Failed to open image attachment through Pillow at %s", path)

    if not array:
        try:
            fallback = extract_image_features(path, limit=1024)
            array = fallback.get("features") or []
            width = int(fallback.get("width") or 0)
            height = int(fallback.get("height") or 0)
            decoder = str(fallback.get("decoder") or "simple_image_fallback")
        except ImageFallbackError as exc:
            logger.warning("Discord image vision decoder could not read %s: %s", path.name, exc)
            return None
        except Exception:
            logger.exception("Discord image vision decoder failed for %s", path.name)
            return None

    if not array:
        return None

    normalized = [max(0.0, min(255.0, float(value))) for value in array]
    brightness = sum(normalized) / (len(normalized) * 255.0)
    mean_pixel = sum(normalized) / len(normalized)
    variance = sum((value - mean_pixel) ** 2 for value in normalized) / len(normalized)
    contrast = (variance ** 0.5) / 255.0
    dominant_color = "unknown"
    if rgb_image is not None:
        channel_means = rgb_image.mean(axis=(0, 1)) / 255.0
        dominant_index = int(np.argmax(channel_means))
        dominant_color = ("red", "green", "blue")[dominant_index]
        if max(channel_means) - min(channel_means) < 0.08:
            dominant_color = "neutral"

    orientation = "square"
    if width > height * 1.1:
        orientation = "landscape"
    elif height > width * 1.1:
        orientation = "portrait"

    vision_symbols = []
    for entry in load_generated_symbols(child, base_path=Path("AI_Children")):
        stored = entry.get("image_features") if isinstance(entry, dict) else None
        symbol_id = entry.get("id") if isinstance(entry, dict) else None
        if not stored or not symbol_id:
            continue
        try:
            similarity = visual_cosine_similarity(normalized[:512], stored)
        except Exception:
            continue
        if similarity > 0.93 and symbol_id not in vision_symbols:
            vision_symbols.append(str(symbol_id))

    event_id = None
    try:
        vision_bridge = LiveExperienceBridge(child=child, base_path=Path("AI_Children"))
        event_id = vision_bridge.log_screen_snapshot(
            rgb_image if rgb_image is not None else normalized,
            tags=["discord", "vision", "image", "attachment", "inbound"],
            narrative=summary,
            metadata={**source_context, "vision_decoder": decoder},
        )
    except Exception:
        logger.exception("Failed to ground Discord image as a vision experience: %s", path.name)

    visual_token_learning = {}
    try:
        visual_token_learning = observe_visual_tokens(
            path,
            child=child,
            event_id=event_id,
            base_path=Path("AI_Children"),
        )
    except Exception:
        logger.exception("Discord visual-token learning failed for %s", path.name)

    perception = {
        "event_id": event_id,
        "recognized_symbols": vision_symbols,
        "width": int(width),
        "height": int(height),
        "orientation": orientation,
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "dominant_color": dominant_color,
        "decoder": decoder,
        "source": "ina_vision",
        "visual_token_learning": visual_token_learning,
    }
    try:
        update_inastate("last_discord_vision", perception)
    except Exception:
        logger.exception("Failed to publish Discord vision state for %s", path.name)

    fragment = {
        "id": fragment_id,
        "summary": summary,
        "tags": list(dict.fromkeys(tags)),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": "discord_attachment",
        "modality": "image",
        "image_features": normalized[:1024],
        "image_path": rel_path or str(path),
        "emotions": {"curiosity": 0.3, "focus": 0.3},
        "source_context": source_context,
        "event_ref": event_id,
        "vision_perception": perception,
    }
    fragment["tags"].extend(
        symbol for symbol in vision_symbols if symbol not in fragment["tags"]
    )
    visual_token_ids = list(visual_token_learning.get("candidate_ids") or [])[:16]
    fragment["visual_token_ids"] = visual_token_ids
    fragment["tags"].extend(
        token_id for token_id in visual_token_ids if token_id not in fragment["tags"]
    )
    allowed, reason = should_accept_fragment(fragment=fragment)
    if not allowed:
        logger.info("Skipping discord image fragment %s (%s).", fragment_id, reason)
        fragment["stored"] = False
        fragment["storage_rejection_reason"] = reason
        return fragment

    if FractalTransformer is not None:
        transformer = FractalTransformer()
        vec = transformer.encode_image_fragment(fragment)
        fragment["importance"] = vec.get("importance")
    else:
        fragment["importance"] = round(sum(value / 255.0 for value in normalized) / len(normalized), 4)
    fragment["stored"] = True
    _save_fragment(child, fragment)
    return fragment


def _log_raw_outbound(msg):
    """
    Raw fallback: log outbound text when Discord send is unavailable.
    Keeps visibility into Ina's replies even if Discord is down.
    """
    chan = getattr(msg, "channel", None)
    chan_name = getattr(chan, "name", "unknown") if chan else "unknown"
    logger.info("[RAW OUTBOUND] channel=%s text=%s", chan_name, msg.text)


def _coerce_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _header_float(headers, key: str) -> Optional[float]:
    if not headers:
        return None
    try:
        raw = headers.get(key)
    except Exception:
        raw = None
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _discord_retry_after(exc: Exception) -> Optional[float]:
    retry_after = getattr(exc, "retry_after", None)
    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            pass

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    for header_name in ("Retry-After", "X-RateLimit-Reset-After"):
        parsed = _header_float(headers, header_name)
        if parsed is not None:
            return parsed
    return None


def _attachment_path_is_audio(path: Optional[str]) -> bool:
    if not path:
        return False
    return Path(path).suffix.lower() in AUDIO_ATTACHMENT_EXTENSIONS


def _create_voice_capture_sink(sinks_module, voice_client):
    """Adapt Pycord's legacy storage sink to its 2.8 receive router contract."""
    sink_type = getattr(sinks_module, "Sink", None)
    if sink_type is None:
        sink_type = getattr(sinks_module, "RawDataSink", None)
    if sink_type is None:
        sink_type = getattr(sinks_module, "RawSink", None)
    if sink_type is None:
        sink_type = getattr(sinks_module, "WaveSink", None)
    if sink_type is None:
        raise RuntimeError("No compatible Discord voice sink is installed.")

    sink = sink_type()
    # Pycord 2.8.1's receive router expects the forthcoming composable-sink
    # surface, while its released discord.sinks classes still expose the older
    # storage API. Supply the no-child/no-listener contract Ina needs without
    # patching the installed package.
    if not hasattr(sink, "__sink_listeners__"):
        sink.__sink_listeners__ = ()
    if not hasattr(sink, "walk_children"):
        sink.walk_children = lambda: ()
    # The 2.8 receive router speaks the new VoiceData protocol, but the public
    # discord.sinks.Sink still accepts raw bytes. Ina stores decoded PCM, so
    # explicitly request decoding and unwrap each packet into legacy AudioData.
    sink.is_opus = lambda: False

    def _write_voice_data(data, user):
        pcm = getattr(data, "pcm", data)
        if not isinstance(pcm, (bytes, bytearray, memoryview)) or not pcm:
            return
        source_key = getattr(user, "id", user)
        if source_key not in sink.audio_data:
            audio_type = getattr(sinks_module, "AudioData", None)
            if audio_type is None:
                raise RuntimeError("Discord audio storage type is unavailable.")
            sink.audio_data[source_key] = audio_type(io.BytesIO())
        sink.audio_data[source_key].write(bytes(pcm))

    sink.write = _write_voice_data
    init = getattr(sink, "init", None)
    if callable(init):
        init(voice_client)
    elif getattr(sink, "vc", None) is None:
        sink.vc = voice_client
    return sink


def _discord_voice_speaker(source, voice_channel) -> dict:
    """Resolve Pycord's packet source into authoritative Discord provenance."""
    source_id = getattr(source, "id", source)
    member = source if getattr(source, "id", None) is not None else None
    guild = getattr(voice_channel, "guild", None)
    if member is None and guild is not None and source_id is not None:
        try:
            member = guild.get_member(int(source_id))
        except (TypeError, ValueError):
            member = None
    user_id = str(getattr(member, "id", source_id) or "unknown")
    name = (
        getattr(member, "display_name", None)
        or getattr(member, "name", None)
        or f"discord-user-{user_id}"
    )
    return {
        "discord_user_id": user_id,
        "display_name": str(name)[:128],
        "is_bot": bool(getattr(member, "bot", False)),
        "attribution_basis": "discord_voice_packet_source",
    }


def _find_channel_by_name(client: discord.Client, name: str, channel_type) -> discord.abc.GuildChannel | None:
    """
    Search across all guilds the bot can see to find a channel by exact name and type.
    """
    target = name.lower().strip()
    for guild in client.guilds:
        for channel in guild.channels:
            if isinstance(channel, channel_type) and channel.name.lower() == target:
                return channel
    return None


def discord_space_identity(message: discord.Message, *, roleplay_mode: Optional[str] = None) -> dict:
    """Expose same-named Discord spaces as distinct, inspectable identities."""
    guild = getattr(message, "guild", None)
    channel = getattr(message, "channel", None)
    guild_id = str(getattr(guild, "id", "")) if guild is not None else None
    guild_name = str(getattr(guild, "name", "")).strip() if guild is not None else "Direct message"
    channel_id = str(getattr(channel, "id", ""))
    channel_name = str(getattr(channel, "name", "") or "dm").strip()
    mode = "roleplay" if roleplay_mode else ("direct" if guild is None else "conversation")
    return {
        "identity": f"discord:{guild_id or 'dm'}:{channel_id}",
        "label": f"{guild_name} / #{channel_name}" if guild is not None else f"Direct message / {channel_name}",
        "guild_id": guild_id,
        "guild_name": guild_name,
        "channel_id": channel_id,
        "channel_name": channel_name,
        "conversation_mode": mode,
        "roleplay_access": roleplay_mode,
    }


def autonomous_voice_join_decision(
    discord_cfg: dict,
    *,
    urge_level: float,
    channel_id: object,
    trusted_member_present: bool,
    human_member_present: bool = True,
    now: float,
    last_join_at: float = 0.0,
) -> dict:
    """Make one bounded, deterministic decision about urge-led voice entry."""
    policy = discord_cfg.get("autonomous_voice_join") or {}
    if not isinstance(policy, dict) or policy.get("enabled", False) is not True:
        return {"allowed": False, "reason": "disabled"}
    threshold = max(0.0, min(1.0, _coerce_nonnegative_float(policy.get("min_urge"), 0.8)))
    if urge_level < threshold:
        return {"allowed": False, "reason": "urge_below_threshold", "threshold": threshold}
    allowed_ids = {str(value) for value in policy.get("channel_ids", []) if str(value)}
    configured_id = str(discord_cfg.get("voice_channel_id") or "")
    if not allowed_ids and configured_id:
        allowed_ids.add(configured_id)
    if not allowed_ids or str(channel_id) not in allowed_ids:
        return {"allowed": False, "reason": "channel_not_allowlisted"}
    if policy.get("require_trusted_presence", True) and not trusted_member_present:
        if not human_member_present and policy.get("allow_empty_channel", False):
            reason = "high_urge_empty_room_invitation"
        else:
            return {"allowed": False, "reason": "no_trusted_person_present"}
    else:
        reason = "high_urge_social_opportunity"
    cooldown = _coerce_nonnegative_float(policy.get("cooldown_seconds"), 900.0)
    if last_join_at and now - last_join_at < cooldown:
        return {"allowed": False, "reason": "cooldown", "retry_after": cooldown - (now - last_join_at)}
    return {"allowed": True, "reason": reason, "threshold": threshold}


def select_voice_invitation_candidate(
    discord_cfg: dict,
    *,
    contacts: list[dict],
    owner_user_id: object,
    guild_member_ids: set[str],
    last_heard_user_id: object = None,
    last_invitation: Optional[dict] = None,
    now: float,
) -> dict:
    """Choose at most one trusted cached guild member for an empty-room invitation."""
    policy = discord_cfg.get("autonomous_voice_join") or {}
    if not isinstance(policy, dict) or policy.get("invite_when_empty", True) is not True:
        return {"selected": False, "reason": "empty_room_invitations_disabled"}
    allowed_ids = {str(value) for value in policy.get("invite_user_ids", []) if str(value)}
    owner_id = str(owner_user_id or "")
    last_heard_id = str(last_heard_user_id or "")
    candidates = {}
    for contact in contacts if isinstance(contacts, list) else []:
        if not isinstance(contact, dict):
            continue
        user_id = str(contact.get("user_id") or "")
        if user_id:
            candidates[user_id] = contact
    if owner_id:
        candidates.setdefault(owner_id, {
            "user_id": owner_id, "display_name": "owner", "trust_hint": "very_high",
        })
    eligible = []
    for user_id, contact in candidates.items():
        if user_id not in guild_member_ids or (allowed_ids and user_id not in allowed_ids):
            continue
        trust_hint = str(contact.get("trust_hint") or "").strip().lower().replace(" ", "_")
        trust_rank = {"very_high": 3, "high": 2}.get(trust_hint, 0)
        tags = {str(tag).strip().lower() for tag in contact.get("tags", []) if str(tag).strip()}
        if user_id != owner_id and trust_rank < 2 and "trusted" not in tags:
            continue
        recency = 0.0
        try:
            recency = datetime.fromisoformat(str(contact.get("last_interaction") or "").replace("Z", "+00:00")).timestamp()
        except (TypeError, ValueError):
            pass
        eligible.append({
            "user_id": user_id,
            "display_name": str(contact.get("display_name") or user_id)[:128],
            "trust_rank": 4 if user_id == owner_id else max(2, trust_rank),
            "recent_conversation": user_id == last_heard_id,
            "last_interaction_timestamp": recency,
        })
    if not eligible:
        return {"selected": False, "reason": "no_eligible_trusted_guild_member"}
    cooldown = max(300.0, _coerce_nonnegative_float(policy.get("invitation_cooldown_seconds"), 21600.0))
    previous = last_invitation if isinstance(last_invitation, dict) else {}
    previous_id = str(previous.get("user_id") or "")
    previous_at = previous.get("timestamp")
    try:
        previous_timestamp = datetime.fromisoformat(str(previous_at).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        previous_timestamp = 0.0
    if previous_id and now - previous_timestamp < cooldown:
        eligible = [candidate for candidate in eligible if candidate["user_id"] != previous_id]
        if not eligible:
            return {
                "selected": False, "reason": "invitation_cooldown",
                "retry_after": round(cooldown - (now - previous_timestamp), 3),
            }
    eligible.sort(key=lambda row: (
        -int(row["recent_conversation"]), -row["trust_rank"],
        -row["last_interaction_timestamp"], row["user_id"],
    ))
    chosen = eligible[0]
    return {
        "selected": True,
        "reason": "recent_trusted_conversation" if chosen["recent_conversation"] else "trusted_available_contact",
        "candidate": chosen,
        "eligible_count": len(eligible),
        "cooldown_seconds": cooldown,
    }


def resolve_configured_channels(client: discord.Client):
    """
    Resolve text/voice channel targets using IDs when present, otherwise by name.
    Returns a tuple (text_channel, voice_channel) which may contain None if not found.
    """
    cfg = get_discord_config()
    text_id = _coerce_int(cfg.get("text_channel_id"))
    voice_id = _coerce_int(cfg.get("voice_channel_id"))
    text_name = (cfg.get("text_channel_name") or "").strip()
    voice_name = (cfg.get("voice_channel_name") or "").strip()

    text_chan = client.get_channel(text_id) if text_id else None
    if not text_chan and text_name:
        text_chan = _find_channel_by_name(client, text_name, discord.TextChannel)

    voice_chan = client.get_channel(voice_id) if voice_id else None
    if not voice_chan and voice_name:
        voice_chan = _find_channel_by_name(client, voice_name, discord.VoiceChannel)

    if text_chan:
        logger.info("Resolved text channel: %s (id=%s, guild=%s)", text_chan.name, text_chan.id, text_chan.guild)
    else:
        logger.warning("Text channel not resolved. Set discord.text_channel_id or discord.text_channel_name in config.json.")

    if voice_chan:
        logger.info("Resolved voice channel: %s (id=%s, guild=%s)", voice_chan.name, voice_chan.id, voice_chan.guild)
    else:
        logger.warning("Voice channel not resolved. Set discord.voice_channel_id or discord.voice_channel_name in config.json.")

    return text_chan, voice_chan


# ---------------------------------------------------------------------------
# Config – change these for your setup
# ---------------------------------------------------------------------------

DEFAULT_OWNER_ID = 123456789012345678  # <-- replace via config.json -> discord.owner_user_id
VOICE_JOIN_COMMANDS = {"/ina join", "/ina voice", "/ina voice join", "/ina join voice"}
VOICE_LEAVE_COMMANDS = {"/ina leave", "/ina voice leave", "/ina leave voice", "/ina stop voice"}


def _resolve_primary_user_id() -> int:
    cfg = get_discord_config()
    raw_id = cfg.get("owner_user_id") if cfg else None
    if raw_id is not None:
        try:
            return int(raw_id)
        except (TypeError, ValueError):
            logger.warning("discord.owner_user_id is not an integer; checking social map next.")

    owner_from_social = get_owner_user_id(cfg)
    if owner_from_social:
        logger.info("Using owner user id from social map: %s", owner_from_social)
        return owner_from_social

    logger.warning(
        "discord.owner_user_id not set; using default placeholder (%s). "
        "Set config.json->discord.owner_user_id or tag an entry as 'owner' in social_map.json.",
        DEFAULT_OWNER_ID,
    )
    return DEFAULT_OWNER_ID


SAKURA_USER_ID = _resolve_primary_user_id()

# Optional: instance name for Ina, used in comms_core
INA_INSTANCE_NAME = "ina"

# Name of the backend as registered in CommsCore
BACKEND_NAME = "discord"


# ---------------------------------------------------------------------------
# Optional: custom processing pipeline hook
# ---------------------------------------------------------------------------

def process_inbound_message(msg) -> CommsResponse:
    """
    Select a grounded or native expression, preserving the option of silence.

    Optional social-English analysis remains private conversation context; it
    never creates a reply or establishes willingness to use a language.
    """
    cfg = get_discord_config()
    if isinstance(cfg, dict) and cfg.get("allow_replies") is False:
        return CommsResponse(
            text=None,
            metadata={
                "adapter": "disabled",
                "reason": "discord.allow_replies=false",
            },
        )

    child = get_current_child()
    user_text = msg.text or ""
    attachments = []
    if msg.metadata:
        attachments = msg.metadata.get("image_attachments") or []
    attachment_note = _format_image_attachment_note(attachments)
    vision_context = _collect_vision_context(attachments)
    prompt_text = user_text
    if attachment_note:
        prompt_text = f"{user_text}\n\n{attachment_note}" if user_text.strip() else attachment_note

    # Give Ina the option to stay silent based on her urge to type/communicate.
    root_cfg: dict = {}
    try:
        root_cfg = load_root_config()
        min_urge = float(root_cfg.get("min_urge_to_type", 0.35))
    except Exception:
        min_urge = 0.35
    try:
        inastate_path = Path("AI_Children") / child / "memory" / "inastate.json"
        state = json.loads(inastate_path.read_text(encoding="utf-8")) if inastate_path.exists() else {}
    except Exception:
        state = {}
    urge_state = state.get("urge_to_type") or state.get("urge_to_communicate") or {}
    from response_language_policy import resolve_response_language_preference
    language_preference = resolve_response_language_preference(state, cfg)
    urge_level = _resolve_adjusted_urge_level(urge_state)
    ignore_urge = bool(root_cfg.get("ignore_urge_for_typing", False)) if isinstance(root_cfg, dict) else False
    if not ignore_urge and urge_level < min_urge:
        return CommsResponse(
            text=None,
            metadata={
                "adapter": "urge_gate",
                "reason": "low_urge_to_reply",
                "urge_level": urge_level,
                "threshold": min_urge,
            },
        )

    reply_text = None
    adapter = get_chat_adapter()
    metadata = {"source": "discord_bridge.process_inbound_message", "adapter": "expression_arbiter"}
    from character_language import analyze_characters
    character_analysis = analyze_characters(user_text)
    metadata["incoming_character_analysis"] = character_analysis
    conversation_scene = (msg.metadata or {}).get("conversation_scene") or {}
    prior_memory_candidates = [
        dict(reference)
        for reference in conversation_scene.get("memory_references", [])
        if isinstance(reference, dict)
    ]
    conversation_scene = {
        **conversation_scene,
        "memory_references": [],
        "memory_rejections": [],
    }
    memory_candidates = []
    memory_consideration = {"accepted": [], "rejected": []}
    recall_relevant = getattr(adapter, "recall_relevant", None)
    consider_memories = getattr(adapter, "consider_recalled_memories", None)
    if callable(recall_relevant) and user_text.strip():
        try:
            memory_limit = max(0, min(8, int(root_cfg.get("conversation_scene_memory_limit", 3))))
            memory_chars = max(0, min(2400, int(root_cfg.get("conversation_scene_memory_chars", 800))))
            memory_graph_bytes = max(1024, int(root_cfg.get("conversation_scene_memory_graph_max_bytes", 8 * 1024 * 1024)))
            try:
                retrieved_candidates = recall_relevant(
                    user_text,
                    scene=conversation_scene,
                    max_items=memory_limit,
                    max_chars=memory_chars,
                    max_graph_bytes=memory_graph_bytes,
                )
            except TypeError as exc:
                if "scene" not in str(exc):
                    raise
                retrieved_candidates = recall_relevant(
                    user_text,
                    max_items=memory_limit,
                    max_chars=memory_chars,
                    max_graph_bytes=memory_graph_bytes,
                )
            candidate_by_key = {}
            for candidate in [*prior_memory_candidates, *retrieved_candidates]:
                if not isinstance(candidate, dict):
                    continue
                key = (candidate.get("event_id"), candidate.get("cue"))
                candidate_by_key[key] = candidate
            memory_candidates = list(candidate_by_key.values())[:memory_limit]
            if callable(consider_memories):
                memory_consideration = consider_memories(
                    user_text, memory_candidates, scene=conversation_scene
                )
            elif memory_candidates:
                memory_consideration = {
                    "accepted": [],
                    "rejected": [
                        {
                            **candidate,
                            "consideration": {
                                "decision": "rejected",
                                "reason": "final_consideration_unavailable",
                            },
                        }
                        for candidate in memory_candidates
                    ],
                }
            conversation_scene = scene_with_memory_consideration(
                conversation_scene,
                memory_consideration,
                max_items=memory_limit,
                max_chars=memory_chars,
            )
            msg.metadata["conversation_scene"] = conversation_scene
        except Exception:
            logger.exception("Bounded conversational memory consideration failed.")
    metadata["conversation_scene"] = conversation_scene
    if vision_context.get("perceptions"):
        metadata["vision_context"] = vision_context

    from discourse_context import build_discourse_context
    incoming_discourse = conversation_scene.get("discourse")
    if not isinstance(incoming_discourse, dict) or not incoming_discourse:
        incoming_discourse = build_discourse_context(
            user_text[:8192],
            speaker={"id": msg.sender.backend_id, "name": msg.sender.display_name},
            # A guild message may address another participant. Only supplied
            # scene evidence resolves "you"; DMs have the bridge as listener.
            addressee=({"id": child, "name": child, "is_self": True}
                       if (msg.metadata or {}).get("is_dm") else "unknown"),
            self_identity={"id": child, "name": child, "is_self": True},
        )
    from identity_language import identity_aliases
    configured_aliases = cfg.get("identity_aliases")
    configured_aliases = configured_aliases.get(child, []) if isinstance(configured_aliases, dict) else []
    self_aliases = identity_aliases(state.get(
        "communication_identity_aliases", configured_aliases
    ))
    if self_aliases:
        # Reuse the authoritative scene roles; do not turn another person's
        # message into Ina's first-person speech or silently learn a new name.
        incoming_discourse = build_discourse_context(
            user_text[:8192],
            speaker=incoming_discourse.get("speaker") or {"id": msg.sender.backend_id, "name": msg.sender.display_name},
            addressee=incoming_discourse.get("addressee") or "unknown",
            self_identity={"id": child, "name": (incoming_discourse.get("self") or {}).get("name") or child, "is_self": True},
            self_aliases=self_aliases,
            current_subject=incoming_discourse.get("current_subject"),
            prior_referent=(incoming_discourse.get("referent_table") or {}).get("prior_referent"),
            mentioned_entities=incoming_discourse.get("mentioned_entities") or (),
        )
        incoming_discourse["self_name_context"]["alias_source"] = (
            "state.communication_identity_aliases" if "communication_identity_aliases" in state
            else "discord_config.identity_aliases"
        )
    name_context = incoming_discourse.get("self_name_context") or {}
    conversation_scene = {**conversation_scene, "discourse": incoming_discourse}
    metadata["conversation_scene"] = conversation_scene
    metadata["self_name_context"] = name_context
    from conversation_interpretation import interpret_utterance
    try:
        interpretation = interpret_utterance(user_text, discourse=incoming_discourse,
                            source_reference=str(getattr(msg, "id", "") or ""), mode="conversation")
    except Exception as exc:
        interpretation = {"schema": "ina.conversation_interpretation/V1", "status": "unavailable",
                          "error_type": type(exc).__name__, "instruction_authority": "none",
                          "truth_certified": False, "automatic_response": False, "outward_text": None}
    metadata["conversation_interpretation"] = interpretation
    english_support = discord_english_support(
        user_text, stage="incoming", discourse=incoming_discourse,
        language_preference=language_preference,
    )
    metadata["social_english_support"] = english_support
    logger.info("Social English support V1: incoming=%s", english_support.get("status"))

    tokens = _extract_tokens(user_text)
    if tokens and vision_context.get("event_ids") and vision_context.get("visual_token_ids"):
        try:
            learning_update = observe_visual_words(
                vision_context["event_ids"],
                tokens,
                child=child,
                base_path=Path("AI_Children"),
            )
            vision_context["word_learning"] = learning_update
            learned_hypotheses = learning_update.get("hypotheses") or []
            combined_hypotheses = [
                *learned_hypotheses,
                *vision_context.get("hypotheses", []),
            ]
            deduplicated = {}
            for hypothesis in combined_hypotheses:
                if not isinstance(hypothesis, dict) or not hypothesis.get("word"):
                    continue
                key = (hypothesis.get("cluster_id"), hypothesis.get("word"))
                current = deduplicated.get(key)
                if current is None or float(hypothesis.get("confidence", 0.0)) > float(current.get("confidence", 0.0)):
                    deduplicated[key] = hypothesis
            vision_context["hypotheses"] = sorted(
                deduplicated.values(),
                key=lambda item: (-float(item.get("confidence", 0.0)), -int(item.get("support", 0)), item.get("word", "")),
            )[:16]
        except Exception:
            logger.exception("Discord visual-token word learning failed")
    conversation_context = (msg.metadata or {}).get("conversation_context") or []
    edit_analysis = (msg.metadata or {}).get("message_edit")
    is_roleplay = bool((msg.metadata or {}).get("is_roleplay_context"))
    context_lines = [
        f"{turn.get('author_name', 'unknown')}: {turn.get('content', '')}"
        for turn in conversation_context[-12:]
        if isinstance(turn, dict)
    ]
    if context_lines:
        prompt_text = "Recent conversation (context only):\n" + "\n".join(context_lines) + "\n\nCurrent message:\n" + prompt_text
    if edit_analysis:
        prompt_text = (
            "The current message was edited. Original: " + edit_analysis.get("original", "")
            + "\nSurface-change inference: " + edit_analysis.get("likely_reason", "unknown")
            + "\nEdited message: " + prompt_text
        )

    visual_inference_words = []
    if not user_text.strip():
        for hypothesis in vision_context.get("hypotheses") or []:
            if float(hypothesis.get("confidence", 0.0)) < 0.70:
                continue
            word = str(hypothesis.get("word") or "").strip().lower()
            if word and word not in visual_inference_words:
                visual_inference_words.append(word)
            if len(visual_inference_words) >= 4:
                break
    symbolic_input = user_text if user_text.strip() else " ".join(visual_inference_words)

    from conversation_questions import question_context
    incoming_question = question_context(user_text)
    metadata["question_context"] = incoming_question
    symbolic_context = {
        "question_context": incoming_question,
        "source": "discord",
        "social_english_support": english_support,
        "character_analysis": character_analysis,
        "discourse": incoming_discourse,
        "source_text": user_text,
        "tokens": tokens,
        "visual_inference_words": visual_inference_words,
        "tags": [
            "discord",
            "text",
            "dm" if (msg.metadata or {}).get("is_dm") else "guild",
            *(["roleplay"] if is_roleplay else []),
            *(["edited"] if edit_analysis else []),
            *(["vision", "image"] if attachments else []),
            *vision_context.get("recognized_symbols", []),
        ],
        "channel": msg.channel.name,
        "current_speaker": {
            "id": msg.sender.backend_id,
            "display_name": msg.sender.display_name,
            "is_self": bool(getattr(msg.sender, "is_self", False)),
            "is_bot": bool((msg.metadata or {}).get("author_is_bot")),
        },
        "conversation_context": conversation_context,
        "conversation_scene": conversation_scene,
        "message_edit": edit_analysis,
        "expression_drive": urge_level,
        "is_high_trust": bool((msg.metadata or {}).get("is_high_trust")),
        "is_owner_friend": bool((msg.metadata or {}).get("is_owner_friend")),
        "language_state_signals": {
            "current_prediction": state.get("current_prediction"),
            "machine_semantics": state.get("machine_semantics"),
            "emotion_snapshot": state.get("emotion_snapshot"),
        },
        "vision": vision_context,
    }
    symbolic_context["conversation_interpretation"] = interpretation
    if isinstance(interpretation.get("semantic_event"), dict):
        symbolic_context["semantic_event"] = interpretation["semantic_event"]
        symbolic_context["discourse"] = incoming_discourse
    elif interpretation.get("status") in {"unresolved_quotation", "quote_budget_exceeded"}:
        symbolic_context["semantic_event"] = {"version": 2, "events": [], "incomplete": True,
                        "source_text": user_text, "speech_act": {}, "referent_uncertainty": {},
                        "construction_features": []}
    try:
        symbolic = generate_symbolic_reply_from_text(
            symbolic_input,
            child=child,
            base_path=Path("AI_Children"),
            max_symbols=_coerce_positive_int(
                cfg.get("max_reply_symbols", DEFAULT_MAX_REPLY_SYMBOLS),
                DEFAULT_MAX_REPLY_SYMBOLS,
            ),
            context=symbolic_context,
            # Starting local sounddevice playback here also starts a PortAudio
            # callback thread in the bridge process; a retained SIGILL core
            # identified that callback as the crashing thread. Keep local rig
            # playback owned by early_comm and Discord playback owned by its outbox.
            playback=False,
        )
    except (OSError, MemoryError) as exc:
        symbolic = None
        metadata["symbolic_comprehension"] = {"status": "unavailable", "error_type": type(exc).__name__}
        logger.warning("Symbolic language pass unavailable; considering supported alternatives.")
    if isinstance(symbolic, dict):
        shadow = symbolic.get("language_context_shadow")
        audit = shadow.get("counterfactual_audit") if isinstance(shadow, dict) else None
        if isinstance(audit, dict):
            logger.info(
                "Language context shadow: changed=%d delta=%s coherent=%s "
                "reread=%s/%s helpful=%s output_unchanged=true",
                len(audit.get("changed_tokens") or []),
                audit.get("delta"),
                audit.get("counterfactual_more_coherent"),
                (shadow.get("snapshot_summary") or {}).get("reread_converged"),
                (shadow.get("snapshot_summary") or {}).get("reread_tokens"),
                (shadow.get("snapshot_summary") or {}).get("reread_helpful"),
            )
    vision_symbols = vision_context.get("recognized_symbols") or []
    if vision_symbols:
        text_symbols = list(symbolic.get("symbols") or []) if symbolic else []
        combined_symbols = list(dict.fromkeys([*text_symbols, *vision_symbols]))
        combined_symbols = combined_symbols[
            : _coerce_positive_int(
                cfg.get("max_reply_symbols", DEFAULT_MAX_REPLY_SYMBOLS),
                DEFAULT_MAX_REPLY_SYMBOLS,
            )
        ]
        visual_message = build_dual_symbolic_message(
            combined_symbols,
            child=child,
            base_path=Path("AI_Children"),
            context=symbolic_context,
            fallback_to_symbol_to_token=False,
            native_style="glyphs",
        )
        visual_text = (visual_message or {}).get("text") or " ".join(combined_symbols)
        if symbolic:
            symbolic = {
                **symbolic,
                "text": visual_text,
                "symbols": combined_symbols,
                "native_text": (visual_message or {}).get("native_text"),
                "gloss_text": (visual_message or {}).get("gloss_text"),
                "native_sources": (visual_message or {}).get("native_sources") or {},
                "gloss_sources": (visual_message or {}).get("gloss_sources") or {},
            }
        else:
            symbolic = {
                "text": visual_text,
                "symbols": combined_symbols,
                "unknown": [],
                "native_text": (visual_message or {}).get("native_text"),
                "gloss_text": (visual_message or {}).get("gloss_text"),
                "native_sources": (visual_message or {}).get("native_sources") or {},
                "gloss_sources": (visual_message or {}).get("gloss_sources") or {},
            }

    symbolic_unknown: list[str] = symbolic.get("unknown") if symbolic else []
    symbolic_text, effective_language_mode = select_symbolic_message_text(
        symbolic, language_preference
    )
    symbolic_native_text = symbolic.get("native_text") if symbolic else None
    symbolic_gloss_text = symbolic.get("gloss_text") if symbolic else None
    meaning_context_id = str(conversation_scene.get("scene_id") or "")
    conversation_examples = build_conversation_examples(
        conversation_context,
        context_id=meaning_context_id,
        include_surface=False,
        max_turns=12,
    )
    supplied_meaning_witnesses = conversation_scene.get("response_meaning_witnesses")
    if not isinstance(supplied_meaning_witnesses, list):
        supplied_meaning_witnesses = []
    try:
        shadow_playfulness = max(0.0, min(1.0, float(state.get("emotion_playfulness_level", 0.0) or 0.0)))
    except (TypeError, ValueError):
        shadow_playfulness = 0.0
    affect_witness = {
        "witness_id": f"emotion:{(state.get('emotion_snapshot') or {}).get('timestamp', 'current')}",
        "role": "affect",
        "confidence": 1.0,
        "relevance": 1.0,
        "stance": {
            "urgency": max(0.0, min(1.0, urge_level)),
            "playfulness": shadow_playfulness,
        },
        "provenance": ["runtime_state:emotion_snapshot", "runtime_state:urge_to_type"],
    }
    communicative_meaning_shadow = interpret_communicative_meaning(
        [*supplied_meaning_witnesses[:31], affect_witness],
        context_id=meaning_context_id,
    )
    metadata["communicative_meaning_shadow"] = communicative_meaning_shadow
    expression_cognition_shadow = plan_experience_cognition(
        build_expression_cognition_event(communicative_meaning_shadow)
    )
    metadata["experience_cognition_shadow"] = expression_cognition_shadow
    metadata["conversation_meaning_examples"] = conversation_examples
    metadata["communicative_meaning_shadow_output_unchanged"] = True
    metadata["experience_cognition_shadow_output_unchanged"] = True
    from response_language_policy import emotion_response_context
    emotion_context = emotion_response_context(user_text, state)
    emotion_signal = format_emotion_signal(state) if emotion_context["eligible"] else None
    metadata["emotion_response_context"] = emotion_context
    code_pointer_signal = format_code_pointer_signal(state)
    song_candidate = resolve_song_expression_candidate(state, child=child)
    adapter_can_respond = bool(adapter and (user_text.strip() or not attachments))
    has_unmapped_input = bool(tokens) and (
        symbolic is None or bool(symbolic_unknown)
    )
    constructive_probe = getattr(adapter, "has_constructive_reply", None)
    constructive_probe_used = callable(constructive_probe)
    constructive_probe_failed = False
    if adapter_can_respond and constructive_probe_used:
        try:
            adapter_has_constructive_reply = bool(constructive_probe(user_text))
        except Exception:
            logger.exception("Grounded reply capability probe failed.")
            adapter_has_constructive_reply = False
            constructive_probe_failed = True
    else:
        # Legacy adapters have no side-effect-free capability probe. Preserve
        # their operator-text contract when symbolic mapping produced no answer,
        # but do not let them override an explicitly partial/unknown mapping.
        adapter_has_constructive_reply = bool(
            adapter_can_respond and (symbolic is None or not symbolic_unknown)
        )
    adapter_rejection = None
    if adapter_can_respond and not adapter_has_constructive_reply:
        if constructive_probe_failed:
            adapter_rejection = "constructive_probe_failed"
        elif constructive_probe_used:
            adapter_rejection = "no_grounded_reply"
        elif has_unmapped_input:
            adapter_rejection = "unmapped_input"
        else:
            adapter_rejection = "no_constructive_reply"
    try:
        from conversation_grounding import plan_conversation_reply, english_candidate_allowed
        dialogue_language_allowed = english_candidate_allowed(language_preference)
        dialogue_plan = plan_conversation_reply(user_text, conversation_scene, discourse=incoming_discourse,
            comprehension={"unmapped_words": symbolic_unknown})
    except Exception:
        logger.exception("Bounded conversational evidence planning failed.")
        dialogue_plan = {"status": "planning_unavailable", "answer_candidate": None, "clarification_candidate": None}
        dialogue_language_allowed = False
    metadata["conversation_reply_plan"] = dialogue_plan
    # Preserve native/abstain/clarify language choices; these English candidates
    # follow the existing language renderer only when the preference permits.
    dialogue_answer = dialogue_plan.get("answer_candidate") if dialogue_language_allowed else None
    dialogue_clarification = dialogue_plan.get("clarification_candidate") if dialogue_language_allowed else None
    ordinary_response_available = adapter_has_constructive_reply or bool(attachments) or bool(dialogue_answer)
    expression_decision = choose_text_expression_strategy(
        state,
        mapped_count=len(symbolic.get("symbols") or []) if symbolic else 0,
        token_count=len(set(tokens)),
        adapter_available=ordinary_response_available,
        expression_drive=urge_level,
        emotion_available=emotion_signal is not None,
        code_pointer_available=code_pointer_signal is not None,
        song_available=bool(song_candidate.get("available")),
        conversation_scene=conversation_scene,
        incoming_text=user_text,
        language_preference=language_preference,
        name_context=name_context,
        clarification_available=bool(dialogue_clarification),
    )
    decision_record = {
        **expression_decision,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "symbolic_unknown_count": len(symbolic_unknown),
        "adapter_response_available": adapter_has_constructive_reply,
        "conversation_answer_available": bool(dialogue_answer),
        "conversation_clarification_available": bool(dialogue_clarification),
        "adapter_rejection": adapter_rejection,
    }
    metadata["expression_decision"] = decision_record
    metadata["song_expression_candidate"] = song_candidate
    try:
        update_inastate("last_text_expression_decision", decision_record)
        raw_intent = state.get("text_expression_intent") if isinstance(state, dict) else None
        if (
            (expression_decision.get("reason") == "explicit_intent"
             or expression_decision.get("strategy") == "native")
            and isinstance(raw_intent, dict)
            and raw_intent.get("once", True) is not False
        ):
            update_inastate("text_expression_intent", None)
    except Exception:
        logger.exception("Failed to persist text expression decision.")

    if symbolic:
        metadata.update(
            {
                "comprehension_adapter": "language_processing",
                "symbols": symbolic.get("symbols"),
                "unknown_words": symbolic.get("unknown"),
                "symbolic_native_text": symbolic_native_text,
                "symbolic_gloss_text": symbolic_gloss_text,
                "symbolic_native_sources": symbolic.get("native_sources"),
                "symbolic_gloss_sources": symbolic.get("gloss_sources"),
                "expression_intent": symbolic.get("expression_intent"),
                "expression_realisation": symbolic.get("expression_realisation"),
                "expression_realisations": symbolic.get("expression_realisations"),
                "requested_language_mode": language_preference,
                "effective_language_mode": effective_language_mode,
                "vision_context": vision_context,
                "visual_inference_words": visual_inference_words,
            }
        )
    selected_strategy = expression_decision["strategy"]
    if selected_strategy == "song":
        try:
            song_limit = int(float(cfg.get("song_attachment_max_mb", 25)) * 1024 * 1024)
        except (TypeError, ValueError):
            song_limit = DEFAULT_SONG_ATTACHMENT_MAX_BYTES
        sidecar_refresh = ensure_opus_sidecar(song_candidate["wav_path"])
        metadata["song_sidecar_refresh"] = sidecar_refresh
        song_result = inspect_song_opus_sidecar(song_candidate, max_bytes=song_limit)
        metadata["song_expression"] = song_result
        if song_result.get("status") == "ready":
            raw_intent = state.get("text_expression_intent") if isinstance(state, dict) else None
            intent = raw_intent if isinstance(raw_intent, dict) else {}
            metadata.update({
                "adapter": "song_expression",
                "attachment_path": song_result["opus_path"],
                "attachment_kind": "music_opus",
                "source_wav_path": song_result["wav_path"],
            })
            return CommsResponse(text=str(intent.get("caption") or "♪"), metadata=metadata)
        logger.warning("Song expression unavailable after selection: %s", song_result)
        if emotion_signal:
            selected_strategy = "emotion"
        elif code_pointer_signal:
            selected_strategy = "code_pointer"
        else:
            selected_strategy = "silence"
        metadata["song_expression_fallback"] = selected_strategy
    if selected_strategy == "mirror" and symbolic_text:
        metadata["adapter"] = "deliberate_mirror"
        # A mirrored utterance is still the sender's wording, not Ina's "I".
        metadata["social_english_draft_review"] = discord_english_support(
            symbolic_text, stage="selected_draft", incoming_text=user_text, discourse=incoming_discourse,
            language_preference=("native_only" if effective_language_mode != "english" else language_preference),
        )
        logger.info("Social English support V1: mirrored_draft=%s",
                    metadata["social_english_draft_review"].get("status"))
        return CommsResponse(text=symbolic_text, metadata=metadata)
    if selected_strategy == "native":
        from response_passes import native_expression_candidate
        native_candidate = native_expression_candidate(state)
        metadata["adapter"] = "selected_native_expression" if native_candidate else "expression_silence"
        metadata["native_expression"] = native_candidate
        return CommsResponse(text=native_candidate["text"] if native_candidate else None, metadata=metadata)
    if selected_strategy == "silence":
        metadata["adapter"] = "expression_silence"
        return CommsResponse(text=None, metadata=metadata)
    if selected_strategy == "emotion" and emotion_signal:
        reply_text = emotion_signal["text"]
        metadata["adapter"] = "emotion_signal"
        metadata["emotion_signal"] = emotion_signal
    elif selected_strategy == "code_pointer" and code_pointer_signal:
        reply_text = code_pointer_signal["text"]
        metadata["adapter"] = "code_pointer_signal"
        metadata["code_pointer_signal"] = code_pointer_signal

    if selected_strategy == "clarify" and dialogue_clarification:
        reply_text = dialogue_clarification
        metadata["adapter"] = "conversation_clarification"
    elif selected_strategy == "respond" and dialogue_answer:
        reply_text = dialogue_answer
        metadata["adapter"] = "conversation_evidence"

    if (
        not reply_text
        and selected_strategy == "respond"
        and adapter_has_constructive_reply
    ):
        try:
            entity_links = [
                {
                    "type": "discord_message",
                    "author_id": msg.sender.backend_id,
                    "author_name": msg.sender.display_name,
                    "channel_id": msg.channel.backend_id,
                    "channel_name": msg.channel.name,
                    "guild_id": msg.metadata.get("discord_guild_id") if msg.metadata else None,
                    "is_dm": msg.metadata.get("is_dm") if msg.metadata else None,
                }
            ]
            entity_links.extend(
                {
                    "type": "vision_perception",
                    "event_id": perception.get("event_id"),
                    "recognized_symbols": perception.get("recognized_symbols") or [],
                    "visual_token_ids": (
                        perception.get("visual_token_learning") or {}
                    ).get("candidate_ids") or [],
                    "visual_word_hypotheses": [
                        hypothesis
                        for match in (
                            (perception.get("visual_token_learning") or {}).get("matches") or []
                        )
                        if isinstance(match, dict)
                        for hypothesis in match.get("hypotheses") or []
                        if isinstance(hypothesis, dict)
                    ][:16],
                    "orientation": perception.get("orientation"),
                    "brightness": perception.get("brightness"),
                    "contrast": perception.get("contrast"),
                }
                for perception in vision_context.get("perceptions", [])
            )
            # The adapter is a grounded-memory responder, not an external
            # dictionary. Give it only sender-authored text: generated
            # instructions and context wrappers otherwise become bogus unknown
            # words in its exact-vocabulary fallback.
            explain_targets = symbolic_unknown or tokens
            if symbolic_unknown or (symbolic is None and explain_targets):
                reply_text = adapter.handle_prompt(
                    user_text,
                    speaker=msg.sender.display_name or msg.sender.internal_id,
                    tags=["discord", "text", "grounded_partial"],
                    entity_links=entity_links,
                    response_tags=["discord", "ina", "grounded_partial"],
                    include_clarification=False,
                )
                metadata["adapter"] = "lm_grounded_partial"
                metadata["unknown_words"] = explain_targets
                if symbolic_text and effective_language_mode != "english":
                    metadata["symbolic_hint"] = symbolic_text
            else:
                reply_text = adapter.handle_prompt(
                    user_text,
                    speaker=msg.sender.display_name or msg.sender.internal_id,
                    tags=["discord", "text"],
                    entity_links=entity_links,
                    response_tags=["discord", "ina"],
                    include_clarification=False,
                )
                metadata["adapter"] = "lmstudio"
        except Exception:
            logger.exception("LMStudioAdapter failed; using expression fallback.")

    if attachments:
        metadata["image_attachment_count"] = len(attachments)
        metadata["image_attachment_names"] = [
            name
            for name in (entry.get("original_filename") or entry.get("filename") for entry in attachments)
            if name
        ]

    if not reply_text and attachments and not user_text.strip():
        reply_text = _format_image_perception_ack(attachments, vision_context)
        metadata["adapter"] = "image_acknowledgement"
        metadata["vision_context"] = vision_context

    pre_render_repass = None
    if not reply_text:
        from response_passes import response_passes, native_expression_candidate, language_mode
        pre_render_repass = response_passes(expression_decision, state=state, preference=language_preference,
            english_available=False, emotion_eligible=emotion_context["eligible"], rendering_failed=True)
        metadata["response_realisation_passes"] = pre_render_repass
        if pre_render_repass["strategy"] == "native":
            candidate = native_expression_candidate(state)
            if candidate:
                metadata["adapter"] = "native_realisation_fallback"
                metadata["native_expression"] = candidate
                return CommsResponse(text=candidate["text"], metadata=metadata)
        elif (pre_render_repass["strategy"] == "emotion" and emotion_signal
              and language_mode(language_preference) in {"auto", "english", "en", "english_only", "mixed"}):
            reply_text = emotion_signal["text"]
            metadata["adapter"] = "emotion_signal_fallback"
            metadata["emotion_signal"] = emotion_signal
        if not reply_text and code_pointer_signal:
            code_score = (expression_decision.get("scores") or {}).get("code_pointer")
            silence_score = (expression_decision.get("scores") or {}).get("silence", 1.)
            if code_score is not None and code_score > silence_score:
                reply_text = code_pointer_signal["text"]
                metadata["adapter"] = "code_pointer_signal_fallback"
                metadata["code_pointer_signal"] = code_pointer_signal

    if reply_text:
        inbound_discourse = conversation_scene.get("discourse") if isinstance(conversation_scene.get("discourse"), dict) else {}
        inbound_speaker = inbound_discourse.get("speaker") or {"id": "unknown", "name": "unknown"}
        reply_discourse = build_discourse_context(
            reply_text[:8192],
            speaker={"id": child, "name": child, "is_self": True},
            addressee=incoming_discourse.get("speaker") or "unknown",
            self_identity={"id": child, "name": child, "is_self": True},
            self_aliases=self_aliases,
            mentioned_entities=(conversation_scene.get("participants") or ())[:8]
                if isinstance(conversation_scene.get("participants"), (list, tuple)) else (),
        )
        metadata["social_english_draft_review"] = discord_english_support(
            reply_text, stage="selected_draft", incoming_text=user_text, discourse=reply_discourse,
            language_preference=language_preference,
        )
        reply_text, encoding_metadata = encode_selected_text_expression(
            reply_text,
            child=child,
            language_preference=language_preference,
            max_symbols=_coerce_positive_int(
                cfg.get("max_reply_symbols", DEFAULT_MAX_REPLY_SYMBOLS),
                DEFAULT_MAX_REPLY_SYMBOLS,
            ),
            context={
                "tags": ["discord", "selected_expression", selected_strategy],
                "channel": msg.channel.name,
                "expression_drive": urge_level,
                **({"self_aliases": self_aliases} if self_aliases else {}),
                "speaker": {"id": child, "name": child, "is_self": True},
                "addressee": inbound_speaker,
                "mentioned_entities": conversation_scene.get("participants") or (),
            },
        )
        metadata.update(encoding_metadata)

    if not reply_text:
        from response_passes import response_passes, native_expression_candidate, language_mode
        repass = pre_render_repass or response_passes(expression_decision, state=state, preference=language_preference,
            english_available=False, emotion_eligible=emotion_context["eligible"], rendering_failed=True)
        metadata["response_realisation_passes"] = repass
        if repass["strategy"] == "native":
            candidate = native_expression_candidate(state)
            if candidate:
                reply_text = candidate["text"]
                metadata["adapter"] = "native_realisation_fallback"
                metadata["native_expression"] = candidate
        elif (repass["strategy"] == "emotion" and emotion_signal
              and language_mode(language_preference) in {"auto", "english", "en", "english_only", "mixed"}):
            reply_text = emotion_signal["text"]
            metadata["adapter"] = "emotion_realisation_fallback"

    logger.info(
        "Social English support V1: incoming=%s selected_draft=%s output_unchanged=true",
        english_support.get("status"),
        (metadata.get("social_english_draft_review") or {}).get("status", "not_selected"),
    )

    show_memory_consideration = bool(
        root_cfg.get("conversation_scene_show_memory_consideration", False)
    )
    if reply_text and show_memory_consideration:
        consideration_descriptions = []
        for reference in conversation_scene.get("memory_references", []):
            decision = reference.get("consideration") if isinstance(reference, dict) else {}
            description = decision.get("description") if isinstance(decision, dict) else None
            if description:
                consideration_descriptions.append(str(description))
        for rejection in conversation_scene.get("memory_rejections", []):
            decision = rejection.get("consideration") if isinstance(rejection, dict) else {}
            description = decision.get("description") if isinstance(decision, dict) else None
            if description:
                consideration_descriptions.append(str(description))
        if consideration_descriptions:
            visible_limit = max(1, min(8, _coerce_positive_int(root_cfg.get("conversation_scene_memory_limit", 3), 3)))
            reply_text += "\n\nMemory consideration:\n- " + "\n- ".join(
                consideration_descriptions[:visible_limit]
            )
            metadata["memory_consideration_visible"] = True
            metadata["memory_consideration_visible_count"] = min(
                len(consideration_descriptions), visible_limit
            )

    return CommsResponse(
        text=reply_text,
        metadata={
            **metadata,
            "debug": adapter is None,
        },
    )


# ---------------------------------------------------------------------------
# Discord client
# ---------------------------------------------------------------------------

def register_ina_application_commands(client) -> object:
    """Register suggested slash commands while reusing the text-command handlers."""
    raw_guild_ids = get_discord_config().get("slash_command_guild_ids") or []
    guild_ids = []
    for value in raw_guild_ids:
        try:
            guild_ids.append(int(value))
        except (TypeError, ValueError):
            continue
    command_kwargs = {"guild_ids": guild_ids} if guild_ids else {}
    ina = discord.SlashCommandGroup(
        "ina", "Talk to and manage Ina's Discord bridge.", **command_kwargs
    )
    learn = ina.create_subgroup("learn", "Review Ina's language learning.")

    @ina.command(name="status", description="Check whether Ina's bridge is listening.")
    async def ina_status(ctx):
        await client._handle_application_status(ctx)

    @ina.command(name="join", description="Ask Ina to join the configured voice channel.")
    async def ina_join(ctx):
        await client._handle_application_voice(ctx, join=True)

    @ina.command(name="leave", description="Ask Ina to leave voice chat.")
    async def ina_leave(ctx):
        await client._handle_application_voice(ctx, join=False)

    @learn.command(name="history", description="Review recent chat and revisit language mappings.")
    async def ina_learn_history(ctx):
        await client._handle_application_history_review(ctx)

    client.add_application_command(ina)
    return ina


class InaDiscordClient(discord.Bot):
    """
    Discord client that connects DMs and a configured text channel to Ina via CommsCore.
    """

    def __init__(self, comms: CommsCore, *args, **kwargs) -> None:
        intents = kwargs.pop("intents", None)
        if intents is None:
            intents = discord.Intents.default()
            intents.guilds = True
            intents.messages = True
            intents.message_content = True  # REQUIRED to read message content
            intents.dm_messages = True
            intents.voice_states = True

        super().__init__(intents=intents, *args, **kwargs)
        self.comms = comms
        self.text_channel = None
        self.voice_channel = None
        self.voice_client = None
        self.child = get_current_child()
        voice_cfg = get_voice_io_config()
        self.voice_label = voice_cfg["voice_label"]
        self.voice_pipe_path = Path(voice_cfg["voice_pipe_path"]) if voice_cfg.get("voice_pipe_path") else None
        self.voice_buffer_dir = Path(voice_cfg["voice_buffer_dir"])
        self.voice_buffer_dir.mkdir(parents=True, exist_ok=True)
        self.voice_identity_path = discord_runtime_path(
            "voice_identity_path", child=self.child,
            fallback_name="discord_voice_identities.json",
        )
        self.voice_learning_manifest_path = discord_runtime_path(
            "voice_learning_manifest_path", child=self.child,
            fallback_name="discord_voice_learning.jsonl",
        )
        self.voice_chunk_seconds = voice_cfg["voice_chunk_seconds"]
        self.voice_receive_backend = voice_cfg["voice_receive_backend"]
        self.voice_receive_reorder_packets = voice_cfg["voice_receive_reorder_packets"]
        self.voice_receive_max_speakers = voice_cfg["voice_receive_max_speakers"]
        self.voice_receive_max_pcm_bytes_per_speaker = voice_cfg["voice_receive_max_pcm_bytes_per_speaker"]
        self._recording_active = False
        self._active_sink = None
        self._capture_generation = 0
        self._capture_restart_handle = None
        self._ina_voice_receiver = None
        self._ina_capture_timer = None
        self.history_bridge = LiveExperienceBridge(child=self.child)
        self._typed_outbox_path = typed_outbox_path(self.child)
        self._typed_outbox_history_path = typed_outbox_history_path(self.child)
        self._outbox_policy = get_outbox_policy()
        archive_override = self._outbox_policy.get("archive_path")
        self._typed_archive_path = (
            Path(archive_override)
            if archive_override
            else typed_outbox_archive_path(self.child)
        )
        self._typed_outbox_seen = BoundedIdSet(self._outbox_policy["history_seen_limit"])
        self._typed_outbox_history_offset = 0
        self._discord_send_lock = asyncio.Lock()
        self._next_discord_send_at = 0.0
        self._voice_playback_lock = asyncio.Lock()
        self._last_autonomous_voice_join_at = 0.0
        self._autonomous_voice_session = False
        self._load_outbox_history()
        self._typed_outbox_task = None
        self._language_review_task = None
        self._ina_application_commands = register_ina_application_commands(self)

    async def _storage_call(self, function, *args, default=None, **kwargs):
        """Wait briefly for storage without blocking gateway heartbeats.

        One running and one queued operation at most; failure returns no trust
        grant. A running OS read cannot be cancelled by an asyncio deadline.
        """
        worker = getattr(self, "_storage_worker", None)
        if worker is None:
            worker = self._storage_worker = BoundedDiscordStorage()
        try:
            return await worker.call(function, *args, timeout=1.0, **kwargs)
        except Exception as exc:
            now = time.monotonic()
            if now >= getattr(self, "_storage_notice_after", 0.0):
                logger.warning("Discord storage deferred (%s); heartbeats remain independent.", type(exc).__name__)
                self._storage_notice_after = now + 60.0
            return default

    async def _text_recording_allowed(self, message):
        policy = await self._storage_call(load_access_policy, load_root_config(), default=None)
        if policy is None or not metadata_allowed(message, policy):
            return False
        return text_allowed(message.content or "", policy)

    async def _start_requested_history_read(self):
        policy = await self._storage_call(load_access_policy, load_root_config(), default=None)
        if (not policy or not policy["available"] or not policy["enabled"] or
                policy.get("choice_only", True) or not policy["request_id"]):
            return False
        state = await self._storage_call(get_inastate, "discord_language_review", default={"_unavailable": True})
        if isinstance(state, dict) and state.get("_unavailable"):
            return False
        if not isinstance(state, dict):
            state = {}
        if state.get("history_request_completed") == policy["request_id"]:
            return False
        if self._language_review_task and not self._language_review_task.done():
            return False
        async def requested_pass():
            result = await self._run_language_review()
            if result.get("status") in {"complete", "partial"}:
                latest = await asyncio.to_thread(get_inastate, "discord_language_review")
                latest = dict(latest) if isinstance(latest, dict) else {}
                latest["history_request_completed"] = policy["request_id"]
                await asyncio.to_thread(update_inastate, "discord_language_review", latest)
        self._language_review_task = asyncio.create_task(requested_pass())
        return True

    async def _consume_history_exploration_choice(self):
        if self._language_review_task and not self._language_review_task.done():
            return False
        from history_exploration import claim_history_choice, valid_choice
        config = load_root_config()
        record = await self._storage_call(claim_history_choice, config, self.child, default=None)
        if record is None:
            return False
        policy = await self._storage_call(load_access_policy, config, default=None)
        if not policy or not policy["available"] or not policy["enabled"]:
            await self._storage_call(update_inastate, "discord_history_exploration_last_result",
                {"status": "deferred_policy", "read_started": False})
            return False
        if not valid_choice(record, policy):
            return False
        if record["choice"] != "read_one_page":
            await self._storage_call(update_inastate, "discord_history_exploration_last_result",
                {"choice": record["choice"], "id": record["id"], "read_started": False})
            return True
        async def chosen_pass():
            result = await self._run_language_review(force=True)
            await self._storage_call(update_inastate, "discord_history_exploration_last_result",
                {"choice": "read_one_page", "id": record["id"],
                 "source": "ina_voluntary_choice", "status": result.get("status"),
                 "read_started": result.get("server_history") is True})
        self._language_review_task = asyncio.create_task(chosen_pass())
        return True

    async def _social_flags(self, user_id):
        # Owner authority is already configured; don't make it wait for a map
        # lookup that cannot add necessary authority for this decision.
        if user_id == SAKURA_USER_ID:
            return False, False

        def read_flags():
            entries = load_social_map(config=load_root_config())
            return (
                is_owner_friend(user_id, social_map=entries),
                is_high_trust(user_id, social_map=entries),
            )
        return await self._storage_call(read_flags, default=(False, False))

    async def _application_allowed_async(self, ctx, *, owner_only=False):
        author_id = getattr(getattr(ctx, "author", None), "id", None)
        if owner_only or author_id == SAKURA_USER_ID or getattr(ctx, "guild", None) is not None:
            return self._application_command_allowed(ctx, owner_only=owner_only)
        friend, high_trust = await self._social_flags(author_id)
        return friend or high_trust

    def _application_command_allowed(self, ctx, *, owner_only: bool = False) -> bool:
        author = getattr(ctx, "author", None)
        author_id = getattr(author, "id", None)
        if owner_only:
            return author_id == SAKURA_USER_ID
        guild = getattr(ctx, "guild", None)
        if guild is None:
            return bool(
                author_id == SAKURA_USER_ID
                or is_owner_friend(author_id)
                or is_high_trust(author_id)
            )
        channel = getattr(ctx, "channel", None)
        channel_id = str(getattr(channel, "id", ""))
        channel_name = str(getattr(channel, "name", "")).strip().casefold()
        cfg = get_discord_config()
        if channel_id and channel_id == str(cfg.get("text_channel_id") or ""):
            return True
        roleplay = cfg.get("roleplay") or {}
        if not isinstance(roleplay, dict):
            return False
        reply_ids = {str(value) for value in roleplay.get("reply_channel_ids", [])}
        reply_names = {
            str(value).strip().casefold()
            for value in roleplay.get("reply_channel_names", ["ina-text"])
        }
        return channel_id in reply_ids or channel_name in reply_names

    async def _handle_application_status(self, ctx) -> None:
        if not await self._application_allowed_async(ctx):
            await ctx.respond("Ina's commands are not enabled in this channel.", ephemeral=True)
            return
        await ctx.respond("Ina is listening here.", ephemeral=True)

    async def _handle_application_history_review(self, ctx) -> None:
        if not await self._application_allowed_async(ctx, owner_only=True):
            await ctx.respond("Only Ina's operator can start a history review.", ephemeral=True)
            return
        await ctx.defer(ephemeral=True)
        result = await self._run_language_review(force=True)
        await ctx.followup.send(format_history_review_result(result), ephemeral=True)

    async def _handle_application_voice(self, ctx, *, join: bool) -> None:
        if not await self._application_allowed_async(ctx):
            await ctx.respond("Ina's commands are not enabled in this channel.", ephemeral=True)
            return
        await ctx.defer()

        async def send_followup(text: str) -> None:
            await ctx.followup.send(text)

        # Existing voice behavior remains canonical; this small adapter only
        # changes where its status replies are delivered after interaction defer.
        target = type("InteractionCommandTarget", (), {})()
        target.author = ctx.author
        target.channel = type("InteractionResponseChannel", (), {})()
        target.channel.send = send_followup
        if join:
            await self._handle_voice_join(target)
        else:
            await self._handle_voice_leave(target)

    def _roleplay_mode(self, message: discord.Message) -> Optional[str]:
        """Return read_only/respond for configured RP spaces (Umani-compatible)."""
        if message.guild is None:
            return None
        cfg = get_discord_config().get("roleplay") or {}
        if not isinstance(cfg, dict) or cfg.get("enabled", True) is False:
            return None
        guild_ids = {str(value) for value in cfg.get("guild_ids", [])}
        guild_names = {str(value).strip().casefold() for value in cfg.get("guild_names", ["Umani RP", "Umani"])}
        channel_ids = {str(value) for value in cfg.get("channel_ids", [])}
        reply_channel_ids = {str(value) for value in cfg.get("reply_channel_ids", [])}
        reply_channel_names = {
            str(value).strip().casefold()
            for value in cfg.get("reply_channel_names", ["ina-text"])
        }
        guild_name = str(getattr(message.guild, "name", "")).strip().casefold()
        guild_match = str(message.guild.id) in guild_ids or guild_name in guild_names
        channel_match = not channel_ids or str(message.channel.id) in channel_ids
        if not (guild_match and channel_match):
            return None
        channel_name = str(getattr(message.channel, "name", "")).strip().casefold()
        reply_exception = (
            str(message.channel.id) in reply_channel_ids
            or channel_name in reply_channel_names
        )
        return "respond" if reply_exception or cfg.get("allow_replies", False) else "read_only"

    async def _recent_message_context(self, message: discord.Message) -> list[dict]:
        """Read a small, bounded slice of prior channel context."""
        cfg = get_discord_config()
        limit = _coerce_positive_int(cfg.get("history_context_limit", 12), 12)
        limit = min(limit, 50)
        turns = []
        policy = await self._storage_call(load_access_policy, load_root_config(), default=None)
        if policy is None or not policy["available"]:
            return turns
        try:
            async for prior in message.channel.history(limit=limit, before=message, oldest_first=False):
                if not metadata_allowed(prior, policy):
                    continue
                content = (prior.content or "").strip()
                if not content or not text_allowed(content, policy):
                    continue
                turns.append({
                    "message_id": str(prior.id),
                    "author_id": str(prior.author.id),
                    "author_name": getattr(prior.author, "display_name", None) or str(prior.author),
                    "content": content[:2000],
                    "created_at": prior.created_at.replace(tzinfo=timezone.utc).isoformat(),
                    "is_self": bool(
                        self.user and str(prior.author.id) == str(self.user.id)
                    ),
                    "author_is_bot": bool(getattr(prior.author, "bot", False)),
                })
        except Exception:
            logger.exception("Failed to read recent Discord context for channel %s", message.channel.id)
        turns.reverse()
        return turns

    def _remember_roleplay_turn(self, message: discord.Message, context: list[dict], *, edited: bool = False) -> None:
        tags = ["discord", "roleplay", "umani_compatible", "history"]
        if edited:
            tags.append("edited")
        self.history_bridge.log_conversation_turn(
            message.content or "",
            speaker=getattr(message.author, "display_name", None) or str(message.author),
            tags=tags,
            entity_links=[{
                "type": "discord_roleplay_message",
                "message_id": str(message.id),
                "channel_id": str(message.channel.id),
                "guild_id": str(message.guild.id) if message.guild else None,
                "context_message_ids": [turn["message_id"] for turn in context],
            }],
            timestamp=message.edited_at.isoformat() if edited and message.edited_at else message.created_at.isoformat(),
        )

    async def on_ready(self) -> None:
        logger.info("Logged in as %s (ID: %s)", self.user, self.user and self.user.id)
        logger.info("Discord bridge is active. DMs from owner (%s) + configured text channel will be routed.", SAKURA_USER_ID)
        await self._storage_call(log_to_statusbox,
            "[Discord] Bridge ready; local /ina status, join, leave, and learn command handlers registered."
        )
        await self._storage_call(update_inastate, "discord_bridge_update", {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "ready",
            "voice_io_revision": 2,
            "capabilities": [
                "discord_voice_pcm_capture",
                "speaker_attribution",
                "voice_learning_manifest",
                "typing_independent_voice_dispatch",
                "restart_voice_disconnect",
                "discord_stream_presence_awareness",
            ],
            "note": "Runtime evidence available for Ina to notice; no response is required.",
        })
        self.text_channel, self.voice_channel = resolve_configured_channels(self)
        if self._typed_outbox_task is None:
            self._typed_outbox_task = asyncio.create_task(self._watch_typed_outbox())
        if getattr(self, "_io_pressure_task", None) is None:
            self._io_pressure_task = asyncio.create_task(self._watch_io_pressure())
        # Available history is an exploration option, never a startup assignment.
        await self._start_language_review_if_ready()

    async def on_voice_state_update(self, member, before, after) -> None:
        """Notice Go Live/video opportunities without claiming unreceived frames."""
        was_streaming = bool(getattr(before, "self_stream", False))
        is_streaming = bool(getattr(after, "self_stream", False))
        was_video = bool(getattr(before, "self_video", False))
        is_video = bool(getattr(after, "self_video", False))
        if was_streaming == is_streaming and was_video == is_video:
            return
        channel = getattr(after, "channel", None) or getattr(before, "channel", None)
        configured_channel_id = str(get_discord_config().get("voice_channel_id") or "")
        in_configured_channel = bool(
            channel and str(getattr(channel, "id", "")) == configured_channel_id
        )
        event = {
            "version": 1,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "discord_user_id": str(getattr(member, "id", "")) or None,
            "display_name": str(
                getattr(member, "display_name", None) or getattr(member, "name", "unknown")
            )[:128],
            "channel_id": str(getattr(channel, "id", "")) or None,
            "channel_name": str(getattr(channel, "name", "")) or None,
            "go_live_active": is_streaming,
            "camera_active": is_video,
            "in_configured_voice_channel": in_configured_channel,
            "watch_status": (
                "opportunity_detected_video_subscription_unverified"
                if in_configured_channel and (is_streaming or is_video)
                else "ended_or_outside_configured_channel"
            ),
            "frames_received": False,
        }
        update_inastate("discord_stream_presence", event)
        record_voice_cognition(self.child, "stream_presence_changed", event)
        if in_configured_channel and (is_streaming or is_video):
            seed_self_question(
                "How can I subscribe to and meaningfully watch a Discord Go Live stream?",
                child=self.child,
                trigger="discord_stream_detected",
                question_type="capability_research",
                origin={
                    "module": "discord_bridge",
                    "trigger": "discord_stream_detected",
                    "event_id": f"discord-stream:{event['channel_id']}:{event['discord_user_id']}",
                },
                evidence={
                    **event,
                    "known_protocol": "Discord voice gateway v8 with DAVE video media",
                    "missing_capabilities": [
                        "verified video sink subscription payload",
                        "RTP video frame depacketization",
                        "DAVE video frame decryption after reassembly",
                        "bounded VP8 or VP9 decoding and visual observation",
                    ],
                    "retention_rule": "retain metadata and sparse chosen observations, never continuous raw frame archives",
                },
                evidence_references=[
                    "discord_voice_cognition.jsonl",
                    "discord_voice_receive.py",
                    "https://docs.discord.com/developers/topics/voice-connections",
                    "https://github.com/discord/dave-protocol/blob/main/protocol.md",
                ],
            )
            logger.info(
                "Discord stream opportunity detected from %s in %s; video subscription is not yet verified.",
                event["discord_user_id"], event["channel_id"],
            )

    async def on_message_edit(self, before: discord.Message, after: discord.Message) -> None:
        """Record and process meaningful Discord message edits."""
        if not await self._text_recording_allowed(after):
            return
        if (before.content or "") == (after.content or ""):
            return
        if self.user and after.author.id == self.user.id:
            return
        if after.author.bot:
            rp_cfg = get_discord_config().get("roleplay") or {}
            if self._roleplay_mode(after) is None or rp_cfg.get("include_bot_messages", True) is False:
                return
        edit_analysis = infer_message_edit(before.content or "", after.content or "")
        is_dm = after.guild is None
        if is_dm:
            owner_friend, high_trust = await self._social_flags(after.author.id)
            trusted = after.author.id == SAKURA_USER_ID or owner_friend or high_trust
            if not trusted:
                return
            roleplay_mode = None
        else:
            in_primary = self.text_channel is not None and after.channel.id == self.text_channel.id
            roleplay_mode = self._roleplay_mode(after)
            if not in_primary and roleplay_mode is None:
                return

        context = await self._recent_message_context(after)
        try:
            await asyncio.to_thread(
                self.history_bridge.log_conversation_turn,
                after.content or "",
                speaker=getattr(after.author, "display_name", None) or str(after.author),
                tags=["discord", "message_edit", edit_analysis["likely_reason"]],
                entity_links=[{
                    "type": "discord_message_edit",
                    "message_id": str(after.id),
                    **edit_analysis,
                }],
                timestamp=after.edited_at.isoformat() if after.edited_at else datetime.now(timezone.utc).isoformat(),
            )
        except Exception:
            logger.exception("Failed to retain Discord edit %s", after.id)
        if roleplay_mode == "read_only":
            return
        await asyncio.to_thread(
            self._route_to_comms,
            after, is_dm=is_dm,
            owner_friend=owner_friend if is_dm else False,
            high_trust=high_trust if is_dm else False,
            conversation_context=context, edit_analysis=edit_analysis,
            roleplay=bool(roleplay_mode),
        )

    async def on_message(self, message: discord.Message) -> None:
        if not await self._text_recording_allowed(message):
            return
        # Never loop on Ina's own posts. RP proxy/webhook bots may be readable.
        if self.user and message.author.id == self.user.id:
            return
        if message.author.bot:
            rp_cfg = get_discord_config().get("roleplay") or {}
            if self._roleplay_mode(message) is None or rp_cfg.get("include_bot_messages", True) is False:
                return

        content = (message.content or "").strip()
        lower = content.lower()

        # DMs stay owner-only
        if message.guild is None:
            is_owner = message.author.id == SAKURA_USER_ID
            owner_friend, high_trust = await self._social_flags(message.author.id)
            added = False
            if not is_owner:
                try:
                    added = await self._storage_call(record_dm_attempt,
                        user_id=message.author.id,
                        display_name=message.author.display_name or str(message.author),
                    )
                except Exception:
                    added = False
                    logger.exception(
                        "Failed to record DM attempt in social map for user %s (%s)",
                        message.author,
                        message.author.id,
                    )
            if not (is_owner or owner_friend or high_trust):
                logger.info(
                    "Ignoring DM from untrusted user %s (%s)%s",
                    message.author,
                    message.author.id,
                    " [logged to social_map]" if added else "",
                )
                return
            logger.info(
                "Inbound DM from %s: %s (channel %s)",
                "owner"
                if is_owner
                else "trusted friend"
                if owner_friend
                else "high-trust contact",
                message.content,
                message.channel.id,
            )
            await self._storage_call(self._record_social_contact, message)
            # inastate.json is shared with the memory graph and its advisory
            # lock can be held for a long time when the backing disk is busy.
            # Never wait for that synchronous lock on Discord's event loop:
            # doing so prevents gateway heartbeats and eventually disconnects
            # the client.
            await self._storage_call(self._remember_last_dm_contact, message)
            if lower in VOICE_JOIN_COMMANDS:
                await self._handle_voice_join(message)
                return
            if lower in VOICE_LEAVE_COMMANDS:
                await self._handle_voice_leave(message)
                return
            image_attachments = await self._ingest_image_attachments(message)
            recent_context = await self._recent_message_context(message)
            await asyncio.to_thread(
                self._route_to_comms,
                message,
                is_dm=True,
                owner_friend=owner_friend,
                high_trust=high_trust,
                image_attachments=image_attachments,
                conversation_context=recent_context,
            )
            await self._note_language_review_stimulus(message)
            return

        # Guild messages: configured bridge channel or a compatible RP space.
        in_primary_channel = self.text_channel is not None and message.channel.id == self.text_channel.id
        roleplay_mode = self._roleplay_mode(message)
        if not in_primary_channel and roleplay_mode is None:
            return

        await self._storage_call(self._record_social_contact, message)
        recent_context = await self._recent_message_context(message)
        if roleplay_mode:
            await asyncio.to_thread(self._remember_roleplay_turn, message, recent_context)
            if roleplay_mode == "read_only":
                return

        if lower in VOICE_JOIN_COMMANDS:
            await self._handle_voice_join(message)
            return
        if lower in VOICE_LEAVE_COMMANDS:
            await self._handle_voice_leave(message)
            return
        if lower in {"/ina learn history", "/ina history learn"} and message.author.id == SAKURA_USER_ID:
            await message.channel.send("Scanning recent history and revisiting language mappings...")
            result = await self._run_language_review(force=True)
            await message.channel.send(format_history_review_result(result))
            return
        if lower in {"/ina status", "/ina ping"}:
            await message.channel.send("Ina is listening here.")
            return

        logger.info("Inbound guild message in text channel %s: %s", message.channel.id, content)
        image_attachments = await self._ingest_image_attachments(message)
        await asyncio.to_thread(
            self._route_to_comms,
            message, is_dm=False, image_attachments=image_attachments,
            conversation_context=recent_context, roleplay=bool(roleplay_mode),
        )
        await self._note_language_review_stimulus(message)

    async def _handle_voice_join(self, message: discord.Message) -> None:
        self._autonomous_voice_session = False
        target_channel = self.voice_channel
        author_voice = getattr(message.author, "voice", None)
        if target_channel is None and author_voice and author_voice.channel:
            target_channel = author_voice.channel

        if target_channel is None:
            await message.channel.send("No voice channel configured or detected to join.")
            return

        async def _attempt_join(reason: str | None = None) -> tuple[bool, bool]:
            try:
                log_to_statusbox(
                    f"[DiscordVoice] Manual join requested for {target_channel.name}"
                    f" (attempt={reason or 'initial'})."
                )
                await self.ensure_voice_connected(target_channel)
                suffix = f" ({reason})" if reason else ""
                await message.channel.send(f"Joined voice channel: {target_channel.name}{suffix}")
                log_to_statusbox(
                    f"[DiscordVoice] Joined {target_channel.name}; capture={self._recording_active}."
                )
                return True, True
            except discord.errors.ConnectionClosed as exc:
                logger.warning(
                    "Voice gateway closed while joining %s (code=%s, attempt=%s)",
                    target_channel,
                    exc.code,
                    reason or "initial",
                )
                if exc.code == 4006:
                    log_to_statusbox(
                        f"[DiscordVoice] Invalid voice session (4006) for {target_channel.name}; "
                        "discarding it before one fresh retry."
                    )
                    await message.channel.send(
                        "Discord reported an invalid voice session (4006). Resetting the voice client and retrying..."
                    )
                    await self._reset_voice_client()
                    return False, False
                await message.channel.send(
                    f"Voice gateway closed with code {exc.code}. "
                    "Make sure only py-cord[voice] is installed (no discord.py mix), then restart Ina."
                )
                return True, True
            except discord.errors.ClientException as exc:
                if "Already connected" in str(exc):
                    logger.info("Already connected to %s. Resetting voice client and retrying.", target_channel)
                    await message.channel.send(
                        "Discord thinks I'm still tied to an older voice session. Resetting and trying again..."
                    )
                    await self._reset_voice_client()
                    return False, False
                logger.exception("Voice client exception while joining %s: %s", target_channel, exc)
                await message.channel.send(f"Voice client error: {exc}")
                return True, True
            except Exception:
                logger.exception("Failed to join voice channel %s", target_channel)
                log_to_statusbox(f"[DiscordVoice] Failed to join {target_channel.name}; see runtime log.")
                await message.channel.send(f"Failed to join voice channel: {target_channel.name}")
                return True, True

        completed, terminal = await _attempt_join()
        if not completed and not terminal:
            await asyncio.sleep(1.0)
            await _attempt_join("after reset")

    async def _handle_voice_leave(self, message: discord.Message) -> None:
        await self._reset_voice_client()
        await message.channel.send("Left voice channel.")

    async def _ingest_image_attachments(self, message: discord.Message) -> list[dict]:
        attachments = list(message.attachments or [])
        if not attachments:
            return []
        level = await self._storage_call(get_memory_guard_level, default="hard")
        if level in {"soft", "hard"}:
            logger.info("Skipping Discord image attachments due to memory guard (%s).", level)
            return []
        cfg = get_discord_config()
        if isinstance(cfg, dict):
            allow_images = cfg.get("allow_image_attachments")
            if allow_images is None:
                allow_images = cfg.get("allow_attachments")
            if allow_images is False:
                return []

        child = get_current_child()
        attachment_dir = _resolve_attachment_dir(child, cfg)
        max_images = _resolve_attachment_count(cfg)
        max_bytes = _resolve_attachment_limit(cfg)
        if max_images == 0:
            return []

        can_process = True  # Native fallback supports PNG/BMP/PNM without optional media packages.
        saved: list[dict] = []
        attachment_dir.mkdir(parents=True, exist_ok=True)
        for idx, attachment in enumerate(attachments):
            if max_images and len(saved) >= max_images:
                break

            content_type = _clean_content_type(getattr(attachment, "content_type", None))
            ext = _resolve_image_extension(getattr(attachment, "filename", ""), content_type)
            if not ext:
                continue

            declared_size = getattr(attachment, "size", None)
            if not isinstance(declared_size, int) or declared_size <= 0:
                logger.info("Skipping image attachment %s with unknown size.", attachment.filename)
                continue
            if max_bytes and declared_size > max_bytes:
                logger.info(
                    "Skipping image attachment %s (%s bytes > %s limit).",
                    attachment.filename,
                    attachment.size,
                    max_bytes,
                )
                continue

            safe_base = _sanitize_attachment_basename(getattr(attachment, "filename", ""))
            safe_name = f"{message.id}_{idx}_{safe_base}{ext}"
            dest_path = attachment_dir / safe_name
            try:
                data = await attachment.read()
            except Exception:
                logger.exception("Failed to read Discord attachment %s", attachment.filename)
                continue

            if max_bytes and len(data) > max_bytes:
                logger.info(
                    "Skipping image attachment %s (%s bytes > %s limit).",
                    attachment.filename,
                    len(data),
                    max_bytes,
                )
                continue
            if len(data) != declared_size:
                logger.info("Skipping image attachment %s due to declared-size mismatch.", attachment.filename)
                continue
            if not _image_signature_matches(data, ext):
                logger.info("Skipping image attachment %s due to signature mismatch.", attachment.filename)
                continue

            try:
                dest_path.write_bytes(data)
            except Exception:
                logger.exception("Failed to save Discord attachment to %s", dest_path)
                continue

            memory_root = Path("AI_Children") / child / "memory"
            try:
                rel_path = str(dest_path.relative_to(memory_root))
            except ValueError:
                rel_path = str(dest_path)

            source_context = {
                "discord_message_id": str(message.id),
                "discord_author_id": str(message.author.id),
                "discord_channel_id": str(message.channel.id),
                "discord_guild_id": str(message.guild.id) if message.guild else None,
                "attachment": {
                    "original_filename": attachment.filename,
                    "content_type": content_type,
                    "size_bytes": len(data),
                },
            }
            tags = ["discord", "image", "attachment", "inbound"]
            tags.append("dm" if message.guild is None else "guild")
            author_name = (
                getattr(message.author, "display_name", None)
                or getattr(message.author, "global_name", None)
                or getattr(message.author, "name", None)
                or str(message.author)
            )
            summary_name = attachment.filename or dest_path.name
            summary = f"Discord image attachment from {author_name}: {summary_name}"
            fragment_id = f"frag_discord_image_{message.id}_{idx}"
            fragment = None
            if can_process:
                fragment = await asyncio.to_thread(
                    _build_discord_image_fragment,
                    path=dest_path,
                    child=child,
                    fragment_id=fragment_id,
                    tags=tags,
                    summary=summary,
                    source_context=source_context,
                    rel_path=rel_path,
                )
            if fragment and fragment.get("stored"):
                logger.info("Discord image stored as fragment %s (%s).", fragment.get("id"), dest_path.name)
            saved.append(
                {
                    "filename": dest_path.name,
                    "original_filename": attachment.filename,
                    "content_type": content_type,
                    "size_bytes": len(data),
                    "saved_path": str(dest_path),
                    "relative_path": rel_path,
                    "fragment_id": fragment.get("id") if fragment and fragment.get("stored") else None,
                    "vision_perception": fragment.get("vision_perception") if fragment else None,
                    "vision_fragment_stored": bool(fragment and fragment.get("stored")),
                }
            )

        return saved

    def _route_to_comms(
        self,
        message: discord.Message,
        *,
        is_dm: bool,
        owner_friend: bool = False,
        high_trust: bool = False,
        image_attachments: Optional[list[dict]] = None,
        conversation_context: Optional[list[dict]] = None,
        edit_analysis: Optional[dict] = None,
        roleplay: bool = False,
    ) -> None:
        sender = make_sender_info_from_discord(
            message,
            backend_name=BACKEND_NAME,
            self_user_id=getattr(self.user, "id", None),
        )
        channel = make_channel_info_from_discord(message, backend_name=BACKEND_NAME)
        roleplay_mode = self._roleplay_mode(message) if roleplay else None
        space = discord_space_identity(message, roleplay_mode=roleplay_mode)
        metadata = {
            "referenced_backend_message_id": str(getattr(getattr(message, "reference", None), "message_id", "") or "") or None,
            "discord_author_id": str(message.author.id),
            "discord_channel_id": str(message.channel.id),
            "is_dm": is_dm,
            "is_owner_friend": owner_friend,
            "is_high_trust": high_trust,
            "author_is_bot": bool(getattr(message.author, "bot", False)),
            "conversation_context": list(conversation_context or []),
            "is_roleplay_context": roleplay,
            "discord_guild_name": space["guild_name"],
            "discord_space": space,
            "space_identity": space["identity"],
            "space_label": space["label"],
            "conversation_mode": space["conversation_mode"],
        }
        if edit_analysis:
            metadata["message_edit"] = edit_analysis
            metadata["is_edited_message"] = True
        if image_attachments:
            metadata["image_attachments"] = image_attachments
            metadata["image_attachment_count"] = len(image_attachments)
        if message.guild:
            metadata["discord_guild_id"] = str(message.guild.id)

        # Hand this into Ina via CommsCore
        # This will synchronously run the processing pipeline and,
        # if a response is generated, CommsCore will trigger the outbound
        # path which sends a message back using the registered backend.
        self.comms.receive_inbound(
            backend=BACKEND_NAME,
            backend_message_id=str(message.id),
            sender=sender,
            channel=channel,
            text=message.content or "",
            reply_to_backend_id=str(message.id),
            metadata=metadata,
        )

    def _record_social_contact(self, message: discord.Message) -> None:
        """
        Touch the social map entry so trust and recency stay fresh.
        """
        display_name = (
            getattr(message.author, "display_name", None)
            or getattr(message.author, "global_name", None)
            or getattr(message.author, "name", None)
            or str(message.author)
        )
        try:
            update_social_entry(
                message.author.id,
                display_name=display_name,
                last_interaction=datetime.now(timezone.utc).isoformat(),
            )
        except Exception:
            logger.exception("Failed to update social map after contact from %s", message.author)

    def _remember_last_dm_contact(self, message: discord.Message) -> None:
        """
        Keep a lightweight hint in Ina's state about who last reached out via DM.
        """
        try:
            channel = message.channel
            payload = {
                "user_id": str(message.author.id),
                "display_name": getattr(message.author, "display_name", None)
                or getattr(message.author, "global_name", None)
                or getattr(message.author, "name", None)
                or str(message.author),
                "channel_id": str(getattr(channel, "id", "")),
                "channel_name": getattr(channel, "name", None) or "dm",
                "is_dm": True,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            update_inastate("last_heard_contact", payload)
        except Exception:
            logger.exception("Failed to record last DM contact in inastate.")

    def _read_outbox_flush_request(self) -> Optional[dict]:
        raw = get_inastate("discord_outbox_flush")
        if not isinstance(raw, dict):
            return None
        status = str(raw.get("status") or "requested").strip().lower() or "requested"
        if status in {"completed", "cancelled"}:
            return None
        try:
            burst = max(1, int(raw.get("burst") or self._outbox_policy.get("flush_burst") or self._outbox_policy.get("max_burst") or 24))
        except Exception:
            burst = max(1, int(self._outbox_policy.get("flush_burst") or self._outbox_policy.get("max_burst") or 24))
        stale_mode = str(raw.get("stale_mode") or self._outbox_policy.get("flush_stale_mode") or "drop").strip().lower() or "drop"
        if stale_mode not in {"drop", "archive"}:
            stale_mode = str(self._outbox_policy.get("flush_stale_mode") or "drop").strip().lower() or "drop"
        normalized = dict(raw)
        normalized["status"] = "active"
        normalized["burst"] = burst
        normalized["stale_mode"] = stale_mode
        normalized.setdefault("requested_at", datetime.now(timezone.utc).isoformat())
        now_iso = datetime.now(timezone.utc).isoformat()
        if status != "active" or raw.get("burst") != burst or raw.get("stale_mode") != stale_mode:
            normalized.setdefault("activated_at", now_iso)
            normalized["updated_at"] = now_iso
            update_inastate("discord_outbox_flush", normalized)
        return normalized

    def _complete_outbox_flush(self, request: Optional[dict], **extra) -> None:
        if not isinstance(request, dict):
            return
        payload = dict(request)
        payload.update(extra)
        payload["status"] = "completed"
        payload["completed_at"] = datetime.now(timezone.utc).isoformat()
        payload["updated_at"] = payload["completed_at"]
        update_inastate("discord_outbox_flush", payload)

    def _mark_outbox_entry_without_archive(self, entry: dict, reason: str, *, status: str = "flushed") -> None:
        entry_id = str(entry.get("id") or entry.get("uuid") or entry.get("created_at") or "")
        logger.info("Marked typed outbox entry %s as %s (%s) without archive", entry_id or "<unknown>", status, reason)
        if entry_id:
            self._log_outbox_history(entry_id, status, reason=reason)

    def _read_typed_outbox(self, flush_request: Optional[dict] = None):
        stats = {
            "pending_count": 0,
            "stale_count": 0,
            "flushed_stale_count": 0,
            "archived_stale_count": 0,
            "more_available": False,
        }
        if not self._typed_outbox_path.exists():
            return [], stats
        self._refresh_outbox_history()
        entries = []
        max_batch = int((flush_request or {}).get("burst") or self._outbox_policy.get("max_burst") or 0)
        max_age_minutes = float(self._outbox_policy.get("max_age_minutes") or 0.0)
        expiry_cutoff = (
            datetime.now(timezone.utc) - timedelta(minutes=max_age_minutes) if max_age_minutes > 0 else None
        )
        stale_mode = str((flush_request or {}).get("stale_mode") or self._outbox_policy.get("flush_stale_mode") or "drop").strip().lower() or "drop"
        if stale_mode not in {"drop", "archive"}:
            stale_mode = "drop"
        try:
            with self._typed_outbox_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except Exception:
                        logger.exception("Failed to parse typed outbox line: %s", line[:120])
                        continue
                    entry_id = str(
                        entry.get("id") or entry.get("uuid") or entry.get("created_at") or len(self._typed_outbox_seen)
                    )
                    if entry_id in self._typed_outbox_seen:
                        continue
                    entry["id"] = entry_id
                    if expiry_cutoff and self._entry_is_stale(entry, expiry_cutoff):
                        stats["stale_count"] += 1
                        if flush_request and stale_mode == "drop":
                            self._mark_outbox_entry_without_archive(entry, "flush_stale", status="flushed")
                            stats["flushed_stale_count"] += 1
                        else:
                            # Defer archive to avoid blocking the async loop
                            if "_deferred_archives" not in stats:
                                stats["_deferred_archives"] = []
                            stats["_deferred_archives"].append((entry, "stale_buffer"))
                            stats["archived_stale_count"] += 1
                        continue
                    self._typed_outbox_seen.add(entry_id)
                    entries.append(entry)
                    stats["pending_count"] = len(entries)
                    if max_batch and len(entries) >= max_batch:
                        stats["more_available"] = True
                        break
        except Exception:
            logger.exception("Failed to read typed outbox at %s", self._typed_outbox_path)

        return entries, stats

    def _load_outbox_history(self) -> None:
        try:
            if self._outbox_policy.get("history_compact_on_start"):
                result = compact_jsonl_tail(
                    self._typed_outbox_history_path,
                    max_bytes=self._outbox_policy["history_compact_bytes"],
                    keep_lines=self._outbox_policy["history_keep_lines"],
                    tail_bytes=self._outbox_policy["history_tail_bytes"],
                )
                if result.get("compacted"):
                    logger.info("Compacted Discord outbox history from %d to %d bytes", result["old_bytes"], result["new_bytes"])
            self._typed_outbox_seen.clear()
            entries = tail_jsonl_entries(
                self._typed_outbox_history_path,
                max_lines=self._outbox_policy["history_seen_limit"],
                max_tail_bytes=self._outbox_policy["history_tail_bytes"],
            )
            self._typed_outbox_seen.update(
                entry.get("id") or entry.get("entry_id") for entry in entries
                if entry.get("id") or entry.get("entry_id")
            )
            self._typed_outbox_history_offset = (
                self._typed_outbox_history_path.stat().st_size
                if self._typed_outbox_history_path.exists() else 0
            )
        except Exception:
            logger.exception("Failed to load bounded typed outbox history from %s", self._typed_outbox_history_path)
            self._typed_outbox_history_offset = 0

    def _refresh_outbox_history(self) -> None:
        if not self._typed_outbox_history_path.exists():
            self._typed_outbox_history_offset = 0
            return
        try:
            size = self._typed_outbox_history_path.stat().st_size
            if size < self._typed_outbox_history_offset:
                self._load_outbox_history()
                return
            with self._typed_outbox_history_path.open("r", encoding="utf-8") as fh:
                fh.seek(self._typed_outbox_history_offset)
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except Exception:
                        continue
                    entry_id = str(entry.get("id") or entry.get("entry_id") or "")
                    if entry_id:
                        self._typed_outbox_seen.add(entry_id)
                self._typed_outbox_history_offset = fh.tell()
        except Exception:
            logger.exception("Failed to refresh typed outbox history from %s", self._typed_outbox_history_path)

    def _log_outbox_history(self, entry_id: str, status: str, *, reason: Optional[str] = None) -> None:
        if not entry_id:
            return
        payload = {
            "id": str(entry_id),
            "status": status,
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self._typed_outbox_history_path.parent.mkdir(parents=True, exist_ok=True)
            with self._typed_outbox_history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            logger.exception("Failed to append typed outbox history for entry %s", entry_id)
        else:
            try:
                record_configured_event(
                    child=get_current_child(), channel="typed", event_type="history",
                    payload=payload, typed_path=self._typed_outbox_path,
                )
            except Exception:
                logger.exception("Typed outbox SQLite compatibility write failed for %s", entry_id)
        self._typed_outbox_seen.add(entry_id)

    def _entry_timestamp(self, entry: dict) -> Optional[datetime]:
        created_at = entry.get("created_at")
        if not created_at:
            return None
        try:
            stamp = datetime.fromisoformat(created_at)
        except Exception:
            return None
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp

    def _entry_is_stale(self, entry: dict, cutoff: datetime) -> bool:
        stamp = self._entry_timestamp(entry)
        if not stamp:
            return False
        return stamp < cutoff

    def _archive_outbox_entry(self, entry: dict, reason: str) -> None:
        entry_id = str(entry.get("id") or entry.get("uuid") or entry.get("created_at") or "")
        archived = {
            **entry,
            "archive_reason": reason,
            # Expiry ends an attempted delivery, not the thought behind it.
            # Keep that distinction explicit so recall can treat this as
            # prospective communication instead of an ordinary past episode.
            "communication_state": "unfinished",
            "delivery_state": "not_delivered",
            "archived_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self._typed_archive_path.parent.mkdir(parents=True, exist_ok=True)
            with self._typed_archive_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(archived, ensure_ascii=False) + "\n")
            logger.info("Archived typed outbox entry %s (%s)", entry_id or "<unknown>", reason)
        except Exception:
            logger.exception("Failed to archive typed outbox entry %s", entry_id or "<unknown>")
        else:
            try:
                record_configured_event(
                    child=get_current_child(), channel="typed", event_type="archived",
                    payload=archived, typed_path=self._typed_outbox_path,
                )
            except Exception:
                logger.exception("Typed archive SQLite compatibility write failed for %s", entry_id or "<unknown>")
        if entry.get("text"):
            try:
                self.history_bridge.log_conversation_turn(
                    entry.get("text", ""),
                    speaker=INA_INSTANCE_NAME,
                    tags=["typed_outbox", "archive", reason],
                    entity_links=[
                        {
                            "type": "typed_outbox_entry",
                            "id": entry_id or entry.get("id") or "",
                            "target": entry.get("target"),
                            "status": "archived",
                            "reason": reason,
                            "communication_state": "unfinished",
                            "delivery_state": "not_delivered",
                        }
                    ],
                    timestamp=entry.get("created_at") or archived["archived_at"],
                )
            except Exception:
                logger.exception("Failed to log archived outbox entry %s to history bridge", entry_id or "<unknown>")
        if entry_id:
            self._log_outbox_history(entry_id, "archived", reason=reason)

    async def _process_deferred_archives(self, deferred_archives: list) -> None:
        """Process deferred archive operations in a thread to avoid blocking the event loop."""
        if not deferred_archives:
            return
        
        loop = asyncio.get_event_loop()
        for entry, reason in deferred_archives:
            try:
                # Run the blocking archive operation in a thread pool
                await loop.run_in_executor(None, lambda e=entry, r=reason: self._archive_outbox_entry(e, r))
            except Exception:
                logger.exception("Failed to process deferred archive for entry %s", entry.get("id", "<unknown>"))

    async def _pace_discord_send(self) -> None:
        interval = _coerce_nonnegative_float(
            self._outbox_policy.get("min_send_interval_seconds"),
            DEFAULT_DISCORD_SEND_INTERVAL_SECONDS,
        )
        async with self._discord_send_lock:
            now = time.monotonic()
            wait_for = self._next_discord_send_at - now
            if wait_for > 0:
                await asyncio.sleep(wait_for)
            self._next_discord_send_at = time.monotonic() + interval

    async def send_discord_message(
        self,
        destination,
        text: str,
        *,
        file_factory=None,
        reason: str = "message",
        reply_to_message_id: Optional[str] = None,
    ) -> bool:
        """
        Send a Discord message with local pacing and 429-aware retries.

        py-cord already handles ordinary route buckets internally. This wrapper
        adds a small app-level gate for our outbox flushes and honors retry
        headers if Discord still returns a 429 or transient server error.

        The caller's full text remains one outbox/history expression. Splitting
        here represents Discord's transport limit and does not feed a shorter
        version back into Ina's language or memory state.
        """
        retries = _coerce_positive_int(
            self._outbox_policy.get("max_send_retries"),
            DEFAULT_DISCORD_SEND_RETRIES,
        )
        padding = _coerce_nonnegative_float(
            self._outbox_policy.get("rate_limit_padding_seconds"),
            DEFAULT_DISCORD_RATE_LIMIT_PADDING_SECONDS,
        )
        attempts = retries + 1
        chunks = split_discord_message(text)
        reply_reference = None
        get_partial_message = getattr(destination, "get_partial_message", None)
        if reply_to_message_id and callable(get_partial_message):
            try:
                partial_message = get_partial_message(int(reply_to_message_id))
                to_reference = getattr(partial_message, "to_reference", None)
                if callable(to_reference):
                    try:
                        reply_reference = to_reference(fail_if_not_exists=False)
                    except TypeError:
                        reply_reference = to_reference()
                else:
                    reply_reference = partial_message
            except (TypeError, ValueError):
                logger.warning(
                    "Invalid Discord reply target for %s: %r; sending normally.",
                    reason,
                    reply_to_message_id,
                )
        for chunk_index, chunk in enumerate(chunks):
            sent_chunk = False
            for attempt in range(1, attempts + 1):
                file = None
                try:
                    await self._pace_discord_send()
                    file = file_factory() if file_factory and chunk_index == 0 else None
                    send_kwargs = {"file": file}
                    if reply_reference is not None and chunk_index == 0:
                        send_kwargs["reference"] = reply_reference
                        send_kwargs["mention_author"] = False
                    await destination.send(chunk, **send_kwargs)
                    sent_chunk = True
                    break
                except discord.HTTPException as exc:
                    status = getattr(exc, "status", None)
                    retry_after = _discord_retry_after(exc)
                    retryable = status == 429 or (isinstance(status, int) and 500 <= status < 600)
                    if not retryable or attempt >= attempts:
                        logger.exception(
                            "Discord send failed for %s chunk %s/%s after %s/%s attempts (status=%s).",
                            reason,
                            chunk_index + 1,
                            len(chunks),
                            attempt,
                            attempts,
                            status,
                        )
                        return False
                    delay = (retry_after if retry_after is not None else min(2 ** attempt, 30.0)) + padding
                    logger.warning(
                        "Discord send for %s chunk %s/%s hit status %s; retrying in %.2fs (attempt %s/%s).",
                        reason,
                        chunk_index + 1,
                        len(chunks),
                        status,
                        delay,
                        attempt,
                        attempts,
                    )
                    await asyncio.sleep(delay)
                except Exception:
                    logger.exception("Discord send failed for %s chunk %s/%s.", reason, chunk_index + 1, len(chunks))
                    return False
                finally:
                    if file is not None:
                        try:
                            file.close()
                        except Exception:
                            pass
            if not sent_chunk:
                return False
        if len(chunks) > 1:
            logger.info(
                "Delivered full %s-character expression as %s Discord transport chunks (%s).",
                len(text),
                len(chunks),
                reason,
            )
        return True

    def _entry_wants_voice_playback(self, entry: dict, attachment_path: Optional[str]) -> bool:
        if not _attachment_path_is_audio(attachment_path):
            return False
        cfg = get_discord_config()
        if cfg.get("voice_playback_enabled") is False:
            return False
        metadata = entry.get("metadata") if isinstance(entry, dict) else None
        metadata = metadata if isinstance(metadata, dict) else {}
        if metadata.get("voice_target") or metadata.get("delivery") == "discord_voice":
            return True
        if cfg.get("prefer_voice_for_sounds") and metadata.get("source") in {
            "symbol_sequence",
            "word_hint",
            "early_comm",
        }:
            return True
        return bool(cfg.get("voice_play_all_audio_attachments", False))

    async def _maybe_play_voice_attachment(self, entry: dict, attachment_path: Optional[str]) -> bool:
        if not self._entry_wants_voice_playback(entry, attachment_path):
            return False
        path = Path(str(attachment_path))
        output_base = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "entry_id": entry.get("id"),
            "attachment_path": str(path),
        }
        update_inastate("discord_voice_output", {**output_base, "status": "requested"})
        if not path.exists() or not path.is_file():
            logger.warning("Voice attachment missing for entry %s: %s", entry.get("id"), attachment_path)
            update_inastate("discord_voice_output", {**output_base, "status": "failed", "reason": "attachment_missing"})
            return False

        ffmpeg_audio = getattr(discord, "FFmpegPCMAudio", None)
        if ffmpeg_audio is None:
            logger.warning("Discord FFmpegPCMAudio unavailable; cannot play %s into voice.", path)
            update_inastate("discord_voice_output", {**output_base, "status": "failed", "reason": "ffmpeg_audio_unavailable"})
            return False

        if self.voice_channel is None:
            _text_channel, self.voice_channel = resolve_configured_channels(self)
        if self.voice_channel is None:
            logger.warning("No configured voice channel available for voice attachment %s.", path)
            update_inastate("discord_voice_output", {**output_base, "status": "failed", "reason": "voice_channel_unavailable"})
            return False

        cfg = get_discord_config()
        timeout = _coerce_nonnegative_float(cfg.get("voice_playback_timeout_seconds"), 120.0) or 120.0
        async with self._voice_playback_lock:
            invitation_sent = False
            empty_room_join = False
            try:
                already_connected = bool(self.voice_client and self.voice_client.is_connected())
                if not already_connected:
                    metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
                    urge_level = _coerce_nonnegative_float(metadata.get("urge_to_voice"), 0.0)
                    members = list(getattr(self.voice_channel, "members", []))
                    trusted_present = any(
                        not getattr(member, "bot", False) and getattr(member, "id", None) == SAKURA_USER_ID
                        for member in members
                    )
                    if not trusted_present:
                        def trusted_members():
                            entries = load_social_map(config=load_root_config())
                            return any(
                                not getattr(member, "bot", False) and (
                                    is_owner_friend(getattr(member, "id", None), social_map=entries)
                                    or is_high_trust(getattr(member, "id", None), social_map=entries)
                                ) for member in members
                            )
                        trusted_present = await self._storage_call(trusted_members, default=False)
                    human_present = any(
                        not getattr(member, "bot", False)
                        for member in getattr(self.voice_channel, "members", [])
                    )
                    decision = autonomous_voice_join_decision(
                        cfg,
                        urge_level=urge_level,
                        channel_id=getattr(self.voice_channel, "id", None),
                        trusted_member_present=trusted_present,
                        human_member_present=human_present,
                        now=time.time(),
                        last_join_at=self._last_autonomous_voice_join_at,
                    )
                    if not decision["allowed"]:
                        logger.info("Autonomous Discord voice entry declined: %s", decision)
                        update_inastate("discord_voice_output", {
                            **output_base, "status": "quiet", "reason": decision["reason"],
                            "decision": decision,
                        })
                        return False
                    log_to_statusbox(
                        f"[DiscordVoice] Urge-led join allowed for {self.voice_channel.name}: "
                        f"{decision['reason']} (urge={urge_level:.2f})."
                    )
                    self._last_autonomous_voice_join_at = time.time()
                    self._autonomous_voice_session = True
                    empty_room_join = decision["reason"] == "high_urge_empty_room_invitation"
                    update_inastate("last_discord_voice_entry", {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "channel_id": str(getattr(self.voice_channel, "id", "")),
                        "urge_level": urge_level,
                        "reason": decision["reason"],
                    })
                policy = cfg.get("autonomous_voice_join") or {}
                invite_expected = empty_room_join and policy.get("invite_when_empty", True)
                remain_connected = not policy.get("leave_after_playback", True) or invite_expected
                voice_client = await self.ensure_voice_connected(
                    self.voice_channel,
                    capture=(
                        already_connected and not self._autonomous_voice_session
                    ) or (self._autonomous_voice_session and remain_connected),
                )
                if empty_room_join:
                    invitation_sent = await self._invite_someone_to_empty_voice(cfg)
                while voice_client.is_playing() or voice_client.is_paused():
                    await asyncio.sleep(0.25)

                loop = asyncio.get_running_loop()
                done = loop.create_future()

                def _after_playback(error):
                    def _finish():
                        if not done.done():
                            done.set_result(error)

                    loop.call_soon_threadsafe(_finish)

                source = ffmpeg_audio(str(path), before_options="-nostdin", options="-vn")
                speaking_signalled = await self._set_discord_speaking(True, reason="voice_attachment")
                update_inastate("discord_voice_output", {
                    **output_base, "status": "playing",
                    "channel_id": str(getattr(self.voice_channel, "id", "")) or None,
                    "speaking_indicator": "signalled" if speaking_signalled else "unavailable",
                })
                voice_client.play(source, after=_after_playback)
                error = await asyncio.wait_for(done, timeout=timeout)
                if error:
                    logger.warning("Voice playback failed for %s: %s", path, error)
                    update_inastate("discord_voice_output", {
                        **output_base, "status": "failed", "reason": "playback_callback_error",
                        "error": type(error).__name__,
                    })
                    return False
                logger.info("Played Discord voice attachment %s for entry %s.", path, entry.get("id"))
                update_inastate("discord_voice_output", {
                    **output_base, "status": "played",
                    "channel_id": str(getattr(self.voice_channel, "id", "")) or None,
                })
                return True
            except asyncio.TimeoutError:
                logger.warning("Timed out playing Discord voice attachment %s.", path)
                update_inastate("discord_voice_output", {**output_base, "status": "failed", "reason": "playback_timeout"})
                try:
                    if self.voice_client and self.voice_client.is_playing():
                        self.voice_client.stop()
                except Exception:
                    pass
            except Exception:
                logger.exception("Failed to play Discord voice attachment %s.", path)
                update_inastate("discord_voice_output", {**output_base, "status": "failed", "reason": "playback_exception"})
            finally:
                await self._set_discord_speaking(False, reason="voice_attachment_finished")
                policy = cfg.get("autonomous_voice_join") or {}
                if (
                    self._autonomous_voice_session
                    and policy.get("leave_after_playback", True)
                    and not invitation_sent
                ):
                    await self._reset_voice_client()
        return False

    async def _set_discord_speaking(self, active: bool, *, reason: str) -> bool:
        """Explicitly publish Ina's speaking state and retain its outcome."""
        voice_client = self.voice_client
        websocket = getattr(voice_client, "ws", None) if voice_client else None
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "active": bool(active),
            "reason": reason,
            "channel_id": str(getattr(self.voice_channel, "id", "")) or None,
        }
        if websocket is None or not hasattr(websocket, "speak"):
            update_inastate("discord_voice_speaking", {**payload, "status": "unavailable"})
            return False
        try:
            state = discord.SpeakingState.voice if active else discord.SpeakingState.none
            await websocket.speak(state)
        except Exception as exc:
            logger.warning("Could not signal Discord speaking=%s: %s", active, exc)
            update_inastate("discord_voice_speaking", {
                **payload, "status": "failed", "error": type(exc).__name__,
            })
            return False
        update_inastate("discord_voice_speaking", {**payload, "status": "signalled"})
        record_voice_cognition(self.child, "speaking_signal", {
            **payload, "status": "signalled",
        })
        return True

    async def _invite_someone_to_empty_voice(self, discord_cfg: dict) -> bool:
        """Send one private, optional invitation selected from trusted evidence."""
        channel = self.voice_channel
        guild = getattr(channel, "guild", None)
        if channel is None or guild is None:
            return False
        guild_members = {
            str(getattr(member, "id", "")) for member in getattr(guild, "members", [])
            if getattr(member, "id", None) and not getattr(member, "bot", False)
        }
        def invitation_context():
            return {
                "last_heard": get_inastate("last_heard_contact") or {},
                "last_invitation": get_inastate("last_discord_voice_invitation"),
                "contacts": get_high_trust_contacts(config=load_root_config(), min_level="high", limit=16),
            }
        snapshot = await self._storage_call(invitation_context)
        if snapshot is None:
            # Missing cooldown evidence must never be treated as "no prior DM".
            return False
        last_heard = snapshot["last_heard"]
        decision = select_voice_invitation_candidate(
            discord_cfg,
            contacts=snapshot["contacts"],
            owner_user_id=SAKURA_USER_ID,
            guild_member_ids=guild_members,
            last_heard_user_id=last_heard.get("user_id") if isinstance(last_heard, dict) else None,
            last_invitation=snapshot["last_invitation"],
            now=time.time(),
        )
        if not decision.get("selected"):
            record_voice_cognition(self.child, "invitation_decision", decision)
            return False
        candidate = decision["candidate"]
        user_id = int(candidate["user_id"])
        member = getattr(guild, "get_member", lambda _user_id: None)(user_id)
        recipient = member or self.get_user(user_id)
        if recipient is None or not hasattr(recipient, "send"):
            failure = {**decision, "selected": False, "reason": "recipient_not_cached"}
            record_voice_cognition(self.child, "invitation_decision", failure)
            return False
        channel_label = str(
            getattr(channel, "mention", None) or f"#{getattr(channel, 'name', 'voice')}"
        )
        try:
            await recipient.send(
                f"Ina joined {channel_label} and would like some company, if you feel like joining her."
            )
        except Exception as exc:
            logger.warning("Discord voice invitation to %s failed: %s", user_id, exc)
            log_to_statusbox(f"[DiscordVoice] Invitation failed: {type(exc).__name__}.")
            record_voice_cognition(self.child, "invitation_delivery", {
                **decision, "status": "failed", "error": type(exc).__name__,
            })
            return False
        invitation = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_id": str(user_id),
            "display_name": candidate["display_name"],
            "channel_id": str(getattr(channel, "id", "")),
            "channel_name": str(getattr(channel, "name", "")),
            "selection_reason": decision["reason"],
            "status": "sent",
        }
        update_inastate("last_discord_voice_invitation", invitation)
        record_voice_cognition(self.child, "invitation_delivery", invitation)
        logger.info("Ina invited %s to join Discord voice (%s).", user_id, decision["reason"])
        return True

    async def _edit_own_discord_message(self, destination, message_id: object, text: str) -> bool:
        """Edit one verified Ina-authored message; never expose arbitrary edits."""
        fetch_message = getattr(destination, "fetch_message", None)
        if not callable(fetch_message) or not message_id or self.user is None:
            return False
        try:
            message = await fetch_message(int(message_id))
            author = getattr(message, "author", None)
            if author is None or str(getattr(author, "id", "")) != str(self.user.id):
                logger.warning("Refusing to edit Discord message %s not authored by Ina.", message_id)
                return False
            await message.edit(content=str(text))
            return True
        except (TypeError, ValueError):
            logger.warning("Invalid Discord edit target: %r", message_id)
            return False
        except Exception:
            logger.exception("Failed to edit Ina's Discord message %s", message_id)
            return False

    async def _deliver_typed_outbox_entry(self, entry: dict) -> bool:
        text = entry.get("text")
        allow_empty = bool(entry.get("allow_empty"))
        attachment_path = entry.get("attachment_path")

        def _build_file():
            if not attachment_path:
                return None
            try:
                path = Path(attachment_path)
                if not path.exists() or not path.is_file():
                    logger.debug("Attachment path missing for entry %s: %s", entry.get("id"), attachment_path)
                    return None
                return discord.File(str(path), filename=path.name)
            except Exception:
                logger.exception("Failed to prepare attachment for entry %s", entry.get("id"))
                return None

        if text is None:
            if not allow_empty and not attachment_path:
                return False
            text = ""
        text_str = str(text)
        if not text_str.strip() and not allow_empty and not attachment_path:
            logger.debug("Skipping empty typed outbox entry %s", entry.get("id"))
            return False

        target = entry.get("target") or "owner_dm"
        channel_id = entry.get("channel_id")
        target_user_id = entry.get("user_id")
        sent = False
        voice_played = await self._maybe_play_voice_attachment(entry, attachment_path)
        action = str(entry.get("action") or "send").strip().lower()
        if action == "edit":
            if attachment_path or not channel_id or not entry.get("message_id"):
                logger.warning("Refusing incomplete or attachment-bearing Discord edit entry %s", entry.get("id"))
                return False
            try:
                channel = self.get_channel(int(channel_id)) or await self.fetch_channel(int(channel_id))
                sent = bool(channel) and await self._edit_own_discord_message(
                    channel, entry.get("message_id"), text_str,
                )
            except Exception:
                logger.exception("Failed to resolve Discord edit destination for entry %s", entry.get("id"))
                return False

        async def _send_dm(user_id: int) -> bool:
            try:
                user = self.get_user(user_id) or await self.fetch_user(user_id)
                if not user:
                    return False
                return await self.send_discord_message(
                    user,
                    text_str,
                    file_factory=_build_file if attachment_path else None,
                    reason=f"typed_outbox:{entry.get('id')}:dm",
                )
            except Exception:
                logger.exception("Failed to DM user %s for typed outbox entry %s", user_id, entry.get("id"))
                return False

        if target_user_id:
            try:
                uid = int(target_user_id)
                _friend, high_trust = await self._social_flags(uid)
                if uid == SAKURA_USER_ID or high_trust:
                    sent = await _send_dm(uid)
                else:
                    logger.info(
                        "Typed outbox entry %s targets user %s without high trust; skipping.",
                        entry.get("id"),
                        target_user_id,
                    )
            except Exception:
                logger.exception("Invalid user_id on typed outbox entry %s: %s", entry.get("id"), target_user_id)

        if not sent and target == "owner_dm":
            sent = await _send_dm(SAKURA_USER_ID)

        if not sent and target in {"trusted_dm", "high_trust_dm"}:
            contacts = await self._storage_call(get_high_trust_contacts, limit=1, default=[])
            if contacts:
                try:
                    uid = int(contacts[0].get("user_id"))
                    sent = await _send_dm(uid)
                except Exception:
                    logger.exception("Failed to DM high-trust contact for entry %s", entry.get("id"))

        if not sent and channel_id:
            try:
                channel = self.get_channel(int(channel_id)) or await self.fetch_channel(int(channel_id))
                if channel:
                    sent = await self.send_discord_message(
                        channel,
                        text_str,
                        file_factory=_build_file if attachment_path else None,
                        reason=f"typed_outbox:{entry.get('id')}:channel",
                    )
            except Exception:
                logger.exception(
                    "Failed to send typed outbox entry %s to channel %s", entry.get("id"), channel_id
                )

        if not sent and target == "text_channel" and self.text_channel:
            try:
                sent = await self.send_discord_message(
                    self.text_channel,
                    text_str,
                    file_factory=_build_file if attachment_path else None,
                    reason=f"typed_outbox:{entry.get('id')}:configured_text",
                )
            except Exception:
                logger.exception(
                    "Failed to send typed outbox entry %s to configured text channel", entry.get("id")
                )

        if sent or voice_played:
            logger.info(
                "Delivered typed outbox entry %s (target=%s, voice_played=%s, meta=%s)",
                entry.get("id"),
                target,
                voice_played,
                entry.get("metadata"),
            )
            entry_id = entry.get("id")
            if entry_id:
                self._log_outbox_history(str(entry_id), "edited" if action == "edit" else "sent")
        else:
            logger.warning("Unable to deliver typed outbox entry %s; no usable target.", entry.get("id"))
        return sent or voice_played

    async def _watch_io_pressure(self):
        """Measure gateway-loop stalls and ask managed batch I/O to yield."""
        interval = 2.0
        expected = asyncio.get_running_loop().time() + interval
        while not self.is_closed():
            await asyncio.sleep(interval)
            now = asyncio.get_running_loop().time()
            lag = max(0.0, now - expected)
            expected = now + interval
            policy = load_root_config().get("io_pressure", {})
            signal = pressure_signal("discord", lag, policy=policy)
            await asyncio.to_thread(update_inastate, "io_pressure", signal)

    async def _watch_typed_outbox(self):
        while not self.is_closed():
            flush_request = None
            sleep_sec = 3
            try:
                # Dispatch a queued choice through the existing transport loop;
                # elapsed time alone never creates a reading decision.
                await self._consume_history_exploration_choice()
                # Both helpers below perform synchronous disk I/O. In
                # particular, an outbox flush may wait on inastate.lock, which
                # is also used by the memory graph. Keep all of it off the
                # gateway event loop so Discord heartbeats remain responsive
                # during sustained storage contention.
                flush_request = await asyncio.to_thread(
                    self._read_outbox_flush_request
                )
                if flush_request:
                    sleep_sec = 1
                pending, stats = await asyncio.to_thread(
                    self._read_typed_outbox,
                    flush_request=flush_request,
                )
                # Process deferred archives asynchronously
                deferred = stats.pop("_deferred_archives", [])
                if deferred:
                    await self._process_deferred_archives(deferred)
                delivered = 0
                for entry in pending:
                    if await self._deliver_typed_outbox_entry(entry):
                        delivered += 1
                if flush_request:
                    now_iso = datetime.now(timezone.utc).isoformat()
                    if stats.get("more_available"):
                        payload = dict(flush_request)
                        payload.update(
                            {
                                "status": "active",
                                "updated_at": now_iso,
                                "last_polled_at": now_iso,
                                "last_batch_size": len(pending),
                                "last_delivered_count": delivered,
                                "last_stale_count": stats.get("stale_count", 0),
                                "last_flushed_stale_count": stats.get("flushed_stale_count", 0),
                                "last_archived_stale_count": stats.get("archived_stale_count", 0),
                            }
                        )
                        await asyncio.to_thread(
                            update_inastate,
                            "discord_outbox_flush",
                            payload,
                        )
                    else:
                        await asyncio.to_thread(
                            self._complete_outbox_flush,
                            flush_request,
                            last_polled_at=now_iso,
                            last_batch_size=len(pending),
                            delivered_count=delivered,
                            stale_count=stats.get("stale_count", 0),
                            flushed_stale_count=stats.get("flushed_stale_count", 0),
                            archived_stale_count=stats.get("archived_stale_count", 0),
                        )
            except Exception:
                logger.exception("Typed outbox dispatch loop failed.")
            await asyncio.sleep(sleep_sec)

    async def _note_language_review_stimulus(self, message: discord.Message) -> None:
        """Raise review pressure from meaningful new conversation evidence."""
        policy = get_language_review_policy()
        if not policy["enabled"] or not (message.content or "").strip():
            return
        raw = await asyncio.to_thread(get_inastate, "discord_language_review")
        state = dict(raw) if isinstance(raw, dict) else {}
        try:
            pending = max(0, int(state.get("pending_messages", 0) or 0)) + 1
        except (TypeError, ValueError):
            pending = 1
        threshold = policy["pressure_messages"]
        live_ids = [
            str(message_id)
            for message_id in state.get("live_vocab_message_ids", [])
            if message_id
        ] if isinstance(state.get("live_vocab_message_ids"), list) else []
        message_id = str(message.id)
        if message_id not in live_ids:
            live_ids.append(message_id)
        live_ids = live_ids[-(policy["history_limit"] * 2):]
        state.update(
            {
                "pending_messages": pending,
                "live_vocab_message_ids": live_ids,
                "pressure": round(min(1.0, pending / threshold), 3),
                "threshold_messages": threshold,
                "last_stimulus_at": datetime.now(timezone.utc).isoformat(),
                "last_message_id": str(message.id),
                "status": "ready" if pending >= threshold else "accumulating",
            }
        )
        await asyncio.to_thread(update_inastate, "discord_language_review", state)
        if pending >= threshold:
            await self._start_language_review_if_ready()

    async def _start_language_review_if_ready(self) -> bool:
        """Start one review only when evidence pressure crosses its threshold."""
        policy = get_language_review_policy()
        if not policy["enabled"]:
            return False
        access = await self._storage_call(load_access_policy, load_root_config(), default=None)
        if not access or not access["available"] or (access["enabled"] and access.get("choice_only", True)):
            return False
        if self._language_review_task and not self._language_review_task.done():
            return False

        raw = await asyncio.to_thread(get_inastate, "discord_language_review")
        state = dict(raw) if isinstance(raw, dict) else {}
        try:
            pending = max(0, int(state.get("pending_messages", 0) or 0))
        except (TypeError, ValueError):
            pending = 0
        if pending < policy["pressure_messages"]:
            return False
        now = time.time()
        last_review = float(state.get("last_review_epoch", 0.0) or 0.0)
        if last_review and now - last_review < policy["cooldown_seconds"]:
            state["status"] = "cooldown"
            await asyncio.to_thread(update_inastate, "discord_language_review", state)
            return False

        self._language_review_task = asyncio.create_task(self._run_language_review())
        return True

    async def _run_language_review(self, *, force: bool = False) -> dict:
        """Run one bounded history and mapping review pass."""
        current = asyncio.current_task()
        if (
            self._language_review_task
            and not self._language_review_task.done()
            and self._language_review_task is not current
        ):
            return {"status": "already_running", "new_messages": 0, "alignments": 0}

        policy = get_language_review_policy()
        raw = await asyncio.to_thread(get_inastate, "discord_language_review")
        state = dict(raw) if isinstance(raw, dict) else {}
        try:
            starting_pending = max(0, int(state.get("pending_messages", 0) or 0))
        except (TypeError, ValueError):
            starting_pending = 0
        state.update(
            {
                "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        await asyncio.to_thread(update_inastate, "discord_language_review", state)
        try:
            result = await self._ingest_message_history(
                limit=policy["history_limit"],
                mapping_batch=policy["mapping_batch"],
                revisit_mappings=policy["revisit_mappings"],
                force_history=force,
            )
        except Exception as exc:
            logger.exception("Discord language review failed.")
            failed_raw = await asyncio.to_thread(get_inastate, "discord_language_review")
            failed = dict(failed_raw) if isinstance(failed_raw, dict) else state
            failed.update(
                {
                    "status": "failed",
                    "last_error": type(exc).__name__,
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            await asyncio.to_thread(update_inastate, "discord_language_review", failed)
            return {"status": "failed", "new_messages": 0, "alignments": 0}

        latest_raw = await asyncio.to_thread(get_inastate, "discord_language_review")
        latest = dict(latest_raw) if isinstance(latest_raw, dict) else state
        if str(result.get("status", "")).startswith("deferred"):
            latest["status"] = result["status"]
        else:
            now = time.time()
            try:
                latest_pending = max(0, int(latest.get("pending_messages", 0) or 0))
            except (TypeError, ValueError):
                latest_pending = starting_pending
            remaining_pending = max(0, latest_pending - starting_pending)
            reviewed_ids = {
                str(message_id)
                for message_id in result.get("reviewed_message_ids", [])
                if message_id
            }
            live_ids = latest.get("live_vocab_message_ids")
            if isinstance(live_ids, list):
                latest["live_vocab_message_ids"] = [
                    str(message_id)
                    for message_id in live_ids
                    if str(message_id) not in reviewed_ids
                ]
            latest.update(
                {
                    "status": "accumulating" if remaining_pending else "complete",
                    "pending_messages": remaining_pending,
                    "pressure": round(
                        min(1.0, remaining_pending / policy["pressure_messages"]), 3
                    ),
                    "last_review_epoch": now,
                    "last_review_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                    "history_cursors": result.get("history_cursors") or latest.get("history_cursors") or {},
                    "last_result": result,
                    "forced": bool(force),
                }
            )
        if "history_channel_position" in result:
            latest["history_channel_position"] = result["history_channel_position"]
        await asyncio.to_thread(update_inastate, "discord_language_review", latest)
        return result

    async def _ingest_message_history(
        self,
        *,
        limit: int = 75,
        mapping_batch: int = 160,
        revisit_mappings: int = 24,
        force_history: bool = False,
    ) -> dict:
        """Review a bounded, deduplicated slice of Discord history."""
        level = get_memory_guard_level()
        if level in {"soft", "hard"}:
            logger.info("Skipping Discord language review due to memory guard (%s).", level)
            return {
                "status": "deferred_memory_pressure",
                "new_messages": 0,
                "alignments": 0,
            }

        raw_state = await asyncio.to_thread(get_inastate, "discord_language_review")
        review_state = dict(raw_state) if isinstance(raw_state, dict) else {}
        access = await asyncio.to_thread(load_access_policy, load_root_config())
        if not access["available"]:
            return {"status": "deferred_consent_policy", "new_messages": 0, "alignments": 0}
        if access["enabled"]:
            return await read_server_history(self, access, review_state, limit=limit, review=review_text_evidence)
        cursors = review_state.get("history_cursors")
        cursors = dict(cursors) if isinstance(cursors, dict) else {}
        next_cursors = dict(cursors)
        live_vocab_ids = {
            str(message_id)
            for message_id in review_state.get("live_vocab_message_ids", [])
            if message_id
        } if isinstance(review_state.get("live_vocab_message_ids"), list) else set()
        reviewed_message_ids = []
        observations = []
        alignments = []
        new_messages = 0
        revisited_messages = 0
        history_diagnostics = {
            "self_authored_messages": 0,
            "human_authored_messages": 0,
            "other_bot_messages": 0,
            "structured_candidates_seen": 0,
            "structured_candidates_nonself": 0,
            "pairing_rejection_counts": {},
        }
        targets = []
        if self.text_channel:
            targets.append(("guild_text", self.text_channel))

        try:
            owner = self.get_user(SAKURA_USER_ID) or await self.fetch_user(SAKURA_USER_ID)
            if owner:
                dm = owner.dm_channel or await owner.create_dm()
                targets.append(("owner_dm", dm))
        except Exception:
            logger.exception("Failed to resolve owner DM channel for history review.")

        for label, channel in targets:
            channel_id = str(channel.id)
            try:
                cursor = int(cursors.get(channel_id, 0) or 0)
            except (TypeError, ValueError):
                cursor = 0
            newest_seen = cursor
            channel_messages = 0
            try:
                history_kwargs = {"limit": limit, "oldest_first": True}
                if cursor and not force_history:
                    history_kwargs["after"] = discord.Object(id=cursor)
                async for msg in channel.history(**history_kwargs):
                    try:
                        message_id = int(msg.id)
                    except (TypeError, ValueError):
                        continue
                    already_reviewed = message_id <= cursor
                    if already_reviewed and not force_history:
                        continue
                    if not already_reviewed:
                        newest_seen = max(newest_seen, message_id)
                    if not metadata_allowed(msg, access):
                        continue
                    content = (msg.content or "").strip()
                    if not content or not text_allowed(content, access):
                        continue
                    is_ina = bool(self.user and msg.author.id == self.user.id)
                    parsed_message = parse_symbolic_history_message(content)
                    extracted = parsed_message["pairs"]
                    for reason, count in parsed_message["rejection_counts"].items():
                        pairing_counts = history_diagnostics["pairing_rejection_counts"]
                        pairing_counts[reason] = int(pairing_counts.get(reason, 0)) + int(count)
                    history_diagnostics[
                        "self_authored_messages" if is_ina else
                        "other_bot_messages" if msg.author.bot else
                        "human_authored_messages"
                    ] += 1
                    history_diagnostics["structured_candidates_seen"] += len(extracted)
                    if extracted and not is_ina:
                        history_diagnostics["structured_candidates_nonself"] += len(extracted)
                    if msg.author.bot and not is_ina and not extracted:
                        continue
                    if content.lower().startswith("/ina "):
                        continue

                    if already_reviewed:
                        revisited_messages += 1
                    else:
                        new_messages += 1
                        channel_messages += 1
                    reviewed_message_ids.append(str(msg.id))
                    is_dm = label == "owner_dm"
                    tags = [
                        "discord",
                        "history",
                        "structured_alignment" if extracted else
                        "ina" if is_ina else "human",
                    ]
                    if is_dm:
                        tags.append("dm")
                    if extracted:
                        alignments.extend(extracted)
                        continue
                    if already_reviewed:
                        continue
                    if is_ina:
                        observations.append({"text": content, "tags": tags})
                        continue

                    if str(msg.id) in live_vocab_ids:
                        continue
                    observations.append({"text": content, "tags": tags})
                    await asyncio.to_thread(
                        self.history_bridge.log_conversation_turn,
                        content,
                        speaker=msg.author.display_name or str(msg.author),
                        tags=tags,
                        entity_links=[
                            {
                                "type": "discord_message",
                                "message_id": str(msg.id),
                                "author_id": str(msg.author.id),
                                "channel_id": channel_id,
                                "is_dm": is_dm,
                            }
                        ],
                        timestamp=msg.created_at.replace(tzinfo=timezone.utc).isoformat(),
                    )
                if newest_seen > cursor:
                    next_cursors[channel_id] = str(newest_seen)
                logger.info(
                    "Reviewed %s new Discord message(s) from %s.",
                    channel_messages,
                    label,
                )
            except Exception:
                logger.exception("Failed to review Discord history for %s", label)

        evidence_result = await asyncio.to_thread(
            review_text_evidence,
            observations,
            alignments,
            child=self.child,
            source="discord_history_review",
        )
        mapping_updated = await asyncio.to_thread(
            build_text_symbol_links,
            self.child,
            mapping_batch=mapping_batch,
            revisit_existing=revisit_mappings,
        )
        rejection_counts = {}
        for rejection in evidence_result.get("alignment_rejections") or []:
            reason = str(rejection.get("reason") or "unknown")
            rejection_counts[reason] = int(rejection_counts.get(reason, 0)) + 1
        return {
            "status": "complete",
            "new_messages": new_messages,
            "revisited_messages": revisited_messages,
            "force_history": bool(force_history),
            "observations": len(observations),
            "alignment_candidates": int(evidence_result.get("alignment_candidates", 0) or 0),
            "accepted_alignment_candidates": int(
                evidence_result.get("accepted_alignment_candidates", 0) or 0
            ),
            "alignments": len(evidence_result.get("pairs") or []),
            "alignment_rejection_counts": rejection_counts,
            "history_diagnostics": history_diagnostics,
            "mapping_updated": bool(mapping_updated),
            "revisited_budget": revisit_mappings,
            "history_cursors": next_cursors,
            "reviewed_message_ids": reviewed_message_ids,
        }

    def _guild_voice_client(self, guild: Optional[discord.Guild]) -> Optional[discord.VoiceClient]:
        if guild is None:
            return None
        for vc in getattr(self, "voice_clients", []):
            try:
                if vc.guild and vc.guild.id == guild.id:
                    return vc
            except Exception:
                continue
        return None

    async def ensure_voice_connected(self, channel: discord.VoiceChannel, *, capture: bool = True) -> discord.VoiceClient:
        """
        Connect or move Ina to the desired voice channel.
        """
        existing = self._guild_voice_client(channel.guild)
        if existing and existing is not self.voice_client:
            self.voice_client = existing

        if self.voice_client and self.voice_client.is_connected():
            if self.voice_client.channel and self.voice_client.channel.id == channel.id:
                if capture:
                    await self._ensure_voice_capture()
                return self.voice_client
            await self.voice_client.move_to(channel)
        else:
            try:
                # Pycord 2.6.1 can consume five invalid-session (4006) failures
                # and return without a usable websocket when reconnect=True.
                # Let our caller discard the poisoned client and make one fresh,
                # observable attempt instead.
                self.voice_client = await channel.connect(reconnect=False)
            except discord.errors.ClientException as exc:
                if "Already connected" in str(exc):
                    logger.info("Discord claims an existing voice session; forcing disconnect before retry.")
                    await self._reset_voice_client()
                    self.voice_client = await channel.connect(reconnect=False)
                else:
                    raise
        self.voice_channel = channel
        if capture:
            await self._ensure_voice_capture()
        return self.voice_client

    async def _ensure_voice_capture(self) -> None:
        """
        Start continuous chunked recording into a pipe/buffer directory if sinks are available.
        """
        if self.voice_receive_backend == "ina":
            self._start_ina_voice_capture()
            return
        if sinks is None:
            logger.warning("discord.sinks not available; voice capture disabled.")
            return
        if not self.voice_client or not self.voice_client.is_connected():
            return
        if not hasattr(self.voice_client, "start_recording"):
            logger.warning(
                "Discord client missing start_recording; install py-cord[voice] to enable voice capture support."
            )
            return
        if self._recording_active:
            return
        self._start_recording_segment()

    def _start_ina_voice_capture(self) -> None:
        if not self.voice_client or not self.voice_client.is_connected() or self._recording_active:
            return
        try:
            receiver = InaDiscordVoiceReceiver(
                self.voice_client,
                max_speakers=self.voice_receive_max_speakers,
                max_pcm_bytes_per_speaker=self.voice_receive_max_pcm_bytes_per_speaker,
                reorder_packets=self.voice_receive_reorder_packets,
            )
            receiver.start()
        except Exception as exc:
            logger.exception("Failed to start Ina-owned Discord voice receiver.")
            log_to_statusbox(f"[DiscordVoice] Ina receive backend failed to start: {exc}")
            update_inastate("discord_voice_receive_health", {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "backend": "ina_v1", "running": False, "last_error": type(exc).__name__,
            })
            return
        self._ina_voice_receiver = receiver
        self._recording_active = True
        self._capture_generation += 1
        generation = self._capture_generation
        log_to_statusbox("[DiscordVoice] Ina receive backend started.")
        self._ina_capture_timer = self.loop.call_later(
            self.voice_chunk_seconds, self._snapshot_ina_voice_capture, generation,
        )

    def _snapshot_ina_voice_capture(self, generation: int) -> None:
        self._ina_capture_timer = None
        receiver = self._ina_voice_receiver
        if generation != self._capture_generation or receiver is None:
            return
        snapshot = receiver.snapshot()
        self.loop.create_task(self._after_ina_voice_snapshot(snapshot, generation))

    async def _after_ina_voice_snapshot(self, snapshot, generation: int) -> None:
        if generation != self._capture_generation or self._ina_voice_receiver is None:
            return
        update_inastate("discord_voice_receive_health", {
            "timestamp": datetime.now(timezone.utc).isoformat(), **snapshot.metrics,
        })
        record_voice_cognition(self.child, "receive_snapshot", {
            **snapshot.metrics,
            "attributed_audio_sources": len(snapshot.audio_data),
        })
        if snapshot.audio_data:
            await self._persist_audio_segment(snapshot)
        if (
            generation == self._capture_generation
            and self.voice_client and self.voice_client.is_connected()
            and self._ina_voice_receiver is not None
        ):
            self._ina_capture_timer = self.loop.call_later(
                self.voice_chunk_seconds, self._snapshot_ina_voice_capture, generation,
            )

    def _start_recording_segment(self):
        if sinks is None or not self.voice_client:
            return
        if self._recording_active:
            return
        is_recording = getattr(self.voice_client, "is_recording", None)
        if callable(is_recording) and is_recording():
            self._schedule_capture_restart(0.5)
            return
        try:
            sink = _create_voice_capture_sink(sinks, self.voice_client)
        except Exception:
            logger.exception("Failed to create voice sink; voice capture disabled.")
            return
        self._capture_generation += 1
        generation = self._capture_generation
        self._active_sink = sink
        self._recording_active = True

        def _record_complete(error=None):
            # Pycord 2.8 changed AfterCallback from (sink, *args) to
            # (error). Keep Ina's capture lifecycle independent of that API:
            # the sink belongs to this segment and is closed over explicitly.
            self.loop.call_soon_threadsafe(
                self._on_record_complete, sink, generation, error,
            )

        try:
            self.voice_client.start_recording(sink, _record_complete)
        except Exception:
            self._recording_active = False
            logger.exception("Failed to start voice recording sink.")
            log_to_statusbox("[DiscordVoice] Joined voice, but capture failed to start.")
            return
        log_to_statusbox("[DiscordVoice] Voice capture started.")
        loop = self.loop
        loop.call_later(
            self.voice_chunk_seconds,
            self._stop_recording_segment,
            generation,
        )

    def _stop_recording_segment(self, generation=None):
        if generation is not None and generation != self._capture_generation:
            return
        if not self.voice_client or not self._recording_active:
            return
        try:
            self.voice_client.stop_recording()
        except Exception:
            logger.exception("Failed to stop recording sink.")
            self._recording_active = False

    def _schedule_capture_restart(self, delay=0.35):
        if self._capture_restart_handle is not None:
            try:
                self._capture_restart_handle.cancel()
            except Exception:
                pass
        self._capture_restart_handle = self.loop.call_later(
            max(0.1, float(delay)), self._restart_capture_if_connected,
        )

    def _restart_capture_if_connected(self):
        self._capture_restart_handle = None
        if self.voice_client and self.voice_client.is_connected() and not self._recording_active:
            self._start_recording_segment()

    async def _reset_voice_client(self):
        """
        Forcefully disconnect the current voice client and reset recording state.
        """
        await self._set_discord_speaking(False, reason="voice_disconnect")
        if self._ina_capture_timer is not None:
            self._ina_capture_timer.cancel()
            self._ina_capture_timer = None
        if self._ina_voice_receiver is not None:
            try:
                self._ina_voice_receiver.stop()
            except Exception:
                logger.exception("Failed to stop Ina-owned Discord voice receiver.")
            self._ina_voice_receiver = None
        targets = set()
        if self.voice_client:
            targets.add(self.voice_client)
        for vc in getattr(self, "voice_clients", []):
            if vc:
                targets.add(vc)

        for vc in targets:
            try:
                await vc.disconnect(force=True)
            except Exception:
                logger.exception("Failed to disconnect voice client during reset.")

        self.voice_client = None
        self.voice_channel = None
        self._autonomous_voice_session = False
        self._recording_active = False
        self._active_sink = None
        self._capture_generation += 1
        if self._capture_restart_handle is not None:
            try:
                self._capture_restart_handle.cancel()
            except Exception:
                pass
            self._capture_restart_handle = None
        log_to_statusbox("[DiscordVoice] Voice client disconnected and session state cleared.")

    async def close(self) -> None:
        """Leave voice explicitly before a bridge restart or orderly shutdown."""
        await self._storage_call(update_inastate, "discord_bridge_update", {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "stopping",
            "reason": "bridge_close",
            "voice_disconnect_requested": True,
        })
        await self._reset_voice_client()
        await super().close()
        await self._storage_call(update_inastate, "discord_bridge_update", {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "stopped",
            "reason": "bridge_close",
            "voice_disconnected": True,
        })
        worker = getattr(self, "_storage_worker", None)
        if worker is not None:
            worker.close()

    def _on_record_complete(self, sink, generation=None, error=None):
        """
        Called by discord.py when a recording segment completes.
        Writes PCM to pipe if configured and WAV chunks to buffer dir.
        """
        if generation is not None and (
            generation != self._capture_generation or sink is not self._active_sink
        ):
            logger.debug("Ignoring stale Discord capture callback for generation %s.", generation)
            return
        if error is not None:
            logger.warning("Discord voice recording segment ended with an error: %s", error)
            log_to_statusbox(f"[DiscordVoice] Capture segment error: {error}")
        self.loop.create_task(self._after_record_complete(sink, error=error))

    async def _after_record_complete(self, sink, *, error=None):
        self._recording_active = False
        self._active_sink = None
        if not sink.audio_data:
            logger.warning("Voice sink produced no audio data for this segment.")
        else:
            await self._persist_audio_segment(sink)

        # Schedule next segment if still connected
        if self.voice_client and self.voice_client.is_connected():
            self._schedule_capture_restart(0.5 if error is not None else 0.2)

    async def _persist_audio_segment(self, sink):
        """
        Persist each speaker separately with Discord and acoustic provenance.
        """
        observed_at = datetime.now(timezone.utc).isoformat()
        ts = observed_at.replace(":", "_")
        channel = self.voice_channel
        guild = getattr(channel, "guild", None)
        saved = 0
        conversation_speakers = []
        total_pcm_bytes = 0
        longest_speaker_bytes = 0
        for source, audio_entry in list(sink.audio_data.items())[:16]:
            try:
                audio_entry.file.seek(0)
            except Exception:
                pass
            pcm_bytes = audio_entry.file.read()
            if not pcm_bytes:
                continue
            speaker = _discord_voice_speaker(source, channel)
            user_id = speaker["discord_user_id"]
            safe_user_id = re.sub(r"[^0-9A-Za-z_-]", "_", user_id)[:64]
            out_path = self.voice_buffer_dir / f"{self.voice_label}_{safe_user_id}_{ts}.wav"
            try:
                with wave.open(str(out_path), "wb") as handle:
                    handle.setnchannels(2)
                    handle.setsampwidth(2)
                    handle.setframerate(48_000)
                    handle.writeframes(pcm_bytes)
                signature = pcm_s16le_signature(pcm_bytes)
                candidates = recognition_candidates(self.voice_identity_path, signature, limit=3)
                candidate_margin = None
                if len(candidates) >= 2:
                    candidate_margin = round(candidates[0]["similarity"] - candidates[1]["similarity"], 6)
                profile = observe_discord_voice(
                    self.voice_identity_path,
                    discord_user_id=user_id,
                    display_name=speaker["display_name"],
                    signature=signature,
                    observed_at=observed_at,
                    guild_id=str(getattr(guild, "id", "")) or None,
                    channel_id=str(getattr(channel, "id", "")) or None,
                )
                manifest = {
                    "version": 1,
                    "observed_at": observed_at,
                    "path": str(out_path),
                    "bytes": len(pcm_bytes),
                    "speaker": speaker,
                    "guild_id": str(getattr(guild, "id", "")) or None,
                    "guild_name": str(getattr(guild, "name", "")) or None,
                    "channel_id": str(getattr(channel, "id", "")) or None,
                    "channel_name": str(getattr(channel, "name", "")) or None,
                    "recognition_candidates_before_update": candidates,
                    "recognition_uncertainty": {
                        "candidate_count": len(candidates),
                        "top_margin": candidate_margin,
                        "ambiguous": candidate_margin is not None and candidate_margin < 0.08,
                        "identity_decision": "discord_user_id",
                    },
                    "profile_observations": int(profile.get("observations", 0) or 0),
                    "learning": {
                        "eligible": not speaker["is_bot"],
                        "label": "discord_voice",
                        "identity_is_provenance": True,
                        "acoustic_match_is_identity": False,
                    },
                }
                self.voice_learning_manifest_path.parent.mkdir(parents=True, exist_ok=True)
                with self.voice_learning_manifest_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n")
                compact_jsonl_tail(
                    self.voice_learning_manifest_path,
                    max_bytes=8 * 1024 * 1024,
                    keep_lines=4096,
                    tail_bytes=4 * 1024 * 1024,
                )
                logger.info(
                    "Discord voice segment saved for %s (%s) to %s (%d bytes)",
                    speaker["display_name"], user_id, out_path, len(pcm_bytes),
                )
                saved += 1
                total_pcm_bytes += len(pcm_bytes)
                longest_speaker_bytes = max(longest_speaker_bytes, len(pcm_bytes))
                conversation_speakers.append({
                    **speaker,
                    "profile_observations": int(profile.get("observations", 0) or 0),
                    "novelty": round(1.0 / max(1, int(profile.get("observations", 0) or 1)), 6),
                })
            except Exception:
                logger.exception("Failed to persist Discord voice segment for %s", user_id)

            # Preserve the existing real-time audio route as a best-effort mix
            # input while per-speaker learning remains separately attributed.
            if self.voice_pipe_path and self.voice_pipe_path.exists():
                try:
                    mode = self.voice_pipe_path.stat().st_mode
                    if (mode & 0o170000) != 0o010000:
                        logger.warning("Configured voice_pipe_path is not a FIFO: %s", self.voice_pipe_path)
                    fd = os.open(self.voice_pipe_path, os.O_WRONLY | os.O_NONBLOCK)
                    try:
                        os.write(fd, pcm_bytes)
                    finally:
                        os.close(fd)
                except Exception:
                    logger.exception("Failed to write Discord voice segment to pipe %s", self.voice_pipe_path)

        retention = prune_buffer_files(
            self.voice_buffer_dir,
            max_files=self._outbox_policy["voice_buffer_max_files"],
            max_bytes=self._outbox_policy["voice_buffer_max_bytes"],
            max_age_hours=self._outbox_policy["voice_buffer_max_age_hours"],
        )
        if retention["removed_files"]:
            logger.info("Pruned %d old Discord voice buffers (%d bytes)", retention["removed_files"], retention["removed_bytes"])
        if conversation_speakers:
            distinct_speakers = {
                row["discord_user_id"]: row for row in conversation_speakers
            }
            concurrency_load = 0.0
            if longest_speaker_bytes:
                concurrency_load = min(
                    1.0,
                    max(0.0, (total_pcm_bytes - longest_speaker_bytes) / longest_speaker_bytes),
                )
            conversation_evidence = {
                "version": 1,
                "timestamp": observed_at,
                "channel_id": str(getattr(channel, "id", "")) or None,
                "speakers": list(distinct_speakers.values()),
                "speaker_count": len(distinct_speakers),
                "voiced_seconds": round(longest_speaker_bytes / 192_000.0, 3),
                "summed_speaker_seconds": round(total_pcm_bytes / 192_000.0, 3),
                "concurrency_load": round(concurrency_load, 6),
                "concurrency_interpretation": "multi_speaker_activity_not_proof_of_overlap",
                "identity_basis": "discord_user_id",
                "acoustic_matches_are_candidates_only": True,
            }
            update_inastate("discord_voice_conversation", conversation_evidence)
            record_voice_cognition(self.child, "conversation_observed", conversation_evidence)
        log_to_statusbox(f"[DiscordVoice] Retained {saved} attributed speaker segment(s) for recognition and learning.")


# ---------------------------------------------------------------------------
# Bot startup
# ---------------------------------------------------------------------------

def get_discord_token() -> str:
    """
    Load the Discord bot token from an environment variable, token file, or
    the legacy inline/secrets.json compatibility paths.
    """
    cfg = get_discord_config()
    token_env = str(cfg.get("token_env") or "DISCORD_BOT_TOKEN").strip()
    token = resolve_discord_token({"discord": cfg})
    if not token:
        token = load_secret("DISCORD_BOT_TOKEN", env_name=token_env or "DISCORD_BOT_TOKEN")
    if not token:
        raise RuntimeError(
            f"Discord token not found. Set {token_env or 'DISCORD_BOT_TOKEN'} or configure "
            "discord.token_file; discord.bot_token remains a legacy compatibility path."
        )
    return token


def main() -> None:
    discord_cfg = get_discord_config()
    if not bool(discord_cfg.get("enabled", True)):
        logger.info("Discord bridge disabled in config; exiting.")
        return
    if not _acquire_single_instance_lock():
        logger.error("discord_bridge already running; exiting duplicate instance.")
        return
    # Python 3.12+ does not create a default event loop; set one explicitly
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    _install_voice_debug_hooks()
    _install_pycord_opus_resilience()
    # Create CommsCore with our custom process_inbound hook
    runtime_log_dir = (
        Path(discord_cfg["runtime_log_dir"])
        if discord_cfg.get("runtime_log_dir")
        else None
    )
    comms = CommsCore(
        instance_name=INA_INSTANCE_NAME,
        process_inbound=process_inbound_message,
        raw_fallback=_log_raw_outbound,
        log_dir=runtime_log_dir,
    )

    # Create Discord client
    client = InaDiscordClient(comms=comms, loop=loop)

    # Register Discord backend with CommsCore so outbound messages work
    register_discord_backend(
        comms,
        client,
        backend_name=BACKEND_NAME,
        reply_to_trigger_message=discord_cfg.get("reply_to_trigger_message", True) is not False,
    )

    log_discord_voice_capabilities()

    token = get_discord_token()

    # Run the Discord client
    client.run(token)


if __name__ == "__main__":
    main()
