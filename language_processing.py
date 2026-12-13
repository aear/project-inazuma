from vector_math import cosine_similarity as shared_cosine_similarity
import os
import re
import json
import hashlib
import tempfile
import math
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, TYPE_CHECKING
from embedding_stack import MultimodalEmbedder, guess_language_code
from runtime_state import load_config, seed_self_question
from self_question_loop import semantic_text_candidate
from experience_logger import ExperienceLogger
from learned_media_lessons import load_output_guidance
from language_context import (
    attach_ambiguity_set,
    audit_counterfactual_expression,
    build_language_context_snapshot,
    score_mapping_candidate,
)
from symbol_generator import (
    ACCENT_GLYPHS,
    ALPHANUMERIC_GLYPHS,
)
from symbol_glyphs import get_symbol_glyph_maps

try:
    import fcntl
except Exception:  # pragma: no cover - non-POSIX environments
    fcntl = None

if TYPE_CHECKING:  # pragma: no cover
    from transformers.fractal_multidimensional_transformers import FractalTransformer


def _memory_root(child: str, base_path: Optional[Path] = None) -> Path:
    base = Path(base_path) if base_path else Path("AI_Children")
    return base / child / "memory"

LEGACY_SOUND_SYMBOL_MAP = Path("sound_symbol_map.json")
_EMBEDDER = MultimodalEmbedder(dim=128)
SOUND_FEATURE_CONFIDENCE_THRESHOLD = 0.5
SOUND_FEATURE_PROMOTION_THRESHOLD = 3
NEUTRAL_SOUND_FINGERPRINT = {
    "pitch_mean": 440,
    "dominant_freq": 440,
    "volume_db": -22,
    "silence_ratio": 0.1,
}
SYMBOLIC_VOICE_DEFAULT_SAMPLE_RATE = 22050
SYMBOLIC_VOICE_MIN_SAMPLE_RATE = 8000
SYMBOLIC_VOICE_MAX_SAMPLE_RATE = 96000
MAX_SYMBOLIC_FREQUENCY_LAYERS = 32
MAX_SYMBOLIC_FREQUENCY_RATIOS = 16
MAX_SYMBOLIC_REPLICAS_PER_LAYER = 8
MAX_SYMBOLIC_FREQUENCY_HZ = 48000.0
MAX_SYMBOLIC_FREQUENCY_RATIO = 64.0
MAX_SYMBOLIC_DETUNE_CENTS = 2400.0
MAX_SYMBOLIC_RENDER_SAMPLES = 4_000_000
MAX_SYMBOLIC_RENDER_WORK = 32_000_000


def _bounded_symbolic_sample_rate(value: Any, *, default: Optional[int] = None) -> int:
    """Return a finite, device-safe symbolic voice sample rate."""
    invalid = isinstance(value, bool)
    try:
        numeric = float(value) if not invalid else math.nan
    except (TypeError, ValueError, OverflowError):
        numeric = math.nan
    if not math.isfinite(numeric) or numeric <= 0:
        if default is None:
            raise ValueError("Symbolic voice sample rate must be a positive finite number.")
        try:
            numeric = float(default)
        except (TypeError, ValueError, OverflowError):
            numeric = float(SYMBOLIC_VOICE_DEFAULT_SAMPLE_RATE)
        if not math.isfinite(numeric) or numeric <= 0:
            numeric = float(SYMBOLIC_VOICE_DEFAULT_SAMPLE_RATE)
    return max(
        SYMBOLIC_VOICE_MIN_SAMPLE_RATE,
        min(SYMBOLIC_VOICE_MAX_SAMPLE_RATE, int(numeric)),
    )


def text_length_profile(text: str) -> Dict[str, Any]:
    """Describe text shape without assuming fixed word or sentence lengths."""
    words = re.findall(r"[A-Za-z0-9']+", text or "")
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
        if part.strip()
    ]
    sentence_word_counts = [len(re.findall(r"[A-Za-z0-9']+", sentence)) for sentence in sentences]
    word_lengths = [len(word) for word in words]
    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "word_lengths": word_lengths,
        "sentence_word_counts": sentence_word_counts,
        "average_word_length": round(sum(word_lengths) / len(word_lengths), 3) if word_lengths else 0.0,
        "average_sentence_words": round(sum(sentence_word_counts) / len(sentence_word_counts), 3) if sentence_word_counts else 0.0,
    }


def adaptive_symbol_limit(
    text: str,
    configured_max: int = 4,
    *,
    child: str = "Inazuma_Yagami",
    available_symbols: Optional[int] = None,
    context: Optional[Dict[str, Any]] = None,
) -> int:
    """Let Ina choose a bounded utterance length instead of mirroring input length."""
    try:
        ceiling = max(1, int(configured_max))
    except (TypeError, ValueError):
        ceiling = 4
    available = max(1, int(available_symbols or ceiling))
    ceiling = min(ceiling, available)
    if ceiling <= 2:
        return ceiling

    decision_context = context if isinstance(context, dict) else {}
    try:
        drive = max(0.0, min(1.0, float(decision_context.get("expression_drive", 0.5))))
    except (TypeError, ValueError):
        drive = 0.5
    tags = sorted(_words_from_value(decision_context.get("tags")))
    seed = _stable_symbol_seed("|".join([child, text, *tags]))
    spontaneous_choice = 1 + (seed % ceiling)
    drive_choice = 1 + round(drive * (ceiling - 1))
    return max(1, min(ceiling, round((spontaneous_choice + drive_choice) / 2)))


def score_text_mirroring(
    state: object,
    *,
    mapping_coverage: float,
    expression_drive: float,
) -> Dict[str, Any]:
    """Score deliberate imitation practice from Ina's existing internal state."""
    state = state if isinstance(state, dict) else {}
    snapshot = state.get("emotion_snapshot")
    values = snapshot.get("values") if isinstance(snapshot, dict) else {}
    values = values if isinstance(values, dict) else {}

    def unit(name: str, default: float = 0.0) -> float:
        try:
            value = float(values.get(name, default))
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
    coverage = max(0.0, min(1.0, float(mapping_coverage or 0.0)))
    drive = max(0.0, min(1.0, float(expression_drive or 0.0)))
    previous = state.get("last_text_expression_decision")
    previous = previous if isinstance(previous, dict) else {}
    if previous.get("strategy") == "mirror":
        previous_streak = int(previous.get("mirror_streak", 0) or 0)
    else:
        grounded_previous = state.get("last_grounded_mirror_decision")
        grounded_previous = grounded_previous if isinstance(grounded_previous, dict) else {}
        previous_streak = (
            int(grounded_previous.get("mirror_streak", 0) or 0)
            if grounded_previous.get("selected")
            else 0
        )
    score = (
        0.20
        + 0.22 * unit("curiosity")
        + 0.12 * unit("novelty")
        + 0.10 * playfulness
        + 0.10 * coverage
        + 0.05 * drive
        - 0.22 * boredom
        - 0.12 * unit("familiarity")
        - 0.12 * min(2, previous_streak)
    )
    return {
        "score": round(score, 4),
        "mapping_coverage": round(coverage, 4),
        "previous_mirror_streak": previous_streak,
        "signals": {
            "curiosity": round(unit("curiosity"), 4),
            "novelty": round(unit("novelty"), 4),
            "familiarity": round(unit("familiarity"), 4),
            "boredom": round(boredom, 4),
            "playfulness": round(playfulness, 4),
            "expression_drive": round(drive, 4),
        },
    }


def choose_expression_symbols(
    symbols: List[str],
    text: str,
    configured_max: int = 24,
    *,
    child: str = "Inazuma_Yagami",
    context: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Choose how much of an available symbolic phrase Ina wants to express.

    configured_max is an attention/safety ceiling, not a target or minimum.
    The returned length remains drive-sensitive and may be a single symbol even
    when a much longer phrase is available.
    """
    available = [str(symbol) for symbol in symbols if symbol]
    if not available:
        return []
    limit = adaptive_symbol_limit(
        text,
        configured_max,
        child=child,
        available_symbols=len(available),
        context=context,
    )
    return available[:limit]


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10 ** (mel / 2595.0) - 1.0)


def _mel_bin_frequencies(n_mels: int, sr: int) -> List[float]:
    if n_mels <= 0:
        return []
    sr = _bounded_symbolic_sample_rate(sr, default=44100)
    mel_min = _hz_to_mel(0.0)
    mel_max = _hz_to_mel(sr / 2.0)
    mel_points = [
        mel_min + (mel_max - mel_min) * i / (n_mels + 1)
        for i in range(n_mels + 2)
    ]
    return [_mel_to_hz(mel) for mel in mel_points[1:-1]]


def _infer_sound_features_from_centroid(
    centroid,
    *,
    sample_rate: int = 44100,
    texture: Optional[Dict[str, Any]] = None,
    uses: Optional[int] = None,
):
    if not isinstance(centroid, (list, tuple)) or len(centroid) < 4:
        return None, None

    values: List[Optional[float]] = []
    for val in centroid:
        try:
            num = float(val)
        except (TypeError, ValueError):
            num = None
        if num is not None and not math.isfinite(num):
            num = None
        values.append(num)

    if not any(v is not None for v in values):
        return None, None

    freqs = _mel_bin_frequencies(len(values), sample_rate)
    if len(freqs) != len(values):
        freqs = freqs[: len(values)]

    weights = [
        pow(10.0, v / 10.0) if v is not None else 0.0
        for v in values[: len(freqs)]
    ]
    total = sum(weights)
    if total <= 0:
        return None, None

    pitch_mean = sum(f * w for f, w in zip(freqs, weights)) / total
    dominant_idx = max(range(len(weights)), key=lambda i: weights[i])
    dominant_freq = freqs[dominant_idx]

    top_idx = sorted(range(len(weights)), key=lambda i: weights[i], reverse=True)[:4]
    max_w = weights[top_idx[0]] or 1.0
    partials = [
        {"freq": round(float(freqs[i]), 2), "gain": round(float(weights[i] / max_w), 3)}
        for i in top_idx
        if weights[i] > 0
    ]

    volume_db = None
    silence_ratio = 0.12
    if isinstance(texture, dict):
        rms = texture.get("rms")
        try:
            rms = float(rms)
        except (TypeError, ValueError):
            rms = None
        if rms is not None:
            volume_db = 20 * math.log10(max(1e-4, rms))
            volume_db = max(-60.0, min(-6.0, volume_db))
            silence_ratio = max(0.05, min(0.5, 0.45 - rms * 1.8))

    if volume_db is None:
        numeric_vals = [v for v in values if v is not None]
        avg_db = sum(numeric_vals) / max(1, len(numeric_vals))
        volume_db = max(-60.0, min(-6.0, avg_db))
        if avg_db < -40.0:
            silence_ratio = 0.35

    confidence = None
    if uses is not None:
        try:
            uses_val = max(0, int(uses))
            confidence = 0.28 + min(0.45, math.log1p(uses_val) / 7.0)
            confidence = min(0.8, confidence)
        except (TypeError, ValueError):
            confidence = None

    fingerprint = {
        "pitch_mean": round(float(pitch_mean), 2),
        "dominant_freq": round(float(dominant_freq), 2),
        "volume_db": round(float(volume_db), 2),
        "silence_ratio": round(float(silence_ratio), 3),
    }
    if partials:
        fingerprint["partials"] = partials

    return fingerprint, confidence


def _load_json(path: Path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _normalize_symbol_map(raw):
    """
    Merge legacy top-level symbol entries into the canonical {"symbols": {...}} shape.
    """
    if not isinstance(raw, dict):
        return {}

    symbols = {}
    if isinstance(raw.get("symbols"), dict):
        symbols.update(raw["symbols"])

    for key, val in raw.items():
        if key == "symbols":
            continue
        if isinstance(val, dict) and (
            key.startswith(("sound_symbol_", "sym_snd_", "combo_snd_"))
        ):
            symbols[key] = val

    return symbols


@contextmanager
def _json_lock(path: Path):
    if not fcntl:
        yield
        return
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = open(lock_path, "w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()


def _atomic_write_json(path: Path, payload: Any, *, indent: int = 4, ensure_ascii: bool = True):
    # Reuse the canonical success-only replacement and failed-stage cleanup.
    from io_utils import atomic_write_json
    return atomic_write_json(path, payload, indent=indent, ensure_ascii=ensure_ascii)

def load_generated_symbols(child: str, base_path: Optional[Path] = None):
    """
    Load Ina's self-generated symbols with any available vision features.
    Prefers the rendered manifest under vision_session/generated_symbols and
    falls back to identity/self_reflection.json entries.
    """
    base = Path(base_path) if base_path else Path("AI_Children")
    vision_dir = base / child / "memory" / "vision_session" / "generated_symbols"
    manifest_path = vision_dir / "manifest.json"
    identity_path = base / child / "identity" / "self_reflection.json"

    symbols: Dict[str, Dict[str, Any]] = {}

    def _attach_image_features(entry: Dict[str, Any]) -> Dict[str, Any]:
        img_name = entry.get("image")
        if not img_name:
            return entry
        img_path = vision_dir / img_name
        if not img_path.exists():
            return entry
        try:
            import cv2  # Lazy import so modules without CV2 still import.

            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                flat = img.flatten().tolist()
                entry["image_features"] = flat[:512]
        except Exception:
            # Best-effort; keep entry even if feature extraction fails.
            pass
        return entry

    if manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f) or []
            for row in manifest:
                symbol = row.get("symbol")
                if not symbol:
                    continue
                sid = row.get("id") or row.get("symbol_id") or symbol
                entry = {
                    "id": sid,
                    "symbol": symbol,
                    "image": row.get("image"),
                    "summary": row.get("summary"),
                    "meaning": row.get("summary"),
                    "timestamp": row.get("timestamp"),
                    "source": row.get("source", "vision_generated"),
                }
                symbols.setdefault(sid, _attach_image_features(entry))
        except Exception:
            pass

    if identity_path.exists():
        try:
            with open(identity_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for row in data.get("self_generated_symbols", []):
                symbol = row.get("symbol")
                if not symbol:
                    continue
                sid = row.get("id") or symbol
                entry = symbols.get(sid, {"id": sid, "symbol": symbol})
                entry.setdefault("summary", row.get("meaning"))
                entry.setdefault("meaning", row.get("meaning"))
                entry.setdefault("timestamp", row.get("timestamp"))
                entry.setdefault("emotions", row.get("emotions"))
                entry.setdefault("clarity", row.get("clarity"))
                entry.setdefault("tags", row.get("tags"))
                entry.setdefault("components", row.get("components"))
                entry.setdefault("transformer_insights", row.get("transformer_insights"))
                entry.setdefault("source", row.get("origin", "self_generated"))
                if "image_features" not in entry and "image_features" in row:
                    entry["image_features"] = row["image_features"]
                symbols[sid] = entry
        except Exception:
            pass

    return list(symbols.values())

def _stable_symbol_seed(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def _default_symbol_for_id(symbol_id: str) -> str:
    """
    Generate a compact, deterministic symbol string for a given id.
    Length varies (2–5 chars) so symbols are not locked to 3 characters.
    """
    seed = _stable_symbol_seed(symbol_id)
    glyphs = get_symbol_glyph_maps()
    emotion_values = list(glyphs["emotion"].values()) or [symbol_id]
    modulation_values = list(glyphs["modulation"].values()) or [symbol_id]
    concept_values = list(glyphs["concept"].values()) or [symbol_id]
    emo = emotion_values[seed % len(emotion_values)]
    mod = modulation_values[(seed // 7) % len(modulation_values)]
    concept = concept_values[(seed // 13) % len(concept_values)]
    target_len = 2 + (seed % 4)  # 2–5 characters

    symbol = emo + concept if target_len == 2 else emo + mod + concept
    filler_pool = ACCENT_GLYPHS + ALPHANUMERIC_GLYPHS
    while len(symbol) < target_len:
        accent_idx = (seed // (len(symbol) + 3)) % len(filler_pool)
        symbol += filler_pool[accent_idx]

    return symbol[:target_len]


def _iter_sound_symbols_for_vocab(symbol_map: Any):
    if not isinstance(symbol_map, dict):
        return []
    raw = symbol_map.get("symbols")
    if isinstance(raw, dict):
        symbol_dict = raw
    else:
        symbol_dict = symbol_map

    return [
        (sid, data) for sid, data in symbol_dict.items() if isinstance(data, dict)
    ]


def _bootstrap_symbol_vocabulary(child: str, vocab: Dict[str, Any], base_path: Optional[Path]):
    """
    Ensure every sound/emotion symbol has a word entry so each symbol id
    can be treated as a distinct word token.
    """
    updated = False
    now = datetime.now(timezone.utc).isoformat()

    # Sound symbols → vocab
    sound_map = load_sound_symbol_map(child, base_path)
    for sym_id, sym_data in _iter_sound_symbols_for_vocab(sound_map):
        if sym_id in vocab:
            continue
        vocab[sym_id] = {
            "word": sym_data.get("symbol") or _default_symbol_for_id(sym_id),
            "uses": sym_data.get("uses", 0),
            "confidence": 0.25,
            "summary": sym_data.get("summary"),
            "source": "sound_symbol_map",
            "created": sym_data.get("timestamp", now),
        }
        updated = True

    # Emotion symbols → vocab
    emo_path = _memory_root(child, base_path) / "emotion_symbol_map.json"
    emo_map = _load_json(emo_path) or {}
    emo_symbols = emo_map.get("symbols") if isinstance(emo_map, dict) else []
    if isinstance(emo_symbols, list):
        for entry in emo_symbols:
            if not isinstance(entry, dict):
                continue
            sym_id = entry.get("symbol_word_id") or entry.get("symbol")
            if not sym_id or sym_id in vocab:
                continue
            vocab[sym_id] = {
                "word": entry.get("symbol") or _default_symbol_for_id(sym_id),
                "uses": entry.get("usage_count", entry.get("count", 0)),
                "confidence": max(entry.get("confidence", 0.15), 0.15),
                "summary": entry.get("summary"),
                "source": "emotion_symbol_map",
                "created": entry.get("birth_time", now),
            }
            updated = True

    return updated


def load_sound_symbol_map(child, base_path: Optional[Path] = None):
    path = _memory_root(child, base_path) / "sound_symbol_map.json"
    data = _load_json(path) if path.exists() else None
    if data is None and LEGACY_SOUND_SYMBOL_MAP.exists():
        data = _load_json(LEGACY_SOUND_SYMBOL_MAP)
    return _normalize_symbol_map(data or {})

def _save_sound_symbol_map(child: str, symbol_map: Dict[str, Any], base_path: Optional[Path] = None):
    """
    Persist the normalized symbol map back to disk, preserving any extra
    top-level keys that might be present in the existing file.
    """
    path = _memory_root(child, base_path) / "sound_symbol_map.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    existing = _load_json(path) if path.exists() else {}
    payload = existing if isinstance(existing, dict) else {}
    if isinstance(payload.get("symbols"), dict):
        payload["symbols"] = symbol_map
    else:
        payload = {"symbols": symbol_map}

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path

def persist_sound_features(
    child: str,
    symbol_id: str,
    fingerprint: Dict[str, Any],
    source: str = "fallback",
    base_path: Optional[Path] = None,
    log_fn=None,
    feature_confidence: Optional[float] = None,
    evidence_increment: int = 0,
) -> bool:
    """
    Cache newly inferred sound features so Ina can reuse or refine them later.
    Only writes when the stored fingerprint differs.
    """
    if not fingerprint:
        return False

    symbol_map = load_sound_symbol_map(child, base_path)
    entry = symbol_map.get(symbol_id, {})
    if not isinstance(entry, dict):
        entry = {}

    now = datetime.now(timezone.utc).isoformat()
    current_conf = entry.get("feature_confidence")
    new_conf = feature_confidence if feature_confidence is not None else current_conf
    if new_conf is None:
        new_conf = 0.25

    evidence = int(entry.get("evidence", 0)) + max(0, evidence_increment)
    status = entry.get("status", "draft")

    changed = (
        entry.get("sound_features") != fingerprint
        or entry.get("feature_source") != source
        or entry.get("feature_confidence") != new_conf
        or entry.get("evidence") != evidence
    )

    entry["sound_features"] = fingerprint
    entry["feature_source"] = source
    entry["feature_confidence"] = new_conf
    entry["evidence"] = evidence
    entry["updated"] = now

    if evidence >= SOUND_FEATURE_PROMOTION_THRESHOLD and status != "promoted":
        status = "promoted"
        entry["promoted_at"] = now
        entry["promotion_reason"] = f"evidence>={SOUND_FEATURE_PROMOTION_THRESHOLD} via {source}"
        if log_fn:
            log_fn(f"[Voice] Promoted sound features for {symbol_id} after {evidence} evidence samples.")

    entry["status"] = status
    symbol_map[symbol_id] = entry

    if changed:
        _save_sound_symbol_map(child, symbol_map, base_path)
        if log_fn:
            log_fn(f"[Voice] Cached sound features for {symbol_id} ({source}).")
    return changed

def load_fragments(child, base_path: Optional[Path] = None):
    frag_path = _memory_root(child, base_path) / "fragments"
    fragments = []
    from memory_index import indexed_fragment_rows, resolve_indexed_fragment
    for row in indexed_fragment_rows(frag_path.parent / "memory_map.sqlite", limit=512):
        f = resolve_indexed_fragment(frag_path, row)
        if f is None:
            continue
        try:
            with open(f, "r", encoding="utf-8") as file:
                data = json.load(file)
                if "sound_symbol" in data:
                    fragments.append(data)
        except:
            continue
    return fragments

def extract_sound_features_from_summary(summary):
    import re
    match = re.search(r"pitch ([\d.]+) Hz, vol (-?[\d.]+) dB, dom freq ([\d.]+) Hz", summary)
    if match:
        pitch, volume, dom_freq = match.groups()
        return {
            "pitch_mean": float(pitch),
            "volume_db": float(volume),
            "dominant_freq": float(dom_freq),
        }
    return {}

def load_symbol_to_token(child, base_path: Optional[Path] = None):
    path = _memory_root(child, base_path) / "symbol_to_token.json"
    try:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except FileNotFoundError:
        data = {}
    except Exception as exc:
        # A failed retained-store read must stop both bootstrap and learners.
        raise OSError("Existing symbol vocabulary could not be read") from exc
    if not isinstance(data, dict):
        raise OSError("Existing symbol vocabulary has an unsupported shape")
    if _bootstrap_symbol_vocabulary(child, data, base_path):
        save_symbol_to_token(child, data, base_path)
    return data


def _load_symbol_subset_scoped(child, base_path=None, *, symbols=(), words=()):
    """Use a fresh indexed projection; preserve legacy learning/write paths."""
    from symbol_vocab_store import load_symbol_subset
    path = _memory_root(child, base_path) / "symbol_to_token.json"
    subset = load_symbol_subset(path, symbols=symbols, words=words)
    if subset is not None:
        return subset
    return load_symbol_to_token(child, base_path=base_path)


def save_symbol_to_token(child, data, base_path: Optional[Path] = None):
    path = _memory_root(child, base_path) / "symbol_to_token.json"
    with _json_lock(path):
        _atomic_write_json(path, data, indent=4, ensure_ascii=True)


def load_text_vocab_links(child, base_path: Optional[Path] = None, *, words=None, symbols=None):
    path = _memory_root(child, base_path) / "text_vocab_links.json"
    try:
        from text_vocab_store import load_text_vocab_store, load_text_vocab_store_subset, sqlite_path_for
        sqlite_path = sqlite_path_for(path)
        sqlite_payload = (
            load_text_vocab_store_subset(sqlite_path, words=words, symbols=symbols)
            if words or symbols else load_text_vocab_store(sqlite_path)
        )
        if sqlite_payload:
            return sqlite_payload
    except Exception:
        pass
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            return loaded if isinstance(loaded, (dict, list)) else {}
    except Exception:
        return {}


def _load_text_vocab_links_scoped(child, base_path=None, *, words=None, symbols=None):
    """Use indexed subsets while preserving older/test loader call contracts."""
    try:
        return load_text_vocab_links(
            child, base_path=base_path, words=words, symbols=symbols,
        )
    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        return load_text_vocab_links(child, base_path=base_path)


def _candidate_word(candidate: Any) -> str:
    if isinstance(candidate, (str, int, float)):
        return str(candidate).strip()
    if not isinstance(candidate, dict):
        return ""
    for key in ("word", "token", "text", "vocab_word", "label", "value"):
        value = candidate.get(key)
        if isinstance(value, (str, int, float)):
            word = str(value).strip()
            if word:
                return word
    return ""


def _candidate_symbols(candidate: Any) -> List[str]:
    if not isinstance(candidate, dict):
        return []
    symbols: List[str] = []
    for key in ("symbol", "symbol_id", "sid", "native", "symbol_word_id"):
        value = candidate.get(key)
        if isinstance(value, (str, int, float)):
            symbols.append(str(value).strip())
    raw_symbols = candidate.get("symbols")
    if isinstance(raw_symbols, dict):
        symbols.extend(str(sym).strip() for sym in raw_symbols.keys())
    elif isinstance(raw_symbols, (list, tuple, set)):
        symbols.extend(str(sym).strip() for sym in raw_symbols)
    return [sym for sym in symbols if sym]


def _iter_word_candidates(value: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(value, list):
        for item in value:
            yield from _iter_word_candidates(item)
    elif isinstance(value, dict):
        if _candidate_word(value):
            yield value
            return
        for word, item in value.items():
            if isinstance(item, dict):
                candidate = dict(item)
                candidate.setdefault("word", word)
                yield candidate
            elif isinstance(item, (str, int, float)):
                yield {"word": word, "score": item}
    elif isinstance(value, (str, int, float)):
        yield {"word": str(value)}


def _candidate_matches_symbol_token(candidate: Any, symbol: str) -> bool:
    if symbol in _candidate_symbols(candidate):
        return True
    native_word = _candidate_native_word(candidate)
    return bool(native_word and native_word == symbol)


def _iter_text_vocab_link_candidates(links_payload: Any, symbol: str) -> Iterable[Dict[str, Any]]:
    if isinstance(links_payload, list):
        for entry in links_payload:
            if _candidate_matches_symbol_token(entry, symbol):
                yield entry
        return

    if not isinstance(links_payload, dict):
        return

    for key in ("links", "items", "candidates"):
        entries = links_payload.get(key)
        if isinstance(entries, list):
            for entry in entries:
                if _candidate_matches_symbol_token(entry, symbol):
                    yield entry

    symbol_map = links_payload.get("symbols")
    if isinstance(symbol_map, dict) and symbol in symbol_map:
        yield from _iter_word_candidates(symbol_map.get(symbol))

    if symbol in links_payload:
        yield from _iter_word_candidates(links_payload.get(symbol))

    vocab = links_payload.get("vocab")
    if isinstance(vocab, dict):
        for word, entry in vocab.items():
            if not _candidate_matches_symbol_token(entry, symbol):
                continue
            candidate = dict(entry) if isinstance(entry, dict) else {}
            candidate.setdefault("word", word)
            yield candidate


def _words_from_value(value: Any) -> List[str]:
    words: List[str] = []
    if isinstance(value, str):
        words.extend(tok.lower() for tok in re.findall(r"[A-Za-z0-9']+", value))
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            words.extend(_words_from_value(item))
    return [word for word in words if word]


def _symbol_lookup_context(context: Optional[Dict[str, Any]]) -> Dict[str, set]:
    words = set()
    tags = set()
    if isinstance(context, dict):
        for key in ("tokens", "words", "input_tokens", "source_tokens"):
            words.update(_words_from_value(context.get(key)))
        for key in ("text", "source_text", "prompt", "utterance", "user_text"):
            words.update(_words_from_value(context.get(key)))
        for key in ("tags", "source", "channel", "adapter"):
            tags.update(_words_from_value(context.get(key)))
    elif context:
        words.update(_words_from_value(context))
    return {"words": words, "tags": tags}


def _candidate_tags(candidate: Dict[str, Any]) -> set:
    tags = set()
    for key in ("tags", "sources", "contexts", "source", "channel", "adapter"):
        tags.update(_words_from_value(candidate.get(key)))
    return tags


def _numeric_candidate_value(candidate: Dict[str, Any], *keys: str) -> float:
    for key in keys:
        try:
            return float(candidate.get(key))
        except (TypeError, ValueError):
            continue
    return 0.0


def _score_text_vocab_candidate(candidate: Dict[str, Any], lookup_context: Dict[str, set]) -> float:
    word = _candidate_word(candidate).lower()
    score = 0.0
    if word and word in lookup_context["words"]:
        score += 100.0

    tag_overlap = _candidate_tags(candidate) & lookup_context["tags"]
    score += len(tag_overlap) * 20.0

    score += _numeric_candidate_value(candidate, "similarity", "score") * 10.0
    score += _numeric_candidate_value(candidate, "symbol_confidence", "confidence") * 5.0

    count = _numeric_candidate_value(candidate, "count", "uses", "use_count")
    if count > 0:
        score += math.log10(count + 1.0)
    return score


def _candidate_native_word(candidate: Any) -> str:
    if not isinstance(candidate, dict):
        return ""
    for key in ("symbol_word", "glyph", "native_word", "native_text"):
        value = candidate.get(key)
        if isinstance(value, (str, int, float)):
            word = str(value).strip()
            if word:
                return word
    return ""


def _use_native_glyphs(native_style: str) -> bool:
    return str(native_style or "symbols").strip().lower() in {
        "glyph",
        "glyphs",
        "symbol_word",
        "native_glyphs",
    }


def _lookup_text_vocab_word(
    symbol: str,
    links_payload: Any,
    *,
    context: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    lookup_context = _symbol_lookup_context(context)
    best: Optional[Dict[str, Any]] = None
    best_score = float("-inf")
    for candidate in _iter_text_vocab_link_candidates(links_payload, symbol):
        if not isinstance(candidate, dict):
            continue
        word = _candidate_word(candidate)
        if not word:
            continue
        score = _score_text_vocab_candidate(candidate, lookup_context)
        if score > best_score:
            best = {**candidate, "word": word, "score": round(score, 4)}
            best_score = score
    return best


def _build_text_vocab_word_symbol_index(links_payload: Any) -> Dict[str, str]:
    index: Dict[str, str] = {}
    scores: Dict[str, float] = {}
    context = {"words": set(), "tags": set()}

    def consider(candidate: Any):
        if not isinstance(candidate, dict):
            return
        word = _candidate_word(candidate).lower()
        symbols = _candidate_symbols(candidate)
        if not word or not symbols:
            return
        score = _score_text_vocab_candidate(candidate, context)
        if score > scores.get(word, float("-inf")):
            index[word] = symbols[0]
            scores[word] = score

    if isinstance(links_payload, list):
        for entry in links_payload:
            consider(entry)
    elif isinstance(links_payload, dict):
        for key in ("links", "items", "candidates"):
            entries = links_payload.get(key)
            if isinstance(entries, list):
                for entry in entries:
                    consider(entry)
        symbol_map = links_payload.get("symbols")
        if isinstance(symbol_map, dict):
            for symbol, value in symbol_map.items():
                for candidate in _iter_word_candidates(value):
                    candidate = dict(candidate)
                    candidate.setdefault("symbol", symbol)
                    consider(candidate)
        for symbol, value in links_payload.items():
            if not str(symbol).startswith("sym_"):
                continue
            for candidate in _iter_word_candidates(value):
                candidate = dict(candidate)
                candidate.setdefault("symbol", symbol)
                consider(candidate)
        vocab = links_payload.get("vocab")
        if isinstance(vocab, dict):
            for word, entry in vocab.items():
                candidate = dict(entry) if isinstance(entry, dict) else {}
                candidate.setdefault("word", word)
                consider(candidate)
    return index


def _build_text_vocab_word_candidate_index(links_payload: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Retain bounded, independently scored meanings for each surface word."""
    index: Dict[str, List[Dict[str, Any]]] = {}

    def consider(candidate: Any):
        if not isinstance(candidate, dict):
            return
        word = _candidate_word(candidate).lower()
        symbols = _candidate_symbols(candidate)
        if not word or not symbols:
            return
        normalized = dict(candidate)
        normalized["symbol"] = symbols[0]
        bucket = index.setdefault(word, [])
        if any(item.get("symbol") == symbols[0] for item in bucket):
            return
        bucket.append(normalized)

    if isinstance(links_payload, list):
        for entry in links_payload:
            consider(entry)
    elif isinstance(links_payload, dict):
        for key in ("links", "items", "candidates"):
            for entry in links_payload.get(key) or []:
                consider(entry)
        vocab = links_payload.get("vocab")
        if isinstance(vocab, dict):
            for word, entry in vocab.items():
                candidate = dict(entry) if isinstance(entry, dict) else {}
                candidate.setdefault("word", word)
                consider(candidate)
    for candidates in index.values():
        candidates.sort(
            key=lambda item: (
                -_numeric_candidate_value(item, "strength", "mapping_score", "similarity"),
                -_numeric_candidate_value(item, "usage_count", "evidence_count", "count"),
                str(item.get("symbol") or ""),
            )
        )
        del candidates[24:]
    return index


def resolve_text_vocab_meanings(
    text: str,
    links_payload: Any,
    *,
    child: str = "Inazuma_Yagami",
    context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Resolve polysemous words from surrounding activation, with provenance."""
    from conversation_surface import lexical_surface
    tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9']+", lexical_surface(text or ""))]
    candidate_index = _build_text_vocab_word_candidate_index(links_payload)
    supplied = context.get("language_context_snapshot") if isinstance(context, dict) else None
    snapshot_context = dict(context) if isinstance(context, dict) else {}
    snapshot_context["source_text"] = text
    snapshot = supplied if isinstance(supplied, dict) else build_language_context_snapshot(
        snapshot_context, child=child, config=load_config()
    )
    resolved = []
    for token_index, token in enumerate(tokens):
        candidates = candidate_index.get(token) or []
        if not candidates:
            continue
        occurrence = {
            "index": token_index,
            "before": tokens[max(0, token_index - 4):token_index],
            "after": tokens[token_index + 1:token_index + 5],
        }
        ranked = []
        for candidate in candidates:
            baseline = _score_text_vocab_candidate(candidate, {"words": set(), "tags": set()})
            contextual = score_mapping_candidate(candidate, snapshot, occurrence_context=occurrence)
            ranked.append((baseline + float(contextual["score"]), candidate, contextual))
        score, selected, contextual = max(ranked, key=lambda item: item[0])
        resolved.append({
            "token": token,
            "token_index": token_index,
            "symbol": str(selected.get("symbol") or ""),
            "score": round(score, 4),
            "candidate_count": len(ranked),
            "strength": _numeric_candidate_value(selected, "strength", "mapping_score", "similarity"),
            "usage_count": int(_numeric_candidate_value(selected, "usage_count", "evidence_count")),
            "last_reinforced": selected.get("last_reinforced"),
            "sources": selected.get("sources") or {},
            "contexts": selected.get("contexts") or [],
            "context_breakdown": contextual,
        })
    return resolved


def _shadow_audit_text_vocab_mappings(
    text: str,
    tokens: List[str],
    links_payload: Any,
    linked_word_to_symbol: Dict[str, str],
    *,
    child: str,
    context: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Audit contextual alternatives without changing the selected mapping."""
    try:
        supplied = context.get("language_context_snapshot") if isinstance(context, dict) else None
        snapshot_context = dict(context) if isinstance(context, dict) else {}
        snapshot_context["source_text"] = text
        snapshot = supplied if isinstance(supplied, dict) else build_language_context_snapshot(
            snapshot_context, child=child, config=load_config()
        )
        if not snapshot.get("enabled"):
            return None
        empty_context = {"words": set(), "tags": set()}
        ambiguity = []
        current = []
        counterfactual = []
        candidate_audits = []
        mapped_tokens = []
        for token_index, token in enumerate(tokens):
            occurrence_context = {
                "index": token_index,
                "before": tokens[max(0, token_index - 4):token_index],
                "after": tokens[token_index + 1:token_index + 5],
            }
            candidates = [
                candidate
                for candidate in _iter_text_vocab_link_candidates(
                    links_payload, linked_word_to_symbol.get(token, "")
                )
                if isinstance(candidate, dict) and _candidate_word(candidate).lower() == token
            ]
            # Alternatives can live under different symbols in flat link lists.
            if isinstance(links_payload, dict):
                for key in ("links", "items", "candidates"):
                    for candidate in links_payload.get(key) or []:
                        if (
                            isinstance(candidate, dict)
                            and _candidate_word(candidate).lower() == token
                            and candidate not in candidates
                        ):
                            candidates.append(candidate)
            candidates = candidates[:24]
            if not candidates:
                continue
            distinct_symbols = list(dict.fromkeys(
                symbol
                for candidate in candidates
                for symbol in _candidate_symbols(candidate)[:1]
                if symbol
            ))
            if len(distinct_symbols) > 1:
                ambiguity.append({"token": token, "candidate_symbols": distinct_symbols})
            ranked = []
            for candidate in candidates:
                symbols = _candidate_symbols(candidate)
                if not symbols:
                    continue
                baseline = _score_text_vocab_candidate(candidate, empty_context)
                contextual = score_mapping_candidate(
                    candidate, snapshot, occurrence_context=occurrence_context
                )
                ranked.append({
                    "symbol": symbols[0],
                    "candidate": candidate,
                    "baseline_score": round(baseline, 4),
                    "context_score": contextual["score"],
                    "combined_score": round(baseline + contextual["score"], 4),
                    "context_breakdown": contextual,
                })
            if not ranked:
                continue
            current_symbol = linked_word_to_symbol.get(token)
            current_choice = next(
                (item for item in ranked if item["symbol"] == current_symbol),
                max(ranked, key=lambda item: item["baseline_score"]),
            )
            shadow_choice = max(ranked, key=lambda item: item["combined_score"])
            reread_choices = []
            reread_limit = int((snapshot.get("reread_policy") or {}).get("max_passes", 1))
            if len(distinct_symbols) > 1 and reread_limit > 1:
                pass_names = ("written_form", "discourse", "prediction_assisted")

                def pass_score(item, pass_index):
                    parts = item["context_breakdown"].get("breakdown") or {}
                    score = item["baseline_score"] + float(parts.get("written_neighbour_overlap", 0.0))
                    if pass_index >= 1:
                        score += float(parts.get("topic_tag_overlap", 0.0))
                        score += float(parts.get("memory_tag_overlap", 0.0))
                    if pass_index >= 2:
                        score += float(parts.get("prediction_identity_match", 0.0))
                    return score

                for pass_index, pass_name in enumerate(pass_names[:reread_limit]):
                    choice = max(ranked, key=lambda item: pass_score(item, pass_index))
                    reread_choices.append({
                        "pass": pass_name,
                        "symbol": choice["symbol"],
                        "score": round(pass_score(choice, pass_index), 4),
                    })
            reread_symbols = [choice["symbol"] for choice in reread_choices]
            reread_converged = bool(
                reread_symbols and len(set(reread_symbols)) == 1
            )
            reread_helpful = bool(
                reread_choices
                and shadow_choice["context_score"] > current_choice["context_score"]
            )
            mapped_tokens.append(token)
            current.append(current_choice)
            counterfactual.append(shadow_choice)
            candidate_audits.append({
                "token": token,
                "token_index": token_index,
                "current_symbol": current_choice["symbol"],
                "shadow_symbol": shadow_choice["symbol"],
                "changed": current_choice["symbol"] != shadow_choice["symbol"],
                "reread_choices": reread_choices,
                "reread_converged": reread_converged,
                "reread_helpful": reread_helpful,
                "mapping_confidence_unchanged": True,
                "candidates": [
                    {
                        "symbol": item["symbol"],
                        "baseline_score": item["baseline_score"],
                        "context_score": item["context_score"],
                        "combined_score": item["combined_score"],
                        "context_breakdown": item["context_breakdown"],
                    }
                    for item in ranked
                ],
            })
        snapshot = attach_ambiguity_set(snapshot, ambiguity)
        snapshot_summary = {
            "scene_turns": len(snapshot.get("recent_scene") or []),
            "memory_reference_count": len(snapshot.get("active_memory_references") or []),
            "ambiguity_count": len(snapshot.get("ambiguity_set") or []),
            "prediction_present": bool((snapshot.get("prediction") or {}).get("present")),
            "prediction_fresh": bool((snapshot.get("prediction") or {}).get("fresh")),
            "prediction_eligible": bool(
                (snapshot.get("prediction") or {}).get("eligible_for_shadow_score")
            ),
            "reread_tokens": sum(
                1 for item in candidate_audits if item.get("reread_choices")
            ),
            "reread_converged": sum(
                1 for item in candidate_audits if item.get("reread_converged")
            ),
            "reread_helpful": sum(
                1 for item in candidate_audits if item.get("reread_helpful")
            ),
        }
        return {
            "mode": "shadow_only",
            "snapshot_summary": snapshot_summary,
            "candidate_audits": candidate_audits,
            "counterfactual_audit": audit_counterfactual_expression(
                mapped_tokens, current, counterfactual, snapshot
            ),
            "selected_output_unchanged": True,
        }
    except Exception as exc:
        # Diagnostics must never make the established compatibility path fail.
        return {
            "mode": "shadow_only",
            "status": "diagnostic_failed",
            "reason": type(exc).__name__,
            "selected_output_unchanged": True,
        }


def load_text_vocab_word_symbol_index(
    child: str,
    base_path: Optional[Path] = None,
    *, words=None,
) -> Dict[str, str]:
    """Return the learned English/native word index used by text translation."""
    links_payload = (_load_text_vocab_links_scoped(child, base_path=base_path, words=words)
                     if words is not None else load_text_vocab_links(child, base_path=base_path))
    return _build_text_vocab_word_symbol_index(links_payload)


def build_dual_symbolic_message(
    symbols,
    *,
    child: str = "Inazuma_Yagami",
    base_path: Optional[Path] = None,
    human_text: Optional[str] = None,
    fallback_human_text: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None,
    fallback_to_symbol_to_token: bool = True,
    native_style: str = "symbols",
    native_label: str = "Native",
    human_label: str = "Human guess",
    symbol_to_token_vocab: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    from expression_core import NativeSymbolRealiser, TextRealiser, create_expression_intent
    if isinstance(symbols, str):
        normalized = [symbols.strip()] if symbols.strip() else []
    else:
        normalized = [str(sym).strip() for sym in (symbols or []) if str(sym).strip()]
    if not normalized:
        return None

    explicit_human_text = str(human_text or "").strip()
    native_tokens: List[str] = list(normalized)
    guessed_words: List[str] = list(normalized)
    unresolved_indexes: List[tuple] = []
    native_sources: Dict[str, str] = {}
    gloss_sources: Dict[str, str] = {}
    use_glyphs = _use_native_glyphs(native_style)
    native_unresolved_indexes: List[tuple] = []

    links_payload = _load_text_vocab_links_scoped(
        child, base_path=base_path, symbols=normalized,
    ) if (use_glyphs or not explicit_human_text) else {}
    for idx, sym in enumerate(normalized):
        link = _lookup_text_vocab_word(sym, links_payload, context=context) if links_payload else None
        if link and use_glyphs:
            native_word = _candidate_native_word(link)
            if native_word:
                native_tokens[idx] = native_word
                native_sources[sym] = "text_vocab_links"
        if use_glyphs and native_tokens[idx] == sym:
            native_unresolved_indexes.append((idx, sym))

        if explicit_human_text:
            continue
        if link:
            guessed_words[idx] = str(link.get("word") or sym)
            gloss_sources[sym] = "text_vocab_links"
        else:
            unresolved_indexes.append((idx, sym))

    vocab: Optional[Dict[str, Any]] = symbol_to_token_vocab if isinstance(symbol_to_token_vocab, dict) else None
    if use_glyphs and native_unresolved_indexes:
        if vocab is None and fallback_to_symbol_to_token:
            vocab = _load_symbol_subset_scoped(child, base_path=base_path, symbols=normalized)
        if isinstance(vocab, dict):
            still_native_unresolved: List[tuple] = []
            for idx, sym in native_unresolved_indexes:
                entry = vocab.get(sym)
                native_word = str(entry.get("word") or "").strip() if isinstance(entry, dict) else ""
                if native_word:
                    native_tokens[idx] = native_word
                    native_sources[sym] = "symbol_to_token"
                else:
                    still_native_unresolved.append((idx, sym))
            native_unresolved_indexes = still_native_unresolved

    if not explicit_human_text and unresolved_indexes and fallback_to_symbol_to_token:
        if vocab is None:
            vocab = _load_symbol_subset_scoped(child, base_path=base_path, symbols=normalized)
        still_unresolved: List[tuple] = []
        for idx, sym in unresolved_indexes:
            entry = vocab.get(sym) if isinstance(vocab, dict) else {}
            word = str(entry.get("word") or "").strip() if isinstance(entry, dict) else ""
            if word:
                guessed_words[idx] = word
                gloss_sources[sym] = "symbol_to_token"
                if use_glyphs and native_tokens[idx] == sym:
                    native_tokens[idx] = word
                    native_sources[sym] = "symbol_to_token"
            else:
                still_unresolved.append((idx, sym))
        unresolved_indexes = still_unresolved

    if not explicit_human_text and use_glyphs:
        for idx, sym in unresolved_indexes:
            if native_tokens[idx] != sym:
                guessed_words[idx] = native_tokens[idx]

    unresolved_symbols: List[str] = [sym for _, sym in unresolved_indexes]
    native_text = " ".join(native_tokens)
    fallback_text = str(fallback_human_text or "").strip()
    gloss_text = explicit_human_text or " ".join(guessed_words)
    from quotation_provenance import trace_gloss_quotations
    quotation_provenance = trace_gloss_quotations(
        guessed_words if not explicit_human_text else [], normalized, gloss_sources,
    )
    if fallback_text and gloss_text == native_text:
        gloss_text = fallback_text
    if not gloss_text:
        gloss_text = native_text

    combined = f"{native_label}: {native_text}\n{human_label}: {gloss_text}"

    expression_context = context if isinstance(context, dict) else {}
    supplied_intent = expression_context.get("expression_intent")
    if isinstance(supplied_intent, dict) and supplied_intent.get("intent_id"):
        expression_intent = dict(supplied_intent)
    else:
        try:
            drive = max(0.0, min(1.0, float(expression_context.get("expression_drive", 0.5))))
        except (TypeError, ValueError):
            drive = 0.5
        expression_intent = create_expression_intent(
            "communicate symbolic meaning",
            semantic_references=[expression_context.get("semantic_event_id")],
            concept_references=normalized,
            affect_references=[expression_context.get("emotion_snapshot_id")],
            audience_references=[expression_context.get("space_identity"), expression_context.get("channel")],
            dimensions={"intensity": drive},
            allowed_media=("text", "native_symbol"),
            provenance=[expression_context.get("source"), expression_context.get("source_message_id")],
        )
    native_realisation = NativeSymbolRealiser().realise(
        expression_intent,
        content={"native_text": native_text, "native_tokens": list(native_tokens)},
        conventions=[native_style, expression_context.get("source")],
        provenance=native_sources.values(),
    )
    text_realisation = TextRealiser().realise(
        expression_intent,
        content={"text": gloss_text, "combined_compatibility_text": combined,
                 "tokens": list(guessed_words), "quotation_provenance": quotation_provenance},
        conventions=[human_label, expression_context.get("source")],
        provenance=gloss_sources.values(),
    )

    mutual_intelligibility_assessment = None
    listener_model = expression_context.get("listener_model")
    clarity_assessments = expression_context.get("realisation_assessments")
    if isinstance(listener_model, dict) and isinstance(clarity_assessments, (list, tuple)):
        from social_expression import assess_mutual_intelligibility
        mutual_intelligibility_assessment = assess_mutual_intelligibility(
            expression_intent,
            clarity_assessments,
            listener_model=listener_model,
            bridge_willingness=expression_context.get("bridge_willingness", 0.0),
            willingness_witnesses=expression_context.get("willingness_witnesses") or (),
        )

    return {
        "text": combined,
        "native_text": native_text,
        "gloss_text": gloss_text,
        "native_tokens": list(native_tokens),
        "gloss_tokens": list(guessed_words),
        "unresolved_symbols": unresolved_symbols,
        "native_sources": native_sources,
        "gloss_sources": gloss_sources,
        "quotation_provenance": quotation_provenance,
        "expression_intent": expression_intent,
        "expression_realisation": native_realisation,
        "expression_realisations": [native_realisation, text_realisation],
        "mutual_intelligibility_assessment": mutual_intelligibility_assessment,
    }


def select_symbolic_message_text(
    message: Optional[Dict[str, Any]],
    preference: Any = "auto",
) -> tuple[Optional[str], str]:
    """Choose an outward rendering without discarding native translation.

    ``english`` may use the human gloss alone. ``native`` and ``mixed`` always
    keep the labelled native/gloss pair, because native text must remain
    understandable to people who do not share Ina's vocabulary. ``auto`` is a
    conservative mixed default. If no distinct gloss exists, an English request
    also falls back to the labelled pair instead of presenting native text as if
    it were English.
    """
    if not isinstance(message, dict):
        return None, "none"

    raw_preference = preference
    embedded_assessment = message.get("mutual_intelligibility_assessment")
    if isinstance(embedded_assessment, dict):
        raw_preference = {"mutual_intelligibility_assessment": embedded_assessment}
    if isinstance(raw_preference, dict):
        assessment = raw_preference.get("mutual_intelligibility_assessment")
        if isinstance(assessment, dict) and assessment.get("schema") == "ina.mutual_intelligibility_assessment/V1":
            assessed_mode = str(assessment.get("mode") or "")
            if assessed_mode == "native_only":
                native = str(message.get("native_text") or "").strip()
                return native or None, "native"
            if assessed_mode == "native_with_english_bridge":
                combined = str(message.get("text") or "").strip()
                return combined or None, "mixed"
            if assessed_mode in {"clarify", "abstain"}:
                return None, assessed_mode
        raw_preference = (
            raw_preference.get("mode")
            or raw_preference.get("language_mode")
            or raw_preference.get("preference")
        )
    normalized = str(raw_preference or "auto").strip().lower().replace("-", "_")
    if normalized == 'native_only':
        native = str(message.get('native_text') or '').strip()
        return native or None, 'native'
    aliases = {
        "en": "english",
        "english_only": "english",
        "dual": "mixed",
        "bilingual": "mixed",
    }
    requested = aliases.get(normalized, normalized)
    if requested not in {"auto", "english", "native", "mixed"}:
        requested = "auto"

    combined = str(message.get("text") or "").strip()
    native_text = str(message.get("native_text") or "").strip()
    gloss_text = str(message.get("gloss_text") or "").strip()
    if requested == "english" and gloss_text and gloss_text != native_text:
        return gloss_text, "english"

    # Auto, mixed, native, and unresolved English all retain the translation.
    if combined:
        effective = "mixed" if requested in {"auto", "english"} else requested
        return combined, effective
    if native_text and gloss_text and gloss_text != native_text:
        return f"Native: {native_text}\nHuman guess: {gloss_text}", "mixed"
    return native_text or gloss_text or None, "unresolved"


def _ensure_vocab_embeddings(vocab: Dict[str, Any], language_hint: Optional[str] = None) -> bool:
    """
    Attach deterministic text embeddings and language hints to vocab entries
    when missing. Returns True if any entry was updated.
    """
    updated = False
    for entry in vocab.values():
        if not isinstance(entry, dict):
            continue
        word = (entry.get("word") or "").strip()
        if not word:
            continue
        emb = entry.get("embedding")
        if isinstance(emb, list) and emb:
            continue
        lang = entry.get("language") or language_hint or guess_language_code(word)
        entry["language"] = lang
        entry["embedding"] = _EMBEDDER.embed_text(word, language=lang)
        updated = True
    return updated

def match_sound_symbol_to_input(input_vector, symbol_map, transformer):
    best_match = None
    best_sim = 0.0
    for symbol_id, entry in symbol_map.items():
        emotions = entry.get("emotions", {})
        result = transformer.encode({"emotions": emotions})
        sim = cosine_similarity(input_vector, result["vector"])
        if sim > best_sim:
            best_sim = sim
            best_match = symbol_id
    return best_match, best_sim

def cosine_similarity(v1, v2):
    return shared_cosine_similarity(v1, v2)

def associate_symbol_with_word(
    child,
    symbol_id,
    word,
    confidence=0.35,
    grounding: Optional[Dict[str, str]] = None,
    language: Optional[str] = None,
    base_path: Optional[Path] = None,
):
    vocab = load_symbol_to_token(child, base_path)
    lang = language or guess_language_code(word)
    text_embedding = _EMBEDDER.embed_text(word, language=lang)
    if symbol_id not in vocab:
        vocab[symbol_id] = {
            "word": word,
            "uses": 1,
            "confidence": round(min(0.9, confidence), 2),
            "language": lang,
            "embedding": text_embedding,
        }
    else:
        entry = vocab[symbol_id]
        if entry["word"].lower() != word.lower():
            seed_self_question(f"Was '{entry['word']}' the wrong word for {symbol_id}? Now seen as '{word}'?")
            entry["confidence"] = round(entry.get("confidence", 0.5) - 0.1, 2)
            entry["language"] = lang
            entry["embedding"] = text_embedding
        else:
            entry["uses"] += 1
            entry["confidence"] = round(min(0.9, entry.get("confidence", 0.35) + 0.05), 2)
            entry.setdefault("language", lang)
            if not entry.get("embedding"):
                entry["embedding"] = text_embedding
        vocab[symbol_id] = entry
    save_symbol_to_token(child, vocab, base_path)
    print(f"[LangLearn] Associated {symbol_id} → '{word}' with confidence {vocab[symbol_id]['confidence']}")
    if grounding and grounding.get("event_id"):
        logger = ExperienceLogger(child=child, base_path=base_path)
        logger.attach_word_usage(
            grounding["event_id"],
            speaker=grounding.get("speaker", "system"),
            utterance=grounding.get("utterance", word),
            words=[word],
            entity_links=grounding.get("entity_links"),
        )
        print(
            f"[LangLearn] Grounded '{word}' in experience event {grounding['event_id']} (speaker: {grounding.get('speaker', 'system')})."
        )
    else:
        lexical_word = semantic_text_candidate(word)
        if lexical_word:
            seed_self_question(
                f"What experience grounds the word '{lexical_word}' for symbol {symbol_id}?"
            )

def backprop_symbol_confidence(child, predicted_word, expressed_symbol, base_path: Optional[Path] = None):
    vocab = load_symbol_to_token(child, base_path)
    if expressed_symbol not in vocab:
        return

    entry = vocab[expressed_symbol]
    current_word = entry["word"]
    if current_word.lower() != predicted_word.lower():
        entry["confidence"] = round(entry.get("confidence", 0.5) - 0.15, 2)
        entry["flagged"] = True
        seed_self_question(f"Was '{current_word}' incorrect for {expressed_symbol}? Prediction suggested '{predicted_word}'.")
    else:
        entry["confidence"] = round(min(0.9, entry.get("confidence", 0.5) + 0.1), 2)

    vocab[expressed_symbol] = entry
    save_symbol_to_token(child, vocab, base_path)
    print(f"[LangLearn] Updated confidence for {expressed_symbol} → '{entry['word']}' to {entry['confidence']}")

def speak_symbolically(
    symbols,
    child="Inazuma_Yagami",
    *,
    record_path: Optional[str | Path] = None,
    playback: bool = True,
    record_format: str = "wav",
):
    import numpy as np
    from gui_hook import log_to_statusbox

    try:
        import sounddevice as sd
    except Exception:  # pragma: no cover - optional for file-only rendering
        sd = None

    if isinstance(symbols, str):
        symbols = [symbols]

    config = load_config()
    polyphonic = bool(config.get("allow_polyphonic_voice", True))
    sample_rate = _bounded_symbolic_sample_rate(
        config.get("voice_sample_rate", SYMBOLIC_VOICE_DEFAULT_SAMPLE_RATE),
        default=SYMBOLIC_VOICE_DEFAULT_SAMPLE_RATE,
    )
    feedback_heard_voice = bool(config.get("feedback_heard_voice", True))
    freq_rep_cfg = config.get("voice_frequency_replication")
    if not isinstance(freq_rep_cfg, dict):
        freq_rep_cfg = {}

    def _harmonic_summary(audio: np.ndarray, sr: int, top_k: int = 5):
        if audio.size == 0:
            return []
        spec = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(audio.shape[0], 1 / sr)
        if spec.size == 0:
            return []
        top_idx = np.argpartition(spec, -top_k)[-top_k:]
        peaks = sorted(zip(freqs[top_idx], spec[top_idx]), key=lambda x: -x[1])
        return [
            {"freq_hz": round(float(f), 2), "mag": round(float(m), 4)}
            for f, m in peaks[:top_k]
        ]

    symbol_map = load_sound_symbol_map(child)
    render_plans = []
    total_render_samples = 0
    total_render_work = 0

    for sid in symbols:
        entry = symbol_map.get(sid) or {}

        fingerprint = entry.get("sound_features")
        feature_confidence = entry.get("feature_confidence")
        feature_source = None
        if not fingerprint and "summary" in entry:
            fingerprint = extract_sound_features_from_summary(entry["summary"])
            feature_source = "summary_reconstruction" if fingerprint else None
            if fingerprint:
                log_to_statusbox(f"[Voice] Reconstructed sound features from summary for {sid}.")
        if not fingerprint:
            analysis_sample_rate = _bounded_symbolic_sample_rate(
                entry.get("sample_rate") or sample_rate,
                default=sample_rate,
            )
            inferred, inferred_conf = _infer_sound_features_from_centroid(
                entry.get("centroid"),
                sample_rate=analysis_sample_rate,
                texture=entry.get("texture"),
                uses=entry.get("uses"),
            )
            if inferred:
                fingerprint = inferred
                feature_source = "centroid_infer"
                if inferred_conf is not None:
                    feature_confidence = inferred_conf
                log_to_statusbox(f"[Voice] Derived sound features from centroid for {sid}.")
        if not fingerprint:
            # Seed a simple tone from the symbol id so it's never silent
            seed = int(hashlib.sha256(sid.encode("utf-8")).hexdigest()[:8], 16)
            base_freq = 300 + (seed % 600)  # 300–900 Hz
            fingerprint = {
                "pitch_mean": base_freq,
                "dominant_freq": base_freq,
                "volume_db": -24 + (seed % 12),  # -24 to -13 dB
                "silence_ratio": 0.1,
            }
            feature_source = "fallback_hash_seed"
            log_to_statusbox(f"[Voice] Synthesizing fallback tone for {sid}.")

        if not fingerprint:
            log_to_statusbox(f"[Voice] Symbol {sid} missing usable sound features.")
            continue

        playback_fingerprint = fingerprint
        if feature_source:
            # Gate low-confidence guesses to a neutral tone unless promoted.
            confidence = feature_confidence if feature_confidence is not None else (0.35 if feature_source == "summary_reconstruction" else 0.25)
            status = entry.get("status", "draft")
            if status != "promoted" and confidence < SOUND_FEATURE_CONFIDENCE_THRESHOLD:
                log_to_statusbox(
                    f"[Voice] Neutralized low-confidence tone for {sid} "
                    f"(conf {confidence:.2f} < {SOUND_FEATURE_CONFIDENCE_THRESHOLD})."
                )
                playback_fingerprint = NEUTRAL_SOUND_FINGERPRINT

            persist_sound_features(
                child,
                sid,
                fingerprint,
                source=feature_source,
                log_fn=log_to_statusbox,
                feature_confidence=confidence,
                evidence_increment=1,
            )

        plan = _build_symbolic_synthesis_plan(
            playback_fingerprint,
            1500,
            sample_rate,
            symbol_id=sid,
            replication_cfg=freq_rep_cfg,
        )
        next_sample_total = total_render_samples + plan["sample_count"]
        if next_sample_total > MAX_SYMBOLIC_RENDER_SAMPLES:
            raise ValueError(
                "Symbolic voice request exceeds the total rendered-sample budget "
                f"of {MAX_SYMBOLIC_RENDER_SAMPLES:,}."
            )
        next_work_total = total_render_work + plan["work_units"]
        if next_work_total > MAX_SYMBOLIC_RENDER_WORK:
            raise ValueError(
                "Symbolic voice request exceeds the total synthesis-work budget "
                f"of {MAX_SYMBOLIC_RENDER_WORK:,}."
            )
        total_render_samples = next_sample_total
        total_render_work = next_work_total
        render_plans.append(plan)

    waveform = [_render_symbolic_synthesis_plan(plan) for plan in render_plans]
    if waveform:
        if len(waveform) == 1 or not polyphonic:
            audio = np.concatenate(waveform)
            log_to_statusbox(f"[Voice] Synthesizing {len(waveform)} sound symbols (stacked).")
        else:
            max_len = max(w.shape[0] for w in waveform)
            padded = []
            for w in waveform:
                if w.shape[0] < max_len:
                    pad = np.zeros(max_len, dtype=np.float32)
                    pad[: w.shape[0]] = w
                    padded.append(pad)
                else:
                    padded.append(w)
            mix = np.sum(np.vstack(padded), axis=0)
            peak = np.max(np.abs(mix)) or 1.0
            mix = (mix / peak) * 0.85  # prevent clipping while keeping some headroom
            audio = mix.astype(np.float32)
            log_to_statusbox(f"[Voice] Synthesizing {len(waveform)} sound symbols (polyphonic mix).")

        if record_path:
            try:
                rec_path = Path(record_path)
                rec_path.parent.mkdir(parents=True, exist_ok=True)
                pcm = np.clip(audio, -1.0, 1.0)
                pcm16 = (pcm * 32767.0).astype(np.int16)
                if record_format.lower() == "mp3":
                    try:
                        from pydub import AudioSegment

                        seg = AudioSegment(
                            pcm16.tobytes(),
                            frame_rate=sample_rate,
                            sample_width=2,
                            channels=1,
                        )
                        seg.export(str(rec_path), format="mp3")
                    except Exception:
                        log_to_statusbox("[Voice] MP3 export failed; falling back to WAV.")
                        record_format = "wav"
                if record_format.lower() != "mp3":
                    import wave
                    with wave.open(str(rec_path), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sample_rate)
                        wf.writeframes(pcm16.tobytes())
                log_to_statusbox(f"[Voice] Saved synthesized audio to {rec_path} ({record_format.upper()}).")
            except Exception as exc:
                log_to_statusbox(f"[Voice] Failed to save synthesized audio: {exc}")

        playback_started = False
        if playback:
            if sd is None:
                log_to_statusbox("[Voice] Playback unavailable; sounddevice is not installed.")
            else:
                try:
                    sd.play(audio, samplerate=sample_rate)
                except Exception as exc:
                    log_to_statusbox(f"[Voice] Playback unavailable; audio device failed to start: {exc}")
                else:
                    playback_started = True
        if feedback_heard_voice and playback_started:
            try:
                logger = ExperienceLogger(child=child)
                harmonic_profile = _harmonic_summary(audio, sample_rate)
                event_id = logger.log_event(
                    situation_tags=["self_voice", "audio", "feedback"],
                    perceived_entities=[
                        {
                            "type": "self_voice",
                            "symbols": symbols,
                            "polyphonic": polyphonic and len(waveform) > 1,
                            "harmonics": harmonic_profile,
                        }
                    ],
                    internal_state={"sample_rate": sample_rate, "polyphonic": polyphonic},
                    narrative="Ina listened to her own synthesized voice.",
                )
                logger.attach_word_usage(
                    event_id,
                    speaker=child,
                    utterance=" ".join(str(s) for s in symbols),
                    words=[str(s) for s in symbols],
                )
                log_to_statusbox(f"[Voice] Logged self-voice feedback as event {event_id}.")
            except Exception as e:
                log_to_statusbox(f"[Voice] Failed to log self-voice feedback: {e}")
    else:
        log_to_statusbox("[Voice] No audio generated from symbolic request.")


# === New: Symbol Image Training ===
def train_from_symbol_images(child):
    from transformers.fractal_multidimensional_transformers import FractalTransformer

    import cv2

    transformer = FractalTransformer()
    symbol_dir = Path("AI_Children") / child / "memory" / "vision_session" / "generated_symbols"
    manifest_path = symbol_dir / "manifest.json"
    if not manifest_path.exists():
        print("[LangTrain] No symbol manifest found.")
        return

    with open(manifest_path, "r") as f:
        entries = json.load(f)

    for entry in entries:
        symbol = entry.get("symbol")
        path = symbol_dir / entry.get("image")
        if not path.exists():
            continue

        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        flat = img.flatten().tolist()
        fragment = {
            "modality": "image",
            "image_features": flat[:512],
            "tags": ["symbolic", "visual", "generated"],
            "summary": symbol,
            "emotions": {"focus": 0.3, "novelty": 0.6}
        }
        vec = transformer.encode_image_fragment(fragment)
        print(f"[LangTrain] Trained on symbol image: {symbol} | Importance: {vec['importance']}")


def _finite_symbolic_float(value: Any, default: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return numeric if math.isfinite(numeric) else float(default)


def _resolve_frequency_layers(fingerprint, base_freq, replication_cfg, symbol_id):
    source = fingerprint if isinstance(fingerprint, dict) else {}
    base_freq = _finite_symbolic_float(base_freq, 440.0)
    base_freq = min(MAX_SYMBOLIC_FREQUENCY_HZ, max(1.0, base_freq))

    freq_seq = source.get("frequency_layers")
    if not isinstance(freq_seq, list):
        freq_seq = source.get("partials")

    layers = []
    if isinstance(freq_seq, list):
        for idx, entry in enumerate(freq_seq[:MAX_SYMBOLIC_FREQUENCY_LAYERS]):
            freq_val = None
            gain = None
            if isinstance(entry, dict):
                freq_val = entry.get("freq") or entry.get("frequency")
                gain = entry.get("gain") or entry.get("weight") or entry.get("amp")
            elif isinstance(entry, (int, float)):
                freq_val = float(entry)
                gain = 1.0 / (idx + 1)

            if freq_val is None:
                continue
            freq_val = _finite_symbolic_float(freq_val, math.nan)
            if not math.isfinite(freq_val) or freq_val <= 0:
                continue
            freq_val = min(MAX_SYMBOLIC_FREQUENCY_HZ, max(1.0, freq_val))

            if gain is None:
                gain = 1.0 / (idx + 1)
            gain = _finite_symbolic_float(gain, 1.0 / (idx + 1))
            layers.append((freq_val, max(0.05, min(1.0, gain))))

    if layers:
        return layers

    cfg = replication_cfg if isinstance(replication_cfg, dict) else {}
    if not cfg.get("enabled"):
        return [(base_freq, 1.0)]

    ratios = cfg.get("ratios")
    if not isinstance(ratios, list) or not ratios:
        ratios = [1.0]
    ratios = ratios[:MAX_SYMBOLIC_FREQUENCY_RATIOS]

    amp_decay = _finite_symbolic_float(cfg.get("amplitude_decay", 0.8), 0.8)
    amp_decay = min(0.95, max(0.3, amp_decay))

    try:
        replicas = int(cfg.get("replicas_per_layer", 1))
    except (TypeError, ValueError, OverflowError):
        replicas = 1
    replicas = max(1, min(MAX_SYMBOLIC_REPLICAS_PER_LAYER, replicas))

    detune_cents = _finite_symbolic_float(cfg.get("detune_cents", 0.0), 0.0)
    detune_cents = min(MAX_SYMBOLIC_DETUNE_CENTS, max(0.0, detune_cents))

    min_freq = _finite_symbolic_float(cfg.get("min_frequency", 55.0), 55.0)
    max_freq = _finite_symbolic_float(cfg.get("max_frequency", 12000.0), 12000.0)
    min_freq = min(MAX_SYMBOLIC_FREQUENCY_HZ, max(1.0, min_freq))
    max_freq = min(MAX_SYMBOLIC_FREQUENCY_HZ, max(min_freq, max_freq))

    seed = _stable_symbol_seed(symbol_id) if symbol_id else 0

    def _clamp(freq):
        return min(max_freq, max(min_freq, freq))

    layers = []
    for idx, raw_ratio in enumerate(ratios):
        ratio = _finite_symbolic_float(raw_ratio, 1.0)
        if ratio == 0:
            ratio = 1.0
        ratio = max(-MAX_SYMBOLIC_FREQUENCY_RATIO, min(MAX_SYMBOLIC_FREQUENCY_RATIO, ratio))
        freq_val = _clamp(base_freq * ratio)
        gain = 1.0 if idx == 0 else pow(amp_decay, idx)
        layers.append((freq_val, gain))
        if len(layers) >= MAX_SYMBOLIC_FREQUENCY_LAYERS:
            break

        if replicas > 1 and detune_cents > 0:
            for rep in range(1, replicas):
                cents = detune_cents * rep
                bit_idx = (idx * 7) + rep
                sign = -1 if ((seed >> bit_idx) & 1) == 0 else 1
                detune_ratio = pow(2.0, (sign * cents) / 1200.0)
                freq_detuned = _clamp(freq_val * detune_ratio)
                layers.append((freq_detuned, gain * pow(amp_decay, rep * 0.5)))
                if len(layers) >= MAX_SYMBOLIC_FREQUENCY_LAYERS:
                    break
        if len(layers) >= MAX_SYMBOLIC_FREQUENCY_LAYERS:
            break

    return layers or [(base_freq, 1.0)]


def _build_symbolic_synthesis_plan(
    fingerprint,
    duration_ms,
    sr,
    *,
    symbol_id: Optional[str],
    replication_cfg: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Validate synthesis inputs and budgets without allocating audio arrays."""
    if not isinstance(fingerprint, dict):
        raise TypeError("Symbolic sound fingerprint must be a mapping.")

    sample_rate = _bounded_symbolic_sample_rate(sr)
    duration = _finite_symbolic_float(duration_ms, math.nan)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Symbolic voice duration must be a positive finite number.")

    max_duration_ms = (MAX_SYMBOLIC_RENDER_SAMPLES * 1000.0) / sample_rate
    if duration > max_duration_ms:
        raise ValueError(
            f"Symbolic voice render exceeds the {MAX_SYMBOLIC_RENDER_SAMPLES:,}-sample budget."
        )
    duration_s = duration / 1000.0
    sample_count = int(sample_rate * duration_s)
    if sample_count <= 0:
        raise ValueError("Symbolic voice duration is shorter than one sample.")

    pitch = _finite_symbolic_float(fingerprint.get("pitch_mean", 440), 440.0)
    freq = _finite_symbolic_float(fingerprint.get("dominant_freq", pitch), pitch)
    volume_db = _finite_symbolic_float(fingerprint.get("volume_db", -40), -40.0)
    volume = min(1.0, max(0.1, (volume_db + 60.0) / 60.0))
    silence = _finite_symbolic_float(fingerprint.get("silence_ratio", 0.1), 0.1)
    silence = min(1.0, max(0.0, silence))
    layers = _resolve_frequency_layers(fingerprint, freq, replication_cfg, symbol_id)
    work_units = sample_count * max(1, len(layers))
    if work_units > MAX_SYMBOLIC_RENDER_WORK:
        raise ValueError(
            f"Symbolic voice render exceeds the {MAX_SYMBOLIC_RENDER_WORK:,}-unit work budget."
        )

    return {
        "duration_s": duration_s,
        "sample_count": sample_count,
        "sample_rate": sample_rate,
        "frequency_layers": layers,
        "volume": volume,
        "silence_ratio": silence,
        "work_units": work_units,
    }


def _render_symbolic_synthesis_plan(plan: Dict[str, Any]):
    """Allocate audio only after the complete plan has passed its budgets."""
    import numpy as np

    sample_count = plan["sample_count"]
    t = np.linspace(0, plan["duration_s"], sample_count, False)
    waveform = np.zeros_like(t)
    for layer_freq, layer_gain in plan["frequency_layers"]:
        waveform += np.sin(2 * np.pi * layer_freq * t) * layer_gain

    peak = np.max(np.abs(waveform)) or 1.0
    waveform = (waveform / peak) * plan["volume"]

    envelope = np.linspace(0, 1, sample_count)
    waveform = waveform * envelope

    silence_len = int(sample_count * plan["silence_ratio"])
    waveform[:silence_len] = 0.0
    return waveform.astype(np.float32)


def synthesize_from_fingerprint(
    fingerprint,
    duration_ms=1500,
    sr=22050,
    *,
    symbol_id: Optional[str] = None,
    replication_cfg: Optional[Dict[str, Any]] = None,
):
    plan = _build_symbolic_synthesis_plan(
        fingerprint,
        duration_ms,
        sr,
        symbol_id=symbol_id,
        replication_cfg=replication_cfg,
    )
    return _render_symbolic_synthesis_plan(plan)


# === New: Book Text Training ===
def train_from_books(child):
    from transformers.fractal_multidimensional_transformers import FractalTransformer

    import fitz  # PyMuPDF

    config = load_config()
    book_path = Path(config.get("book_folder_path", "books/"))
    if not book_path.exists():
        print("[LangTrain] Book folder not found.")
        return

    transformer = FractalTransformer()
    all_texts = []

    for file in book_path.glob("*.pdf"):
        try:
            with fitz.open(file) as doc:
                text = "".join(page.get_text() for page in doc)
            all_texts.append(text)
        except Exception as e:
            print(f"[LangTrain] Failed to read {file}: {e}")

    for file in book_path.glob("*.txt"):
        try:
            text = file.read_text(encoding="utf-8")
            all_texts.append(text)
        except Exception as e:
            print(f"[LangTrain] Failed to read {file}: {e}")

    count = 0
    for text in all_texts:
        parts = [text[i:i+300] for i in range(0, len(text), 300)]
        for chunk in parts[:10]:
            fragment = {
                "summary": chunk,
                "tags": ["text", "book", "read"],
                "emotions": {"curiosity": 0.5, "focus": 0.4}
            }
            vec = transformer.encode(fragment)
            print(f"[LangTrain] Book fragment score: {vec['importance']}")
            count += 1

    print(f"[LangTrain] Total book chunks processed: {count}")

def summarize_known_words(child):
    vocab_path = Path("AI_Children") / child / "memory" / "symbol_to_token.json"
    if not vocab_path.exists():
        print("[LangLearn] No known vocabulary yet.")
        return
    with open(vocab_path, "r") as f:
        vocab = json.load(f)

    print("[LangLearn] Known vocabulary:")
    for sym, entry in vocab.items():
        print(f" - {entry['word']} (symbol: {sym}, uses: {entry['uses']})")
        groundings = describe_word_grounding(child, entry["word"])
        for grounding in groundings:
            tags = ", ".join(grounding.get("situation_tags", []))
            print(
                f"    ↳ grounded in event {grounding['event_id']} ({tags or 'no tags'})"
                f" — narrative: {grounding.get('narrative', '')}"
            )

def respond_to_word(child, word, *, base_path: Optional[Path] = None):
    vocab_path = _memory_root(child, base_path) / "symbol_to_token.json"
    symbol_map = load_sound_symbol_map(child, base_path)

    if not os.path.exists(vocab_path) or not symbol_map:
        print("[LangLearn] No vocab or symbol map found.")
        return

    if not ensure_word_grounded(child, word, base_path=base_path):
        print(f"[LangLearn] Cannot respond with '{word}' without experiential grounding.")
        return

    with open(vocab_path, "r") as f:
        vocab = json.load(f)
    for sym, entry in vocab.items():
        if entry.get("word", "").lower() == word.lower():
            clip = symbol_map.get(sym, {}).get("clip")
            if clip:
                clip_path = _memory_root(child, base_path) / "audio_session" / clip
                if clip_path.exists():
                    print(f"[LangLearn] Responding with: {word} → {clip_path.name}")
                    try:
                        from pydub import AudioSegment
                        from pydub.playback import play

                        audio = AudioSegment.from_file(clip_path)
                        play(audio)
                    except Exception as exc:
                        print(f"[LangLearn] Failed to play {clip_path.name}: {exc}")
            describe_word_grounding(child, word, base_path=base_path, verbose=True)
            return
    print(f"[LangLearn] No audio response found for: '{word}'")


def _build_reply_transformer_insights(
    symbols: List[str],
    vocab: Dict[str, Any],
    unknown: List[str],
) -> Optional[Dict[str, Any]]:
    known_words = [
        str((vocab.get(sym, {}) or {}).get("word") or sym).strip()
        for sym in symbols
        if str((vocab.get(sym, {}) or {}).get("word") or sym).strip()
    ]
    seed_inputs = []
    for value in known_words + list(unknown[:4]) + list(symbols[:4]):
        token = str(value or "").strip()
        if token and token not in seed_inputs:
            seed_inputs.append(token)

    insights: Dict[str, Any] = {}

    if seed_inputs:
        try:
            from transformers.seedling_transformer import SeedlingTransformer

            germinated = SeedlingTransformer(seed=_stable_symbol_seed("|".join(seed_inputs))).germinate(seed_inputs[:8])
            clusters = germinated.get("clusters") if isinstance(germinated, dict) else {}
            seeds = germinated.get("seeds") if isinstance(germinated, dict) else {}
            seed_suggestions = []
            if isinstance(seeds, dict):
                for value in seeds.values():
                    token = str(value or "").strip()
                    if token and token not in seed_suggestions:
                        seed_suggestions.append(token)
            insights["seedling"] = {
                "cluster_count": len(clusters) if isinstance(clusters, dict) else 0,
                "seed_suggestions": seed_suggestions[:4],
            }
        except Exception:
            pass

    if symbols or known_words or unknown:
        try:
            from transformers.mycelial_transformer import MycelialTransformer

            result = MycelialTransformer(max_links=2).weave(
                {
                    "tags": list(symbols[:4]),
                    "fragments": list(unknown[:4]),
                    "text": list(known_words[:4]),
                }
            )
            pathways = result.get("pathways") if isinstance(result, dict) else []
            pathways = pathways if isinstance(pathways, list) else []
            insights["mycelial"] = {
                "pathway_count": len(pathways),
                "sample_pathways": [item for item in pathways[:4] if isinstance(item, dict)],
            }
        except Exception:
            pass

    return insights or None


def generate_symbolic_reply_from_text(
    text: str,
    *,
    child: str = "Inazuma_Yagami",
    base_path: Optional[Path] = None,
    max_symbols: int = 4,
    context: Optional[Dict[str, Any]] = None,
    playback: bool = True,
    record_path: Optional[str | Path] = None,
    record_format: str = "wav",
) -> Optional[Dict[str, Any]]:
    """
    Try to reply to a text prompt using Ina's known symbol vocabulary.
    Returns a dict with {"text", "symbols", "unknown"} or None if no match found.
    """
    from conversation_surface import lexical_surface
    surface_tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9']+", lexical_surface(text))]
    tokens = list(surface_tokens)
    if not tokens:
        return None

    reply_context: Dict[str, Any] = dict(context) if isinstance(context, dict) else {}
    from character_language import analyze_characters
    character_analysis = analyze_characters(
        text, known_words=reply_context.get("known_words") or (),
        expansions=reply_context.get("surface_expansions") or (),
    )
    reply_context["character_analysis"] = character_analysis
    from semantic_event import build_native_intent, build_semantic_event
    semantic_event = reply_context.get("semantic_event")
    if not isinstance(semantic_event, dict):
        semantic_event = build_semantic_event(text, reply_context.get("discourse"))
        reply_context["semantic_event"] = semantic_event
    native_intent = build_native_intent(semantic_event)
    reply_context["native_intent"] = native_intent
    guidance_consumer = "daw" if str(reply_context.get("source") or "").casefold() == "daw_window" else "speech"
    learned_media_guidance = load_output_guidance(child, guidance_consumer, base_path=base_path)
    reply_context.setdefault("learned_media_guidance", learned_media_guidance)

    links_payload = _load_text_vocab_links_scoped(child, base_path=base_path, words=tokens)
    linked_word_to_symbol = _build_text_vocab_word_symbol_index(links_payload) if links_payload else {}
    resolved_meanings = resolve_text_vocab_meanings(
        text, links_payload, child=child, context=reply_context
    ) if links_payload else []
    resolved_by_index = {item["token_index"]: item for item in resolved_meanings}
    language_context_shadow = _shadow_audit_text_vocab_mappings(
        text,
        tokens,
        links_payload,
        linked_word_to_symbol,
        child=child,
        context=reply_context,
    )
    lang_hint = guess_language_code(text)
    vocab: Dict[str, Any] = {}
    word_to_symbol: Dict[str, str] = {}
    embedding_index = []
    vocab_loaded = False
    projected_vocab = None
    projected_words = {}
    used_projection_exact = False
    try:
        from symbol_vocab_store import load_symbol_subset
        projected_vocab = load_symbol_subset(
            _memory_root(child, base_path) / "symbol_to_token.json", words=tokens[:256])
        if projected_vocab is not None:
            projected_words = {(entry.get("word") or "").lower(): symbol
                for symbol, entry in projected_vocab.items() if isinstance(entry, dict) and entry.get("word")}
    except Exception:
        projected_vocab = None

    def ensure_vocab_loaded():
        nonlocal vocab, word_to_symbol, embedding_index, vocab_loaded
        if vocab_loaded:
            return
        vocab = load_symbol_to_token(child, base_path=base_path)
        if not reply_context.get("require_exact_word_mapping") and _ensure_vocab_embeddings(vocab, language_hint=lang_hint):
            save_symbol_to_token(child, vocab, base_path)
        word_to_symbol = {
            (entry.get("word") or "").lower(): symbol
            for symbol, entry in vocab.items()
            if isinstance(entry, dict) and entry.get("word")
        }
        embedding_index = []
        for sym, entry in vocab.items():
            if not isinstance(entry, dict):
                continue
            emb = entry.get("embedding")
            if isinstance(emb, list) and emb:
                embedding_index.append((sym, emb, entry.get("language")))
        vocab_loaded = True

    exact_only = reply_context.get("require_exact_word_mapping") is True
    preserve_occurrences = reply_context.get("preserve_token_occurrences") is True
    matched: List[str] = []
    matched_source_indexes = []
    unknown: List[str] = []
    seen = set()

    def admit(symbol, source_index):
        if preserve_occurrences or symbol not in seen:
            matched.append(symbol); matched_source_indexes.append(source_index); seen.add(symbol)

    for token_index, tok in enumerate(tokens):
        resolved_meaning = resolved_by_index.get(token_index)
        sym = (resolved_meaning or {}).get("symbol") or linked_word_to_symbol.get(tok)
        if sym:
            admit(sym, token_index)
            continue

        sym = projected_words.get(tok) if not vocab_loaded else None
        if sym:
            used_projection_exact = True
            vocab.update(projected_vocab or {})
            admit(sym, token_index)
            continue
        ensure_vocab_loaded()
        sym = word_to_symbol.get(tok)
        if sym:
            admit(sym, token_index)
            continue

        if exact_only:
            if tok not in unknown:unknown.append(tok)
            continue
        tok_emb = _EMBEDDER.embed_text(tok, language=lang_hint)
        best_sym = None
        best_sim = 0.0
        for sym_id, emb, lang in embedding_index:
            if sym_id in seen:
                continue
            if lang_hint != "und" and lang and lang != lang_hint:
                continue
            sim = _EMBEDDER.cosine(tok_emb, emb)
            if sim > 0.42 and sim > best_sim:
                best_sim = sim
                best_sym = sym_id
        if best_sym:
            admit(best_sym, token_index)
        elif tok not in unknown:
            unknown.append(tok)

    if unknown and not exact_only:
        seed_self_question(
            "What symbols align with the word(s): " + ", ".join(unknown[:6])
        )

    if not matched:
        return None

    symbol_limit = adaptive_symbol_limit(
        text, max_symbols, child=child, available_symbols=len(matched), context=reply_context
    )
    symbols_to_speak = matched[:symbol_limit]
    try:
        speak_symbolically(
            symbols_to_speak,
            child=child,
            playback=playback,
            record_path=record_path,
            record_format=record_format,
        )
    except Exception:
        pass

    reply_context.setdefault("source_text", text)
    reply_context.setdefault("tokens", tokens)
    reply_tags = ["symbolic_reply"]
    for tag in _words_from_value(reply_context.get("tags")):
        if tag not in reply_tags:
            reply_tags.append(tag)
    reply_context["tags"] = reply_tags

    if used_projection_exact and not vocab_loaded:
        # Preserve the matched-symbol metadata used by realisation/insights,
        # including symbols selected by the independent learned-link route.
        try:
            projected_matched = load_symbol_subset(
                _memory_root(child, base_path) / "symbol_to_token.json", symbols=symbols_to_speak)
            if projected_matched is None:
                ensure_vocab_loaded()
            else:
                vocab.update(projected_matched)
        except Exception:
            ensure_vocab_loaded()

    dual_message = build_dual_symbolic_message(
        symbols_to_speak,
        child=child,
        base_path=base_path,
        context=reply_context,
        fallback_to_symbol_to_token=False,
        native_style="glyphs",
        symbol_to_token_vocab=vocab if vocab_loaded or used_projection_exact else None,
    )
    fallback_text = " ".join(symbols_to_speak)
    transformer_insights = _build_reply_transformer_insights(symbols_to_speak, vocab, unknown)
    return {
        "text": (dual_message or {}).get("text") or fallback_text,
        "symbols": symbols_to_speak,
        "symbol_source_indexes": matched_source_indexes[:symbol_limit],
        "selected_mapping_policy": "explicit_or_contextual_links_only" if exact_only else "existing_symbol_selection",
        "token_occurrences_preserved": preserve_occurrences,
        "unknown": unknown,
        "native_text": (dual_message or {}).get("native_text"),
        "gloss_text": (dual_message or {}).get("gloss_text"),
        "unresolved_symbols": (dual_message or {}).get("unresolved_symbols") or [],
        "native_sources": (dual_message or {}).get("native_sources") or {},
        "gloss_sources": (dual_message or {}).get("gloss_sources") or {},
        "transformer_insights": transformer_insights,
        "length_profile": text_length_profile(text),
        "symbol_limit": symbol_limit,
        "language_context_shadow": language_context_shadow,
        "resolved_meanings": resolved_meanings,
        "character_analysis": character_analysis,
        "learned_media_guidance": learned_media_guidance,
        "semantic_event": semantic_event,
        "native_intent": native_intent,
        "expression_intent": (dual_message or {}).get("expression_intent"),
        "expression_realisation": (dual_message or {}).get("expression_realisation"),
        "expression_realisations": (dual_message or {}).get("expression_realisations") or [],
    }


def ensure_word_grounded(
    child: str,
    word: str,
    *,
    base_path: Optional[Path] = None,
) -> bool:
    """Ensure that a word is backed by experiential memory before use."""

    word = semantic_text_candidate(word)
    if not word:
        return False
    if is_word_grounded(child, word, base_path=base_path):
        return True

    groundings = describe_word_grounding(child, word, base_path=base_path)
    if groundings:
        context = ", ".join(g.get("event_id", "?") for g in groundings)
        seed_self_question(
            f"I recall events {context} but they do not ground '{word}' sufficiently."
        )
    else:
        seed_self_question(
            f"What experience grounds the word '{word}'? I should ask for clarification."
        )
    return False


# === Experience Graph Queries ===
def load_experience_graph(child: str, base_path: Optional[Path] = None) -> Dict[str, Any]:
    base = Path(base_path) if base_path else Path("AI_Children")
    path = base / child / "memory" / "experiences" / "experience_graph.json"
    if not path.exists():
        return {"events": [], "edges": [], "words_index": {}}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {"events": [], "edges": [], "words_index": {}}


def describe_word_grounding(
    child: str,
    word: str,
    *,
    base_path: Optional[Path] = None,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """Return the experiences that ground a given word."""

    graph = load_experience_graph(child, base_path)
    grounded_events: List[Dict[str, Any]] = []
    target = word.lower()
    for event in graph.get("events", []):
        for usage in event.get("word_usage", []):
            if target in [w.lower() for w in usage.get("words", [])]:
                result = {
                    "event_id": event.get("id"),
                    "timestamp": event.get("timestamp"),
                    "situation_tags": event.get("situation_tags", []),
                    "narrative": event.get("narrative", ""),
                    "speaker": usage.get("speaker"),
                    "utterance": usage.get("utterance"),
                    "words": usage.get("words", []),
                }
                grounded_events.append(result)
                if verbose:
                    tags = ", ".join(result["situation_tags"])
                    print(
                        f"[LangLearn] Experience grounding for '{word}': event {result['event_id']}"
                        f" ({tags or 'no tags'}) — utterance '{usage.get('utterance')}'"
                    )
    return grounded_events


def suggest_words_for_context(
    child: str,
    *,
    situation_tags: Optional[Iterable[str]] = None,
    entity_labels: Optional[Iterable[str]] = None,
    base_path: Optional[Path] = None,
) -> List[str]:
    """Suggest vocabulary grounded in experiences matching the context."""

    graph = load_experience_graph(child, base_path)
    tags = set(tag.lower() for tag in (situation_tags or []))
    entities = set(label.lower() for label in (entity_labels or []))
    candidates: Dict[str, int] = {}

    for event in graph.get("events", []):
        event_tags = {tag.lower() for tag in event.get("situation_tags", [])}
        event_entities = {ent.lower() for ent in event.get("entities", [])}
        if tags and not tags.intersection(event_tags):
            continue
        if entities and not entities.intersection(event_entities):
            continue
        for usage in event.get("word_usage", []):
            for word in usage.get("words", []):
                candidates[word] = candidates.get(word, 0) + 1

    return sorted(candidates, key=lambda w: (-candidates[w], w))


def is_word_grounded(child: str, word: str, base_path: Optional[Path] = None) -> bool:
    """Check whether a vocabulary item is backed by at least one experience."""

    graph = load_experience_graph(child, base_path)
    target = word.lower()
    index = graph.get("words_index", {})
    if target in index and index[target]:
        return True
    for event in graph.get("events", []):
        for usage in event.get("word_usage", []):
            if target in [w.lower() for w in usage.get("words", [])]:
                return True
    return False

if __name__ == "__main__":
    config = load_config()
    child = config.get("current_child", "default_child")

    from transformers.fractal_multidimensional_transformers import FractalTransformer

    transformer = FractalTransformer()
    symbol_map = load_sound_symbol_map(child)
    fragments = load_fragments(child)

    print(f"[LangLearn] Loaded {len(fragments)} fragments and {len(symbol_map)} sound symbols.")
    summarize_known_words(child)
