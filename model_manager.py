# === model_manager.py (Final Rewrite + Module Awareness) ===

import json
import time
import subprocess
import sqlite3
import hashlib
import uuid
import threading
import os
import sys
import random
import signal
import gc
import traceback
import math
import precision_memory_map
from config_layers import load_config
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from gui_hook import log_to_statusbox
from alignment.metrics import evaluate_alignment
from alignment import check_action
from deep_recall import DeepRecallConfig, DeepRecallManager
from memory_graph import MEMORY_TIERS, MemoryManager
from self_reflection_core import SelfReflectionCore
from self_adjustment_scheduler import SelfAdjustmentScheduler
from continuity_manager import ContinuityManager, continuity_improvement_evidence
from intuition_engine import QuantumIntuitionEngine
from fragment_health import scan_fragment_integrity
from fragment_repair import process_corrupt_queue
from io_utils import atomic_write_json
from memory_index import ensure_memory_index_db, index_is_current, touch_fragments
from resource_envelope import cgroup_status, desired_limits
from discord_runtime import typed_outbox_path
from self_read_policy import SELF_READ_FOCUS_ENV, self_read_focus_from_emotions
from learned_media_lessons import load_output_guidance
from creative_experience import begin_experience, record_experiment, experience_command_fields
from runtime_state import (
    get_inastate_snapshot, update_inastate_many,
    append_inastate_queue, get_inastate as _runtime_get_inastate,
    increment_inastate_metric as _runtime_increment_metric,
    set_inastate_metric as _runtime_set_metric, update_inastate as _runtime_update_inastate,
    seed_self_question as _runtime_seed_self_question,
    set_self_question_hidden as _runtime_set_self_question_hidden,
    mark_self_question_resolved as _runtime_mark_self_question_resolved,
    create_self_question_help_request as _runtime_create_self_question_help_request,
    record_self_question_evidence as _runtime_record_self_question_evidence,
    append_typed_outbox_entry as _runtime_append_typed_outbox_entry,
)
from ina_desktop.client import workspace_command_environment
from storage_layout import fast_runtime_path
from storage_vitals import sample_storage_vitals
from io_pressure import active_pressure
from movement_drive import calculate_movement_urge
from voice_identity import conversation_urge_influence
from voice_cognition_trace import record_voice_cognition
from operator_permissions import (
    FAST_RUNTIME_PERMISSION_TYPE,
    OPERATOR_PERMISSION_KEY,
    attach_storage_permission_requests,
)
from github_submission import append_github_issue_entry, get_github_submission_config, github_delivery_request_path, labels_for_kind, report_github_finding, request_github_delivery
from transformers.fractal_multidimensional_transformers import FractalTransformer
from cognition_runtime import (
    CapabilityRegistry, CapabilitySpec, CognitionRuntime, CognitiveContext,
    CostEstimate, ExistingSchedulerAdapter, ResourceBudget, ResultBus,
    capability_specs_from_task_profiles,
)
from cognition_runtime.default_capabilities import build_task_profiles
from thought_processor import ThoughtProcessor

try:
    from ina_process import psutil
except ImportError:  # pragma: no cover - optional dependency
    psutil = None

config = load_config()
CHILD = config.get("current_child", "Inazuma_Yagami")
MEMORY_PATH = Path("AI_Children") / CHILD / "memory"
SELF_READ_PREF_PATH = MEMORY_PATH / "self_read_preferences.json"
RAW_FILE_MANAGER_STATE_PATH = MEMORY_PATH / "raw_file_manager_state.json"
_REFLECTION_LOG = Path("AI_Children") / CHILD / "identity" / "self_reflection.json"
RUNNING_MODULES_PATH = Path("running_modules.json")
_SEMANTIC_SCAFFOLD_PATH = MEMORY_PATH / "semantic_scaffold.json"
TYPED_OUTBOX_PATH = typed_outbox_path(CHILD, config)
GITHUB_SUBMISSION_STATE_PATH = MEMORY_PATH / "github_submission_state.json"
_RESOURCE_BUDGET = ResourceBudget(
    config_loader=load_config, envelope_reader=cgroup_status, desired_reader=desired_limits,
)
_COGNITION_RUNTIME: Optional[CognitionRuntime] = None
_COGNITION_RUNTIME_LOCK = threading.RLock()
_THOUGHT_PROCESSOR = ThoughtProcessor()
_DECISION_PANIC_LOG_PATH = MEMORY_PATH / "decision_panic_log.jsonl"
_FRAGMENT_HEALTH_PATH = MEMORY_PATH / "fragment_integrity.json"

_DEFAULT_SELF_READ_SOURCE_CHOICES = {
    "code": True,
    "music": True,
    "books": True,
    "venv": False,
    "github_history": True,
    "discord_history": True,
}

_MEMORY_GUARD_DEFAULTS = {
    "enabled": True,
    "ram_soft_percent": 35.0,
    "ram_hard_percent": 45.0,
    "swap_soft_percent": 5.0,
    "swap_hard_percent": 10.0,
    "min_available_gb": 8.0,
    "ina_soft_gb": 0.0,
    "ina_hard_gb": 0.0,
    "shed_on_soft": False,
    "shed_on_hard": True,
    "shed_cooldown_sec": 45.0,
    "shed_process_patterns": [],
    "queue_enabled": False,
    "queue_ram_used_gb": 0.0,
    "queue_swap_used_gb": 0.0,
    "queue_max_items": 64,
    "queue_event_cooldown_sec": 20.0,
    "queue_auto_shed": True,
    "queue_process_cooldown_sec": 30.0,
    "log_cooldown_sec": 120.0,
}
_META_ARBITRATION_DEFAULTS = {
    "enabled": True,
    "activation_threshold": 0.35,
    "conflict_margin": 0.12,
    "conflict_min_level": 0.3,
    "indecision_horizon_sec": 180.0,
    "resolution_decay": 0.55,
    "narrowing_gain": 0.35,
    "narrowing_band_high": 0.24,
    "narrowing_band_low": 0.08,
    "boost_gain": 0.22,
    "suppression_gain": 0.18,
    "stall_action_window_sec": 30.0,
    "log_discomfort_threshold": 0.65,
    "log_cooldown_sec": 90.0,
    "panic_enabled": True,
    "panic_discomfort_threshold": 0.82,
    "panic_conflict_threshold": 0.55,
    "panic_indecision_sec": 240.0,
    "panic_repeat_sec": 90.0,
    "panic_popup_enabled": True,
    "panic_popup_cooldown_sec": 300.0,
    "need_aliases_enabled": True,
    "auto_generate_need_aliases": True,
    "alias_prefix": "sym_need_",
}
_NEED_CANONICAL_VARIABLES = {
    "reversibility_estimate": {
        "description": "Estimated reversibility of candidate actions before committing.",
        "default_probe": "simulate action on shadow state",
        "default_provider_modules": ["logic_engine.py", "predictive_layer.py"],
        "default_output": "scalar [-1..1] where +1 is reversible",
    },
    "urgency_signal": {
        "description": "Relative urgency gradient to break ties across active urges.",
        "default_probe": "compare delayed-cost delta across candidate actions",
        "default_provider_modules": ["predictive_layer.py", "emotion_engine.py"],
        "default_output": "scalar [0..1] where higher means immediate action cost of delay",
    },
    "context_scope": {
        "description": "How complete and bounded the current decision context is.",
        "default_probe": "measure coverage of relevant world/self context channels",
        "default_provider_modules": ["memory_graph.py", "logic_engine.py"],
        "default_output": "scalar [0..1] where higher means sufficient context coverage",
    },
}
_MEMORY_GUARD_CHECK_INTERVAL = 5.0
_last_memory_guard_check = 0.0
_last_memory_guard_log = 0.0
_last_memory_guard_key: Optional[tuple] = None
_memory_guard_state: Dict[str, Any] = {"level": "unknown"}
_last_memory_shed_ts = 0.0
_last_memory_queue_event_ts = 0.0
_last_memory_queue_process_ts = 0.0
_RUNTIME_HEARTBEAT_INTERVAL = 30.0
_last_runtime_heartbeat = 0.0
_STORAGE_VITALS_INTERVAL = 60.0
_last_storage_vitals = 0.0
_REFLECTION_JOURNAL_INTERVAL_SECONDS = 24 * 60 * 60
_REFLECTION_JOURNAL_STATE_KEY = "reflection_journal_state"
_PROCESS_SCHEDULER_RUNTIME_STATE_PATH = MEMORY_PATH / "process_scheduler_state.json"
_PROCESS_SCHEDULER_STATE_PATH = _PROCESS_SCHEDULER_RUNTIME_STATE_PATH
_PROCESS_SCHEDULER_TICK_INTERVAL = 5.0
_RESOURCE_VITALS_STALE_SEC = 180.0
_last_process_scheduler_tick = 0.0
_scheduler_process_cpu_samples = {}
_PROCESS_SCHEDULER_DEFAULTS = {
    "enabled": True,
    "max_queue_slots": 10,
    "max_parallel_tasks": 2,
    "max_memory_heavy_tasks": 1,
    "max_cpu_heavy_tasks": 2,
    "max_gpu_tasks": 1,
    "cpu_soft_percent": 70.0,
    "cpu_hard_percent": 85.0,
    "gpu_soft_percent": 70.0,
    "gpu_hard_percent": 90.0,
    "history_limit": 512,
    "history_window_hours": 24.0,
    "decision_limit": 24,
    "track_gpu": True,
    "memory_budget_enabled": True,
    "max_total_rss_gb": 96.0,
    "max_managed_rss_gb": 72.0,
    "min_available_gb": 8.0,
    "memory_estimate_low_gb": 0.75,
    "memory_estimate_medium_gb": 3.0,
    "memory_estimate_high_gb": 12.0,
    "terminate_over_budget_tasks": True,
    "terminate_grace_sec": 10.0,
}
_ATTENTION_POLICY_DEFAULTS = {
    "enabled": True,
    "suppress_vision_for_memory_lane": True,
    "suppress_vision_for_focus": True,
    "deep_focus_threshold": 0.72,
    "queue_pressure_depth": 3,
    "vision_cpu_soft_percent": 70.0,
    "audio_cpu_hard_percent": 84.0,
    "suppress_audio_on_hard_guard": True,
    "suppress_vision_during_dream": True,
    "suppress_audio_during_dream": True,
    "default_request_ttl_sec": 300.0,
    "max_request_ttl_sec": 1800.0,
}
_PROCESS_TASK_PROFILES = build_task_profiles(CHILD)

_BUNDLE_POLICY_DEFAULTS = {
    "enabled": False,
    "allow_apply": False,
    "cooldown_seconds": 3600.0,
    "max_files_per_bundle": 10_000,
    "max_bundle_bytes": 512 * 1024 * 1024,
    "max_file_bytes": 256 * 1024,
    "bundle_dir": "bundles",
    "write_manifest": True,
    "follow_symlinks": False,
    "default_include": [],
    "default_exclude": [],
    "allowed_roots": [],
    "exclude_dirs": [],
}
_FRAGMENT_REPAIR_DEFAULTS = {
    "enabled": True,
    "mode": "repair",  # quarantine | delete | repair | inspect
    "require_intent": True,
    "consume_intent": True,
    "cooldown_seconds": 900.0,
    "max_actions_per_pass": 3,
    "max_repair_bytes": 256 * 1024,
    "quarantine_dir": "fragments/corrupt",
    "pending_delete_dir": "fragments/pending_delete",
}

def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return default


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clamp_percent(value: Any, default: float) -> float:
    coerced = _coerce_float(value, default)
    return max(0.0, min(100.0, coerced))


def _clamp_positive(value: Any, default: float) -> float:
    coerced = _coerce_float(value, default)
    return coerced if coerced >= 0.0 else default


def _coerce_str_list(value: Any) -> List[str]:
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if item]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def _parse_utc_datetime(value: Any) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except Exception:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def _resource_vitals_ram_gb(payload: Optional[Dict[str, Any]]) -> float:
    if not isinstance(payload, dict):
        return 0.0
    bytes_value = max(0.0, _coerce_float(payload.get("ina_ram_bytes"), 0.0))
    if bytes_value <= 0.0:
        return 0.0
    return round(bytes_value / (1024.0 ** 3), 3)


def _resource_module_ram_gb(entry: Optional[Dict[str, Any]]) -> float:
    if not isinstance(entry, dict):
        return 0.0
    bytes_value = max(0.0, _coerce_float(entry.get("ram_bytes"), 0.0))
    if bytes_value <= 0.0:
        return 0.0
    return round(bytes_value / (1024.0 ** 3), 3)


def _fresh_resource_vitals(max_age_sec: float = _RESOURCE_VITALS_STALE_SEC) -> Dict[str, Any]:
    payload = get_inastate("resource_vitals") or {}
    if not isinstance(payload, dict):
        return {}
    timestamp = _parse_utc_datetime(payload.get("timestamp") or payload.get("updated_at"))
    if timestamp is None:
        return {}
    age = (datetime.now(timezone.utc) - timestamp).total_seconds()
    if age < 0:
        age = 0.0
    if max_age_sec > 0 and age > max_age_sec:
        return {}
    return payload


def _ina_process_tree_rss_gb() -> float:
    if psutil is None:
        return 0.0
    try:
        root = psutil.Process(os.getpid())
    except Exception:
        return 0.0
    procs = [root]
    try:
        procs.extend(root.children(recursive=True))
    except Exception:
        pass

    rss_bytes = 0
    for proc in procs:
        try:
            rss_bytes += int(proc.memory_info().rss)
        except Exception:
            continue
    return rss_bytes / (1024.0 ** 3)


def _ina_cgroup_memory_gb() -> float:
    try:
        status = cgroup_status()
        current = status.get("ram_current_bytes")
        if status.get("enforced") and isinstance(current, int):
            return max(0.0, current / (1024.0 ** 3))
    except Exception:
        pass
    return 0.0


def _trim_allocator_memory() -> bool:
    """
    Best-effort trim for glibc allocators on Linux to return free arenas.
    Safe no-op when unavailable.
    """
    try:
        import ctypes  # local import to avoid hard dependency

        libc = ctypes.CDLL("libc.so.6")
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
            return True
    except Exception:
        return False
    return False


def _memory_guard_limits(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    guard_raw = cfg.get("memory_guard") if isinstance(cfg, dict) else None
    guard = guard_raw if isinstance(guard_raw, dict) else {}

    limits = _MEMORY_GUARD_DEFAULTS.copy()
    limits["enabled"] = _coerce_bool(guard.get("enabled", limits["enabled"]), limits["enabled"])

    for key in ("ram_soft_percent", "ram_hard_percent", "swap_soft_percent", "swap_hard_percent"):
        if key in guard:
            limits[key] = _clamp_percent(guard.get(key), limits[key])

    if "min_available_gb" in guard:
        limits["min_available_gb"] = _clamp_positive(guard.get("min_available_gb"), limits["min_available_gb"])
    if "ina_soft_gb" in guard:
        limits["ina_soft_gb"] = _clamp_positive(guard.get("ina_soft_gb"), limits["ina_soft_gb"])
    if "ina_hard_gb" in guard:
        limits["ina_hard_gb"] = _clamp_positive(guard.get("ina_hard_gb"), limits["ina_hard_gb"])
    if "shed_on_soft" in guard:
        limits["shed_on_soft"] = _coerce_bool(guard.get("shed_on_soft"), limits["shed_on_soft"])
    if "shed_on_hard" in guard:
        limits["shed_on_hard"] = _coerce_bool(guard.get("shed_on_hard"), limits["shed_on_hard"])
    if "shed_cooldown_sec" in guard:
        limits["shed_cooldown_sec"] = _clamp_positive(guard.get("shed_cooldown_sec"), limits["shed_cooldown_sec"])
    if "shed_process_patterns" in guard:
        limits["shed_process_patterns"] = _coerce_str_list(guard.get("shed_process_patterns"))
    if "queue_enabled" in guard:
        limits["queue_enabled"] = _coerce_bool(guard.get("queue_enabled"), limits["queue_enabled"])
    if "queue_ram_used_gb" in guard:
        limits["queue_ram_used_gb"] = _clamp_positive(guard.get("queue_ram_used_gb"), limits["queue_ram_used_gb"])
    if "queue_swap_used_gb" in guard:
        limits["queue_swap_used_gb"] = _clamp_positive(guard.get("queue_swap_used_gb"), limits["queue_swap_used_gb"])
    if "queue_max_items" in guard:
        limits["queue_max_items"] = max(1, _coerce_int(guard.get("queue_max_items"), int(limits["queue_max_items"])))
    if "queue_event_cooldown_sec" in guard:
        limits["queue_event_cooldown_sec"] = _clamp_positive(
            guard.get("queue_event_cooldown_sec"), limits["queue_event_cooldown_sec"]
        )
    if "queue_auto_shed" in guard:
        limits["queue_auto_shed"] = _coerce_bool(guard.get("queue_auto_shed"), limits["queue_auto_shed"])
    if "queue_process_cooldown_sec" in guard:
        limits["queue_process_cooldown_sec"] = _clamp_positive(
            guard.get("queue_process_cooldown_sec"), limits["queue_process_cooldown_sec"]
        )
    if "log_cooldown_sec" in guard:
        limits["log_cooldown_sec"] = _clamp_positive(guard.get("log_cooldown_sec"), limits["log_cooldown_sec"])

    if "ram_hard_percent" not in guard:
        try:
            fraction = float(cfg.get("max_ram_fraction"))
        except (TypeError, ValueError):
            fraction = None
        if fraction is not None and fraction > 0:
            hard = max(0.0, min(100.0, fraction * 100.0))
            limits["ram_hard_percent"] = hard
            limits["ram_soft_percent"] = min(limits["ram_soft_percent"], hard * 0.85)

    limits["ram_soft_percent"] = min(limits["ram_soft_percent"], limits["ram_hard_percent"])
    limits["swap_soft_percent"] = min(limits["swap_soft_percent"], limits["swap_hard_percent"])
    envelope = desired_limits(cfg)
    envelope_hard_gb = float(envelope.get("ram_limit_bytes", 0)) / (1024.0 ** 3)
    if envelope.get("enabled") and envelope_hard_gb > 0:
        if limits["ina_hard_gb"] <= 0:
            limits["ina_hard_gb"] = envelope_hard_gb
        else:
            limits["ina_hard_gb"] = min(limits["ina_hard_gb"], envelope_hard_gb)
    if limits["ina_hard_gb"] > 0:
        if limits["ina_soft_gb"] <= 0:
            limits["ina_soft_gb"] = max(0.0, limits["ina_hard_gb"] * 0.85)
        else:
            limits["ina_soft_gb"] = min(limits["ina_soft_gb"], limits["ina_hard_gb"])
    limits["resource_envelope_required"] = bool(envelope.get("required"))
    limits["resource_envelope_ram_gb"] = round(envelope_hard_gb, 3)
    limits["resource_envelope_swap_gb"] = round(float(envelope.get("swap_limit_bytes", 0)) / (1024.0 ** 3), 3)
    return limits


def _meta_arbitration_limits(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    raw = cfg.get("meta_arbitration") if isinstance(cfg, dict) else None
    section = raw if isinstance(raw, dict) else {}

    limits = _META_ARBITRATION_DEFAULTS.copy()
    limits["enabled"] = _coerce_bool(section.get("enabled", limits["enabled"]), limits["enabled"])
    limits["panic_enabled"] = _coerce_bool(section.get("panic_enabled", limits["panic_enabled"]), limits["panic_enabled"])
    limits["panic_popup_enabled"] = _coerce_bool(
        section.get("panic_popup_enabled", limits["panic_popup_enabled"]),
        limits["panic_popup_enabled"],
    )
    limits["need_aliases_enabled"] = _coerce_bool(
        section.get("need_aliases_enabled", limits["need_aliases_enabled"]),
        limits["need_aliases_enabled"],
    )
    limits["auto_generate_need_aliases"] = _coerce_bool(
        section.get("auto_generate_need_aliases", limits["auto_generate_need_aliases"]),
        limits["auto_generate_need_aliases"],
    )

    for key in (
        "activation_threshold",
        "conflict_margin",
        "conflict_min_level",
        "resolution_decay",
        "narrowing_gain",
        "narrowing_band_high",
        "narrowing_band_low",
        "boost_gain",
        "suppression_gain",
        "log_discomfort_threshold",
        "panic_discomfort_threshold",
        "panic_conflict_threshold",
    ):
        if key in section:
            limits[key] = _clamp01(section.get(key), default=limits[key])

    for key in (
        "indecision_horizon_sec",
        "stall_action_window_sec",
        "log_cooldown_sec",
        "panic_indecision_sec",
        "panic_repeat_sec",
        "panic_popup_cooldown_sec",
    ):
        if key in section:
            limits[key] = _clamp_positive(section.get(key), limits[key])

    limits["conflict_margin"] = max(0.01, limits["conflict_margin"])
    limits["indecision_horizon_sec"] = max(5.0, limits["indecision_horizon_sec"])
    limits["stall_action_window_sec"] = max(1.0, limits["stall_action_window_sec"])
    limits["panic_indecision_sec"] = max(10.0, limits["panic_indecision_sec"])
    limits["panic_repeat_sec"] = max(10.0, limits["panic_repeat_sec"])
    limits["panic_popup_cooldown_sec"] = max(30.0, limits["panic_popup_cooldown_sec"])
    limits["resolution_decay"] = min(1.0, max(0.0, limits["resolution_decay"]))
    alias_prefix = section.get("alias_prefix")
    if isinstance(alias_prefix, str) and alias_prefix.strip():
        limits["alias_prefix"] = alias_prefix.strip().lower()
    if not str(limits.get("alias_prefix", "")).startswith("sym_need_"):
        limits["alias_prefix"] = "sym_need_"
    limits["narrowing_band_high"] = max(0.01, limits["narrowing_band_high"])
    limits["narrowing_band_low"] = max(0.0, limits["narrowing_band_low"])
    if limits["narrowing_band_low"] > limits["narrowing_band_high"]:
        limits["narrowing_band_low"], limits["narrowing_band_high"] = (
            limits["narrowing_band_high"],
            limits["narrowing_band_low"],
        )
    return limits


def _publish_memory_guard_state(state: Dict[str, Any]) -> None:
    global _last_memory_guard_key
    key = (
        state.get("level"),
        state.get("ram_percent"),
        state.get("swap_percent"),
        state.get("ram_available_gb"),
        state.get("ina_rss_gb"),
    )
    if key == _last_memory_guard_key:
        return
    update_inastate("memory_guard", state)
    _last_memory_guard_key = key


def _maybe_log_memory_guard_state(state: Dict[str, Any], limits: Dict[str, Any]) -> None:
    global _last_memory_guard_log
    level = state.get("level")
    if level not in {"soft", "hard"}:
        return
    now = time.time()
    cooldown = float(limits.get("log_cooldown_sec", _MEMORY_GUARD_DEFAULTS["log_cooldown_sec"]))
    if _last_memory_guard_log and (now - _last_memory_guard_log) < cooldown:
        return
    _last_memory_guard_log = now
    ina_rss = state.get("ina_rss_gb")
    ina_text = f", Ina RSS {ina_rss}GB" if isinstance(ina_rss, (int, float)) else ""
    log_to_statusbox(
        "[Manager] Memory pressure "
        f"{level}: RAM {state.get('ram_percent')}% "
        f"(avail {state.get('ram_available_gb')}GB), "
        f"swap {state.get('swap_percent')}%{ina_text}. Deferring non-critical work."
    )


def _refresh_memory_guard_state(force: bool = False) -> Dict[str, Any]:
    global _memory_guard_state, _last_memory_guard_check
    now = time.time()
    if not force and _memory_guard_state and (now - _last_memory_guard_check) < _MEMORY_GUARD_CHECK_INTERVAL:
        return _memory_guard_state

    _last_memory_guard_check = now
    timestamp = datetime.now(timezone.utc).isoformat()
    limits = _memory_guard_limits()
    try:
        envelope_status = cgroup_status()
    except Exception as exc:
        envelope_status = {"enforced": False, "verification": "error", "reason": str(exc)}

    if psutil is None:
        state = {"timestamp": timestamp, "level": "unknown", "reason": "psutil_unavailable"}
    elif not limits.get("enabled", True):
        state = {"timestamp": timestamp, "level": "disabled", "limits": limits}
    else:
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        available_gb = vm.available / (1024.0 ** 3)
        process_tree_rss_gb = _ina_process_tree_rss_gb()
        cgroup_memory_gb = _ina_cgroup_memory_gb()
        ina_rss_gb = cgroup_memory_gb if cgroup_memory_gb > 0 else process_tree_rss_gb
        triggers = []
        level = "ok"

        hard = False
        if limits.get("resource_envelope_required") and not envelope_status.get("enforced"):
            triggers.append("hard_limit_unverified")
            hard = True
        if limits["min_available_gb"] > 0 and available_gb <= limits["min_available_gb"]:
            triggers.append("available_low")
            hard = True
        if limits["ram_hard_percent"] > 0 and vm.percent >= limits["ram_hard_percent"]:
            triggers.append("ram_hard")
            hard = True
        if limits["swap_hard_percent"] > 0 and swap.percent >= limits["swap_hard_percent"]:
            triggers.append("swap_hard")
            hard = True
        if limits["ina_hard_gb"] > 0 and ina_rss_gb >= limits["ina_hard_gb"]:
            triggers.append("ina_hard")
            hard = True

        if hard:
            level = "hard"
        else:
            soft = False
            if limits["ram_soft_percent"] > 0 and vm.percent >= limits["ram_soft_percent"]:
                triggers.append("ram_soft")
                soft = True
            if limits["swap_soft_percent"] > 0 and swap.percent >= limits["swap_soft_percent"]:
                triggers.append("swap_soft")
                soft = True
            if limits["ina_soft_gb"] > 0 and ina_rss_gb >= limits["ina_soft_gb"]:
                triggers.append("ina_soft")
                soft = True
            if soft:
                level = "soft"

        state = {
            "timestamp": timestamp,
            "level": level,
            "ram_percent": round(vm.percent, 1),
            "ram_used_gb": round(vm.used / (1024.0 ** 3), 2),
            "ram_available_gb": round(available_gb, 2),
            "swap_percent": round(swap.percent, 1),
            "swap_used_gb": round(swap.used / (1024.0 ** 3), 2),
            "ina_rss_gb": round(ina_rss_gb, 2),
            "ina_memory_source": "cgroup_v2" if cgroup_memory_gb > 0 else "process_tree_rss",
            "ina_process_tree_rss_gb": round(process_tree_rss_gb, 2),
            "resource_envelope": envelope_status,
            "limits": {
                "ram_soft_percent": limits["ram_soft_percent"],
                "ram_hard_percent": limits["ram_hard_percent"],
                "swap_soft_percent": limits["swap_soft_percent"],
                "swap_hard_percent": limits["swap_hard_percent"],
                "min_available_gb": limits["min_available_gb"],
                "ina_soft_gb": limits["ina_soft_gb"],
                "ina_hard_gb": limits["ina_hard_gb"],
                "resource_envelope_ram_gb": limits["resource_envelope_ram_gb"],
                "resource_envelope_swap_gb": limits["resource_envelope_swap_gb"],
                "queue_enabled": limits["queue_enabled"],
                "queue_ram_used_gb": limits["queue_ram_used_gb"],
                "queue_swap_used_gb": limits["queue_swap_used_gb"],
            },
            "triggers": triggers,
        }

    _memory_guard_state = state
    if isinstance(state, dict) and state.get("level") in {"soft", "hard"}:
        _maybe_log_memory_guard_state(state, limits)
    _publish_memory_guard_state(state)
    return state


def _process_scheduler_limits(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compatibility façade over cognition_runtime.resource_budget."""
    return _RESOURCE_BUDGET.scheduler_limits(cfg or load_config(), _PROCESS_SCHEDULER_DEFAULTS)


def _attention_policy(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    raw = cfg.get("attention_scheduler") if isinstance(cfg, dict) else None
    raw = raw if isinstance(raw, dict) else {}

    policy = _ATTENTION_POLICY_DEFAULTS.copy()
    for key in (
        "enabled",
        "suppress_vision_for_memory_lane",
        "suppress_vision_for_focus",
        "suppress_audio_on_hard_guard",
        "suppress_vision_during_dream",
        "suppress_audio_during_dream",
    ):
        if key in raw:
            policy[key] = _coerce_bool(raw.get(key), policy[key])
    for key in ("deep_focus_threshold",):
        if key in raw:
            policy[key] = _clamp01(raw.get(key), default=policy[key])
    for key in ("vision_cpu_soft_percent", "audio_cpu_hard_percent"):
        if key in raw:
            policy[key] = _clamp_percent(raw.get(key), policy[key])
    for key in ("default_request_ttl_sec", "max_request_ttl_sec"):
        if key in raw:
            policy[key] = max(1.0, _coerce_float(raw.get(key), policy[key]))
    if "queue_pressure_depth" in raw:
        policy["queue_pressure_depth"] = max(1, _coerce_int(raw.get("queue_pressure_depth"), int(policy["queue_pressure_depth"])))
    policy["default_request_ttl_sec"] = min(policy["default_request_ttl_sec"], policy["max_request_ttl_sec"])
    return policy


def _new_process_scheduler_state() -> Dict[str, Any]:
    return {
        "queue": [],
        "running": [],
        "history": [],
        "last_decisions": [],
        "resources": {},
        "slot_summary": {},
        "planner": {},
        "updated_at": None,
    }


def _scheduler_task_profile(task_key: str) -> Optional[Dict[str, Any]]:
    key = str(task_key or "").strip()
    profile = _PROCESS_TASK_PROFILES.get(key)
    if not profile:
        return None
    payload = dict(profile)
    payload["task_key"] = key
    return payload


def _scheduler_memory_estimate_gb(profile: Optional[Dict[str, Any]], limits: Optional[Dict[str, Any]] = None) -> float:
    if not isinstance(profile, dict):
        return 0.0
    explicit = max(0.0, _coerce_float(profile.get("memory_estimate_gb"), 0.0))
    if explicit > 0.0:
        return round(explicit, 3)
    limits = limits or _process_scheduler_limits()
    memory_class = str(profile.get("memory_class") or "").strip().lower()
    if memory_class == "high":
        return round(max(0.0, _coerce_float(limits.get("memory_estimate_high_gb"), 12.0)), 3)
    if memory_class == "medium":
        return round(max(0.0, _coerce_float(limits.get("memory_estimate_medium_gb"), 3.0)), 3)
    return round(max(0.0, _coerce_float(limits.get("memory_estimate_low_gb"), 0.75)), 3)


def _scheduler_task_memory_limit_gb(profile: Optional[Dict[str, Any]], limits: Optional[Dict[str, Any]] = None) -> float:
    if not isinstance(profile, dict):
        return 0.0
    explicit = max(0.0, _coerce_float(profile.get("memory_limit_gb"), 0.0))
    if explicit > 0.0:
        return round(explicit, 3)
    return 0.0


def _scheduler_entry_memory_usage_gb(entry: Dict[str, Any], limits: Optional[Dict[str, Any]] = None) -> float:
    rss_gb = max(0.0, _coerce_float(entry.get("rss_gb"), 0.0))
    if rss_gb > 0.0:
        return round(rss_gb, 3)
    resource_profile = entry.get("resource_profile") if isinstance(entry.get("resource_profile"), dict) else {}
    stored_estimate = max(0.0, _coerce_float(resource_profile.get("memory_estimate_gb"), 0.0))
    if stored_estimate > 0.0:
        return round(stored_estimate, 3)
    profile = _scheduler_task_profile(str(entry.get("task_key") or "")) or resource_profile
    return _scheduler_memory_estimate_gb(profile, limits)


def _scheduler_memory_overview(state: Dict[str, Any], resources: Dict[str, Any], limits: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    limits = limits or _process_scheduler_limits()
    running = state.get("running") if isinstance(state.get("running"), list) else []
    managed_running_rss_gb = round(
        sum(_scheduler_entry_memory_usage_gb(entry, limits) for entry in running if isinstance(entry, dict)),
        3,
    )
    return {
        "managed_running_rss_gb": managed_running_rss_gb,
        "total_rss_gb": round(max(0.0, _coerce_float(resources.get("ina_rss_gb"), 0.0)), 3),
        "ram_available_gb": round(max(0.0, _coerce_float(resources.get("ram_available_gb"), 0.0)), 3),
        "max_total_rss_gb": round(max(0.0, _coerce_float(limits.get("max_total_rss_gb"), 0.0)), 3),
        "max_managed_rss_gb": round(max(0.0, _coerce_float(limits.get("max_managed_rss_gb"), 0.0)), 3),
        "min_available_gb": round(max(0.0, _coerce_float(limits.get("min_available_gb"), 0.0)), 3),
        "ina_rss_source": str(resources.get("ina_rss_source") or "process_tree").strip() or "process_tree",
        "ina_process_tree_rss_gb": round(max(0.0, _coerce_float(resources.get("ina_process_tree_rss_gb"), 0.0)), 3),
        "resource_vitals_rss_gb": round(max(0.0, _coerce_float(resources.get("resource_vitals_rss_gb"), 0.0)), 3),
    }


def _scheduler_resource_profile(profile: Dict[str, Any], limits: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    limits = limits or _process_scheduler_limits()
    return {
        "kind": profile.get("kind"),
        "module": profile.get("module"),
        "memory_class": profile.get("memory_class"),
        "cpu_class": profile.get("cpu_class"),
        "gpu_class": profile.get("gpu_class"),
        "exclusive_group": profile.get("exclusive_group"),
        "memory_estimate_gb": _scheduler_memory_estimate_gb(profile, limits),
        "io_class": profile.get("io_class", "high" if profile.get("module") in {"memory_graph", "memory_reconciliation", "meaning_map", "neural_graph", "logic_map", "emotion_map"} else "low"),
        "memory_limit_gb": _scheduler_task_memory_limit_gb(profile, limits),
    }


def _sort_process_scheduler_queue(state: Dict[str, Any]) -> None:
    queue = state.get("queue") if isinstance(state.get("queue"), list) else []
    queue.sort(
        key=lambda item: (
            -int(item.get("priority", 0) or 0),
            str(item.get("requested_at") or ""),
            str(item.get("id") or ""),
        )
    )
    state["queue"] = queue


def _load_process_scheduler_state() -> Dict[str, Any]:
    if not _PROCESS_SCHEDULER_STATE_PATH.exists():
        return _new_process_scheduler_state()
    try:
        with _PROCESS_SCHEDULER_STATE_PATH.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception:
        return _new_process_scheduler_state()
    if not isinstance(payload, dict):
        return _new_process_scheduler_state()
    state = _new_process_scheduler_state()
    state.update(payload)
    for key in ("queue", "running", "history", "last_decisions"):
        value = state.get(key)
        state[key] = value if isinstance(value, list) else []
    state["resources"] = state.get("resources") if isinstance(state.get("resources"), dict) else {}
    state["slot_summary"] = state.get("slot_summary") if isinstance(state.get("slot_summary"), dict) else {}
    state["planner"] = state.get("planner") if isinstance(state.get("planner"), dict) else {}
    state["history"] = _scheduler_prune_history_entries(
        state.get("history") if isinstance(state.get("history"), list) else [],
        _process_scheduler_limits(),
    )
    _sort_process_scheduler_queue(state)
    return state


def _scheduler_task_label(task_key: str) -> str:
    key = str(task_key or "").strip()
    labels = {
        "memory_graph_neural": "memory graph neural",
        "deep_recall_step": "deep recall step",
    }
    if key in labels:
        return labels[key]
    profile = _scheduler_task_profile(key)
    base = str((profile or {}).get("module") or key or "task").replace("_", " ").strip()
    return base or "task"


def _scheduler_brief_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    task_key = str(entry.get("task_key") or "").strip()
    profile = _scheduler_task_profile(task_key) or {}
    resource_profile = entry.get("resource_profile") if isinstance(entry.get("resource_profile"), dict) else {}
    pid = _coerce_int(entry.get("pid"), 0)
    reason = str(
        entry.get("last_request_reason")
        or entry.get("request_reason")
        or entry.get("reason")
        or ""
    ).strip().lower()
    rss_gb = max(0.0, _coerce_float(entry.get("rss_gb"), 0.0))
    memory_estimate = max(0.0, _coerce_float(resource_profile.get("memory_estimate_gb"), 0.0))
    memory_limit = max(0.0, _coerce_float(resource_profile.get("memory_limit_gb"), 0.0))
    status = str(entry.get("status") or ("running" if pid > 0 else "queued")).strip().lower()
    cpu_value = entry.get("cpu_percent")
    return {
        "task_key": task_key,
        "label": _scheduler_task_label(task_key),
        "module": str(profile.get("module") or task_key or "").strip(),
        "status": status,
        "priority": int(entry.get("priority", profile.get("priority", 0)) or 0),
        "pid": pid if pid > 0 else None,
        "reason": reason,
        "requested_at": entry.get("requested_at") or entry.get("last_requested_at"),
        "started_at": entry.get("started_at"),
        "memory_class": str(profile.get("memory_class") or resource_profile.get("memory_class") or "").strip().lower() or "unknown",
        "cpu_class": str(profile.get("cpu_class") or resource_profile.get("cpu_class") or "").strip().lower() or "unknown",
        "gpu_class": str(profile.get("gpu_class") or resource_profile.get("gpu_class") or "").strip().lower() or "none",
        "rss_gb": round(rss_gb, 3) if rss_gb > 0.0 else None,
        "cpu_percent": round(_coerce_float(cpu_value, 0.0), 1) if cpu_value is not None else None,
        "memory_estimate_gb": round(memory_estimate, 3) if memory_estimate > 0.0 else None,
        "memory_limit_gb": round(memory_limit, 3) if memory_limit > 0.0 else None,
        "stop_reason": str(entry.get("stop_reason") or "").strip().lower() or None,
    }


def _scheduler_learning_hint(last_blocked_reason: str, queue_depth: int, running_count: int) -> str:
    reason = str(last_blocked_reason or "").strip().lower()
    if reason == "exclusive_group_busy":
        return "Deep recall and the neural memory graph share the same high-memory lane. Finish one before starting the other."
    if reason in {"memory_guard_soft", "memory_guard_hard"}:
        return "Memory guard is active. Delay high-memory work until RAM pressure drops."
    if reason in {"scheduler_total_rss_limit", "scheduler_managed_rss_limit", "scheduler_available_ram_limit"}:
        return "The scheduler memory budget is full. Wait for RSS to fall or free a lane before starting another heavy task."
    if reason == "task_memory_limit":
        return "A running task crossed its memory budget. Keep it smaller or split the work into shorter passes."
    if reason in {"cpu_soft_limit", "cpu_hard_limit", "cpu_heavy_slot_full"}:
        return "CPU pressure is already high. Prefer lighter work or wait for a free compute lane."
    if reason in {"gpu_soft_limit", "gpu_hard_limit", "gpu_slot_full"}:
        return "GPU pressure is already high. Avoid launching another GPU-leaning task yet."
    if reason == "parallel_slots_full":
        return "All parallel task slots are busy. Let one finish before starting another heavy job."
    if reason == "memory_heavy_slot_full":
        return "The high-memory lane is occupied. Keep only one memory-heavy task active at a time."
    if queue_depth > 0 and running_count == 0:
        return "The queue has pending work. Start the highest-priority slot that fits current resource pressure."
    if queue_depth > 1:
        return "The queue has multiple pending slots. Prefer shorter or lighter work first when pressure is rising."
    return ""


def _build_process_scheduler_summary(state: Dict[str, Any], limits: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    limits = limits or _process_scheduler_limits()
    queue = state.get("queue") if isinstance(state.get("queue"), list) else []
    running = state.get("running") if isinstance(state.get("running"), list) else []
    history = state.get("history") if isinstance(state.get("history"), list) else []
    resources = state.get("resources") if isinstance(state.get("resources"), dict) else {}
    decisions = state.get("last_decisions") if isinstance(state.get("last_decisions"), list) else []
    running_briefs = [_scheduler_brief_entry(entry) for entry in running if isinstance(entry, dict)]
    queue_briefs = [_scheduler_brief_entry(entry) for entry in queue if isinstance(entry, dict)]
    recent_activity = _scheduler_recent_activity_briefs(history, limits)
    module_history = _scheduler_module_history_briefs(recent_activity)
    decision_briefs = [
        {
            "timestamp": item.get("timestamp"),
            "task_key": str(item.get("task_key") or "").strip(),
            "label": _scheduler_task_label(str(item.get("task_key") or "").strip()),
            "decision": str(item.get("decision") or "").strip().lower(),
            "reason": str(item.get("reason") or "").strip().lower(),
            "priority": item.get("priority"),
        }
        for item in decisions[-6:]
        if isinstance(item, dict)
    ]
    blocked = [item for item in decision_briefs if item.get("decision") == "blocked"]
    last_blocked = blocked[-1] if blocked else {}
    memory = _scheduler_memory_overview(state, resources, limits)
    cancelled_count = sum(
        1
        for item in recent_activity
        if str(item.get("status") or "").strip().lower() == "cancelled"
    )

    max_parallel = int(limits.get("max_parallel_tasks", 2))
    max_queue = int(limits.get("max_queue_slots", 10))
    guard_level = str(resources.get("memory_guard_level") or "unknown").strip().lower() or "unknown"
    cpu_percent = round(float(resources.get("cpu_percent", 0.0) or 0.0), 1)
    gpu_percent = round(float(resources.get("gpu_utilization_percent", 0.0) or 0.0), 1)

    summary_parts = [
        f"Running {len(running_briefs)}/{max_parallel} task(s)",
        f"queue {len(queue_briefs)}/{max_queue}",
        f"guard {guard_level}",
        f"CPU {cpu_percent:.1f}%",
    ]
    total_rss = memory.get("total_rss_gb", 0.0)
    max_total = memory.get("max_total_rss_gb", 0.0)
    managed_rss = memory.get("managed_running_rss_gb", 0.0)
    max_managed = memory.get("max_managed_rss_gb", 0.0)
    rss_source = str(memory.get("ina_rss_source") or "process_tree").strip().lower() or "process_tree"
    rss_suffix = " via vitals" if rss_source == "resource_vitals" else ""
    if max_total > 0:
        summary_parts.append(f"Ina RSS {total_rss:.1f}/{max_total:.1f}GB{rss_suffix}")
    else:
        summary_parts.append(f"Ina RSS {total_rss:.1f}GB{rss_suffix}")
    if max_managed > 0:
        summary_parts.append(f"managed {managed_rss:.1f}/{max_managed:.1f}GB")
    available_gb = memory.get("ram_available_gb", 0.0)
    min_available = memory.get("min_available_gb", 0.0)
    if min_available > 0:
        summary_parts.append(f"avail {available_gb:.1f}/{min_available:.1f}GB")
    if bool(resources.get("gpu_available", False)):
        summary_parts.append(f"GPU {gpu_percent:.1f}%")
    summary = " | ".join(summary_parts) + "."
    if running_briefs:
        summary += " Active: " + ", ".join(item["label"] for item in running_briefs[:3]) + "."
    if queue_briefs:
        summary += " Next: " + ", ".join(
            f"{item['label']} (p{item['priority']})" for item in queue_briefs[:3]
        ) + "."
    if last_blocked:
        summary += f" Last block: {last_blocked['label']} held for {str(last_blocked.get('reason') or '').replace('_', ' ')}."
    if cancelled_count:
        summary += f" Cancelled in last 24h: {cancelled_count}."

    return {
        "available": True,
        "summary": summary.strip(),
        "learning_hint": _scheduler_learning_hint(
            str(last_blocked.get("reason") or ""),
            len(queue_briefs),
            len(running_briefs),
        ),
        "running": running_briefs,
        "next_slots": queue_briefs[:max_queue],
        "last_decisions": decision_briefs,
        "blocked_count": len(blocked),
        "cancelled_count": cancelled_count,
        "queue_depth": len(queue_briefs),
        "running_count": len(running_briefs),
        "memory_guard_level": guard_level,
        "cpu_percent": cpu_percent,
        "gpu_utilization_percent": gpu_percent,
        "gpu_available": bool(resources.get("gpu_available", False)),
        "history_window_hours": round(float(limits.get("history_window_hours", 24.0) or 24.0), 2),
        "recent_activity": recent_activity[:12],
        "module_history": module_history[:8],
        "ina_rss_gb": round(total_rss, 3),
        "ina_rss_source": rss_source,
        "ina_process_tree_rss_gb": round(_coerce_float(memory.get("ina_process_tree_rss_gb"), 0.0), 3),
        "resource_vitals_rss_gb": round(_coerce_float(memory.get("resource_vitals_rss_gb"), 0.0), 3),
        "managed_running_rss_gb": round(managed_rss, 3),
        "max_total_rss_gb": round(max_total, 3),
        "max_managed_rss_gb": round(max_managed, 3),
        "ram_available_gb": round(available_gb, 3),
        "min_available_gb": round(min_available, 3),
    }


def _save_process_scheduler_state(state: Dict[str, Any], limits: Optional[Dict[str, Any]] = None) -> None:
    limits = limits or _process_scheduler_limits()
    queue = state.get("queue") if isinstance(state.get("queue"), list) else []
    running = state.get("running") if isinstance(state.get("running"), list) else []
    history = state.get("history") if isinstance(state.get("history"), list) else []
    decisions = state.get("last_decisions") if isinstance(state.get("last_decisions"), list) else []

    state["queue"] = queue[: max(1, int(limits.get("max_queue_slots", 10)))]
    state["running"] = running
    state["history"] = _scheduler_prune_history_entries(history, limits)
    state["last_decisions"] = decisions[-max(1, int(limits.get("decision_limit", 24))):]
    _sort_process_scheduler_queue(state)
    for index, entry in enumerate(state["queue"], 1):
        entry["slot"] = index
    memory = _scheduler_memory_overview(state, state.get("resources") if isinstance(state.get("resources"), dict) else {}, limits)
    state["slot_summary"] = {
        "max_queue_slots": int(limits.get("max_queue_slots", 10)),
        "queued_slots": len(state["queue"]),
        "running_slots": len(state["running"]),
        "max_parallel_tasks": int(limits.get("max_parallel_tasks", 2)),
        "available_parallel_slots": max(0, int(limits.get("max_parallel_tasks", 2)) - len(state["running"])),
        "max_memory_heavy_tasks": int(limits.get("max_memory_heavy_tasks", 1)),
        "max_cpu_heavy_tasks": int(limits.get("max_cpu_heavy_tasks", 2)),
        "max_gpu_tasks": int(limits.get("max_gpu_tasks", 1)),
        "memory_budget_enabled": bool(limits.get("memory_budget_enabled", True)),
        "total_rss_gb": memory.get("total_rss_gb"),
        "ina_rss_source": memory.get("ina_rss_source"),
        "ina_process_tree_rss_gb": memory.get("ina_process_tree_rss_gb"),
        "resource_vitals_rss_gb": memory.get("resource_vitals_rss_gb"),
        "max_total_rss_gb": memory.get("max_total_rss_gb"),
        "max_managed_rss_gb": memory.get("max_managed_rss_gb"),
        "managed_running_rss_gb": memory.get("managed_running_rss_gb"),
        "ram_available_gb": memory.get("ram_available_gb"),
        "min_available_gb": memory.get("min_available_gb"),
    }
    state["planner"] = _build_process_scheduler_summary(state, limits)
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    saved = False
    try:
        _PROCESS_SCHEDULER_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(_PROCESS_SCHEDULER_STATE_PATH, state)
        saved = True
    except Exception as exc:
        log_to_statusbox(f"[Scheduler] Failed to save process scheduler state: {exc}")
    # Tests and diagnostic callers redirect the scheduler file to an isolated
    # path. Never mirror those synthetic states into Ina's live inastate.
    if saved and _PROCESS_SCHEDULER_STATE_PATH == _PROCESS_SCHEDULER_RUNTIME_STATE_PATH:
        update_inastate("process_scheduler", state)


def _scheduler_gpu_snapshot(track_gpu: bool = True) -> Dict[str, Any]:
    snapshot = {
        "available": False,
        "device_count": 0,
        "utilization_percent": 0.0,
        "memory_used_mb": 0.0,
        "memory_total_mb": 0.0,
        "memory_percent": 0.0,
    }
    if not track_gpu:
        return snapshot
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
    except Exception:
        return snapshot
    if result.returncode != 0:
        return snapshot
    rows = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    if not rows:
        return snapshot
    utils: List[float] = []
    mem_used: List[float] = []
    mem_total: List[float] = []
    for row in rows:
        parts = [part.strip() for part in row.split(",")]
        if len(parts) < 3:
            continue
        try:
            utils.append(float(parts[0]))
            mem_used.append(float(parts[1]))
            mem_total.append(float(parts[2]))
        except (TypeError, ValueError):
            continue
    if not utils or not mem_total:
        return snapshot
    total_memory = sum(mem_total)
    used_memory = sum(mem_used)
    snapshot.update(
        {
            "available": True,
            "device_count": len(utils),
            "utilization_percent": round(sum(utils) / len(utils), 1),
            "memory_used_mb": round(used_memory, 1),
            "memory_total_mb": round(total_memory, 1),
            "memory_percent": round((used_memory / total_memory) * 100.0, 1) if total_memory > 0 else 0.0,
        }
    )
    return snapshot


def _scheduler_resource_snapshot(memory_guard: Optional[Dict[str, Any]] = None, limits: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    limits = limits or _process_scheduler_limits()
    guard_state = memory_guard if isinstance(memory_guard, dict) else _refresh_memory_guard_state()
    cpu_percent = 0.0
    if psutil is not None:
        try:
            cpu_percent = float(psutil.cpu_percent(interval=None))
        except Exception:
            cpu_percent = 0.0
    gpu = _scheduler_gpu_snapshot(track_gpu=bool(limits.get("track_gpu", True)))
    tree_rss_gb = round(_ina_process_tree_rss_gb(), 3)
    cgroup_memory_gb = round(_ina_cgroup_memory_gb(), 3)
    vitals = _fresh_resource_vitals()
    vitals_rss_gb = _resource_vitals_ram_gb(vitals)
    if cgroup_memory_gb > 0:
        ina_rss_gb, ina_rss_source = cgroup_memory_gb, "cgroup_v2"
    elif vitals_rss_gb > tree_rss_gb:
        ina_rss_gb, ina_rss_source = vitals_rss_gb, "resource_vitals"
    else:
        ina_rss_gb, ina_rss_source = tree_rss_gb, "process_tree_rss"
    running_modules = set(get_running_modules())
    for item in (vitals.get("top_modules") if isinstance(vitals.get("top_modules"), list) else [])[:8]:
        if isinstance(item, dict) and str(item.get("name") or "").strip():
            running_modules.add(str(item.get("name")).strip())
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "memory_guard_level": str(guard_state.get("level") or "unknown").strip().lower() or "unknown",
        "ina_rss_gb": round(ina_rss_gb, 3),
        "ina_rss_source": ina_rss_source,
        "ina_process_tree_rss_gb": tree_rss_gb,
        "ina_cgroup_memory_gb": cgroup_memory_gb,
        "resource_vitals_rss_gb": round(vitals_rss_gb, 3),
        "ram_available_gb": round(max(0.0, _coerce_float(guard_state.get("ram_available_gb"), 0.0)), 3),
        "ram_used_gb": round(max(0.0, _coerce_float(guard_state.get("ram_used_gb"), 0.0)), 3),
        "ram_percent": round(max(0.0, _coerce_float(guard_state.get("ram_percent"), 0.0)), 1),
        "swap_percent": round(max(0.0, _coerce_float(guard_state.get("swap_percent"), 0.0)), 1),
        "cpu_percent": round(cpu_percent, 1),
        "gpu_available": bool(gpu.get("available", False)),
        "gpu_utilization_percent": round(float(gpu.get("utilization_percent", 0.0) or 0.0), 1),
        "gpu_memory_percent": round(float(gpu.get("memory_percent", 0.0) or 0.0), 1),
        "gpu_memory_used_mb": round(float(gpu.get("memory_used_mb", 0.0) or 0.0), 1),
        "running_modules": sorted(running_modules),
        "io_pressure_level": active_pressure(get_inastate("io_pressure"), policy=load_config().get("io_pressure", {})),
        "resource_vitals_timestamp": vitals.get("timestamp") or vitals.get("updated_at"),
        "resource_vitals_top_modules": [
            item for item in (vitals.get("top_modules") if isinstance(vitals.get("top_modules"), list) else [])[:6]
            if isinstance(item, dict)
        ],
    }


def _scheduler_history_order(status: str) -> int:
    order = {
        "queued": 0,
        "started": 1,
        "cancel_requested": 2,
        "force_cancel_requested": 3,
        "completed": 4,
        "cancelled": 5,
        "dropped": 6,
        "deferred": 7,
        "skipped": 8,
    }
    return order.get(str(status or "").strip().lower(), 99)


def _scheduler_history_event_time(payload: Dict[str, Any]) -> Optional[datetime]:
    for key in ("timestamp", "finished_at", "started_at", "requested_at", "last_requested_at"):
        raw = payload.get(key)
        if not raw:
            continue
        try:
            stamp = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except Exception:
            continue
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc)
    return None


def _scheduler_prune_history_entries(
    history: List[Dict[str, Any]],
    limits: Optional[Dict[str, Any]] = None,
    *,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    limits = limits or _process_scheduler_limits()
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(hours=float(limits.get("history_window_hours", 24.0) or 24.0))
    trimmed: List[Dict[str, Any]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        event_time = _scheduler_history_event_time(item)
        if event_time is not None and event_time < cutoff:
            continue
        trimmed.append(item)
    return trimmed[-max(1, int(limits.get("history_limit", 512))):]


def _scheduler_history_brief(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    task_key = str(payload.get("task_key") or "").strip()
    if not task_key:
        return None
    profile = _scheduler_task_profile(task_key) or {}
    resource_profile = payload.get("resource_profile") if isinstance(payload.get("resource_profile"), dict) else {}
    module = str(
        payload.get("module")
        or profile.get("module")
        or resource_profile.get("module")
        or task_key
    ).strip() or task_key
    status = str(payload.get("status") or "").strip().lower()
    reason = str(payload.get("reason") or "").strip().lower()
    event_time = _scheduler_history_event_time(payload)
    timestamp = event_time.isoformat() if event_time is not None else ""
    return {
        "timestamp": timestamp,
        "task_key": task_key,
        "label": str(payload.get("label") or _scheduler_task_label(task_key)).strip() or _scheduler_task_label(task_key),
        "module": module,
        "status": status,
        "reason": reason,
        "priority": int(payload.get("priority") or profile.get("priority") or 0),
        "task_id": payload.get("task_id"),
        "pid": _coerce_int(payload.get("pid"), 0) or None,
        "signal": payload.get("signal"),
        "duration_sec": payload.get("duration_sec"),
    }


def _scheduler_recent_activity_briefs(
    history: List[Dict[str, Any]],
    limits: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    trimmed = _scheduler_prune_history_entries(history, limits)
    briefs = [brief for brief in (_scheduler_history_brief(item) for item in trimmed) if isinstance(brief, dict)]
    return sorted(
        briefs,
        key=lambda item: (
            str(item.get("timestamp") or ""),
            _scheduler_history_order(str(item.get("status") or "")),
            str(item.get("task_id") or ""),
        ),
        reverse=True,
    )


def _scheduler_module_history_briefs(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    status_fields = {
        "queued": "queued_count",
        "started": "started_count",
        "completed": "completed_count",
        "cancel_requested": "cancel_requested_count",
        "force_cancel_requested": "cancel_requested_count",
        "cancelled": "cancelled_count",
        "dropped": "dropped_count",
        "deferred": "deferred_count",
        "skipped": "skipped_count",
    }
    buckets: Dict[str, Dict[str, Any]] = {}
    for item in history:
        if not isinstance(item, dict):
            continue
        module_key = str(item.get("module") or item.get("task_key") or "").strip()
        if not module_key:
            continue
        bucket = buckets.setdefault(
            module_key,
            {
                "module": module_key,
                "label": str(item.get("label") or module_key).strip() or module_key,
                "task_keys": set(),
                "status_spectrum": set(),
                "event_count": 0,
                "queued_count": 0,
                "started_count": 0,
                "completed_count": 0,
                "cancel_requested_count": 0,
                "cancelled_count": 0,
                "dropped_count": 0,
                "deferred_count": 0,
                "skipped_count": 0,
                "last_event_at": "",
                "last_status": "",
                "last_reason": "",
            },
        )
        status = str(item.get("status") or "").strip().lower()
        timestamp = str(item.get("timestamp") or "").strip()
        bucket["event_count"] += 1
        bucket["task_keys"].add(str(item.get("task_key") or "").strip())
        if status:
            bucket["status_spectrum"].add(status)
        field = status_fields.get(status)
        if field:
            bucket[field] += 1
        if timestamp >= str(bucket.get("last_event_at") or ""):
            bucket["label"] = str(item.get("label") or bucket["label"]).strip() or bucket["label"]
            bucket["last_event_at"] = timestamp
            bucket["last_status"] = status
            bucket["last_reason"] = str(item.get("reason") or "").strip().lower()

    results: List[Dict[str, Any]] = []
    for bucket in buckets.values():
        results.append(
            {
                "module": bucket["module"],
                "label": bucket["label"],
                "task_keys": sorted(key for key in bucket["task_keys"] if key),
                "status_spectrum": sorted(
                    (status for status in bucket["status_spectrum"] if status),
                    key=_scheduler_history_order,
                ),
                "event_count": int(bucket["event_count"]),
                "queued_count": int(bucket["queued_count"]),
                "started_count": int(bucket["started_count"]),
                "completed_count": int(bucket["completed_count"]),
                "cancel_requested_count": int(bucket["cancel_requested_count"]),
                "cancelled_count": int(bucket["cancelled_count"]),
                "dropped_count": int(bucket["dropped_count"]),
                "deferred_count": int(bucket["deferred_count"]),
                "skipped_count": int(bucket["skipped_count"]),
                "last_event_at": str(bucket.get("last_event_at") or ""),
                "last_status": str(bucket.get("last_status") or ""),
                "last_reason": str(bucket.get("last_reason") or ""),
            }
        )
    return sorted(
        results,
        key=lambda item: (
            str(item.get("last_event_at") or ""),
            int(item.get("cancelled_count") or 0),
            int(item.get("event_count") or 0),
            str(item.get("module") or ""),
        ),
        reverse=True,
    )


def _scheduler_record_history(state: Dict[str, Any], payload: Dict[str, Any], limits: Optional[Dict[str, Any]] = None) -> None:
    limits = limits or _process_scheduler_limits()
    history = state.get("history") if isinstance(state.get("history"), list) else []
    entry = dict(payload)
    entry.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    task_key = str(entry.get("task_key") or "").strip()
    if task_key:
        profile = _scheduler_task_profile(task_key) or {}
        resource_profile = entry.get("resource_profile") if isinstance(entry.get("resource_profile"), dict) else {}
        entry["task_key"] = task_key
        entry.setdefault("label", _scheduler_task_label(task_key))
        entry.setdefault(
            "module",
            str(entry.get("module") or profile.get("module") or resource_profile.get("module") or task_key).strip() or task_key,
        )
    if entry.get("status") is not None:
        entry["status"] = str(entry.get("status") or "").strip().lower()
    if entry.get("reason") is not None:
        entry["reason"] = str(entry.get("reason") or "").strip().lower()
    history.append(entry)
    state["history"] = _scheduler_prune_history_entries(history, limits)


def _scheduler_note_decision(state: Dict[str, Any], task_key: str, decision: str, reason: str, limits: Optional[Dict[str, Any]] = None, entry: Optional[Dict[str, Any]] = None) -> None:
    limits = limits or _process_scheduler_limits()
    decisions = state.get("last_decisions") if isinstance(state.get("last_decisions"), list) else []
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_key": str(task_key or "").strip(),
        "decision": str(decision or "").strip().lower(),
        "reason": str(reason or "").strip().lower(),
    }
    if isinstance(entry, dict):
        payload["task_id"] = entry.get("id")
        payload["priority"] = entry.get("priority")
    decisions.append(payload)
    state["last_decisions"] = decisions[-max(1, int(limits.get("decision_limit", 24))):]


def _remove_process_task(
    state: Dict[str, Any],
    task_key: str,
    *,
    limits: Optional[Dict[str, Any]] = None,
    reason: str = "cancelled",
) -> None:
    key = str(task_key or "").strip()
    queue = state.get("queue") if isinstance(state.get("queue"), list) else []
    if not key:
        state["queue"] = list(queue)
        return
    remaining = []
    removed = []
    for entry in queue:
        if str(entry.get("task_key") or "").strip() == key:
            removed.append(entry)
        else:
            remaining.append(entry)
    state["queue"] = remaining
    if not removed:
        return
    limits = limits or _process_scheduler_limits()
    now_iso = datetime.now(timezone.utc).isoformat()
    clean_reason = str(reason or "cancelled").strip().lower() or "cancelled"
    for entry in removed:
        _scheduler_record_history(
            state,
            {
                "task_key": entry.get("task_key"),
                "task_id": entry.get("id"),
                "status": "cancelled",
                "reason": clean_reason,
                "timestamp": now_iso,
                "priority": entry.get("priority"),
                "resource_profile": entry.get("resource_profile"),
            },
            limits,
        )


def _enqueue_process_task(state: Dict[str, Any], task_key: str, *, limits: Dict[str, Any], priority: Optional[int] = None, reason: str = "", metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
    profile = _scheduler_task_profile(task_key)
    if profile is None:
        return None
    key = profile["task_key"]
    final_priority = int(priority if priority is not None else profile.get("priority", 50))
    now_iso = datetime.now(timezone.utc).isoformat()
    clean_reason = str(reason or "").strip().lower()

    for entry in state.get("running", []):
        if str(entry.get("task_key") or "").strip() == key:
            return str(entry.get("id") or "") or None

    queue = state.get("queue") if isinstance(state.get("queue"), list) else []
    for entry in queue:
        if str(entry.get("task_key") or "").strip() != key:
            continue
        entry["priority"] = max(int(entry.get("priority", 0) or 0), final_priority)
        entry["last_request_reason"] = clean_reason
        entry["last_requested_at"] = now_iso
        merged = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        merged.update(metadata or {})
        entry["metadata"] = merged
        entry["resource_profile"] = _scheduler_resource_profile(profile, limits)
        _sort_process_scheduler_queue(state)
        return str(entry.get("id") or "") or None

    entry = {
        "id": f"task_{uuid.uuid4().hex}",
        "task_key": key,
        "priority": final_priority,
        "requested_at": now_iso,
        "last_requested_at": now_iso,
        "request_reason": clean_reason,
        "last_request_reason": clean_reason,
        "metadata": metadata or {},
        "resource_profile": _scheduler_resource_profile(profile, limits),
    }
    queue.append(entry)
    state["queue"] = queue
    _sort_process_scheduler_queue(state)
    _scheduler_record_history(
        state,
        {
            "task_key": entry.get("task_key"),
            "task_id": entry.get("id"),
            "status": "queued",
            "reason": clean_reason or "requested",
            "requested_at": now_iso,
            "timestamp": now_iso,
            "priority": entry.get("priority"),
            "resource_profile": entry.get("resource_profile"),
        },
        limits,
    )
    while len(state["queue"]) > int(limits.get("max_queue_slots", 10)):
        dropped = state["queue"].pop()
        _scheduler_record_history(state, {
            "task_key": dropped.get("task_key"),
            "task_id": dropped.get("id"),
            "status": "dropped",
            "reason": "queue_cap",
            "timestamp": now_iso,
            "priority": dropped.get("priority"),
        }, limits)
    return entry["id"]


def _scheduler_running_counts(state: Dict[str, Any]) -> Dict[str, Any]:
    counts = {
        "parallel": 0,
        "memory_heavy": 0,
        "cpu_heavy": 0,
        "gpu_tasks": 0,
        "exclusive_groups": set(),
        "task_keys": set(),
    }
    for entry in state.get("running", []):
        profile = _scheduler_task_profile(str(entry.get("task_key") or ""))
        if profile is None:
            continue
        counts["parallel"] += 1
        counts["task_keys"].add(profile["task_key"])
        if profile.get("memory_class") == "high":
            counts["memory_heavy"] += 1
        if profile.get("cpu_class") == "high":
            counts["cpu_heavy"] += 1
        if profile.get("gpu_class") not in {None, "none", ""}:
            counts["gpu_tasks"] += 1
        group = str(profile.get("exclusive_group") or "").strip()
        if group:
            counts["exclusive_groups"].add(group)
    return counts


def _storage_migration_active() -> bool:
    path = MEMORY_PATH / "storage_migration_request.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(payload, dict) and str(payload.get("status") or "").lower() in {"requested", "copying", "verifying"}


def _scheduler_can_start_task(entry: Dict[str, Any], state: Dict[str, Any], resources: Dict[str, Any], limits: Dict[str, Any]) -> Tuple[bool, str]:
    if _storage_migration_active() and str(entry.get("task_key") or "") != "storage_migration_step":
        return False, "storage_migration_active"
    profile = _scheduler_task_profile(str(entry.get("task_key") or ""))
    if profile is None:
        return False, "unknown_task"
    counts = _scheduler_running_counts(state)
    if profile["task_key"] in counts["task_keys"]:
        return False, "already_running"
    group = str(profile.get("exclusive_group") or "").strip()
    if group and group in counts["exclusive_groups"]:
        return False, "exclusive_group_busy"
    if counts["parallel"] >= int(limits.get("max_parallel_tasks", 2)):
        return False, "parallel_slots_full"
    if profile.get("memory_class") == "high" and counts["memory_heavy"] >= int(limits.get("max_memory_heavy_tasks", 1)):
        return False, "memory_heavy_slot_full"
    # Reserve scarce cpu-heavy slots for the genuinely high-cost reasoning/graph jobs.
    if profile.get("cpu_class") == "high" and counts["cpu_heavy"] >= int(limits.get("max_cpu_heavy_tasks", 2)):
        return False, "cpu_heavy_slot_full"
    if profile.get("gpu_class") not in {None, "none", ""} and counts["gpu_tasks"] >= int(limits.get("max_gpu_tasks", 1)):
        return False, "gpu_slot_full"

    guard_level = str(resources.get("memory_guard_level") or "unknown").strip().lower()
    if profile.get("memory_class") == "high":
        if guard_level == "hard":
            return False, "memory_guard_hard"
        if guard_level == "soft":
            return False, "memory_guard_soft"

    if bool(limits.get("memory_budget_enabled", True)):
        estimate_gb = _scheduler_memory_estimate_gb(profile, limits)
        memory = _scheduler_memory_overview(state, resources, limits)
        max_total = float(memory.get("max_total_rss_gb", 0.0) or 0.0)
        if max_total > 0 and (float(memory.get("total_rss_gb", 0.0) or 0.0) + estimate_gb) > max_total:
            return False, "scheduler_total_rss_limit"
        max_managed = float(memory.get("max_managed_rss_gb", 0.0) or 0.0)
        if max_managed > 0 and (float(memory.get("managed_running_rss_gb", 0.0) or 0.0) + estimate_gb) > max_managed:
            return False, "scheduler_managed_rss_limit"
        min_available = float(memory.get("min_available_gb", 0.0) or 0.0)
        available_gb = float(memory.get("ram_available_gb", 0.0) or 0.0)
        if min_available > 0 and available_gb > 0 and (available_gb - estimate_gb) < min_available:
            return False, "scheduler_available_ram_limit"

    io_class = str(profile.get("io_class") or ("high" if profile.get("module") in {"memory_graph", "memory_reconciliation", "meaning_map", "neural_graph", "logic_map", "emotion_map"} else "low")).lower()
    io_pressure_level = str(resources.get("io_pressure_level") or "clear").lower()
    if io_pressure_level == "hard" and io_class != "low":
        return False, "latency_io_pressure_hard"
    if io_pressure_level == "soft" and io_class == "high":
        return False, "latency_io_pressure_soft"

    cpu_percent = float(resources.get("cpu_percent", 0.0) or 0.0)
    if cpu_percent >= float(limits.get("cpu_hard_percent", 85.0)):
        return False, "cpu_hard_limit"
    if profile.get("cpu_class") == "high" and cpu_percent >= float(limits.get("cpu_soft_percent", 70.0)):
        return False, "cpu_soft_limit"

    gpu_util = float(resources.get("gpu_utilization_percent", 0.0) or 0.0)
    gpu_mem = float(resources.get("gpu_memory_percent", 0.0) or 0.0)
    if profile.get("gpu_class") not in {None, "none", ""}:
        if gpu_util >= float(limits.get("gpu_hard_percent", 90.0)) or gpu_mem >= float(limits.get("gpu_hard_percent", 90.0)):
            return False, "gpu_hard_limit"
        if gpu_util >= float(limits.get("gpu_soft_percent", 70.0)) or gpu_mem >= float(limits.get("gpu_soft_percent", 70.0)):
            return False, "gpu_soft_limit"
    return True, "ok"


def _scheduler_process_cpu_sample_key(proc: Any) -> Tuple[int, Optional[float]]:
    try:
        created = round(float(proc.create_time()), 3)
    except Exception:
        created = None
    return int(proc.pid), created


def _scheduler_sample_process_cpu_percent(proc: Any, now: Optional[float] = None) -> float:
    sample_now = time.monotonic() if now is None else float(now)
    key = _scheduler_process_cpu_sample_key(proc)
    try:
        times = proc.cpu_times()
        total_cpu_time = float(getattr(times, "user", 0.0)) + float(getattr(times, "system", 0.0))
    except Exception:
        return 0.0
    previous = _scheduler_process_cpu_samples.get(key)
    _scheduler_process_cpu_samples[key] = (sample_now, total_cpu_time)
    if not previous:
        return 0.0
    elapsed = sample_now - float(previous[0])
    cpu_delta = total_cpu_time - float(previous[1])
    if elapsed <= 0.0 or cpu_delta < 0.0:
        return 0.0
    return max(0.0, (cpu_delta / elapsed) * 100.0)


def _scheduler_prune_process_cpu_samples(live_keys: set, now: Optional[float] = None) -> None:
    sample_now = time.monotonic() if now is None else float(now)
    cutoff = sample_now - 120.0
    for key, sample in list(_scheduler_process_cpu_samples.items()):
        if key not in live_keys and float(sample[0]) < cutoff:
            _scheduler_process_cpu_samples.pop(key, None)


def _scheduler_pid_metrics(pid: int) -> Tuple[bool, Dict[str, Any]]:
    if pid <= 0:
        return False, {}
    if psutil is not None:
        try:
            proc = psutil.Process(pid)
            if not proc.is_running():
                return False, {}
            status = proc.status()
            if status == getattr(psutil, "STATUS_ZOMBIE", "zombie"):
                return False, {}
            sample_now = time.monotonic()
            live_keys = {_scheduler_process_cpu_sample_key(proc)}
            rss_bytes = float(proc.memory_info().rss)
            cpu_percent = _scheduler_sample_process_cpu_percent(proc, now=sample_now)
            for child in proc.children(recursive=True):
                try:
                    live_keys.add(_scheduler_process_cpu_sample_key(child))
                    rss_bytes += float(child.memory_info().rss)
                    cpu_percent += _scheduler_sample_process_cpu_percent(child, now=sample_now)
                except Exception:
                    continue
            _scheduler_prune_process_cpu_samples(live_keys, now=sample_now)
            return True, {
                "rss_gb": round(rss_bytes / (1024.0 ** 3), 3),
                "cpu_percent": round(cpu_percent, 1),
                "process_status": status,
            }
        except Exception:
            pass
    try:
        os.kill(pid, 0)
    except OSError:
        return False, {}
    return True, {}


def _scheduler_signal_process(pid: int, *, force: bool = False) -> bool:
    if pid <= 0:
        return False
    if psutil is not None:
        try:
            proc = psutil.Process(pid)
            if force:
                proc.kill()
            else:
                proc.terminate()
            return True
        except Exception:
            pass
    try:
        os.kill(pid, signal.SIGKILL if force else signal.SIGTERM)
        return True
    except Exception:
        return False


def _scheduler_request_task_stop(
    entry: Dict[str, Any],
    state: Dict[str, Any],
    limits: Dict[str, Any],
    reason: str,
    *,
    force: bool = False,
) -> bool:
    pid = _coerce_int(entry.get("pid"), 0)
    if pid <= 0:
        return False
    signal_name = "sigkill" if force else "sigterm"
    if not _scheduler_signal_process(pid, force=force):
        return False
    now_iso = datetime.now(timezone.utc).isoformat()
    entry["status"] = "stopping"
    entry["stop_requested_at"] = now_iso
    entry["stop_requested_ts"] = time.time()
    entry["stop_reason"] = str(reason or "scheduler_stop").strip().lower() or "scheduler_stop"
    entry["stop_signal"] = signal_name
    entry["last_seen_at"] = now_iso
    decision = "force_stopped" if force else "stop_requested"
    _scheduler_note_decision(state, str(entry.get("task_key") or ""), decision, entry["stop_reason"], limits, entry=entry)
    _scheduler_record_history(
        state,
        {
            "task_key": entry.get("task_key"),
            "task_id": entry.get("id"),
            "status": "force_cancel_requested" if force else "cancel_requested",
            "reason": entry["stop_reason"],
            "timestamp": now_iso,
            "pid": pid,
            "signal": signal_name,
            "priority": entry.get("priority"),
            "rss_gb": entry.get("rss_gb"),
            "resource_profile": entry.get("resource_profile"),
        },
        limits,
    )
    log_to_statusbox(
        f"[Scheduler] {'Force stopping' if force else 'Stopping'} {_scheduler_task_label(str(entry.get('task_key') or ''))} "
        f"pid={pid} due to {entry['stop_reason'].replace('_', ' ')}."
    )
    return True


def _scheduler_enforce_memory_limits(state: Dict[str, Any], resources: Dict[str, Any], limits: Dict[str, Any]) -> None:
    if not bool(limits.get("memory_budget_enabled", True)):
        return
    if not bool(limits.get("terminate_over_budget_tasks", True)):
        return
    running = state.get("running") if isinstance(state.get("running"), list) else []
    if not running:
        return

    for entry in running:
        if not isinstance(entry, dict) or str(entry.get("status") or "running").strip().lower() == "stopping":
            continue
        profile = _scheduler_task_profile(str(entry.get("task_key") or "")) or {}
        memory_limit = _scheduler_task_memory_limit_gb(profile or entry.get("resource_profile"), limits)
        if memory_limit > 0.0 and _scheduler_entry_memory_usage_gb(entry, limits) > memory_limit:
            _scheduler_request_task_stop(entry, state, limits, "task_memory_limit", force=False)

    projected_total = max(0.0, _coerce_float(resources.get("ina_rss_gb"), 0.0))
    projected_available = max(0.0, _coerce_float(resources.get("ram_available_gb"), 0.0))
    projected_managed = round(
        sum(
            _scheduler_entry_memory_usage_gb(entry, limits)
            for entry in running
            if isinstance(entry, dict)
        ),
        3,
    )

    max_total = max(0.0, _coerce_float(limits.get("max_total_rss_gb"), 0.0))
    max_managed = max(0.0, _coerce_float(limits.get("max_managed_rss_gb"), 0.0))
    min_available = max(0.0, _coerce_float(limits.get("min_available_gb"), 0.0))

    while True:
        over_total = max_total > 0.0 and projected_total > max_total
        over_managed = max_managed > 0.0 and projected_managed > max_managed
        low_available = min_available > 0.0 and projected_available > 0.0 and projected_available < min_available
        if not (over_total or over_managed or low_available):
            break

        reason = "scheduler_total_rss_limit" if over_total else "scheduler_managed_rss_limit"
        if low_available and not over_total and not over_managed:
            reason = "scheduler_available_ram_limit"

        candidates = []
        for entry in running:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("status") or "running").strip().lower() == "stopping":
                continue
            pid = _coerce_int(entry.get("pid"), 0)
            if pid <= 0:
                continue
            usage = _scheduler_entry_memory_usage_gb(entry, limits)
            priority = int(entry.get("priority", 0) or 0)
            started_ts = _coerce_float(entry.get("started_ts"), 0.0)
            candidates.append(((priority, -usage, -started_ts, str(entry.get("task_key") or "")), entry, usage))
        if not candidates:
            break
        _, victim, usage = min(candidates, key=lambda item: item[0])
        if not _scheduler_request_task_stop(victim, state, limits, reason, force=False):
            break
        projected_total = max(0.0, projected_total - usage)
        projected_managed = max(0.0, projected_managed - usage)
        projected_available += usage



def _reconcile_process_scheduler_running(state: Dict[str, Any], limits: Dict[str, Any]) -> None:
    running = state.get("running") if isinstance(state.get("running"), list) else []
    next_running: List[Dict[str, Any]] = []
    restart_after_exit: List[Tuple[str, int]] = []
    finished_at = datetime.now(timezone.utc).isoformat()
    for entry in running:
        pid = _coerce_int(entry.get("pid"), 0)
        alive, metrics = _scheduler_pid_metrics(pid)
        if alive:
            entry.update(metrics)
            profile = _scheduler_task_profile(str(entry.get("task_key") or "")) or {}
            max_runtime_sec = _coerce_float(profile.get("max_runtime_sec"), 0.0)
            started_ts = _coerce_float(entry.get("started_ts"), 0.0)
            if (
                max_runtime_sec > 0.0
                and started_ts > 0.0
                and (time.time() - started_ts) >= max_runtime_sec
                and str(entry.get("status") or "running").strip().lower() != "stopping"
            ):
                _scheduler_request_task_stop(
                    entry,
                    state,
                    limits,
                    "task_runtime_limit",
                    force=False,
                )
            if str(entry.get("status") or "running").strip().lower() == "stopping":
                stop_requested_ts = _coerce_float(entry.get("stop_requested_ts"), 0.0)
                grace = max(1.0, _coerce_float(limits.get("terminate_grace_sec"), 10.0))
                if stop_requested_ts and (time.time() - stop_requested_ts) >= grace:
                    _scheduler_request_task_stop(
                        entry,
                        state,
                        limits,
                        str(entry.get("stop_reason") or "scheduler_stop_timeout"),
                        force=True,
                    )
            entry["last_seen_at"] = finished_at
            next_running.append(entry)
            continue

        profile = _scheduler_task_profile(str(entry.get("task_key") or ""))
        module_name = str((profile or {}).get("module") or "").strip()
        if module_name:
            clear_module_running(module_name)

        stop_reason = str(entry.get("stop_reason") or "").strip().lower()
        task_key = str(entry.get("task_key") or "")
        if task_key == "memory_graph_neural":
            graph_state_raw = get_inastate("memory_graph_deferred_build")
            graph_state = graph_state_raw if isinstance(graph_state_raw, dict) else {}
            graph_status = str(graph_state.get("status") or "").strip().lower()
            if stop_reason:
                graph_state["status"] = "queued"
                graph_state["updated_at"] = finished_at
                graph_state["queue_reason"] = stop_reason
                graph_state["last_error"] = stop_reason
                graph_state.pop("pid", None)
                update_inastate("memory_graph_deferred_build", graph_state)
            elif graph_status == "running":
                graph_state["status"] = "failed"
                graph_state["updated_at"] = finished_at
                graph_state["last_error"] = "process_exited_without_state_update"
                graph_state.pop("pid", None)
                update_inastate("memory_graph_deferred_build", graph_state)

        started_ts = float(entry.get("started_ts", 0.0) or 0.0)
        duration_sec = round(max(0.0, time.time() - started_ts), 3) if started_ts else None
        history_payload = {
            "task_key": entry.get("task_key"),
            "task_id": entry.get("id"),
            "status": "cancelled" if stop_reason else "completed",
            "finished_at": finished_at,
            "timestamp": finished_at,
            "duration_sec": duration_sec,
            "reason": stop_reason or "process_exit",
            "pid": pid,
            "resource_profile": entry.get("resource_profile"),
        }
        if entry.get("stop_signal"):
            history_payload["signal"] = entry.get("stop_signal")
        if metrics:
            history_payload["last_metrics"] = metrics
        _scheduler_record_history(state, history_payload, limits)
        if entry.get("restart_after_exit") and task_key:
            restart_after_exit.append((task_key, int(entry.get("priority", 0) or 0)))
    state["running"] = next_running
    for task_key, priority in restart_after_exit:
        _enqueue_process_task(
            state, task_key, limits=limits, priority=priority or None,
            reason="operator_restart", metadata={"restart_after_exit": True},
        )


def _default_shed_patterns() -> List[str]:
    return [
        "dreamstate.py",
        "meditation_state.py",
        "emotion_engine.py",
        "early_comm.py",
        "predictive_layer.py",
        "logic_engine.py",
        "paint_window.py",
        "boredom_state.py",
        "trauma_processor.py",
    ]


def _shed_memory_now(
    *,
    level: str,
    limits: Dict[str, Any],
    reason: str,
    respect_cooldown: bool = True,
) -> bool:
    global _last_memory_shed_ts
    now = time.time()
    cooldown = float(limits.get("shed_cooldown_sec", _MEMORY_GUARD_DEFAULTS["shed_cooldown_sec"]))
    if respect_cooldown and _last_memory_shed_ts and (now - _last_memory_shed_ts) < cooldown:
        return False

    gc.collect()
    trimmed = _trim_allocator_memory()

    patterns = limits.get("shed_process_patterns") or _default_shed_patterns()
    stopped: List[str] = []
    for pattern in patterns:
        if not pattern:
            continue
        if _is_process_running(pattern):
            safe_call(["pkill", "-f", pattern], description=f"memory_shed_stop:{pattern}")
            stopped.append(pattern)

    _last_memory_shed_ts = now
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "reason": reason,
        "trimmed_allocator": bool(trimmed),
        "stopped_processes": stopped,
    }
    update_inastate("memory_shed_last", payload)
    log_to_statusbox(
        f"[Manager] Memory shed ({level}/{reason}): gc run, allocator_trim={bool(trimmed)}, stopped={len(stopped)}."
    )
    return True


def _maybe_shed_memory_pressure(level: str, limits: Dict[str, Any]) -> None:
    if level not in {"soft", "hard"}:
        return
    if level == "soft" and not limits.get("shed_on_soft", False):
        return
    if level == "hard" and not limits.get("shed_on_hard", True):
        return
    _shed_memory_now(level=level, limits=limits, reason="memory_guard", respect_cooldown=True)


def _push_memory_pressure_queue_event(event: Dict[str, Any], limits: Dict[str, Any]) -> None:
    queue = get_inastate("memory_pressure_queue") or []
    if not isinstance(queue, list):
        queue = []
    queue.append(event)
    max_items = max(1, int(limits.get("queue_max_items", _MEMORY_GUARD_DEFAULTS["queue_max_items"])))
    queue = queue[-max_items:]
    update_inastate("memory_pressure_queue", queue)
    update_inastate(
        "memory_pressure_queue_state",
        {
            "pending": len(queue),
            "last_event": event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


def _maybe_enqueue_memory_pressure_event(state: Dict[str, Any], limits: Dict[str, Any]) -> None:
    global _last_memory_queue_event_ts
    if not limits.get("queue_enabled", False):
        return
    if not isinstance(state, dict):
        return

    ram_used = _coerce_float(state.get("ram_used_gb"), 0.0)
    swap_used = _coerce_float(state.get("swap_used_gb"), 0.0)
    ram_limit = _coerce_float(limits.get("queue_ram_used_gb"), 0.0)
    swap_limit = _coerce_float(limits.get("queue_swap_used_gb"), 0.0)

    reasons = []
    if ram_limit > 0 and ram_used >= ram_limit:
        reasons.append("ram_used")
    if swap_limit > 0 and swap_used >= swap_limit:
        reasons.append("swap_used")
    if not reasons:
        return

    now = time.time()
    event_cooldown = float(
        limits.get("queue_event_cooldown_sec", _MEMORY_GUARD_DEFAULTS["queue_event_cooldown_sec"])
    )
    if _last_memory_queue_event_ts and (now - _last_memory_queue_event_ts) < event_cooldown:
        return

    event = {
        "id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": "memory_guard",
        "reasons": reasons,
        "ram_used_gb": ram_used,
        "swap_used_gb": swap_used,
        "ina_rss_gb": _coerce_float(state.get("ina_rss_gb"), 0.0),
        "limits": {
            "queue_ram_used_gb": ram_limit,
            "queue_swap_used_gb": swap_limit,
        },
    }
    _push_memory_pressure_queue_event(event, limits)
    _last_memory_queue_event_ts = now
    log_to_statusbox(
        f"[Manager] Memory event queued: ram={ram_used:.2f}GB swap={swap_used:.2f}GB reasons={','.join(reasons)}."
    )


def _process_memory_pressure_queue(limits: Dict[str, Any]) -> None:
    global _last_memory_queue_process_ts
    queue = get_inastate("memory_pressure_queue") or []
    if not isinstance(queue, list) or not queue:
        return
    if not limits.get("queue_auto_shed", True):
        return

    now = time.time()
    process_cooldown = float(
        limits.get("queue_process_cooldown_sec", _MEMORY_GUARD_DEFAULTS["queue_process_cooldown_sec"])
    )
    if _last_memory_queue_process_ts and (now - _last_memory_queue_process_ts) < process_cooldown:
        return

    event = queue[0]
    did_shed = _shed_memory_now(level="queue", limits=limits, reason="queued_event", respect_cooldown=True)
    if not did_shed:
        return

    queue.pop(0)
    update_inastate("memory_pressure_queue", queue)
    update_inastate(
        "memory_pressure_queue_state",
        {
            "pending": len(queue),
            "last_processed": event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
    _last_memory_queue_process_ts = now


def _consume_operator_memory_signal(limits: Dict[str, Any]) -> None:
    signal = get_inastate("operator_memory_signal")
    if not isinstance(signal, dict):
        return
    action = str(signal.get("action") or "").strip().lower()
    if action not in {"too_much_memory", "memory_too_high", "shed_memory_now"}:
        return

    update_inastate("operator_memory_signal", None)
    state = _refresh_memory_guard_state(force=True)
    event = {
        "id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": str(signal.get("source") or "operator"),
        "action": action,
        "note": signal.get("note"),
        "ram_used_gb": _coerce_float(state.get("ram_used_gb"), 0.0),
        "swap_used_gb": _coerce_float(state.get("swap_used_gb"), 0.0),
        "ina_rss_gb": _coerce_float(state.get("ina_rss_gb"), 0.0),
        "reasons": ["operator_signal"],
    }
    _push_memory_pressure_queue_event(event, limits)
    _shed_memory_now(level="operator", limits=limits, reason="operator_signal", respect_cooldown=False)


def _bundle_policy(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    raw = cfg.get("bundle_policy") if isinstance(cfg, dict) else None
    raw = raw if isinstance(raw, dict) else {}

    policy = _BUNDLE_POLICY_DEFAULTS.copy()
    policy["enabled"] = _coerce_bool(raw.get("enabled", policy["enabled"]), policy["enabled"])
    policy["allow_apply"] = _coerce_bool(raw.get("allow_apply", policy["allow_apply"]), policy["allow_apply"])
    policy["write_manifest"] = _coerce_bool(raw.get("write_manifest", policy["write_manifest"]), policy["write_manifest"])
    policy["follow_symlinks"] = _coerce_bool(raw.get("follow_symlinks", policy["follow_symlinks"]), policy["follow_symlinks"])
    policy["cooldown_seconds"] = _clamp_positive(raw.get("cooldown_seconds", policy["cooldown_seconds"]), policy["cooldown_seconds"])

    policy["max_files_per_bundle"] = max(
        1, _coerce_int(raw.get("max_files_per_bundle", policy["max_files_per_bundle"]), policy["max_files_per_bundle"])
    )
    policy["max_bundle_bytes"] = max(
        1, _coerce_int(raw.get("max_bundle_bytes", policy["max_bundle_bytes"]), policy["max_bundle_bytes"])
    )
    policy["max_file_bytes"] = max(
        1, _coerce_int(raw.get("max_file_bytes", policy["max_file_bytes"]), policy["max_file_bytes"])
    )

    policy["bundle_dir"] = str(raw.get("bundle_dir", policy["bundle_dir"]) or policy["bundle_dir"])
    policy["default_include"] = _coerce_str_list(raw.get("default_include"))
    policy["default_exclude"] = _coerce_str_list(raw.get("default_exclude"))
    policy["allowed_roots"] = _coerce_str_list(raw.get("allowed_roots"))
    policy["exclude_dirs"] = _coerce_str_list(raw.get("exclude_dirs"))
    return policy


def _fragment_repair_policy(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    raw = cfg.get("fragment_repair_policy") if isinstance(cfg, dict) else None
    raw = raw if isinstance(raw, dict) else {}

    policy = _FRAGMENT_REPAIR_DEFAULTS.copy()
    policy["enabled"] = _coerce_bool(raw.get("enabled", policy["enabled"]), policy["enabled"])
    policy["require_intent"] = _coerce_bool(raw.get("require_intent", policy["require_intent"]), policy["require_intent"])
    policy["consume_intent"] = _coerce_bool(raw.get("consume_intent", policy["consume_intent"]), policy["consume_intent"])
    policy["cooldown_seconds"] = _clamp_positive(raw.get("cooldown_seconds", policy["cooldown_seconds"]), policy["cooldown_seconds"])

    mode = str(raw.get("mode", policy["mode"]) or policy["mode"]).lower()
    if mode not in {"quarantine", "delete", "repair", "inspect"}:
        mode = policy["mode"]
    policy["mode"] = mode

    policy["max_actions_per_pass"] = max(
        1, _coerce_int(raw.get("max_actions_per_pass", policy["max_actions_per_pass"]), policy["max_actions_per_pass"])
    )
    policy["max_repair_bytes"] = max(
        0, _coerce_int(raw.get("max_repair_bytes", policy["max_repair_bytes"]), policy["max_repair_bytes"])
    )
    policy["quarantine_dir"] = str(raw.get("quarantine_dir", policy["quarantine_dir"]) or policy["quarantine_dir"])
    policy["pending_delete_dir"] = str(raw.get("pending_delete_dir", policy["pending_delete_dir"]) or policy["pending_delete_dir"])
    return policy


def _resolve_bundle_roots(policy: Dict[str, Any], child: str) -> List[Path]:
    roots: List[Path] = []
    for entry in policy.get("allowed_roots", []) or []:
        if not entry:
            continue
        try:
            formatted = entry.format(child=child)
        except Exception:
            formatted = entry
        roots.append(Path(formatted).expanduser())
    if not roots:
        roots = [Path("AI_Children") / child / "memory"]
    return [root.resolve() for root in roots]


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    if value is None:
        return default
    coerced = _coerce_int(value, default)
    return max(minimum, min(coerced, maximum))


def _maybe_bundle_memory(defer_optional: bool) -> None:
    global _last_bundle_launch, _bundle_thread
    if defer_optional:
        return
    if get_inastate("dreaming") or get_inastate("meditating"):
        return

    policy = _bundle_policy()
    if not policy.get("enabled", False):
        return
    if _bundle_thread and _bundle_thread.is_alive():
        return

    request = get_inastate("bundle_request")
    if not request:
        return
    if not isinstance(request, dict):
        update_inastate("bundle_request", None)
        update_inastate(
            "bundle_status",
            {
                "status": "error",
                "reason": "bundle_request_not_dict",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        return

    now = time.time()
    cooldown = float(policy.get("cooldown_seconds", _BUNDLE_POLICY_DEFAULTS["cooldown_seconds"]))
    if _last_bundle_launch and (now - _last_bundle_launch) < cooldown:
        return

    child = load_config().get("current_child", CHILD)
    allowed_roots = _resolve_bundle_roots(policy, child)
    root_value = request.get("root") or None
    if root_value:
        root = Path(str(root_value)).expanduser()
    else:
        root = allowed_roots[0]
    root = root.resolve()
    if not any(_is_relative_to(root, allowed) for allowed in allowed_roots):
        update_inastate("bundle_request", None)
        update_inastate(
            "bundle_status",
            {
                "status": "blocked",
                "reason": "root_not_allowed",
                "root": str(root),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        return
    if not root.exists():
        update_inastate("bundle_request", None)
        update_inastate(
            "bundle_status",
            {
                "status": "error",
                "reason": "root_missing",
                "root": str(root),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        return
    if not root.is_dir():
        update_inastate("bundle_request", None)
        update_inastate(
            "bundle_status",
            {
                "status": "error",
                "reason": "root_not_dir",
                "root": str(root),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        return

    bundle_dir_value = request.get("bundle_dir") or policy.get("bundle_dir")
    if bundle_dir_value:
        bundle_dir = Path(str(bundle_dir_value)).expanduser()
        if not bundle_dir.is_absolute():
            bundle_dir = root / bundle_dir
    else:
        bundle_dir = root / "bundles"
    bundle_dir_resolved = bundle_dir.resolve() if bundle_dir.exists() else bundle_dir
    if not _is_relative_to(bundle_dir_resolved, root):
        update_inastate("bundle_request", None)
        update_inastate(
            "bundle_status",
            {
                "status": "blocked",
                "reason": "bundle_dir_not_under_root",
                "bundle_dir": str(bundle_dir),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        return

    include_globs = _coerce_str_list(request.get("include")) or policy.get("default_include", [])
    exclude_globs = list(policy.get("default_exclude", []))
    for entry in _coerce_str_list(request.get("exclude")):
        if entry not in exclude_globs:
            exclude_globs.append(entry)

    max_files_per_bundle = _bounded_int(
        request.get("max_files_per_bundle"),
        policy["max_files_per_bundle"],
        1,
        policy["max_files_per_bundle"],
    )
    max_bundle_bytes = _bounded_int(
        request.get("max_bundle_bytes"),
        policy["max_bundle_bytes"],
        1,
        policy["max_bundle_bytes"],
    )
    max_file_bytes = _bounded_int(
        request.get("max_file_bytes"),
        policy["max_file_bytes"],
        1,
        policy["max_file_bytes"],
    )
    max_file_bytes = min(max_file_bytes, max_bundle_bytes)

    apply_requested = _coerce_bool(request.get("apply", False), False)
    apply_allowed = apply_requested and policy.get("allow_apply", False)
    apply_note = "apply_not_allowed" if apply_requested and not apply_allowed else None
    follow_symlinks = _coerce_bool(request.get("follow_symlinks", policy["follow_symlinks"]), policy["follow_symlinks"])
    write_manifest = _coerce_bool(request.get("write_manifest", policy["write_manifest"]), policy["write_manifest"])

    action_desc = f"memory bundle {'apply' if apply_allowed else 'plan'}"
    feedback = check_action({"description": action_desc})
    if not feedback.get("overall", {}).get("pass", False):
        update_inastate("bundle_request", None)
        update_inastate(
            "bundle_status",
            {
                "status": "blocked",
                "reason": feedback.get("overall", {}).get("rationale"),
                "action": action_desc,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        return

    update_inastate("bundle_request", None)
    _last_bundle_launch = now
    started_at = datetime.now(timezone.utc).isoformat()

    def _worker():
        global _bundle_thread
        try:
            from memory_bundler import apply_bundle, plan_bundle

            if apply_allowed:
                report = apply_bundle(
                    root=root,
                    bundle_dir=bundle_dir,
                    include_globs=include_globs,
                    exclude_globs=exclude_globs,
                    follow_symlinks=follow_symlinks,
                    max_file_bytes=max_file_bytes,
                    max_bundle_bytes=max_bundle_bytes,
                    max_files_per_bundle=max_files_per_bundle,
                    exclude_dirs=policy.get("exclude_dirs"),
                    write_manifest=write_manifest,
                )
                status = "applied"
            else:
                report = plan_bundle(
                    root=root,
                    bundle_dir=bundle_dir,
                    include_globs=include_globs,
                    exclude_globs=exclude_globs,
                    follow_symlinks=follow_symlinks,
                    max_file_bytes=max_file_bytes,
                    max_bundle_bytes=max_bundle_bytes,
                    max_files_per_bundle=max_files_per_bundle,
                    exclude_dirs=policy.get("exclude_dirs"),
                    write_manifest=write_manifest,
                )
                status = "planned"

            payload = report.to_dict()
            payload.update(
                {
                    "status": status,
                    "apply_requested": apply_requested,
                    "apply_allowed": apply_allowed,
                    "apply_note": apply_note,
                    "root": str(root),
                    "bundle_dir": str(bundle_dir),
                    "include": include_globs,
                    "exclude": exclude_globs,
                    "max_files_per_bundle": max_files_per_bundle,
                    "max_bundle_bytes": max_bundle_bytes,
                    "max_file_bytes": max_file_bytes,
                    "started_at": started_at,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            update_inastate("bundle_status", payload)
            update_inastate(
                "bundle_prune_ready",
                {
                    "ready": status == "applied",
                    "status": status,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "root": str(root),
                    "bundle_dir": str(bundle_dir),
                },
            )
            log_to_statusbox(
                f"[Manager] Memory bundle {status}: {report.total_files} -> {report.new_file_count}"
            )
        except Exception as exc:
            update_inastate(
                "bundle_status",
                {
                    "status": "failed",
                    "reason": str(exc),
                    "root": str(root),
                    "bundle_dir": str(bundle_dir),
                    "started_at": started_at,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            update_inastate(
                "bundle_prune_ready",
                {
                    "ready": False,
                    "status": "failed",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "root": str(root),
                    "bundle_dir": str(bundle_dir),
                },
            )
            log_to_statusbox(f"[Manager] Memory bundling failed: {exc}")
        finally:
            _bundle_thread = None

    _bundle_thread = threading.Thread(target=_worker, name="memory_bundle", daemon=True)
    _bundle_thread.start()

reflection_core = SelfReflectionCore(ina_reference="model_manager")
adjustment_scheduler = SelfAdjustmentScheduler()
memory_manager = MemoryManager(CHILD, autoload=False)
continuity_manager = ContinuityManager(CHILD)
intuition_engine = QuantumIntuitionEngine(CHILD)
_last_opportunities = set()
_storage_maintenance_checked = False
_last_boredom_launch = 0.0
_BOREDOM_COOLDOWN = 30  # seconds
_last_paint_launch = 0.0
_PAINT_COOLDOWN = 600  # seconds
_last_music_studio_launch = 0.0
_MUSIC_STUDIO_COOLDOWN = 600  # seconds
_DAW_COMMAND_QUEUE_LIMIT = 32
_last_self_read_launch = 0.0
_SELF_READ_COOLDOWN = 300  # seconds
_last_self_read_hold_log = 0.0
_SELF_READ_HOLD_LOG_COOLDOWN = 120.0
_EXPLORATION_NUDGE_WINDOW_SEC = 6 * 3600.0
_EXPLORATION_NUDGE_HISTORY_LIMIT = 32
_last_voice_urge_log = 0.0
_last_typing_urge_log = 0.0
_last_voice_cognition_trace = 0.0
_COMM_URGE_LOG_COOLDOWN = 180  # seconds
_last_stable_urge_log = 0.0
_STABLE_URGE_LOG_COOLDOWN = 180  # seconds
_last_motor_intent_ts = 0.0
_MOTOR_INTENT_COOLDOWN = 12.0
_MOTOR_URGE_THRESHOLD = 0.6
_last_walk_to_marker_ts = 0.0
_walk_to_marker_attempt: Optional[Dict[str, Any]] = None
_ground_fault_streak = 0
_ground_fault_clear_streak = 0
_ground_fault_active = False
_ground_fault_window_id: Optional[str] = None
_ground_fault_window_started_at: Optional[str] = None
_last_ground_fault_log = 0.0
_GROUND_FAULT_LOG_COOLDOWN = 60.0
_last_continuity_run = 0.0
_CONTINUITY_COOLDOWN = 3600.0  # seconds between heavy continuity sweeps
_last_intuition_run = 0.0
_INTUITION_COOLDOWN = 600.0
_last_meta_alert = 0.0
_META_ALERT_COOLDOWN = 900.0
_last_meta_arbitration_log = 0.0
_last_fragment_health_scan = 0.0
_FRAGMENT_HEALTH_COOLDOWN = 1800.0
_fragment_health_thread: Optional[threading.Thread] = None
_last_fragment_repair_run = 0.0
_last_bundle_launch = 0.0
_bundle_thread: Optional[threading.Thread] = None
_last_world_sense_mode: Optional[str] = None
_last_attention_signature: Optional[Tuple[Any, ...]] = None
_last_exploration_invite_log = 0.0
_EXPLORATION_INVITE_COOLDOWN = 240.0
_last_humor_bridge_log = 0.0
_HUMOR_BRIDGE_LOG_COOLDOWN = 240.0
_last_trauma_run = 0.0
_TRAUMA_COOLDOWN = 900.0
_last_ina_client_check = 0.0
_INA_CLIENT_CHECK_COOLDOWN = 300.0
_NUTRITION_TARGET = 0.64
_NUTRITION_DECAY_PER_SEC = 0.000045
_NUTRITION_MIN = 0.05
_NUTRITION_OFFER_TTL = 3600.0
_MEAL_OPTIONS = {
    "snack": {
        "label": "Snack",
        "hunger_delta": 0.09,
        "energy_delta": 0.007,
        "fitness_shift": 0.001,
        "cooldown": 600,
        "size": 0.25,
        "energy_weight": 0.35,
        "sleep_bias": 0.15,
        "tags": ["nutrition", "snack", "light"]
    },
    "small_meal": {
        "label": "Small Meal",
        "hunger_delta": 0.18,
        "energy_delta": 0.015,
        "fitness_shift": 0.002,
        "cooldown": 1200,
        "size": 0.5,
        "energy_weight": 0.55,
        "sleep_bias": 0.25,
        "tags": ["nutrition", "meal", "light"]
    },
    "meal": {
        "label": "Meal",
        "hunger_delta": 0.28,
        "energy_delta": 0.025,
        "fitness_shift": 0.0,
        "cooldown": 2100,
        "size": 0.75,
        "energy_weight": 0.7,
        "sleep_bias": 0.4,
        "tags": ["nutrition", "meal"]
    },
    "large_meal": {
        "label": "Large Meal",
        "hunger_delta": 0.4,
        "energy_delta": 0.035,
        "fitness_shift": -0.002,
        "cooldown": 3600,
        "size": 1.0,
        "energy_weight": 0.85,
        "sleep_bias": 0.5,
        "tags": ["nutrition", "meal", "heavy"]
    },
}
_nutrition_transformer = FractalTransformer(depth=2, length=5, embed_dim=48)


def _load_offer_store(now: Optional[float] = None) -> List[Dict[str, Any]]:
    offers = get_inastate("nutrition_offers") or []
    if not isinstance(offers, list):
        offers = []
    now_ts = now or time.time()
    changed = False
    for offer in offers:
        if offer.get("status", "pending") != "pending":
            continue
        expires_ts = offer.get("expires_ts")
        try:
            expires_ts = float(expires_ts) if expires_ts is not None else None
        except (TypeError, ValueError):
            expires_ts = None
        if expires_ts and now_ts >= expires_ts:
            offer["status"] = "expired"
            offer["expired_ts"] = now_ts
            changed = True
    if changed:
        update_inastate("nutrition_offers", offers)
    return offers


def _active_offers(offers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        offer for offer in offers if offer.get("status", "pending") == "pending"
    ]


def safe_popen(cmd, description=None, **popen_kwargs):
    action = {"command": cmd, "description": description or " ".join(map(str, cmd))}
    feedback = check_action(action)
    if not feedback["overall"]["pass"]:
        log_to_statusbox(
            f"[Manager] Alignment blocked: {feedback['overall']['rationale']} ({action['description']})"
        )
        return None
    try:
        return subprocess.Popen(cmd, **popen_kwargs)
    except Exception as e:
        log_to_statusbox(f"[Manager] Failed to start {' '.join(map(str, cmd))}: {e}")
        return None


def safe_call(cmd, description=None):
    action = {"command": cmd, "description": description or " ".join(map(str, cmd))}
    feedback = check_action(action)
    if not feedback["overall"]["pass"]:
        log_to_statusbox(
            f"[Manager] Alignment blocked: {feedback['overall']['rationale']} ({action['description']})"
        )
        return
    try:
        subprocess.call(cmd)
    except Exception as e:
        log_to_statusbox(f"[Manager] Failed to call {' '.join(map(str, cmd))}: {e}")


def safe_run(cmd, description=None):
    action = {"command": cmd, "description": description or " ".join(map(str, cmd))}
    feedback = check_action(action)
    if not feedback["overall"]["pass"]:
        log_to_statusbox(
            f"[Manager] Alignment blocked: {feedback['overall']['rationale']} ({action['description']})"
        )
        return
    try:
        subprocess.run(cmd, check=False)
    except Exception as e:
        log_to_statusbox(f"[Manager] Failed to run {' '.join(map(str, cmd))}: {e}")


def _is_process_running(pattern: str) -> bool:
    try:
        result = subprocess.run(
            ["pgrep", "-f", pattern],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.returncode == 0
    except Exception:
        return False


def _emotion_focus_level(snapshot: Optional[Dict[str, Any]] = None) -> float:
    raw = snapshot if isinstance(snapshot, dict) else (get_inastate("emotion_snapshot") or {})
    values = raw.get("values") if isinstance(raw, dict) else {}
    if not isinstance(values, dict):
        values = raw if isinstance(raw, dict) else {}
    focus = _coerce_float(values.get("focus"), 0.0)
    attention = _coerce_float(values.get("attention"), 0.0)
    return max(0.0, focus, attention)



def _derive_attention_allocation(
    memory_guard: Optional[Dict[str, Any]] = None,
    scheduler_state: Optional[Dict[str, Any]] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = cfg or load_config()
    policy = _attention_policy(cfg)
    world_connected = bool(get_inastate("world_connected", False))
    dreaming = bool(get_inastate("dreaming", False))
    meditating = bool(get_inastate("meditating", False))
    snapshot = get_inastate("emotion_snapshot") or {}
    focus = _emotion_focus_level(snapshot)

    scheduler = scheduler_state if isinstance(scheduler_state, dict) else (get_inastate("process_scheduler") or {})
    scheduler = scheduler if isinstance(scheduler, dict) else {}
    planner = scheduler.get("planner") if isinstance(scheduler.get("planner"), dict) else {}
    resources = scheduler.get("resources") if isinstance(scheduler.get("resources"), dict) else {}
    running = planner.get("running") if isinstance(planner.get("running"), list) else []
    next_slots = planner.get("next_slots") if isinstance(planner.get("next_slots"), list) else []
    running_keys = {str(item.get("task_key") or "").strip() for item in running if isinstance(item, dict)}
    queued_keys = {str(item.get("task_key") or "").strip() for item in next_slots if isinstance(item, dict)}
    queue_depth = int(_coerce_float(planner.get("queue_depth"), float(len(next_slots))))
    cpu_percent = _coerce_float(planner.get("cpu_percent"), _coerce_float(resources.get("cpu_percent"), 0.0))

    guard = memory_guard if isinstance(memory_guard, dict) else (get_inastate("memory_guard") or {})
    guard_level = str(guard.get("level") or "unknown").strip().lower() or "unknown"
    attention_request = _active_attention_request(cfg=cfg)

    vision_mode = "world" if world_connected else "default"
    audio_mode = "world" if world_connected else "default"
    reasons: List[str] = []

    if policy.get("enabled", True):
        memory_lane_active = bool({"memory_graph_neural", "deep_recall_step"} & (running_keys | queued_keys))
        focus_lane_active = bool({"logic_engine_run", "predictive_layer_run", "meditation_state_run"} & (running_keys | queued_keys))

        if dreaming:
            if policy.get("suppress_vision_during_dream", True):
                vision_mode = "suppressed"
                reasons.append("dreaming_internal_focus")
            if policy.get("suppress_audio_during_dream", True):
                audio_mode = "suppressed"
                reasons.append("dreaming_internal_focus")

        if policy.get("suppress_vision_for_memory_lane", True) and memory_lane_active:
            vision_mode = "suppressed"
            reasons.append("memory_recall_lane_active")

        if policy.get("suppress_vision_for_focus", True) and focus >= float(policy.get("deep_focus_threshold", 0.72)) and (meditating or focus_lane_active):
            vision_mode = "suppressed"
            reasons.append("deep_focus_allocation")

        if queue_depth >= int(policy.get("queue_pressure_depth", 3)) and cpu_percent >= float(policy.get("vision_cpu_soft_percent", 70.0)):
            vision_mode = "suppressed"
            reasons.append("queue_cpu_pressure")

        if policy.get("suppress_audio_on_hard_guard", True) and guard_level == "hard":
            audio_mode = "suppressed"
            reasons.append("memory_guard_hard")
        elif queue_depth >= int(policy.get("queue_pressure_depth", 3)) and cpu_percent >= float(policy.get("audio_cpu_hard_percent", 84.0)):
            audio_mode = "suppressed"
            reasons.append("cpu_pressure_hard")

    if attention_request.get("suppress_vision"):
        vision_mode = "suppressed"
        reasons.append("attention_request_vision")
    if attention_request.get("suppress_audio"):
        audio_mode = "suppressed"
        reasons.append("attention_request_audio")

    if vision_mode == "suppressed" and audio_mode == "suppressed":
        sensory_mode = "internal"
    elif vision_mode == "suppressed":
        sensory_mode = "audio_priority"
    elif audio_mode == "suppressed":
        sensory_mode = "vision_priority"
    else:
        sensory_mode = "world" if world_connected else "default"

    reasons = list(dict.fromkeys(reasons))
    summary = (
        f"Attention allocation: sensory_mode={sensory_mode}, vision={vision_mode}, audio={audio_mode}, "
        f"queue={queue_depth}, cpu={cpu_percent:.1f}%, guard={guard_level}."
    )
    if reasons:
        summary += " Reasons: " + ", ".join(reasons) + "."
    if attention_request:
        request_summary = f" Request={attention_request.get('source') or 'internal'}"
        if attention_request.get("remaining_sec") is not None:
            request_summary += f" for {int(float(attention_request['remaining_sec']))}s"
        if attention_request.get("reason"):
            request_summary += f" ({attention_request['reason']})"
        summary += request_summary + "."

    return {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "enabled": bool(policy.get("enabled", True)),
        "sensory_mode": sensory_mode,
        "vision_mode": vision_mode,
        "audio_mode": audio_mode,
        "world_connected": world_connected,
        "dreaming": dreaming,
        "meditating": meditating,
        "focus": round(focus, 3),
        "queue_depth": queue_depth,
        "cpu_percent": round(cpu_percent, 1),
        "memory_guard_level": guard_level,
        "running_tasks": sorted(key for key in running_keys if key),
        "queued_tasks": sorted(key for key in queued_keys if key),
        "reasons": reasons,
        "attention_request": attention_request or None,
        "summary": summary,
    }


def _apply_world_sense_override(memory_guard: Optional[Dict[str, Any]] = None) -> None:
    global _last_world_sense_mode, _last_attention_signature
    plan = _derive_attention_allocation(memory_guard=memory_guard)
    signature = (
        plan.get("sensory_mode"),
        plan.get("vision_mode"),
        plan.get("audio_mode"),
        tuple(plan.get("reasons") or []),
    )
    update_inastate("attention_allocation", plan)
    if signature == _last_attention_signature:
        return
    _last_attention_signature = signature
    _last_world_sense_mode = str(plan.get("sensory_mode") or "default")

    vision_mode = str(plan.get("vision_mode") or "default")
    audio_mode = str(plan.get("audio_mode") or "default")
    world_connected = bool(plan.get("world_connected", False))

    update_inastate("sensory_mode", plan.get("sensory_mode"))
    update_inastate("vision_mode", vision_mode)
    update_inastate("audio_mode", audio_mode)

    if audio_mode == "default":
        if not _is_process_running("audio_listener.py"):
            safe_popen(["python", "audio_listener.py"])
    else:
        if _is_process_running("audio_listener.py"):
            safe_call(["pkill", "-f", "audio_listener.py"])

    if vision_mode in {"default", "world"}:
        if not _is_process_running("vision_window.py"):
            safe_popen(["python", "vision_window.py"])
    else:
        if _is_process_running("vision_window.py"):
            safe_call(["pkill", "-f", "vision_window.py"])

    if world_connected and vision_mode == "world":
        try:
            auto_launch = bool(load_config().get("auto_launch_ina_viewer", False))
        except Exception:
            auto_launch = False
        if auto_launch and not _is_process_running("ina_arch_viewer.py"):
            safe_popen(["python", "ina_arch_viewer.py"])

    log_to_statusbox(f"[Manager] {plan.get('summary')}")


def _maybe_ensure_ina_client() -> None:
    global _last_ina_client_check
    now = time.time()
    try:
        interval = float(load_config().get("ina_client_check_interval", _INA_CLIENT_CHECK_COOLDOWN))
    except Exception:
        interval = _INA_CLIENT_CHECK_COOLDOWN
    if interval <= 0:
        return
    if _last_ina_client_check and (now - _last_ina_client_check) < interval:
        return
    _last_ina_client_check = now
    if not _is_process_running("ina_client.py"):
        safe_popen(["python", "ina_client.py", "--daemon"])
        log_to_statusbox("[Manager] Restarted ina_client (was not running).")

def get_sweet_spots():
    path = MEMORY_PATH / "sweet_spots.json"
    if path.exists():
        try:
            with open(path, "r") as f:
                return json.load(f)
        except:
            pass
    return {
        "stress_range": {"max": 0.7},
        "intensity_range": {"max": 0.8},
        "energy_drain_threshold": 0.6,
        "map_rebuild_fuzz": 0.7,
        "map_rebuild_drift": 0.5
    }

def get_inastate(key, default=None):
    """Compatibility façade over the canonical runtime-state store."""
    return _runtime_get_inastate(key, default, child=CHILD)


def update_inastate(key, value):
    return _runtime_update_inastate(key, value, child=CHILD)


def clear_attention_request() -> None:
    update_inastate("attention_request", None)


def request_attention_allocation(
    suppress_vision: bool = False,
    suppress_audio: bool = False,
    duration_sec: Optional[float] = None,
    reason: str = "",
    source: str = "internal",
) -> Optional[Dict[str, Any]]:
    if not suppress_vision and not suppress_audio:
        clear_attention_request()
        return None
    policy = _attention_policy(load_config())
    ttl_default = float(policy.get("default_request_ttl_sec", 300.0) or 300.0)
    ttl_max = float(policy.get("max_request_ttl_sec", 1800.0) or 1800.0)
    ttl_value = ttl_default if duration_sec is None else _coerce_float(duration_sec, ttl_default)
    ttl_sec = max(1.0, min(ttl_value, ttl_max))
    now = datetime.now(timezone.utc)
    payload = {
        "requested_at": now.isoformat(),
        "expires_at": (now + timedelta(seconds=ttl_sec)).isoformat(),
        "suppress_vision": bool(suppress_vision),
        "suppress_audio": bool(suppress_audio),
        "reason": str(reason or "").strip(),
        "source": str(source or "internal").strip() or "internal",
        "duration_sec": round(ttl_sec, 3),
    }
    update_inastate("attention_request", payload)
    return payload


def _active_attention_request(
    request: Optional[Dict[str, Any]] = None,
    cfg: Optional[Dict[str, Any]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    stored_request = request is None
    request = request if isinstance(request, dict) else (get_inastate("attention_request") or {})
    if not isinstance(request, dict):
        return {}
    suppress_vision = _coerce_bool(request.get("suppress_vision"), False)
    suppress_audio = _coerce_bool(request.get("suppress_audio"), False)
    if not (suppress_vision or suppress_audio):
        return {}
    current_time = now if isinstance(now, datetime) else datetime.now(timezone.utc)
    expires_raw = str(request.get("expires_at") or "").strip()
    expires_at = None
    if expires_raw:
        try:
            expires_at = datetime.fromisoformat(expires_raw.replace("Z", "+00:00"))
        except Exception:
            expires_at = None
    if isinstance(expires_at, datetime) and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if isinstance(expires_at, datetime) and expires_at <= current_time:
        if stored_request:
            clear_attention_request()
        return {}
    requested_at = str(request.get("requested_at") or "").strip()
    reason = str(request.get("reason") or "").strip()
    source = str(request.get("source") or "internal").strip() or "internal"
    remaining_sec = None
    if isinstance(expires_at, datetime):
        remaining_sec = max(0.0, round((expires_at - current_time).total_seconds(), 3))
    return {
        "requested_at": requested_at,
        "expires_at": expires_at.isoformat() if isinstance(expires_at, datetime) else None,
        "suppress_vision": suppress_vision,
        "suppress_audio": suppress_audio,
        "reason": reason,
        "source": source,
        "remaining_sec": remaining_sec,
    }


def _maybe_update_runtime_heartbeat() -> None:
    global _last_runtime_heartbeat
    now = time.time()
    if _last_runtime_heartbeat and (now - _last_runtime_heartbeat) < _RUNTIME_HEARTBEAT_INTERVAL:
        return
    update_inastate("runtime_heartbeat", datetime.now(timezone.utc).isoformat())
    _last_runtime_heartbeat = now
    _maybe_update_storage_vitals(now=now)


_OPERATOR_PERMISSION_RESPONSE_STATUSES = {
    "approved_pending_manual_execution",
    "denied_by_operator",
}


def _merge_operator_permission_response(permission_request: Dict[str, Any]) -> Dict[str, Any]:
    existing = get_inastate(OPERATOR_PERMISSION_KEY)
    if not isinstance(existing, dict):
        return permission_request
    if existing.get("id") != permission_request.get("id"):
        return permission_request

    existing_response = existing.get("operator_response")
    has_decision = (
        isinstance(existing_response, dict)
        and str(existing_response.get("decision") or "").strip().lower() in {"approved", "denied"}
    )
    sticky_status = str(existing.get("status") or "") in _OPERATOR_PERMISSION_RESPONSE_STATUSES
    if not has_decision and not sticky_status:
        return permission_request

    merged = dict(permission_request)
    merged["status"] = existing.get("status") or merged.get("status")
    merged["created_at"] = existing.get("created_at") or merged.get("created_at")
    merged["operator_response"] = existing_response or merged.get("operator_response")
    if isinstance(existing.get("feedback"), dict):
        merged["feedback"] = existing["feedback"]
    merged["last_detected_at"] = permission_request.get("created_at")
    return merged


def _maybe_update_storage_vitals(*, now: Optional[float] = None, force: bool = False) -> None:
    global _last_storage_vitals
    sample_now = time.time() if now is None else float(now)
    if not force and _last_storage_vitals and (sample_now - _last_storage_vitals) < _STORAGE_VITALS_INTERVAL:
        return

    permission_request = None
    try:
        cfg = load_config()
        payload = sample_storage_vitals(CHILD, cfg)
        permission_request = attach_storage_permission_requests(payload, CHILD, cfg)
    except Exception as exc:
        payload = {
            "available": False,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "error": str(exc),
        }

    if permission_request is not None:
        permission_request = _merge_operator_permission_response(permission_request)
        if isinstance(payload, dict):
            payload["operator_permission_requests"] = [permission_request]
            summary = payload.setdefault("summary", {})
            if isinstance(summary, dict):
                summary["pending_operator_permission_count"] = 1
                summary["pending_operator_permission_types"] = [permission_request.get("request_type")]

    update_inastate("storage_vitals", payload)
    if permission_request is not None:
        update_inastate(OPERATOR_PERMISSION_KEY, permission_request)
    else:
        try:
            existing_request = get_inastate(OPERATOR_PERMISSION_KEY)
            if (
                isinstance(existing_request, dict)
                and existing_request.get("request_type") == FAST_RUNTIME_PERMISSION_TYPE
            ):
                update_inastate(OPERATOR_PERMISSION_KEY, None)
        except Exception:
            pass
    _last_storage_vitals = sample_now


def increment_inastate_metric(metric: str, amount: int = 1):
    return _runtime_increment_metric(metric, amount, child=CHILD)


def set_inastate_metric(metric: str, value):
    return _runtime_set_metric(metric, value, child=CHILD)


def append_typed_outbox_entry(
    text: Optional[str], *, target: str = "owner_dm", user_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None, allow_empty: bool = False,
    attachment_path: Optional[str] = None,
) -> Optional[str]:
    return _runtime_append_typed_outbox_entry(
        text, target=target, user_id=user_id, metadata=metadata,
        allow_empty=allow_empty, attachment_path=attachment_path, child=CHILD,
    )


def request_discord_outbox_flush(
    *,
    reason: str = "manual_flush",
    burst: Optional[int] = None,
    stale_mode: str = "drop",
    source: str = "internal",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "status": "requested",
        "requested_at": datetime.now(timezone.utc).isoformat(),
        "reason": str(reason or "manual_flush").strip().lower() or "manual_flush",
        "source": str(source or "internal").strip().lower() or "internal",
    }
    if burst is not None:
        try:
            payload["burst"] = max(1, min(512, int(burst)))
        except Exception:
            pass
    stale_value = str(stale_mode or "drop").strip().lower() or "drop"
    payload["stale_mode"] = stale_value if stale_value in {"drop", "archive"} else "drop"
    update_inastate("discord_outbox_flush", payload)
    return payload


def _load_github_submission_state() -> Dict[str, Any]:
    if not GITHUB_SUBMISSION_STATE_PATH.exists():
        return {}
    try:
        with GITHUB_SUBMISSION_STATE_PATH.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _save_github_submission_state(payload: Dict[str, Any]) -> None:
    try:
        GITHUB_SUBMISSION_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(GITHUB_SUBMISSION_STATE_PATH, payload)
    except Exception as exc:
        log_to_statusbox(f"[Manager] Failed to save GitHub submission state: {exc}")


def append_github_proposal_entry(
    title: str,
    body: str,
    *,
    kind: str = "request",
    labels: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    attachment_path: Optional[str] = None,
    patch_text: Optional[str] = None,
    delivery_choice: str = "submit",
) -> Optional[str]:
    entry_id = append_github_issue_entry(
        CHILD,
        title,
        body,
        kind=kind,
        labels=labels,
        metadata=metadata,
        attachment_path=attachment_path,
        patch_text=patch_text,
        delivery_choice=delivery_choice,
    )
    if entry_id:
        normalized_choice = str(delivery_choice or "submit").strip().lower()
        if normalized_choice == "submit":
            request_github_delivery(CHILD, reason="proposal_queued", cfg=load_config())
        update_inastate(
            "last_github_submission",
            {
                "id": entry_id,
                "title": str(title or "").strip(),
                "kind": str(kind or "request").strip().lower() or "request",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "metadata": metadata or {},
                "delivery_choice": normalized_choice,
            },
        )
    return entry_id


def _normalize_github_submission_mode(value: Any) -> str:
    mode = str(value or "explain").strip().lower()
    return mode if mode in {"explain", "code", "both"} else "explain"


def queue_github_submission(
    title: str,
    summary: str,
    *,
    kind: str = "request",
    submission_mode: str = "explain",
    suggestion: Optional[str] = None,
    evidence: Optional[List[str]] = None,
    touched_files: Optional[List[str]] = None,
    review_notes: Optional[List[str]] = None,
    confidence: Optional[float] = None,
    labels: Optional[List[str]] = None,
    patch_text: Optional[str] = None,
    attachment_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    delivery_choice: str = "submit",
) -> Optional[str]:
    cfg = load_config()
    title_text = str(title or "").strip()
    summary_text = str(summary or "").strip()
    if not title_text or not summary_text:
        return None

    normalized_kind = str(kind or "request").strip().lower() or "request"
    normalized_mode = _normalize_github_submission_mode(submission_mode)
    has_code_attachment = bool(str(attachment_path or "").strip() or str(patch_text or "").strip())
    if normalized_mode == "code" and not has_code_attachment:
        return None
    if normalized_mode == "both" and not has_code_attachment:
        normalized_mode = "explain"

    lines = [summary_text]
    suggestion_text = str(suggestion or "").strip()
    if suggestion_text:
        lines.extend(["", "## Suggested Direction", suggestion_text])
    if normalized_mode == "code":
        lines.extend(["", "## Proposed Delivery", "A draft code change is attached for review."])
    elif normalized_mode == "both":
        lines.extend(["", "## Proposed Delivery", "This submission includes both an explanation and a draft code change."])

    body = "\n".join(lines).strip()
    meta = dict(metadata or {})
    if evidence:
        meta["evidence"] = [str(item).strip() for item in evidence if str(item).strip()]
    if touched_files:
        meta["touched_files"] = [str(item).strip() for item in touched_files if str(item).strip()]
    if review_notes:
        meta["review_notes"] = [str(item).strip() for item in review_notes if str(item).strip()]
    if confidence is not None:
        meta["confidence"] = round(max(0.0, min(1.0, float(confidence))), 3)
    meta["submission_mode"] = normalized_mode

    entry_id = append_github_proposal_entry(
        title_text,
        body,
        kind=normalized_kind,
        labels=labels or labels_for_kind(normalized_kind, cfg),
        metadata=meta,
        attachment_path=attachment_path,
        patch_text=patch_text,
        delivery_choice=delivery_choice,
    )
    if entry_id:
        log_to_statusbox(f"[Manager] Queued GitHub {normalized_kind} proposal {entry_id} ({normalized_mode}).")
    return entry_id


def queue_github_optimization_request(
    title: str,
    problem: str,
    *,
    submission_mode: str = "explain",
    suggestion: Optional[str] = None,
    evidence: Optional[List[str]] = None,
    touched_files: Optional[List[str]] = None,
    review_notes: Optional[List[str]] = None,
    confidence: Optional[float] = None,
    labels: Optional[List[str]] = None,
    patch_text: Optional[str] = None,
    attachment_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    delivery_choice: str = "submit",
) -> Optional[str]:
    meta = dict(metadata or {})
    meta.setdefault("source", "resource_vitals")
    kind = "optimization_patch" if _normalize_github_submission_mode(submission_mode) in {"code", "both"} and (patch_text or attachment_path) else "optimization_request"
    return queue_github_submission(
        title,
        problem,
        kind=kind,
        submission_mode=submission_mode,
        suggestion=suggestion,
        evidence=evidence,
        touched_files=touched_files,
        review_notes=review_notes,
        confidence=confidence,
        labels=labels,
        patch_text=patch_text,
        attachment_path=attachment_path,
        metadata=meta,
        delivery_choice=delivery_choice,
    )


def queue_github_bug_report(
    title: str,
    problem: str,
    *,
    component: str = "unknown",
    severity: str = "medium",
    confidence: float = 0.5,
    evidence: Optional[List[str]] = None,
    reproduction_steps: Optional[List[str]] = None,
    expected: Optional[str] = None,
    actual: Optional[str] = None,
    impact: Optional[str] = None,
    suggestion: Optional[str] = None,
    touched_files: Optional[List[str]] = None,
    dedupe_key: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    delivery_choice: str = "submit",
) -> Dict[str, Any]:
    """Public runtime hook for any subsystem that discovers a defect."""
    result = report_github_finding(
        CHILD, title, problem, kind="bug", component=component, severity=severity,
        confidence=confidence, evidence=evidence, reproduction_steps=reproduction_steps,
        expected=expected, actual=actual, impact=impact, suggestion=suggestion,
        touched_files=touched_files, dedupe_key=dedupe_key, metadata=metadata, cfg=load_config(), delivery_choice=delivery_choice,
    )
    if result.get("queued"):
        update_inastate("last_github_submission", {"id": result.get("entry_id"), "title": title, "kind": "bug_report", "timestamp": datetime.now(timezone.utc).isoformat(), "metadata": metadata or {}})
        log_to_statusbox(f"[Manager] Queued Ina bug report {result.get('entry_id')}.")
    return result


def queue_github_finding(
    title: str,
    summary: str,
    *,
    kind: str = "issue",
    component: str = "unknown",
    severity: str = "medium",
    confidence: float = 0.5,
    **details: Any,
) -> Dict[str, Any]:
    """General hook for operational issues, bugs, ideas, and feature requests."""
    return report_github_finding(CHILD, title, summary, kind=kind, component=component, severity=severity, confidence=confidence, cfg=load_config(), **details)


def queue_github_feature_request(
    title: str,
    request: str,
    *,
    submission_mode: str = "explain",
    suggestion: Optional[str] = None,
    evidence: Optional[List[str]] = None,
    touched_files: Optional[List[str]] = None,
    review_notes: Optional[List[str]] = None,
    confidence: Optional[float] = None,
    labels: Optional[List[str]] = None,
    patch_text: Optional[str] = None,
    attachment_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    delivery_choice: str = "submit",
) -> Optional[str]:
    meta = dict(metadata or {})
    meta.setdefault("source", "feature_request")
    kind = "feature_patch" if _normalize_github_submission_mode(submission_mode) in {"code", "both"} and (patch_text or attachment_path) else "feature_request"
    return queue_github_submission(
        title,
        request,
        kind=kind,
        submission_mode=submission_mode,
        suggestion=suggestion,
        evidence=evidence,
        touched_files=touched_files,
        review_notes=review_notes,
        confidence=confidence,
        labels=labels,
        patch_text=patch_text,
        attachment_path=attachment_path,
        metadata=meta,
        delivery_choice=delivery_choice,
    )


def queue_github_patch_attempt(
    title: str,
    summary: str,
    patch_text: str,
    *,
    proposal_kind: str = "optimization",
    touched_files: Optional[List[str]] = None,
    review_notes: Optional[List[str]] = None,
    confidence: Optional[float] = None,
    labels: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    normalized_kind = str(proposal_kind or "optimization").strip().lower()
    if normalized_kind == "feature":
        return queue_github_feature_request(
            title,
            summary,
            submission_mode="code",
            touched_files=touched_files,
            review_notes=review_notes,
            confidence=confidence,
            labels=labels,
            patch_text=patch_text,
            metadata=metadata,
        )

    meta = dict(metadata or {})
    meta.setdefault("source", "patch_attempt")
    return queue_github_optimization_request(
        title,
        summary,
        submission_mode="code",
        touched_files=touched_files,
        review_notes=review_notes,
        confidence=confidence,
        labels=labels,
        patch_text=patch_text,
        metadata=meta,
    )


def _should_request_continuity_core_map_proposal(resource_context: Dict[str, Any]) -> bool:
    largest_module = str(resource_context.get("largest_module") or "").strip().lower()
    if largest_module not in {"meaning_map.py", "meaning_map"}:
        return False
    max_total = _coerce_float(resource_context.get("scheduler_max_total_rss_gb"), 0.0)
    if max_total <= 0.0:
        return False
    largest_ram = _coerce_float(resource_context.get("largest_module_ram_gb"), 0.0)
    ina_rss = _coerce_float(resource_context.get("ina_rss_gb"), 0.0)
    return bool(largest_ram > max_total or ina_rss > max_total)


def _format_continuity_core_map_options(proposal: Dict[str, Any]) -> str:
    options = proposal.get("options") if isinstance(proposal.get("options"), list) else []
    lines = [
        "Ask Ina to compare these continuity-engine integration methods and return a recommendation before code changes:"
    ]
    for index, option in enumerate([item for item in options if isinstance(item, dict)][:3], 1):
        title = str(option.get("title") or option.get("id") or f"Option {index}").strip()
        method = str(option.get("method") or "").strip()
        memory_profile = str(option.get("memory_profile") or "").strip()
        line = f"{index}. {title}"
        if method:
            line += f": {method}"
        if memory_profile:
            line += f" Memory profile: {memory_profile}."
        lines.append(line)
    limit_rules = proposal.get("limit_rules") if isinstance(proposal.get("limit_rules"), dict) else {}
    max_total = _coerce_float(limit_rules.get("max_total_rss_gb"), 0.0)
    if max_total > 0.0:
        lines.append(f"All options must keep normal-boot projected Ina RSS under {max_total:g}GB.")
    lines.append("This is proposal-only; do not directly patch meaning_map.py from the disruption report.")
    return "\n".join(lines)


def _continuity_core_map_review_payload(
    resource_context: Dict[str, Any],
    guard_level: str,
    limits: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    limits = limits or _process_scheduler_limits()
    trigger = {
        "source": "resource_vitals",
        "largest_module": resource_context.get("largest_module"),
        "largest_module_ram_gb": resource_context.get("largest_module_ram_gb"),
        "ina_rss_gb": resource_context.get("ina_rss_gb"),
        "memory_guard_level": guard_level,
        "note": "meaning_map exceeded scheduler total RSS budget after a runtime disruption",
    }
    try:
        proposal = continuity_manager.propose_minimum_core_map_integration(
            limit_rules={
                "max_total_rss_gb": limits.get("max_total_rss_gb"),
                "max_managed_rss_gb": limits.get("max_managed_rss_gb"),
                "min_available_gb": limits.get("min_available_gb"),
                "memory_estimate_high_gb": limits.get("memory_estimate_high_gb"),
            },
            trigger=trigger,
        )
    except Exception:
        proposal = {
            "status": "proposal_requested",
            "review_required": True,
            "trigger": trigger,
            "limit_rules": {
                "max_total_rss_gb": limits.get("max_total_rss_gb"),
                "max_managed_rss_gb": limits.get("max_managed_rss_gb"),
                "min_available_gb": limits.get("min_available_gb"),
            },
            "options": [],
        }

    max_total = _coerce_float(limits.get("max_total_rss_gb"), 96.0)
    largest_ram = _coerce_float(resource_context.get("largest_module_ram_gb"), 0.0)
    ina_rss = _coerce_float(resource_context.get("ina_rss_gb"), 0.0)
    problem = (
        f"`meaning_map.py` is reported as the dominant RAM holder at {largest_ram:.1f}GB, "
        f"with Ina RSS around {ina_rss:.1f}GB against the scheduler total limit of {max_total:.1f}GB. "
        "Because this followed a runtime disruption, request proposal options for using the continuity engine "
        "as a minimum core map for normal boots instead of directly fixing the disrupted map."
    )
    return {
        "title": "Proposal request: continuity engine as minimum boot core map",
        "problem": problem,
        "suggestion": _format_continuity_core_map_options(proposal),
        "touched_files": ["continuity_manager.py", "model_manager.py", "meaning_map.py", "self_adjusment_scheduler.py"],
        "review_notes": [
            "Human review required before implementation.",
            f"Normal boot must respect max_total_rss_gb={max_total:.1f}.",
            "Do not treat this as approval to directly rewrite or expand meaning_map.py.",
            "Prefer a bounded continuity core map that can boot without a corpus-wide scan.",
        ],
        "metadata": {
            "source": "resource_vitals",
            "proposal_type": "continuity_core_map_boot",
            "memory_guard_level": guard_level,
            "largest_module": resource_context.get("largest_module"),
            "continuity_core_map_proposal": proposal,
        },
    }


def _resource_pressure_warrants_github_report(
    resource_context: Dict[str, Any],
    policy: Dict[str, Any],
) -> bool:
    """Require current evidence, rather than a possibly stale guard label."""
    threshold = float(policy.get("min_resource_trend_pressure", 0.74) or 0.74)
    trend_pressure = float(resource_context.get("trend_pressure", 0.0) or 0.0)
    current_pressure = float(resource_context.get("current_pressure", 0.0) or 0.0)
    if max(trend_pressure, current_pressure) >= threshold:
        return True

    max_total = _coerce_float(resource_context.get("scheduler_max_total_rss_gb"), 0.0)
    ina_rss = _coerce_float(resource_context.get("ina_rss_gb"), 0.0)
    return max_total > 0.0 and ina_rss >= max_total * 0.8


def _github_optimization_fingerprint(
    *,
    continuity_proposal_mode: bool,
    largest_module: str,
) -> str:
    # Keep one cooldown identity per target. Volatile pressure samples and trend
    # directions belong in evidence, not in duplicate identity.
    fingerprint_basis = "|".join(
        [
            "continuity_core_map" if continuity_proposal_mode else "optimization",
            largest_module,
        ]
    )
    return hashlib.sha1(fingerprint_basis.encode("utf-8")).hexdigest()[:16]


def _maybe_queue_github_optimization_request(memory_guard: Optional[Dict[str, Any]] = None) -> Optional[str]:
    cfg = load_config()
    policy = get_github_submission_config(cfg)
    if not bool(policy.get("enabled", False)):
        return None
    if not bool(policy.get("auto_submit_optimization_requests", True)):
        return None

    resource_context = _extract_resource_context()
    if not resource_context.get("available", False):
        return None

    guard_state = memory_guard if isinstance(memory_guard, dict) else (get_inastate("memory_guard") or {})
    guard_level = str(guard_state.get("level") or "unknown").strip().lower()
    trend_pressure = float(resource_context.get("trend_pressure", 0.0) or 0.0)
    current_pressure = float(resource_context.get("current_pressure", 0.0) or 0.0)
    short_direction = str(resource_context.get("short_direction") or "unknown").strip().lower()
    long_direction = str(resource_context.get("long_direction") or "unknown").strip().lower()
    if not _resource_pressure_warrants_github_report(resource_context, policy):
        return None
    if short_direction == "falling" and long_direction == "falling" and guard_level not in {"soft", "hard"}:
        return None

    state = _load_github_submission_state()
    today = datetime.now(timezone.utc).date().isoformat()
    daily_count = int(state.get("daily_count", 0) or 0) if state.get("day") == today else 0
    if daily_count >= int(policy.get("daily_issue_cap", 4) or 4):
        return None

    largest_module = str(resource_context.get("largest_module") or "runtime").strip() or "runtime"
    continuity_proposal_mode = _should_request_continuity_core_map_proposal(resource_context)
    optimization_hint = str(resource_context.get("optimization_hint") or "").strip()
    summary = str(resource_context.get("summary") or "").strip()
    trend_summary = str(resource_context.get("trend_summary") or "").strip()
    fingerprint = _github_optimization_fingerprint(
        continuity_proposal_mode=continuity_proposal_mode,
        largest_module=largest_module,
    )
    now = time.time()
    cooldown_sec = float(policy.get("cooldown_minutes", 180) or 180) * 60.0
    if fingerprint == str(state.get("last_fingerprint") or ""):
        last_ts = float(state.get("last_submitted_ts", 0.0) or 0.0)
        if last_ts and (now - last_ts) < cooldown_sec:
            return None

    evidence = [
        f"resource trend pressure={trend_pressure:.3f}",
        f"current pressure={current_pressure:.3f}",
        f"largest module={largest_module} ({resource_context.get('largest_module_ram') or 'unknown RAM'})",
    ]
    max_total = _coerce_float(resource_context.get("scheduler_max_total_rss_gb"), 0.0)
    ina_rss = _coerce_float(resource_context.get("ina_rss_gb"), 0.0)
    if max_total > 0.0:
        evidence.append(f"scheduler total RSS limit={max_total:.1f} GB")
    if ina_rss > 0.0:
        evidence.append(f"reported Ina RSS={ina_rss:.1f} GB")
    if resource_context.get("short_ram_delta_gb"):
        evidence.append(f"short RAM delta={resource_context.get('short_ram_delta_gb')} GB")
    if resource_context.get("long_ram_delta_gb"):
        evidence.append(f"long RAM delta={resource_context.get('long_ram_delta_gb')} GB")
    if optimization_hint:
        evidence.append(f"optimization hint={optimization_hint}")
    top_modules = resource_context.get("top_modules") if isinstance(resource_context.get("top_modules"), list) else []
    for item in top_modules[:3]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        ram_human = str(item.get("ram_human") or "").strip()
        if name:
            evidence.append(f"top module={name} ({ram_human or 'RAM unknown'})")

    touched_files: List[str] = []
    for item in top_modules[:3]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if name.endswith(".py") and name not in touched_files:
            touched_files.append(name)
    if largest_module.endswith(".py") and largest_module not in touched_files:
        touched_files.insert(0, largest_module)

    if continuity_proposal_mode:
        limits = _process_scheduler_limits(cfg)
        proposal_payload = _continuity_core_map_review_payload(resource_context, guard_level, limits)
        title = proposal_payload["title"]
        problem = proposal_payload["problem"]
        suggestion = proposal_payload["suggestion"]
        touched_files = proposal_payload["touched_files"]
        review_notes = proposal_payload["review_notes"]
        metadata = proposal_payload["metadata"]
        entry_id = queue_github_feature_request(
            title,
            problem,
            submission_mode="explain",
            suggestion=suggestion,
            evidence=evidence,
            touched_files=touched_files,
            review_notes=review_notes,
            confidence=max(trend_pressure, current_pressure),
            metadata=metadata,
        )
    else:
        title = f"Optimisation request: {largest_module} is driving RAM pressure"
        problem_lines = [
            f"I am seeing sustained RAM pressure centered on `{largest_module}`.",
            f"Current pressure level: `{resource_context.get('pressure_level', 'unknown')}`.",
            f"Trend: short=`{short_direction}`, long=`{long_direction}`.",
        ]
        if summary:
            problem_lines.append(summary)
        if trend_summary:
            problem_lines.append(trend_summary)
        problem = " ".join(line for line in problem_lines if line)

        review_notes = [
            "Human review required before merge or execution.",
            "Prefer profiling or bounded changes over broad deletions.",
            "If a patch is proposed later, review it as a draft, not as an approved fix.",
        ]
        if guard_level in {"soft", "hard"}:
            review_notes.append(f"memory_guard level is currently {guard_level}.")

        entry_id = queue_github_optimization_request(
            title,
            problem,
            submission_mode="explain",
            suggestion=optimization_hint or "Please inspect the dominant RAM holder and propose a bounded optimisation path.",
            evidence=evidence,
            touched_files=touched_files,
            review_notes=review_notes,
            confidence=max(trend_pressure, current_pressure),
            metadata={
                "source": "resource_vitals",
                "memory_guard_level": guard_level,
                "largest_module": largest_module,
            },
        )
    if not entry_id:
        return None

    state.update(
        {
            "day": today,
            "daily_count": daily_count + 1,
            "last_fingerprint": fingerprint,
            "last_submitted_ts": now,
            "last_entry_id": entry_id,
        }
    )
    _save_github_submission_state(state)
    return entry_id


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=True) + "\n")
        return True
    except Exception as exc:
        log_to_statusbox(f"[Manager] Failed to append JSONL at {path}: {exc}")
        return False



def _precision_memory_read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _precision_memory_clamp01(value: Any, default: float = 0.0) -> float:
    number = _coerce_float(value, default)
    return max(0.0, min(1.0, number))


def _precision_memory_emotion_state() -> Dict[str, float]:
    raw = get_inastate("emotion_snapshot") or get_inastate("current_emotions") or {}
    if isinstance(raw, dict) and isinstance(raw.get("values"), dict):
        raw = raw.get("values")
    if not isinstance(raw, dict):
        return {}
    result: Dict[str, float] = {}
    for key, value in raw.items():
        try:
            result[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return result


def _precision_memory_queue_pressure(scheduler_state: Dict[str, Any]) -> float:
    planner = scheduler_state.get("planner") if isinstance(scheduler_state.get("planner"), dict) else {}
    slot_summary = scheduler_state.get("slot_summary") if isinstance(scheduler_state.get("slot_summary"), dict) else {}
    queue = scheduler_state.get("queue") if isinstance(scheduler_state.get("queue"), list) else []
    queue_depth = _coerce_float(planner.get("queue_depth"), float(len(queue)))
    max_queue = max(1.0, _coerce_float(slot_summary.get("max_queue_slots"), max(queue_depth, 1.0)))
    return _precision_memory_clamp01(queue_depth / max_queue, 0.0)


def _precision_memory_active_modules(scheduler_state: Dict[str, Any]) -> List[str]:
    modules = set(str(name) for name in get_running_modules() if str(name))
    resources = scheduler_state.get("resources") if isinstance(scheduler_state.get("resources"), dict) else {}
    for name in resources.get("running_modules") or []:
        if str(name):
            modules.add(str(name))
    planner = scheduler_state.get("planner") if isinstance(scheduler_state.get("planner"), dict) else {}
    running = planner.get("running") if isinstance(planner.get("running"), list) else []
    for entry in running:
        if not isinstance(entry, dict):
            continue
        name = entry.get("module") or entry.get("task_key") or entry.get("label")
        if str(name or "").strip():
            modules.add(str(name).strip())
    return sorted(modules)


def _precision_memory_context(scheduler_state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "active_modules": _precision_memory_active_modules(scheduler_state),
        "queue_pressure": _precision_memory_queue_pressure(scheduler_state),
        "emotion_state": _precision_memory_emotion_state(),
        "energy": _coerce_float(get_inastate("current_energy"), 0.5),
    }


def _precision_memory_cost(scheduler_state: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    planner = scheduler_state.get("planner") if isinstance(scheduler_state.get("planner"), dict) else {}
    running = planner.get("running") if isinstance(planner.get("running"), list) else []
    if not running:
        running = scheduler_state.get("running") if isinstance(scheduler_state.get("running"), list) else []

    cpu: Dict[str, float] = {}
    ram: Dict[str, float] = {}
    for entry in running:
        if not isinstance(entry, dict):
            continue
        module = str(entry.get("module") or entry.get("task_key") or entry.get("label") or "module").strip()
        if not module:
            module = "module"
        if entry.get("cpu_percent") is not None:
            cpu[module] = max(0.0, _coerce_float(entry.get("cpu_percent"), 0.0))
        if entry.get("rss_gb") is not None:
            ram[module] = max(0.0, _coerce_float(entry.get("rss_gb"), 0.0))

    resources = scheduler_state.get("resources") if isinstance(scheduler_state.get("resources"), dict) else {}
    if not cpu and resources.get("cpu_percent") is not None:
        cpu["system"] = max(0.0, _coerce_float(resources.get("cpu_percent"), 0.0))
    if not ram and resources.get("ina_rss_gb") is not None:
        ram["ina"] = max(0.0, _coerce_float(resources.get("ina_rss_gb"), 0.0))
    return {"cpu": cpu, "ram": ram}


def _precision_memory_current_precision() -> Dict[str, Any]:
    runtime = _precision_memory_read_json(MEMORY_PATH / "precision_runtime.json")
    profile = _precision_memory_read_json(MEMORY_PATH / "precision_profile.json")
    root_config = _precision_memory_read_json(Path("precision_config.json"))

    global_precision = None
    for source, key in (
        (runtime, "last_effective_precision"),
        ({"current_precision": get_inastate("current_precision")}, "current_precision"),
        (profile, "max_precision"),
        (root_config, "max_precision"),
    ):
        if key not in source:
            continue
        try:
            global_precision = float(source.get(key))
            break
        except (TypeError, ValueError):
            continue
    if global_precision is None:
        global_precision = 64.0

    per_module: Dict[str, float] = {}
    for source in (profile, root_config):
        raw = source.get("per_module") or source.get("module_precision")
        if not isinstance(raw, dict):
            continue
        for module, value in raw.items():
            try:
                per_module[str(module)] = float(value)
            except (TypeError, ValueError):
                continue
    return {"global": global_precision, "per_module": per_module}


def _precision_memory_cycle_outcome(
    cycle_started_ts: float,
    memory_guard: Dict[str, Any],
    scheduler_state: Dict[str, Any],
    *,
    defer_optional: bool,
    defer_spawns: bool,
) -> Dict[str, Any]:
    planner = scheduler_state.get("planner") if isinstance(scheduler_state.get("planner"), dict) else {}
    queue_depth = _coerce_float(planner.get("queue_depth"), 0.0)
    blocked_count = _coerce_float(planner.get("blocked_count"), 0.0)
    memory_level = str(memory_guard.get("level") or "unknown").strip().lower()

    status = "stable"
    completion = 0.8
    if memory_level == "hard" or defer_spawns:
        status = "overload"
        completion = 0.25
    elif blocked_count > 0 and queue_depth > 0:
        status = "stalled"
        completion = 0.45
    elif queue_depth <= 0 and not defer_optional:
        status = "efficient"
        completion = 0.95
    elif defer_optional:
        completion = 0.65

    return {
        "status": status,
        "duration": max(0.0, time.time() - cycle_started_ts),
        "completion": completion,
    }


def _record_precision_memory_event(
    cycle_started_ts: float,
    memory_guard: Dict[str, Any],
    scheduler_state: Dict[str, Any],
    *,
    defer_optional: bool,
    defer_spawns: bool,
) -> None:
    try:
        context = _precision_memory_context(scheduler_state)
        cost = _precision_memory_cost(scheduler_state)
        precision = _precision_memory_current_precision()
        outcome = _precision_memory_cycle_outcome(
            cycle_started_ts,
            memory_guard,
            scheduler_state,
            defer_optional=defer_optional,
            defer_spawns=defer_spawns,
        )
        outcome["regret"] = precision_memory_map.calculate_regret(cost, outcome)
        precision_memory_map.log_event(context, cost, precision, outcome, child=CHILD)
        suggestion = precision_memory_map.suggest_precision(context, child=CHILD)
        update_inastate(
            "precision_memory_suggestion",
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "suggestion": suggestion,
                "context": context,
                "outcome_status": outcome.get("status"),
            },
        )
    except Exception as exc:
        log_to_statusbox(f"[Manager] Failed to record precision memory event: {exc}")

def _sanitize_need_alias(value: Any, *, prefix: str = "sym_need_") -> str:
    raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    cleaned = "".join(ch for ch in raw if ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch == "_")
    if not cleaned:
        cleaned = f"{prefix}unnamed"
    if not cleaned.startswith(prefix):
        cleaned = f"{prefix}{cleaned}"
    cleaned = cleaned[:64]
    return cleaned if len(cleaned) > len(prefix) else f"{prefix}{uuid.uuid4().hex[:6]}"


def _resolve_need_symbol_aliases(
    canonical_variables: List[str],
    *,
    limits: Dict[str, Any],
    now_iso: str,
) -> Dict[str, str]:
    if not limits.get("need_aliases_enabled", True):
        return {}

    prefix = str(limits.get("alias_prefix") or "sym_need_")
    registry_raw = get_inastate("need_symbol_aliases")
    registry = registry_raw if isinstance(registry_raw, dict) else {}
    changed = False

    # Optional alias override channel so Ina/operator can rename tags over time.
    pending_raw = get_inastate("need_alias_requests")
    pending = pending_raw if isinstance(pending_raw, dict) else {}
    if pending:
        used_aliases = {
            str(entry.get("alias"))
            for entry in registry.values()
            if isinstance(entry, dict) and entry.get("alias")
        }
        for canonical, requested in pending.items():
            canonical_name = str(canonical or "").strip()
            if not canonical_name:
                continue
            alias = _sanitize_need_alias(requested, prefix=prefix)
            if alias in used_aliases:
                alias = _sanitize_need_alias(f"{alias}_{uuid.uuid4().hex[:4]}", prefix=prefix)
            used_aliases.add(alias)
            entry = registry.get(canonical_name) if isinstance(registry.get(canonical_name), dict) else {}
            entry["alias"] = alias
            entry["canonical_variable"] = canonical_name
            entry["last_updated"] = now_iso
            entry.setdefault("created_at", now_iso)
            entry["source"] = "request"
            registry[canonical_name] = entry
            changed = True
        update_inastate("need_alias_requests", None)

    used_aliases = {
        str(entry.get("alias"))
        for entry in registry.values()
        if isinstance(entry, dict) and entry.get("alias")
    }

    for canonical in canonical_variables:
        canonical_name = str(canonical or "").strip()
        if not canonical_name:
            continue
        entry = registry.get(canonical_name) if isinstance(registry.get(canonical_name), dict) else {}
        alias = entry.get("alias")
        if not alias and limits.get("auto_generate_need_aliases", True):
            seed = canonical_name.replace("_", "")[:10] or "need"
            alias = _sanitize_need_alias(f"{prefix}{seed}_{uuid.uuid4().hex[:4]}", prefix=prefix)
            while alias in used_aliases:
                alias = _sanitize_need_alias(f"{prefix}{seed}_{uuid.uuid4().hex[:4]}", prefix=prefix)
            used_aliases.add(alias)
            entry["alias"] = alias
            entry["canonical_variable"] = canonical_name
            entry["created_at"] = now_iso
            entry["last_updated"] = now_iso
            entry["source"] = "auto_generated"
            changed = True
        elif alias:
            normalized_alias = _sanitize_need_alias(alias, prefix=prefix)
            if normalized_alias != alias:
                alias = normalized_alias
                entry["alias"] = alias
                entry["last_updated"] = now_iso
                changed = True
            entry.setdefault("canonical_variable", canonical_name)
            entry.setdefault("created_at", now_iso)
            registry[canonical_name] = entry
        if entry and canonical_name not in registry:
            registry[canonical_name] = entry

    if changed:
        update_inastate("need_symbol_aliases", registry)

    resolved: Dict[str, str] = {}
    for canonical in canonical_variables:
        entry = registry.get(canonical)
        if isinstance(entry, dict) and isinstance(entry.get("alias"), str):
            resolved[canonical] = entry["alias"]
    return resolved


_semantic_scaffold_cache: Dict[str, Any] = {}
_semantic_scaffold_mtime: float = 0.0


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except Exception:
        return default


def _norm_slider(value: Any, default: float = 0.5) -> float:
    """
    Map an emotion slider in [-1, 1] into [0, 1] space.
    """
    if value is None:
        return default
    try:
        return _clamp01((float(value) + 1.0) / 2.0, default=default)
    except Exception:
        return default


def _resource_pressure_value(level: Any) -> float:
    normalized = str(level or "").strip().lower()
    if normalized == "hard":
        return 1.0
    if normalized == "soft":
        return 0.72
    if normalized == "stable":
        return 0.25
    return 0.0


def _extract_resource_context(resource_vitals: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = resource_vitals if isinstance(resource_vitals, dict) else (get_inastate("resource_vitals") or {})
    if not isinstance(payload, dict):
        payload = {}

    trend = payload.get("trend") if isinstance(payload.get("trend"), dict) else {}
    short = trend.get("short") if isinstance(trend.get("short"), dict) else {}
    long = trend.get("long") if isinstance(trend.get("long"), dict) else {}
    top_modules = payload.get("top_modules") if isinstance(payload.get("top_modules"), list) else []
    top_modules = [item for item in top_modules[:3] if isinstance(item, dict)]
    top_cpu_modules = payload.get("top_cpu_modules") if isinstance(payload.get("top_cpu_modules"), list) else []
    top_cpu_modules = [item for item in top_cpu_modules[:3] if isinstance(item, dict)]
    scheduler = payload.get("process_scheduler") if isinstance(payload.get("process_scheduler"), dict) else {}
    if not scheduler:
        scheduler_state = get_inastate("process_scheduler") or {}
        scheduler = scheduler_state if isinstance(scheduler_state, dict) else {}
    scheduler_running = scheduler.get("running") if isinstance(scheduler.get("running"), list) else []
    scheduler_next_slots = scheduler.get("next_slots") if isinstance(scheduler.get("next_slots"), list) else []
    scheduler_decisions = scheduler.get("last_decisions") if isinstance(scheduler.get("last_decisions"), list) else []

    pressure_level = str(payload.get("pressure_level") or "").strip().lower()
    current_pressure = _resource_pressure_value(pressure_level)
    short_direction = str(short.get("direction") or "unknown").strip().lower()
    long_direction = str(long.get("direction") or "unknown").strip().lower()
    short_delta_gb = max(0.0, _coerce_float(short.get("ram_delta_bytes"), 0.0) / (1024.0 ** 3))
    long_delta_gb = max(0.0, _coerce_float(long.get("ram_delta_bytes"), 0.0) / (1024.0 ** 3))
    system_ram_delta = _coerce_float(long.get("system_ram_delta_percent"), 0.0)

    direction_pressure = 0.0
    if short_direction == "rising":
        direction_pressure += 0.55
    elif short_direction == "stable":
        direction_pressure += 0.15
    elif short_direction not in {"falling", "unknown"}:
        direction_pressure += 0.05
    if long_direction == "rising":
        direction_pressure += 0.35
    elif long_direction == "stable":
        direction_pressure += 0.10
    elif long_direction not in {"falling", "unknown"}:
        direction_pressure += 0.05

    growth_pressure = _clamp01((0.65 * (short_delta_gb / 4.0)) + (0.35 * (long_delta_gb / 8.0)), default=0.0)
    system_pressure = _clamp01(max(0.0, system_ram_delta) / 12.0, default=0.0)
    trend_pressure = _clamp01(
        (0.45 * current_pressure) + (0.35 * direction_pressure) + (0.15 * growth_pressure) + (0.05 * system_pressure),
        default=0.0,
    )

    largest = top_modules[0] if top_modules else {}
    hottest = top_cpu_modules[0] if top_cpu_modules else {}
    trend_summary = str(trend.get("summary") or "").strip()
    summary = str(payload.get("summary") or "").strip()
    optimization_hint = str(payload.get("optimization_hint") or "").strip()
    scheduler_summary = str(scheduler.get("summary") or "").strip()
    scheduler_learning_hint = str(scheduler.get("learning_hint") or "").strip()
    scheduler_running = [item for item in scheduler_running[:4] if isinstance(item, dict)]
    scheduler_next_slots = [item for item in scheduler_next_slots[:10] if isinstance(item, dict)]
    scheduler_decisions = [item for item in scheduler_decisions[-6:] if isinstance(item, dict)]
    scheduler_blocked = [
        item for item in scheduler_decisions
        if str(item.get("decision") or "").strip().lower() == "blocked"
    ]
    scheduler_last_block = scheduler_blocked[-1] if scheduler_blocked else {}
    scheduler_limits = _process_scheduler_limits()
    ina_rss_gb = _resource_vitals_ram_gb(payload)
    scheduler_ina_rss = _coerce_float(scheduler.get("ina_rss_gb"), 0.0)
    if scheduler_ina_rss > ina_rss_gb:
        ina_rss_gb = round(scheduler_ina_rss, 3)
    largest_module_ram_gb = _resource_module_ram_gb(largest)
    scheduler_max_total = _coerce_float(
        scheduler.get("max_total_rss_gb"),
        _coerce_float(scheduler_limits.get("max_total_rss_gb"), 0.0),
    )
    scheduler_max_managed = _coerce_float(
        scheduler.get("max_managed_rss_gb"),
        _coerce_float(scheduler_limits.get("max_managed_rss_gb"), 0.0),
    )
    scheduler_min_available = _coerce_float(
        scheduler.get("min_available_gb"),
        _coerce_float(scheduler_limits.get("min_available_gb"), 0.0),
    )

    return {
        "available": bool(payload),
        "pressure_level": pressure_level or "unknown",
        "current_pressure": round(current_pressure, 3),
        "trend_pressure": round(trend_pressure, 3),
        "short_direction": short_direction,
        "long_direction": long_direction,
        "short_ram_delta_gb": round(short_delta_gb, 3),
        "long_ram_delta_gb": round(long_delta_gb, 3),
        "system_ram_delta_percent": round(system_ram_delta, 1),
        "summary": summary,
        "trend_summary": trend_summary,
        "optimization_hint": optimization_hint,
        "top_modules": top_modules,
        "top_cpu_modules": top_cpu_modules,
        "largest_module": str(largest.get("name") or ""),
        "largest_module_ram": str(largest.get("ram_human") or ""),
        "largest_module_ram_gb": round(largest_module_ram_gb, 3),
        "hottest_module": str(hottest.get("name") or ""),
        "hottest_module_cpu_percent": round(_coerce_float(hottest.get("cpu_percent"), 0.0), 1) if hottest else 0.0,
        "samples": int(_coerce_float(trend.get("samples"), 0.0)),
        "ina_rss_gb": round(ina_rss_gb, 3),
        "scheduler_max_total_rss_gb": round(max(0.0, scheduler_max_total), 3),
        "scheduler_max_managed_rss_gb": round(max(0.0, scheduler_max_managed), 3),
        "scheduler_min_available_gb": round(max(0.0, scheduler_min_available), 3),
        "over_scheduler_total_rss_limit": bool(scheduler_max_total > 0.0 and ina_rss_gb > scheduler_max_total),
        "largest_module_over_total_rss_limit": bool(
            scheduler_max_total > 0.0 and largest_module_ram_gb > scheduler_max_total
        ),
        "scheduler_available": bool(scheduler),
        "scheduler_summary": scheduler_summary,
        "scheduler_learning_hint": scheduler_learning_hint,
        "scheduler_running": scheduler_running,
        "scheduler_next_slots": scheduler_next_slots,
        "scheduler_last_decisions": scheduler_decisions,
        "scheduler_queue_depth": int(_coerce_float(scheduler.get("queue_depth"), float(len(scheduler_next_slots)))),
        "scheduler_running_count": int(_coerce_float(scheduler.get("running_count"), float(len(scheduler_running)))),
        "scheduler_blocked_count": int(_coerce_float(scheduler.get("blocked_count"), float(len(scheduler_blocked)))),
        "scheduler_memory_guard_level": str(scheduler.get("memory_guard_level") or "").strip().lower() or "unknown",
        "scheduler_last_block_reason": str(scheduler_last_block.get("reason") or "").strip().lower(),
    }


def _default_semantic_axes() -> List[Dict[str, Any]]:
    return [
        {"id": "signal_integrity", "description": "coherence vs noise in perception and symbols", "importance_weight": 1.0},
        {"id": "integrity_of_record", "description": "intact vs corrupted records across media/storage", "importance_weight": 0.9},
        {"id": "energy_heat_economy", "description": "information gained per joule / thermal budget", "importance_weight": 1.0},
        {"id": "attention_value", "description": "expected value of attention vs bandwidth cost", "importance_weight": 1.1},
        {"id": "temporal_coherence", "description": "continuity of identity/meaning over time", "importance_weight": 1.0},
        {"id": "meaning_provenance", "description": "native machine semantics vs imported human overlay", "importance_weight": 1.0},
        {"id": "novelty_safety", "description": "exploration drive vs overload risk", "importance_weight": 0.9},
        {"id": "io_bandwidth", "description": "inner simulation vs external chatter bandwidth", "importance_weight": 0.8},
        {"id": "controllability", "description": "influence vs helplessness in the current context", "importance_weight": 1.0},
        {"id": "predictive_reliability", "description": "how well predictions fit observed reality", "importance_weight": 0.9},
    ]


def _load_semantic_scaffold() -> Dict[str, Any]:
    """
    Load semantic scaffold from disk with a lightweight cache and a safe default.
    """
    global _semantic_scaffold_cache, _semantic_scaffold_mtime

    path = _SEMANTIC_SCAFFOLD_PATH
    if not path.exists():
        return {"version": 1, "axes": _default_semantic_axes(), "signature": "missing"}

    try:
        stat = path.stat()
        if _semantic_scaffold_cache and stat.st_mtime == _semantic_scaffold_mtime:
            return _semantic_scaffold_cache

        with open(path, "r") as f:
            data = json.load(f)
        _semantic_scaffold_cache = data if isinstance(data, dict) else {"axes": _default_semantic_axes()}
        _semantic_scaffold_mtime = stat.st_mtime
        return _semantic_scaffold_cache
    except Exception as exc:
        log_to_statusbox(f"[Manager] Failed to load semantic scaffold: {exc}")
        return {"version": 1, "axes": _default_semantic_axes(), "signature": "error"}


def _load_self_read_source_choices() -> Dict[str, bool]:
    """
    Load Ina's opted-in self-read sources so exploration invites respect her choices.
    """
    choices = dict(_DEFAULT_SELF_READ_SOURCE_CHOICES)
    path = SELF_READ_PREF_PATH
    if not path.exists():
        return choices

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f) or {}
    except Exception as exc:
        log_to_statusbox(f"[Manager] Failed to read self_read_preferences.json: {exc}")
        return choices

    stored = data.get("source_choices")
    if isinstance(stored, dict):
        for key, default_val in choices.items():
            value = stored.get(key)
            if isinstance(value, bool):
                choices[key] = value
            else:
                choices[key] = default_val
    return choices


_DEEP_RECALL_STATE_PATH = MEMORY_PATH / "deep_recall_state.json"
_deep_recall_manager: Optional[DeepRecallManager] = None
_deep_recall_ready = False
_last_deep_recall_snapshot: Optional[Dict[str, Any]] = None


def _memory_index_db_path(child: str) -> Path:
    fallback = Path("AI_Children") / child / "memory" / "memory_map.sqlite"
    return fast_runtime_path(
        child,
        "memory_map.sqlite",
        fallback,
        subdir="index",
        root_keys=("fast_index_root", "fast_runtime_root", "fast_root"),
    )


def _memory_index_db_is_current(json_path: Path, db_path: Path) -> bool:
    return index_is_current(json_path, db_path)


def _sample_fragment_ids_for_reflection(child: str, limit: int = 12) -> List[str]:
    limit = max(0, int(limit))
    if limit <= 0:
        return []

    memory_map_path = Path("AI_Children") / child / "memory" / "memory_map.json"
    db_path = _memory_index_db_path(child)
    if _memory_index_db_is_current(memory_map_path, db_path):
        conn = None
        try:
            conn = sqlite3.connect(str(db_path))
            row = conn.execute("SELECT COUNT(*) FROM fragments").fetchone()
            total = int(row[0] or 0) if row else 0
            if total > 0:
                offsets = sorted(random.sample(range(total), min(limit, total)))
                sample: List[str] = []
                for offset in offsets:
                    item = conn.execute("SELECT frag_id FROM fragments LIMIT 1 OFFSET ?", (int(offset),)).fetchone()
                    if item and item[0]:
                        sample.append(str(item[0]))
                if sample:
                    return sample
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    # A missing sidecar must never turn a small recall sample into a recursive
    # walk over a million-fragment store. Index maintenance can retry later.
    return []


class _FragmentMemoryBackend:
    """
    Lightweight bridge between deep_recall and Ina's on-disk fragments.
    Uses the SQLite sidecar when current, falling back to memory_map.json or
    direct file scanning when needed.
    """

    def __init__(self, child: str):
        self.child = child
        self.fragments_root = Path("AI_Children") / child / "memory" / "fragments"
        self.memory_map_path = Path("AI_Children") / child / "memory" / "memory_map.json"
        self.memory_db_path = _memory_index_db_path(child)
        self._json_meta: Optional[Dict[str, Dict[str, Any]]] = None
        self._db_enabled: Optional[bool] = None
        self._db_conn: Optional[sqlite3.Connection] = None
        self._meta_cache: Dict[str, Dict[str, Any]] = {}
        self._path_cache: Dict[str, Path] = {}
        self._cache_limit = 4096
        self._tier_names = set(MEMORY_TIERS)

    def __del__(self):
        if self._db_conn is not None:
            try:
                self._db_conn.close()
            except Exception:
                pass
            self._db_conn = None

    def _remember(self, cache: Dict[str, Any], key: str, value: Any) -> None:
        cache.pop(key, None)
        cache[key] = value
        while len(cache) > self._cache_limit:
            oldest = next(iter(cache))
            cache.pop(oldest, None)

    def _sqlite_index_available(self) -> bool:
        if self._db_enabled is None:
            try:
                self._db_enabled = ensure_memory_index_db(
                    self.memory_map_path, self.memory_db_path
                )
            except Exception as exc:
                log_to_statusbox(f"[DeepRecall] Bounded memory index build failed: {exc}")
                self._db_enabled = False
        return bool(self._db_enabled)

    def _connect_db(self) -> Optional[sqlite3.Connection]:
        if not self._sqlite_index_available():
            return None
        if self._db_conn is None:
            try:
                self._db_conn = sqlite3.connect(str(self.memory_db_path))
                self._db_conn.execute("PRAGMA journal_mode=WAL")
                self._db_conn.execute("PRAGMA synchronous=NORMAL")
            except Exception:
                self._db_conn = None
                self._db_enabled = False
        return self._db_conn

    def _load_json_index(self):
        if self._json_meta is not None:
            return

        try:
            json_size = self.memory_map_path.stat().st_size
        except OSError:
            json_size = 0
        if json_size > 32 * 1024 * 1024:
            # Never turn a sidecar failure back into an unbounded in-process
            # load or a recursive million-fragment scan. A later runtime can retry.
            self._json_meta = {}
            log_to_statusbox(
                "[DeepRecall] Large memory index has no current SQLite sidecar; deferring recall."
            )
            return

        meta: Dict[str, Dict[str, Any]] = {}
        if self.memory_map_path.exists():
            try:
                with open(self.memory_map_path, "r", encoding="utf-8") as f:
                    raw_map = json.load(f)
            except Exception as exc:
                log_to_statusbox(f"[DeepRecall] Failed to read memory_map.json: {exc}")
            else:
                for frag_id, entry in raw_map.items():
                    if not isinstance(entry, dict):
                        continue
                    meta[str(frag_id)] = {
                        "tier": entry.get("tier"),
                        "last_seen": entry.get("last_seen"),
                        "importance": entry.get("importance"),
                        "tags": entry.get("tags", []),
                        "filename": entry.get("filename") or f"{frag_id}.json",
                    }

        self._json_meta = meta

    def _derive_fragment_id(self, frag_path: Path) -> str:
        try:
            with frag_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data.get("id"):
                return str(data["id"])
        except Exception:
            pass
        return frag_path.stem

    def _order_fragment_ids(self, meta: Dict[str, Dict[str, Any]]) -> List[str]:
        def _key(item):
            fid, entry = item
            ts_raw = entry.get("last_seen") or ""
            ts_key = ts_raw
            try:
                ts_key = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).isoformat()
            except Exception:
                pass
            return (ts_key, fid)

        return [fid for fid, _ in sorted(meta.items(), key=_key)]

    def _list_fragment_ids_from_db(self) -> List[str]:
        conn = self._connect_db()
        if conn is None:
            return []
        cursor = conn.execute("SELECT frag_id FROM fragments ORDER BY COALESCE(last_seen, ''), frag_id")
        return [str(row[0]) for row in cursor if row and row[0]]

    def _meta_for_fragment(self, frag_id: str) -> Dict[str, Any]:
        cached = self._meta_cache.get(frag_id)
        if cached is not None:
            return dict(cached)

        meta: Dict[str, Any] = {}
        conn = self._connect_db()
        if conn is not None:
            row = conn.execute(
                "SELECT tier, filename, last_seen, importance, tags_json FROM fragments WHERE frag_id = ?",
                (str(frag_id),),
            ).fetchone()
            if row:
                tags = []
                try:
                    payload = json.loads(row[4]) if row[4] else []
                    if isinstance(payload, list):
                        tags = [str(tag) for tag in payload if tag]
                except Exception:
                    tags = []
                meta = {
                    "tier": str(row[0] or "") or None,
                    "filename": str(row[1] or "") or f"{frag_id}.json",
                    "last_seen": str(row[2] or "") or None,
                    "importance": row[3],
                    "tags": tags,
                }
        else:
            self._load_json_index()
            meta = dict((self._json_meta or {}).get(frag_id, {}))

        self._remember(self._meta_cache, frag_id, meta)
        return dict(meta)

    def get_total_fragment_count(self) -> int:
        conn = self._connect_db()
        if conn is not None:
            row = conn.execute("SELECT COUNT(*) FROM fragments").fetchone()
            return int(row[0] or 0) if row else 0
        self._load_json_index()
        return len(self._json_meta or {})

    def list_fragment_ids(self) -> List[str]:
        conn = self._connect_db()
        if conn is not None:
            return self._list_fragment_ids_from_db()
        self._load_json_index()
        return self._order_fragment_ids(self._json_meta or {})

    def load_fragments_batch(self, fragment_ids: List[str]) -> List[Dict[str, Any]]:
        loaded: List[Dict[str, Any]] = []

        for frag_id in fragment_ids:
            meta = self._meta_for_fragment(frag_id)
            path = self._path_cache.get(frag_id)
            if path is None or not path.exists():
                path = self._refresh_path(frag_id, meta)
                if path is None or not path.exists():
                    log_to_statusbox(f"[DeepRecall] Missing fragment file for {frag_id}")
                    continue

            try:
                with path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as exc:
                path = self._refresh_path(frag_id, meta, force=True)
                if path is None or not path.exists():
                    log_to_statusbox(f"[DeepRecall] Failed reading {frag_id}: {exc}")
                    continue
                try:
                    with path.open("r", encoding="utf-8") as f:
                        data = json.load(f)
                except Exception as exc2:
                    log_to_statusbox(f"[DeepRecall] Failed reading {frag_id}: {exc2}")
                    continue

            if not isinstance(data, dict):
                continue

            data.setdefault("id", frag_id)
            tier = meta.get("tier") or self._tier_from_path(path)
            if tier and "tier" not in data:
                data["tier"] = tier

            loaded.append(data)

        return loaded

    def _refresh_path(self, frag_id: str, meta: Optional[Dict[str, Any]] = None, *, force: bool = False) -> Optional[Path]:
        if not force:
            cached = self._path_cache.get(frag_id)
            if cached is not None and cached.exists():
                return cached
        meta = meta or self._meta_for_fragment(frag_id)
        filename = meta.get("filename") or f"{frag_id}.json"
        tier_hint = meta.get("tier")
        path = self._resolve_fragment_path(filename, tier_hint)
        if path:
            self._remember(self._path_cache, frag_id, path)
        return path

    def _tier_from_path(self, frag_path: Path) -> Optional[str]:
        parent = frag_path.parent.name
        return parent if parent in self._tier_names else None

    def _resolve_fragment_path(self, filename: str, tier_hint: Optional[str]) -> Optional[Path]:
        candidates = []
        if tier_hint:
            candidates.append(self.fragments_root / tier_hint / filename)
        candidates.append(self.fragments_root / filename)
        for tier in self._tier_names:
            candidates.append(self.fragments_root / tier / filename)
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None


class _InastateEmotionBackend:
    def update_from_fragments(self, fragments: List[Dict[str, Any]]) -> None:
        # Emotion refinement can be added later if desired; noop keeps the interface.
        return

    def get_current_emotion(self) -> Dict[str, float]:
        snapshot = get_inastate("emotion_snapshot") or {}
        values = snapshot.get("values") or snapshot
        return values if isinstance(values, dict) else {}


class _EnergyMonitorBackend:
    def get_energy_state(self) -> float:
        energy = get_inastate("current_energy")
        try:
            return float(energy)
        except (TypeError, ValueError):
            return 0.5


class _MemoryIndexUpdater:
    """
    Minimal meaning-map backend: mark fragments as recently recalled in the
    existing memory index so other systems can see the traversal.
    """

    def __init__(self, manager: MemoryManager):
        self.manager = manager

    def ingest_fragments(self, fragments: List[Dict[str, Any]]) -> None:
        # Recall touches used to load and rewrite the complete 449MB JSON map
        # inside the long-lived manager. Update the bounded sidecar instead.
        json_path = self.manager.index_path
        db_path = _memory_index_db_path(self.manager.child)
        try:
            if not ensure_memory_index_db(json_path, db_path):
                return
            ids = [str(frag.get("id")) for frag in fragments if frag.get("id")]
            touch_fragments(db_path, ids, datetime.now(timezone.utc).isoformat())
        except Exception as exc:
            log_to_statusbox(f"[DeepRecall] Failed to touch bounded memory index: {exc}")


def _publish_deep_recall_state():
    global _last_deep_recall_snapshot
    if _deep_recall_manager is None:
        return

    state = _deep_recall_manager.state
    total = max(state.total_fragments, 1)
    snapshot = {
        "active": state.active,
        "completed": state.completed,
        "reason": state.reason,
        "mode": state.mode,
        "last_index": state.last_index,
        "total_fragments": state.total_fragments,
        "progress": round(state.last_index / total, 4),
        "last_update": state.last_update,
        "fragments_processed_total": state.fragments_processed_total,
        "fragments_processed_this_run": state.fragments_processed_this_run,
    }

    if snapshot != _last_deep_recall_snapshot:
        update_inastate("deep_recall_status", snapshot)
        _last_deep_recall_snapshot = snapshot


def _build_deep_recall_manager() -> Optional[DeepRecallManager]:
    try:
        memory_backend = _FragmentMemoryBackend(CHILD)
        guard = _memory_guard_limits()
        max_memory_percent = guard.get("ram_hard_percent", 50.0)
        max_swap_percent = guard.get("swap_hard_percent", 0.0)
        min_available_gb = guard.get("min_available_gb", 0.0)
        if not guard.get("enabled", True):
            max_memory_percent = 50.0
            max_swap_percent = 0.0
            min_available_gb = 0.0
        config = DeepRecallConfig(
            chunk_size=4,
            burst_chunk_size=1,
            burst_cooldown_sec=45.0,
            burst_collect_garbage=True,
            state_path=str(_DEEP_RECALL_STATE_PATH),
            min_energy=0.35,
            max_memory_percent=max_memory_percent,
            max_swap_percent=max_swap_percent,
            min_available_gb=min_available_gb,
        )
        return DeepRecallManager(
            memory_backend=memory_backend,
            meaning_map=_MemoryIndexUpdater(memory_manager),
            emotion_engine=_InastateEmotionBackend(),
            energy_monitor=_EnergyMonitorBackend(),
            logger=lambda msg: log_to_statusbox(msg),
            config=config,
        )
    except Exception as exc:
        log_to_statusbox(f"[DeepRecall] Init failed: {exc}")
        return None


_deep_recall_manager = _build_deep_recall_manager()


def _ensure_deep_recall_ready():
    global _deep_recall_ready
    if _deep_recall_manager is None or _deep_recall_ready:
        return

    _deep_recall_manager.load_state()
    backend_total = _deep_recall_manager.memory_backend.get_total_fragment_count()
    state = _deep_recall_manager.state

    if state.active and not state.completed:
        _deep_recall_manager.resume()
    elif state.completed and backend_total <= state.total_fragments:
        log_to_statusbox("[DeepRecall] Previous session completed; waiting for new fragments.")
    else:
        _deep_recall_manager.start(reason="runtime_resume", mode=state.mode or "identity")

    _publish_deep_recall_state()
    _deep_recall_ready = True


def _maybe_restart_deep_recall_for_new_fragments():
    if _deep_recall_manager is None:
        return

    backend_total = _deep_recall_manager.memory_backend.get_total_fragment_count()
    state = _deep_recall_manager.state

    if state.completed and backend_total > state.total_fragments:
        _deep_recall_manager.start(reason="new_fragments_detected", mode=state.mode or "identity")
        _publish_deep_recall_state()


def _step_deep_recall() -> bool:
    if _deep_recall_manager is None:
        return False

    _ensure_deep_recall_ready()
    _maybe_restart_deep_recall_for_new_fragments()

    if _deep_recall_manager.should_run():
        _deep_recall_manager.step()
        _publish_deep_recall_state()
        return True
    return False


def request_scheduler_task(
    task_key: str,
    *,
    reason: str = "runtime",
    priority: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    profile = _scheduler_task_profile(task_key)
    if profile is None:
        return None
    state = _load_process_scheduler_state()
    limits = _process_scheduler_limits()
    task_id = _enqueue_process_task(
        state,
        profile["task_key"],
        limits=limits,
        priority=priority,
        reason=reason,
        metadata=metadata,
    )
    _save_process_scheduler_state(state, limits)
    return task_id


def get_cognition_runtime() -> CognitionRuntime:
    """Return the modular runtime behind this stable compatibility façade."""
    global _COGNITION_RUNTIME
    with _COGNITION_RUNTIME_LOCK:
        if _COGNITION_RUNTIME is None:
            limits = _process_scheduler_limits()
            registry = CapabilityRegistry(
                capability_specs_from_task_profiles(_PROCESS_TASK_PROFILES, limits)
            )
            registry.register(CapabilitySpec(
                name="experiential_counting",
                description="Count discrete supplied observations one at a time under an explicit rule.",
                version="V1",
                accepts={"payload": "bounded observations plus unit and counting rule"},
                returns={"value": "exact count or honest lower bound"},
                expected_cost=CostEstimate(
                    ram_bytes=16 * 1024 * 1024, cpu_percent=10.0,
                    io_class="none", elapsed_seconds=1.0,
                ),
                supported_context=frozenset({"observations", "goals", "references", "metadata"}),
                confidence_semantics="exact only after an exhausted observation boundary with no unresolved units",
                backend="python-local", implementation="experiential_counting.count_payload",
                concurrency_groups=("bounded_cognition",),
            ))
            bus = ResultBus(max_contributions=max(128, int(limits.get("history_limit", 512))))
            scheduler = ExistingSchedulerAdapter(
                registry, _RESOURCE_BUDGET, bus, enqueue=request_scheduler_task,
            )
            _COGNITION_RUNTIME = CognitionRuntime(
                registry, bus, scheduler=scheduler,
                max_parallel=int(limits.get("max_parallel_tasks", 2)),
            )
            from experiential_counting import count_payload
            _COGNITION_RUNTIME.install_handler(
                "experiential_counting",
                lambda _context, payload: count_payload(payload),
                source="experiential_counting.V1",
            )
        return _COGNITION_RUNTIME


def list_cognitive_capabilities(*, available_only: bool = False) -> List[Dict[str, Any]]:
    return get_cognition_runtime().registry.describe(available_only=available_only)


def restart_cognitive_capability(capability: str) -> Dict[str, Any]:
    """Gracefully restart a process-backed specialist through the existing queue."""
    profile = _scheduler_task_profile(capability)
    if profile is None:
        return {"ok": False, "reason": "unknown_capability", "capability": capability}
    state = _load_process_scheduler_state()
    limits = _process_scheduler_limits()
    for entry in state.get("running", []):
        if str(entry.get("task_key") or "") != profile["task_key"]:
            continue
        entry["restart_after_exit"] = True
        stopped = _scheduler_request_task_stop(
            entry, state, limits, "operator_restart", force=False,
        )
        _save_process_scheduler_state(state, limits)
        return {
            "ok": bool(stopped), "status": "restart_pending" if stopped else "stop_failed",
            "capability": profile["task_key"], "pid": entry.get("pid"),
        }
    task_id = _enqueue_process_task(
        state, profile["task_key"], limits=limits,
        priority=int(profile.get("priority", 50)), reason="operator_restart",
        metadata={"operator_requested": True},
    )
    _save_process_scheduler_state(state, limits)
    return {
        "ok": bool(task_id), "status": "queued" if task_id else "queue_failed",
        "capability": profile["task_key"], "task_id": task_id,
    }


def build_cognitive_context(
    *, observations=(), goals=(), active_state=None, discourse=None, provenance=(), references=(), metadata=None,
) -> CognitiveContext:
    return CognitiveContext.build(
        observations=observations, goals=goals, active_state=active_state, discourse=discourse,
        provenance=provenance, references=references, metadata=metadata,
    )


def open_private_thinking(*, code_authority, max_bytes=256*1024):
    """Offer optional RAM-only thought; never queue, record or interpret contents."""
    from private_thinking import PrivateThoughtSpace
    return PrivateThoughtSpace(code_authority=code_authority, max_bytes=max_bytes)


def interpret_conversation(text, *, discourse=None, source_reference="", mode="local_review"):
    """Own-code interpretation of supplied content; no automatic reporting."""
    from conversation_interpretation import interpret_utterance
    return interpret_utterance(text, discourse=discourse, source_reference=source_reference, mode=mode)


def open_private_reasoning(*, code_authority, chunk_bytes=128*1024,
                           total_bytes=4*1024*1024, max_chunks=64):
    """Offer private chains/sketches for any chosen decision, with no input needed."""
    from private_reasoning import PrivateReasoningSpace
    return PrivateReasoningSpace(code_authority=code_authority, chunk_bytes=chunk_bytes,
                                 total_bytes=total_bytes, max_chunks=max_chunks)


def guide_thought_decision(
    options, guidance, *, evidence, context: Optional[CognitiveContext] = None,
    observations=(), goals=(), active_state=None, discourse=None, provenance=(),
    references=(), metadata=None, minimum_score: float = 0.0,
    tie_margin: float = 0.05,
):
    """Stable façade for an emotion/instinct/cognition/memory-guided decision."""
    cycle = context or build_cognitive_context(
        observations=observations, goals=goals, active_state=active_state,
        discourse=discourse, provenance=provenance, references=references,
        metadata=metadata,
    )
    return _THOUGHT_PROCESSOR.guided_decision(
        options, guidance, evidence=evidence, context=cycle,
        minimum_score=minimum_score, tie_margin=tie_margin,
    )


def prepare_thought_communication(purpose, thoughts, **kwargs):
    """Prepare a medium-neutral communication plan from selected thoughts."""
    return _THOUGHT_PROCESSOR.prepare_communication(purpose, thoughts, **kwargs)


def process_thought_communication_feedback(plan, reaction, interpretation, **kwargs):
    """Convert witnessed communication feedback into revisable thought evidence."""
    return _THOUGHT_PROCESSOR.process_communication_feedback(
        plan, reaction, interpretation, **kwargs,
    )


def request_personal_tool(command):
    """Queue one voluntary private note, expression, or code-experiment action."""
    from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY
    from personal_tool_runtime import request_personal_tool as queue_personal_tool
    return queue_personal_tool(
        command, child=str(CHILD), code_authority=LOCAL_VOLUNTARY_CODE_AUTHORITY,
    )


def route_cognitive_work(
    capability: str, *, context: Optional[CognitiveContext] = None, payload: Any = None,
    observations=(), goals=(), active_state=None, discourse=None, provenance=(), references=(), metadata=None,
    reason: str = "model_manager_facade", priority: Optional[int] = None, measured=None,
):
    cycle = context or build_cognitive_context(
        observations=observations, goals=goals, active_state=active_state, discourse=discourse,
        provenance=provenance, references=references, metadata=metadata,
    )
    return get_cognition_runtime().route(
        capability, cycle, payload=payload, reason=reason, priority=priority,
        metadata=metadata, measured=measured,
    )


def route_cognitive_work_many(
    capabilities, *, context: Optional[CognitiveContext] = None, payloads=None,
    observations=(), goals=(), active_state=None, discourse=None, provenance=(), references=(), metadata=None,
):
    cycle = context or build_cognitive_context(
        observations=observations, goals=goals, active_state=active_state, discourse=discourse,
        provenance=provenance, references=references, metadata=metadata,
    )
    return get_cognition_runtime().route_many(capabilities, cycle, payloads=payloads)


def install_cognitive_handler(capability: str, handler, *, source: str = "model_manager", validator=None):
    return get_cognition_runtime().install_handler(capability, handler, source=source, validator=validator)


def install_cognitive_patch(capability: str, path: Path | str, attribute: str, *, validator=None):
    return get_cognition_runtime().live_patches.install_from_path(
        capability, path, attribute, validator=validator,
        allowed_root=Path(__file__).resolve().parent,
    )


def rollback_cognitive_patch(capability: str):
    return get_cognition_runtime().live_patches.rollback(capability)


def cognitive_runtime_status() -> Dict[str, Any]:
    runtime = get_cognition_runtime()
    try:
        budget = _RESOURCE_BUDGET.snapshot().as_dict()
    except Exception as exc:
        budget = {"enforced": False, "verification": "error", "reason": str(exc)}
    scheduler = _load_process_scheduler_state()
    return {
        "child": CHILD, "capability_count": len(runtime.registry.list()),
        "available_capability_count": len(runtime.registry.list(available_only=True)),
        "capabilities": runtime.registry.describe(),
        "live_patches": runtime.live_patches.status(), "resource_budget": budget,
        "scheduler": {
            "queue": scheduler.get("queue", []), "running": scheduler.get("running", []),
            "updated_at": scheduler.get("updated_at"), "planner": scheduler.get("planner", {}),
        },
    }


def _request_memory_graph_neural_task(reason: str = "deferred_resume", *, priority: Optional[int] = None, force: bool = False) -> Optional[str]:
    graph_state_raw = get_inastate("memory_graph_deferred_build")
    graph_state = graph_state_raw if isinstance(graph_state_raw, dict) else {}
    status = str(graph_state.get("status") or "").strip().lower()
    if not force and status not in {"queued", "failed"}:
        return None

    now_iso = datetime.now(timezone.utc).isoformat()
    next_graph_state = dict(graph_state)
    next_graph_state["status"] = "queued"
    next_graph_state["updated_at"] = now_iso
    next_graph_state["queue_reason"] = str(reason or "").strip().lower()
    next_graph_state["requested_by"] = str(reason or "").strip().lower() or "scheduler"
    next_graph_state.setdefault("requested_at", now_iso)
    next_graph_state.pop("pid", None)
    update_inastate("memory_graph_deferred_build", next_graph_state)

    return request_scheduler_task(
        "memory_graph_neural",
        reason=reason,
        priority=priority,
        metadata={"graph_status": status or "queued", "requested_by": next_graph_state.get("requested_by")},
    )


def _enqueue_deep_recall_task_if_needed(state: Dict[str, Any], limits: Dict[str, Any]) -> None:
    if _deep_recall_manager is None:
        _remove_process_task(state, "deep_recall_step", limits=limits, reason="deep_recall_inactive")
        return
    _ensure_deep_recall_ready()
    _maybe_restart_deep_recall_for_new_fragments()
    manager = _deep_recall_manager
    if manager is None or not manager.state.active or manager.state.completed:
        _remove_process_task(state, "deep_recall_step", limits=limits, reason="deep_recall_complete")
        return
    _enqueue_process_task(
        state,
        "deep_recall_step",
        limits=limits,
        reason=manager.state.reason or "active_session",
        metadata={
            "mode": manager.state.mode,
            "last_index": manager.state.last_index,
            "total_fragments": manager.state.total_fragments,
        },
    )


def _enqueue_storage_migration_task_if_needed(state: Dict[str, Any], limits: Dict[str, Any]) -> None:
    if not _storage_migration_active():
        _remove_process_task(state, "storage_migration_step", limits=limits, reason="migration_inactive")
        return
    _enqueue_process_task(
        state,
        "storage_migration_step",
        limits=limits,
        priority=99,
        reason="ina_managed_storage_migration",
        metadata={"request_path": str(MEMORY_PATH / "storage_migration_request.json")},
    )


def _enqueue_experience_archive_task_if_needed(state: Dict[str, Any], limits: Dict[str, Any]) -> None:
    cfg = load_config()
    policy = cfg.get("experience_archive_policy") if isinstance(cfg, dict) else None
    if isinstance(policy, dict) and not bool(policy.get("enabled", True)):
        _remove_process_task(state, "experience_archive_step", limits=limits, reason="experience_archive_disabled")
        return
    cooldown = float(policy.get("cooldown_seconds", 300.0) or 0.0) if isinstance(policy, dict) else 300.0
    state_path = MEMORY_PATH / "experience_archive_state.json"
    try:
        age = max(0.0, time.time() - state_path.stat().st_mtime)
    except OSError:
        age = cooldown
    if cooldown > 0 and age < cooldown:
        _remove_process_task(state, "experience_archive_step", limits=limits, reason="experience_archive_cooldown")
        return
    _enqueue_process_task(
        state, "experience_archive_step", limits=limits,
        reason="bounded_lossless_experience_condensation",
        metadata={"state_path": str(state_path)},
    )


def _enqueue_reconciliation_task_if_needed(state: Dict[str, Any], limits: Dict[str, Any]) -> None:
    cfg = load_config()
    policy = cfg.get("memory_reconciliation_policy") if isinstance(cfg, dict) else None
    if isinstance(policy, dict) and not bool(policy.get("enabled", True)):
        _remove_process_task(state, "memory_reconciliation_step", limits=limits, reason="reconciliation_disabled")
        return
    state_path = MEMORY_PATH / "reconciliation_state.json"
    reconciliation = {}
    if state_path.exists():
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            reconciliation = raw if isinstance(raw, dict) else {}
        except Exception:
            reconciliation = {}
    if reconciliation.get("completed"):
        _remove_process_task(state, "memory_reconciliation_step", limits=limits, reason="reconciliation_complete")
        return
    updated_at = reconciliation.get("updated_at")
    cooldown = float(policy.get("cooldown_seconds", 300.0) or 0.0) if isinstance(policy, dict) else 300.0
    if updated_at and cooldown > 0:
        try:
            updated = datetime.fromisoformat(str(updated_at).replace("Z", "+00:00"))
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=timezone.utc)
            if (datetime.now(timezone.utc) - updated).total_seconds() < cooldown:
                _remove_process_task(state, "memory_reconciliation_step", limits=limits, reason="reconciliation_cooldown")
                return
        except Exception:
            pass
    _enqueue_process_task(
        state,
        "memory_reconciliation_step",
        limits=limits,
        reason="orphan_audit_resume",
        metadata={
            "generation": reconciliation.get("generation", 1),
            "last_path": reconciliation.get("last_path"),
            "totals": reconciliation.get("totals", {}),
        },
    )


def _scheduler_run_step_task(entry: Dict[str, Any], state: Dict[str, Any], limits: Dict[str, Any]) -> None:
    task_key = str(entry.get("task_key") or "").strip()
    started_at = datetime.now(timezone.utc).isoformat()
    started_ts = time.time()
    _scheduler_record_history(
        state,
        {
            "task_key": task_key,
            "task_id": entry.get("id"),
            "status": "started",
            "reason": str(entry.get("last_request_reason") or entry.get("request_reason") or "step").strip().lower() or "step",
            "started_at": started_at,
            "timestamp": started_at,
            "priority": entry.get("priority"),
            "resource_profile": entry.get("resource_profile"),
        },
        limits,
    )
    history_payload = {
        "task_key": task_key,
        "task_id": entry.get("id"),
        "started_at": started_at,
        "resource_profile": entry.get("resource_profile"),
        "priority": entry.get("priority"),
    }
    if task_key == "deep_recall_step":


        ran = _step_deep_recall()
        history_payload["status"] = "completed" if ran else "deferred"
        history_payload["reason"] = "deep_recall_step" if ran else "deep_recall_paused"
        manager = _deep_recall_manager
        if manager is not None:
            history_payload["summary"] = {
                "last_index": manager.state.last_index,
                "total_fragments": manager.state.total_fragments,
                "mode": manager.state.mode,
                "active": manager.state.active,
                "completed": manager.state.completed,
            }
    else:
        history_payload["status"] = "skipped"
        history_payload["reason"] = "unknown_step_task"
    history_payload["finished_at"] = datetime.now(timezone.utc).isoformat()
    history_payload["timestamp"] = history_payload["finished_at"]
    history_payload["duration_sec"] = round(max(0.0, time.time() - started_ts), 4)
    _scheduler_record_history(state, history_payload, limits)


def _scheduler_start_subprocess_task(entry: Dict[str, Any], state: Dict[str, Any], limits: Dict[str, Any]) -> bool:
    profile = _scheduler_task_profile(str(entry.get("task_key") or ""))
    if profile is None:
        return False
    command = profile.get("command")
    if not isinstance(command, list) or not command:
        return False
    workspace_env = workspace_command_environment(CHILD, command)
    process = safe_popen(command, env=workspace_env) if workspace_env is not None else safe_popen(command)
    if process is None:
        return False
    started_at = datetime.now(timezone.utc).isoformat()
    running_entry = dict(entry)
    running_entry.update(
        {
            "status": "running",
            "pid": int(process.pid),
            "started_at": started_at,
            "started_ts": time.time(),
            "last_seen_at": started_at,
            "resource_profile": _scheduler_resource_profile(profile, _process_scheduler_limits()),
        }
    )
    state.setdefault("running", []).append(running_entry)
    _scheduler_record_history(
        state,
        {
            "task_key": running_entry.get("task_key"),
            "task_id": running_entry.get("id"),
            "status": "started",
            "reason": str(running_entry.get("last_request_reason") or running_entry.get("request_reason") or "subprocess").strip().lower() or "subprocess",
            "started_at": started_at,
            "timestamp": started_at,
            "pid": int(process.pid),
            "priority": running_entry.get("priority"),
            "resource_profile": running_entry.get("resource_profile"),
        },
        limits,
    )
    module_name = str(profile.get("module") or "").strip()
    if module_name:
        mark_module_running(module_name)
    return True


def _process_scheduler_tick(memory_guard: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    global _last_process_scheduler_tick
    limits = _process_scheduler_limits()
    state = _load_process_scheduler_state()
    _reconcile_process_scheduler_running(state, limits)
    _enqueue_storage_migration_task_if_needed(state, limits)
    _enqueue_experience_archive_task_if_needed(state, limits)
    _enqueue_reconciliation_task_if_needed(state, limits)
    _enqueue_deep_recall_task_if_needed(state, limits)
    resources = _scheduler_resource_snapshot(memory_guard=memory_guard, limits=limits)
    state["resources"] = resources
    _scheduler_enforce_memory_limits(state, resources, limits)
    if not limits.get("enabled", True):
        _save_process_scheduler_state(state, limits)
        _last_process_scheduler_tick = time.time()
        return state

    for entry in list(state.get("queue", [])):
        allowed, reason = _scheduler_can_start_task(entry, state, resources, limits)
        if not allowed:
            _scheduler_note_decision(state, str(entry.get("task_key") or ""), "blocked", reason, limits, entry=entry)
            continue
        if entry in state.get("queue", []):
            state["queue"].remove(entry)
        profile = _scheduler_task_profile(str(entry.get("task_key") or ""))
        if profile is None:
            _scheduler_note_decision(state, str(entry.get("task_key") or ""), "blocked", "unknown_task", limits, entry=entry)
            continue
        if profile.get("kind") == "step":
            _scheduler_note_decision(state, profile["task_key"], "started", "step", limits, entry=entry)
            _scheduler_run_step_task(entry, state, limits)
        else:
            if _scheduler_start_subprocess_task(entry, state, limits):
                _scheduler_note_decision(state, profile["task_key"], "started", "subprocess", limits, entry=entry)
            else:
                state.setdefault("queue", []).append(entry)
                _sort_process_scheduler_queue(state)
                _scheduler_note_decision(state, profile["task_key"], "blocked", "launch_failed", limits, entry=entry)
        resources = _scheduler_resource_snapshot(memory_guard=memory_guard, limits=limits)
        state["resources"] = resources
        _scheduler_enforce_memory_limits(state, resources, limits)

    _save_process_scheduler_state(state, limits)
    _last_process_scheduler_tick = time.time()
    return state


def _load_running_modules():
    if RUNNING_MODULES_PATH.exists():
        try:
            with open(RUNNING_MODULES_PATH, "r") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def _save_running_modules(data):
    try:
        with open(RUNNING_MODULES_PATH, "w") as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        log_to_statusbox(f"[Manager] Failed to persist running modules: {e}")


def mark_module_running(name):
    modules = _load_running_modules()
    modules[str(name)] = datetime.now(timezone.utc).isoformat()
    _save_running_modules(modules)
    update_inastate("running_modules", sorted(modules.keys()))


def clear_module_running(name):
    modules = _load_running_modules()
    modules.pop(str(name), None)
    _save_running_modules(modules)
    update_inastate("running_modules", sorted(modules.keys()))


def get_running_modules():
    return sorted(_load_running_modules().keys())


def is_dreaming():
    return bool(get_inastate("dreaming", False))


def _ensure_continuity_thread(force: bool = False):
    """
    Run the continuity manager at startup (and at most once per cooldown)
    so Ina can re-link her symbolic/emotional threads across incarnations.
    """
    global _last_continuity_run
    if continuity_manager is None:
        return

    now = time.time()
    if not force and _last_continuity_run and (now - _last_continuity_run) < _CONTINUITY_COOLDOWN:
        return

    try:
        status = continuity_manager.run()
        update_inastate("continuity_status", status)
        update_inastate("continuity_core_map_status", status.get("minimum_boot", {}))
        core = continuity_manager.load_minimum_boot_core()
        improvement_evidence = continuity_improvement_evidence(status, core)
        if improvement_evidence:
            _runtime_seed_self_question(
                "How can I improve the continuity engine's missing or weak dimensions without rewriting source memories?",
                child=CHILD,
                trigger="continuity_core_recommendations",
                question_type="system_improvement",
                origin={"module": "continuity_manager", "trigger": "bounded_continuity_sweep"},
                evidence=improvement_evidence,
                evidence_references=[
                    "continuity/continuity_map.json",
                    "continuity/continuity_core_map.json",
                ],
            )
        _last_continuity_run = now
        try:
            continuity = status.get("overall_continuity")
            if continuity is None:
                continuity = status.get("similarity", 0.0)
            similarity = float(continuity or 0.0)
            coverage = float(status.get("evidence_coverage", 0.0) or 0.0)
        except Exception:
            similarity = 0.0
            coverage = 0.0
        log_to_statusbox(
            f"[Continuity] {'Aligned' if status.get('aligned') else 'Re-seeding'} threads "
            f"(overall={similarity:.2%}, evidence={coverage:.2%})."
        )
    except Exception as exc:
        _last_continuity_run = now
        log_to_statusbox(f"[Continuity] Continuity scan failed: {exc}")


def _maybe_run_intuition_probe():
    """
    Invoke the quantum intuition engine when fuzziness/anxiety spike or during
    dream/meditation cycles.
    """
    global _last_intuition_run
    if intuition_engine is None:
        return

    now = time.time()
    if _last_intuition_run and (now - _last_intuition_run) < _INTUITION_COOLDOWN:
        return

    snapshot = get_inastate("emotion_snapshot") or {}
    values = snapshot.get("values") if isinstance(snapshot, dict) else snapshot
    if not isinstance(values, dict):
        values = {}

    fuzz = float(values.get("fuzziness", values.get("fuzz_level", 0.0)) or 0.0)
    stress = max(
        float(values.get("stress", 0.0) or 0.0),
        float(values.get("risk", 0.0) or 0.0),
        float(values.get("threat", 0.0) or 0.0),
    )

    dreaming = bool(get_inastate("dreaming"))
    meditating = bool(get_inastate("meditating"))
    uncertainty = fuzz >= 0.45 or stress >= 0.45
    if not (dreaming or meditating or uncertainty):
        return

    context_tags = []
    if dreaming:
        context_tags.append("dreamstate")
    if meditating:
        context_tags.append("meditation")
    if fuzz >= 0.45:
        context_tags.append("uncertain")
    if stress >= 0.45:
        context_tags.append("anxious")

    last_reflection = get_inastate("last_reflection_event") or {}
    for frag_id in (last_reflection.get("peek") or [])[:2]:
        context_tags.append(f"peek:{frag_id}")

    prediction = get_inastate("current_prediction") or {}
    for frag_id in (prediction.get("fragments_used") or [])[:2]:
        context_tags.append(f"prediction:{frag_id}")

    try:
        insight = intuition_engine.probe(
            context_tags=context_tags,
            emotion_snapshot=snapshot if isinstance(snapshot, dict) else {"values": values},
            fuzz_level=fuzz,
        )
    except Exception as exc:
        log_to_statusbox(f"[Intuition] Quantum probe failed: {exc}")
        _last_intuition_run = now
        return

    update_inastate("quantum_intuition", insight)
    if insight.get("emotion_bias"):
        update_inastate("quantum_emotion_bias", insight["emotion_bias"])

    log_to_statusbox("[Intuition] Quantum intuitive hint refreshed.")
    _last_intuition_run = now


def _write_precision_hint(score: int, reason: str) -> None:
    payload = {
        "override_precision": score,
        "reason": reason,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    try:
        with open("precision_hint.json", "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=4)
    except Exception as exc:
        log_to_statusbox(f"[Manager] Failed to write precision hint: {exc}")


def _run_prediction_meta_analysis():
    """
    Inspect recent logic_memory entries to see if predictions keep diverging
    from logic checks.  When persistent, surface a precision hint and seed a
    self-question about re-clustering.
    """
    global _last_meta_alert
    logic_path = MEMORY_PATH / "logic_memory.json"
    if not logic_path.exists():
        return
    try:
        with logic_path.open("r", encoding="utf-8") as fh:
            history = json.load(fh)
    except Exception:
        return
    if not isinstance(history, list) or not history:
        return

    window = history[-15:]
    similarities = []
    for entry in window:
        try:
            similarities.append(float(entry.get("similarity", 1.0) or 1.0))
        except Exception:
            similarities.append(1.0)
    mismatches = [sim for sim in similarities if sim < 0.5]

    if len(window) < 8 or len(mismatches) < max(5, len(window) // 2):
        return

    now = time.time()
    if _last_meta_alert and (now - _last_meta_alert) < _META_ALERT_COOLDOWN:
        return

    reason = f"{len(mismatches)}/{len(window)} logic comparisons <0.50"
    seed_self_question("Do I need to re-cluster my predictive symbols?")
    _write_precision_hint(32, f"Meta-analysis: {reason}")
    update_inastate(
        "prediction_meta",
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "window": len(window),
            "mismatches": len(mismatches),
            "reason": reason,
        },
    )
    log_to_statusbox(f"[Manager] Prediction meta-analysis flagged: {reason}")
    _last_meta_alert = now

def seed_self_question(
    question: str, *, origin: Optional[Dict[str, Any]] = None,
    provenance: Optional[Dict[str, Any]] = None,
    trigger: Optional[str] = None,
    question_type: Optional[str] = None,
    evidence: Any = None,
    evidence_references: Optional[List[Any]] = None,
    candidate_symbols: Optional[List[Any]] = None,
) -> None:
    return _runtime_seed_self_question(
        question, child=CHILD, origin=origin, provenance=provenance, trigger=trigger,
        question_type=question_type, evidence=evidence,
        evidence_references=evidence_references, candidate_symbols=candidate_symbols,
    )


def mark_self_question_resolved(
    question: str, reason: Optional[str] = None, *, evidence: Any = None,
    evidence_references: Optional[List[Any]] = None,
) -> None:
    return _runtime_mark_self_question_resolved(
        question, reason, child=CHILD, evidence=evidence,
        evidence_references=evidence_references,
    )


def set_self_question_hidden(question: str, hidden: bool = True) -> bool:
    """Let Ina suppress a question from display without erasing it."""
    return _runtime_set_self_question_hidden(question, hidden, child=CHILD)


def create_self_question_help_request(question: str) -> Optional[str]:
    return _runtime_create_self_question_help_request(question, child=CHILD)


def record_self_question_evidence(
    question: str, evidence: Any, *, references: Optional[List[Any]] = None,
    uncertainty_changed: bool = False, resolved: bool = False,
    evaluation: Optional[Dict[str, Any]] = None,
) -> bool:
    return _runtime_record_self_question_evidence(
        question, evidence, references=references,
        uncertainty_changed=uncertainty_changed, resolved=resolved,
        evaluation=evaluation, child=CHILD,
    )


def _load_symbol_map():
    """
    Lightweight loader for the current child's sound symbol map without
    importing language_processing (avoids circular dependency).
    """
    path = MEMORY_PATH / "sound_symbol_map.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except Exception:
        return {}
    if isinstance(data, dict) and "symbols" in data:
        return data.get("symbols", {})
    return data if isinstance(data, dict) else {}


def _persist_reflection_event(event):
    """
    Append the reflection event to the shared self_reflection.json log.
    """
    _REFLECTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(_REFLECTION_LOG, "r") as f:
            reflection = json.load(f)
    except Exception:
        reflection = {}

    event_copy = dict(event)
    ts_iso = datetime.fromtimestamp(event_copy.get("timestamp", time.time()), timezone.utc).isoformat()
    event_copy["timestamp"] = ts_iso

    entries = reflection.get("core_reflections", [])
    entries.append(event_copy)
    reflection["core_reflections"] = entries[-50:]

    with open(_REFLECTION_LOG, "w") as f:
        json.dump(reflection, f, indent=4)


def _run_passive_reflection():
    """
    Runs the passive reflection core using the latest emotion snapshot,
    a lightweight fragment-ID sample, and sound symbols, then stores the hint
    back into inastate.
    """
    try:
        emotion_snapshot = get_inastate("emotion_snapshot") or {}
        symbol_map = _load_symbol_map()
        memory_sample = _sample_fragment_ids_for_reflection(CHILD, limit=12)
        scheduler = get_inastate("process_scheduler") or {}
        scheduler_decisions = scheduler.get("last_decisions", []) if isinstance(scheduler, dict) else []
        scheduler_history = scheduler.get("history", []) if isinstance(scheduler, dict) else []
        actions = [item for item in scheduler_history[-6:] if isinstance(item, dict)]
        motor_status = get_inastate("motor_control_status") or {}
        if isinstance(motor_status, dict) and motor_status:
            actions.append({
                key: motor_status.get(key)
                for key in (
                    "timestamp", "source", "decision", "reason",
                    "standing_by_choice", "intent_issued",
                )
                if key in motor_status
            })

        event = reflection_core.reflect(
            emotional_state=emotion_snapshot.get("values") or emotion_snapshot,
            memory_graph=memory_sample,
            symbol_map=symbol_map,
            actions=actions,
            decisions=[item for item in scheduler_decisions[-6:] if isinstance(item, dict)],
        )

        _persist_reflection_event(event)

        update_inastate(
            "last_reflection_event",
            {
                "timestamp": datetime.fromtimestamp(event.get("timestamp", time.time()), timezone.utc).isoformat(),
                "identity_hint": event.get("identity_hint", {}),
                "peek": event.get("memory_peek", []),
                "action_snapshot": event.get("action_snapshot", {}),
                "decision_snapshot": event.get("decision_snapshot", {}),
            },
        )
    except Exception as exc:
        log_to_statusbox(f"[Manager] Passive reflection failed: {exc}")


def _journal_timestamp_to_seconds(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if math.isfinite(number) and number > 0.0:
        return number
    if not isinstance(value, str) or not value.strip():
        return 0.0
    try:
        stamp = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except Exception:
        return 0.0
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.timestamp()


def _maybe_deliver_github_outbox() -> None:
    request_path = github_delivery_request_path(CHILD)
    if not request_path.exists():
        return
    process = safe_popen(["python", "github_bridge.py", "--once"], description="deliver Ina queued GitHub reports")
    if process is not None:
        try:
            request_path.unlink(missing_ok=True)
        except OSError:
            pass


def _maybe_generate_reflection_journal() -> None:
    now = time.time()
    state = get_inastate(_REFLECTION_JOURNAL_STATE_KEY) or {}
    if not isinstance(state, dict):
        state = {}
    last_ts = _journal_timestamp_to_seconds(state.get("last_daily_ts") or state.get("last_daily"))
    if last_ts and (now - last_ts) < _REFLECTION_JOURNAL_INTERVAL_SECONDS:
        return

    try:
        from reflection_journal import generate_journal

        content = generate_journal(period="daily", child=CHILD)
        timestamp = datetime.now(timezone.utc).isoformat()
        update_inastate(
            _REFLECTION_JOURNAL_STATE_KEY,
            {
                "last_daily_ts": now,
                "last_daily": timestamp,
                "last_period": "daily",
                "last_content_preview": content[:240],
            },
        )
        try:
            from storage_migration_report import maybe_queue_daily_migration_report

            migration_report = maybe_queue_daily_migration_report(CHILD, load_config())
            update_inastate(
                "storage_migration_report",
                {
                    "timestamp": timestamp,
                    "queued": bool(migration_report.get("queued")),
                    "delivery": migration_report.get("delivery"),
                    "detail_level": migration_report.get("detail_level"),
                    "reason": migration_report.get("reason"),
                    "entry_id": migration_report.get("entry_id"),
                },
            )
        except Exception as report_exc:
            log_to_statusbox(f"[Manager] Failed to generate daily storage migration report: {report_exc}")
    except Exception as exc:
        log_to_statusbox(f"[Manager] Failed to generate reflection journal: {exc}")


def _check_self_adjustment():
    """
    Surface optional introspection opportunities and prompts to inastate.
    """
    global _last_opportunities
    opportunities = adjustment_scheduler.check_opportunities()
    prompts = adjustment_scheduler.propose_introspection_prompts(_process_scheduler_limits())

    update_inastate("self_adjustment_opportunities", opportunities)
    update_inastate("introspection_prompts", prompts)
    _update_storage_maintenance_opportunity()

    new_keys = set(opportunities.keys()) - _last_opportunities
    if new_keys:
        log_to_statusbox(f"[Manager] Optional introspection windows: {', '.join(sorted(new_keys))}")
    _last_opportunities = set(opportunities.keys())


def request_storage_maintenance(choice: str = "inspect", *, refresh: bool = False) -> None:
    """Let Ina explicitly inspect, perform, defer, or decline one maintenance action."""
    from storage_maintenance import CHOICES

    selected = str(choice or "").strip().lower()
    if selected not in CHOICES:
        raise ValueError(f"choice must be one of: {', '.join(CHOICES)}")
    update_inastate(
        "storage_maintenance_request",
        {
            "choice": selected,
            "refresh": bool(refresh),
            "requested_at": datetime.now(timezone.utc).isoformat(),
            "source": "ina_choice",
        },
    )


def request_file_move(source: str, target: str, *, choice: str = "inspect") -> Dict[str, Any]:
    """Expose Ina's capability-scoped, resumable file-migration choice."""
    from storage_migration import request_managed_file_move

    result = request_managed_file_move(
        CHILD, Path(source), Path(target), choice=choice, cfg=load_config(),
    )
    update_inastate("last_file_move_choice", result)
    if result.get("status") == "requested":
        log_to_statusbox("[Manager] Ina requested one bounded verified file migration.")
    return result


def _update_storage_maintenance_opportunity() -> None:
    """Publish threshold-triggered maintenance once; act only on an explicit choice."""
    global _storage_maintenance_checked
    request = get_inastate("storage_maintenance_request")
    request = request if isinstance(request, dict) else None
    stored = get_inastate("storage_maintenance_opportunity")
    stored = stored if isinstance(stored, dict) else {}
    if not request and stored.get("status") in {"deferred", "declined"}:
        _storage_maintenance_checked = True
        return
    if _storage_maintenance_checked and not request:
        return

    from storage_maintenance import maintenance_opportunity, perform_choice

    if request:
        choice = str(request.get("choice") or "inspect").strip().lower()
        try:
            project_root = Path(__file__).resolve().parent
            result = perform_choice(project_root, choice)
            update_inastate("storage_maintenance_result", result)
            opportunity = maintenance_opportunity(project_root)
            opportunity["status"] = result.get("status")
            opportunity["last_choice"] = choice
            update_inastate("storage_maintenance_opportunity", opportunity)
            log_to_statusbox(f"[Manager] Storage maintenance choice '{choice}': {result.get('status')}.")
        except Exception as exc:
            update_inastate(
                "storage_maintenance_result",
                {
                    "status": "failed", "choice": choice, "error": str(exc),
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            log_to_statusbox(f"[Manager] Storage maintenance choice failed: {exc}")
        finally:
            update_inastate("storage_maintenance_request", None)
            _storage_maintenance_checked = True
        return

    opportunity = maintenance_opportunity(Path(__file__).resolve().parent)
    opportunity["status"] = "offered" if opportunity.get("available") else "nothing_eligible"
    update_inastate("storage_maintenance_opportunity", opportunity)
    if opportunity.get("available"):
        log_to_statusbox("[Manager] Optional storage-maintenance opportunity is available for Ina's choice.")
    _storage_maintenance_checked = True

def launch_background_loops():
    if not _is_process_running("ina_client.py"):
        safe_popen(["python", "ina_client.py", "--daemon"])
    _apply_world_sense_override()
    log_to_statusbox("[Manager] Background loops launched.")

def monitor_energy():
    """
    Track Ina's energy with a simple fatigue model:
    - Pulls stress/intensity from the emotion snapshot (values block).
    - Builds sleep pressure over time and at night.
    - Nudges toward dreamstate when fatigue piles up after dark.
    """
    emo_snapshot = get_inastate("emotion_snapshot") or {}
    emo = emo_snapshot.get("values") or emo_snapshot

    dreaming = bool(get_inastate("dreaming"))
    meditating = bool(get_inastate("meditating"))

    stress = max(emo.get("stress", 0.0), 0.0)
    intensity = abs(emo.get("intensity", 0.0))
    presence = max(emo.get("presence", 0.0), 0.0)

    energy = get_inastate("current_energy") or 0.5
    sleep_pressure = float(get_inastate("sleep_pressure") or 0.0)
    hunger = _clamp01(get_inastate("hunger_level") or 0.65, default=0.65)
    fitness = _clamp01(get_inastate("fitness_level") or 0.55, default=0.55)
    metabolic_eff = _metabolic_efficiency(hunger, fitness)

    now_ts = time.time()
    local_hour = datetime.now().hour
    is_night = local_hour >= 22 or local_hour < 7

    if dreaming:
        rest_need = max(0.1, min(1.2, sleep_pressure))
        recovery = (0.0006 + rest_need * 0.0024) * metabolic_eff
        if intensity > 0.6:
            recovery *= 0.55
        elif intensity < 0.3:
            recovery *= 1.1
        energy = min(1.0, energy + recovery)
        pressure_release = max(0.0008, recovery * 0.9)
        sleep_pressure = max(0.0, sleep_pressure - pressure_release)
    elif meditating:
        meditation_gain = 0.01 * metabolic_eff
        energy = min(1.0, energy + meditation_gain)
        sleep_pressure = max(0.0, sleep_pressure - 0.01 * metabolic_eff)
    else:
        base_drain = 0.00005
        activity_drain = ((stress + intensity) / 2.0) * 0.001
        circadian_drain = 0.00015 if is_night else 0.0
        pressure_drain = min(1.0, sleep_pressure) * 0.0007
        presence_drain = 0.00008 if presence < 0.2 else 0.0

        drain = base_drain + activity_drain + circadian_drain + pressure_drain + presence_drain
        drain *= 1.0 + max(0.0, 1.0 - metabolic_eff)
        energy = max(0.0, energy - drain)

        sleep_pressure = min(
            1.2,
            sleep_pressure
            + (0.00035 if is_night else 0.0002)
            + activity_drain
        )
        sleep_pressure = min(1.2, sleep_pressure + max(0.0, 1.0 - metabolic_eff) * 0.0002)

    update_inastate("current_energy", round(energy, 4))
    update_inastate("sleep_pressure", round(sleep_pressure, 4))
    log_to_statusbox(f"[Manager] Energy updated: {energy:.4f} (sleep_pressure={sleep_pressure:.3f})")

    try:
        last_sleep_trigger = float(get_inastate("last_sleep_trigger_ts") or 0.0)
    except (TypeError, ValueError):
        last_sleep_trigger = 0.0

    should_sleep = (
        not dreaming
        and is_night
        and (energy <= 0.25 or sleep_pressure >= 0.7)
        and (now_ts - last_sleep_trigger) >= 900
    )

    if should_sleep:
        update_inastate("last_sleep_trigger_ts", now_ts)
        update_inastate("last_sleep_trigger", datetime.fromtimestamp(now_ts, timezone.utc).isoformat())
        log_to_statusbox("[Manager] Nighttime fatigue detected - starting dreamstate for rest.")
        safe_popen(["python", "dreamstate.py"])

def feedback_inhibition():
    stress = get_inastate("emotion_stress") or 0.0
    last_stress = get_inastate("previous_stress") or 0.0
    update_inastate("previous_stress", stress)
    if stress > 0.6 and (stress - last_stress) > 0.2:
        log_to_statusbox("[Manager] Logic inhibited due to stress spike.")
        return True
    return False


def _metabolic_efficiency(hunger: float, fitness: float) -> float:
    hunger_alignment = 1.0 - min(abs(hunger - _NUTRITION_TARGET) * 1.2, 0.65)
    fitness_alignment = 0.85 + fitness * 0.25
    return max(0.5, min(1.3, hunger_alignment * fitness_alignment))


def _build_nutrition_options(
    hunger: float,
    energy: float,
    fitness: float,
    intensity: float,
    sleep_pressure: float,
) -> List[Dict[str, Any]]:
    return _build_nutrition_options_with_offers(hunger, energy, fitness, intensity, sleep_pressure, None)


def _build_nutrition_options_with_offers(
    hunger: float,
    energy: float,
    fitness: float,
    intensity: float,
    sleep_pressure: float,
    offers: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    status = get_inastate("nutrition_status") or {}
    last_meal_ts = float(status.get("last_meal_ts") or 0.0)
    now = time.time()
    offer_list = offers if offers is not None else _active_offers(_load_offer_store(now))
    options: List[Dict[str, Any]] = []
    for name, config in _MEAL_OPTIONS.items():
        fragment = {
            "summary": f"nutrition|{name}|{datetime.now(timezone.utc).isoformat()}",
            "tags": config["tags"] + ["nutrition_decision"],
            "emotions": {
                "hunger": hunger,
                "energy": energy,
                "fitness": fitness,
                "intensity": intensity,
                "sleep_pressure": sleep_pressure,
                "size": config["size"],
            },
        }
        encoded = _nutrition_transformer.encode(fragment)
        transformer_value = max(0.0, encoded.get("importance", 0.0))
        transformer_score = _clamp01(transformer_value / 5.0, default=0.5)
        hunger_projection = _clamp01(hunger + config["hunger_delta"], default=hunger)
        hunger_alignment = 1.0 - min(abs(hunger_projection - _NUTRITION_TARGET) * 1.2, 1.0)
        energy_need = (1.0 - energy) * config["energy_weight"]
        fitness_balance = 1.0 - min(abs(fitness - 0.55) * 1.1, 1.0)
        sleep_lift = min(1.0, sleep_pressure + config["sleep_bias"])
        offer_entry = None
        offer_bonus = 0.0
        for pending in offer_list:
            if pending.get("name") == name:
                offer_entry = pending
                offer_bonus = 0.08 + 0.04 * hunger_alignment
                break
        score = (
            0.32 * hunger_alignment
            + 0.2 * energy_need
            + 0.18 * transformer_score
            + 0.15 * sleep_lift
            + 0.15 * fitness_balance
        )
        score = _clamp01(score + offer_bonus + random.uniform(-0.03, 0.03), default=0.5)
        ready = True
        if last_meal_ts:
            ready = (now - last_meal_ts) >= config["cooldown"]
        options.append(
            {
                "name": name,
                "label": config["label"],
                "score": round(score, 3),
                "cooldown_ready": bool(ready),
                "projected_hunger": round(hunger_projection, 3),
                "projected_energy": round(_clamp01(energy + config["energy_delta"], default=energy), 3),
                "cooldown": config["cooldown"],
                "size": config["size"],
                "tags": config["tags"],
                "offered": bool(offer_entry),
                "offer_note": (offer_entry or {}).get("note"),
                "offer_id": (offer_entry or {}).get("id"),
                "offer_expires_at": (offer_entry or {}).get("expires_at"),
                "offer_offered_at": (offer_entry or {}).get("offered_at"),
            }
        )
    options.sort(key=lambda item: item["score"], reverse=True)
    return options


def _update_nutrition_snapshot(
    hunger: float,
    fitness: float,
    energy: float,
    intensity: float,
    sleep_pressure: float,
    *,
    options: Optional[List[Dict[str, Any]]] = None,
    last_meal: Optional[Dict[str, Any]] = None,
    last_meal_ts: Optional[float] = None,
    offers_meta: Optional[List[Dict[str, Any]]] = None,
) -> None:
    status = get_inastate("nutrition_status") or {}
    snapshot_options = options or _build_nutrition_options(
        hunger,
        energy,
        fitness,
        intensity,
        sleep_pressure,
    )
    pending_offers = []
    for offer in offers_meta or []:
        pending_offers.append(
            {
                "name": offer.get("name"),
                "label": offer.get("label"),
                "note": offer.get("note"),
                "offered_at": offer.get("offered_at"),
                "expires_at": offer.get("expires_at"),
                "id": offer.get("id"),
            }
        )
    record = {
        "last_update": datetime.now(timezone.utc).isoformat(),
        "metabolic_efficiency": round(_metabolic_efficiency(hunger, fitness), 4),
        "hunger": round(hunger, 4),
        "fitness": round(fitness, 4),
        "options": snapshot_options,
        "intensity_hint": round(float(intensity or 0.0), 3),
        "sleep_pressure": round(float(sleep_pressure or 0.0), 3),
        "last_meal": last_meal or status.get("last_meal"),
        "last_meal_ts": last_meal_ts or status.get("last_meal_ts"),
        "pending_offers": pending_offers,
    }
    update_inastate("nutrition_status", record)


def _apply_meal_choice(
    option_name: str,
    config: Dict[str, Any],
    *,
    reason: str,
    manual: bool,
) -> bool:
    emo_snapshot = get_inastate("emotion_snapshot") or {}
    emo = emo_snapshot.get("values") or emo_snapshot
    intensity = abs(float(emo.get("intensity", 0.0) or 0.0))
    sleep_pressure = _clamp01(get_inastate("sleep_pressure") or 0.0, default=0.0)
    hunger = _clamp01(get_inastate("hunger_level") or 0.65, default=0.65)
    fitness = _clamp01(get_inastate("fitness_level") or 0.55, default=0.55)
    energy = _clamp01(get_inastate("current_energy") or 0.5, default=0.5)
    hunger = _clamp01(hunger + config["hunger_delta"], default=hunger)
    energy = _clamp01(energy + config["energy_delta"], default=energy)
    balance_bonus = 0.002 * (1.0 - min(abs(hunger - _NUTRITION_TARGET) * 1.4, 1.0))
    heaviness_penalty = 0.0
    if hunger > 0.92:
        heaviness_penalty = (hunger - 0.92) * 0.02
    fitness = _clamp01(
        fitness + config.get("fitness_shift", 0.0) + balance_bonus - heaviness_penalty,
        default=fitness,
    )
    now = time.time()
    update_inastate("hunger_level", round(hunger, 4))
    update_inastate("fitness_level", round(fitness, 4))
    update_inastate("current_energy", round(energy, 4))
    update_inastate("last_hunger_update_ts", now)
    offers_store = _load_offer_store(now)
    offer_consumed = False
    for offer in offers_store:
        if offer.get("status", "pending") != "pending":
            continue
        if offer.get("name") == option_name:
            offer["status"] = "accepted"
            offer["decision_ts"] = now
            offer["decision_reason"] = reason
            offer_consumed = True
            break
    if offer_consumed:
        update_inastate("nutrition_offers", offers_store)
    active_offers = _active_offers(offers_store)
    meal_record = {
        "name": option_name,
        "label": config["label"],
        "reason": reason,
        "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "manual": manual,
    }
    options = _build_nutrition_options_with_offers(
        hunger,
        energy,
        fitness,
        intensity,
        sleep_pressure,
        active_offers,
    )
    _update_nutrition_snapshot(
        hunger,
        fitness,
        energy,
        intensity,
        sleep_pressure,
        options=options,
        last_meal=meal_record,
        last_meal_ts=now,
        offers_meta=active_offers,
    )
    source = "Manual" if manual else "Autonomic"
    log_to_statusbox(
        f"[Nutrition] {source} {config['label']} used ({reason}) — hunger={hunger:.3f}, fitness={fitness:.3f}, energy={energy:.3f}"
    )
    return True


def request_meal(meal_name: str, reason: str = "manual") -> bool:
    config = _MEAL_OPTIONS.get(meal_name)
    if not config:
        log_to_statusbox(f"[Nutrition] Unknown meal request: {meal_name}")
        return False
    return _apply_meal_choice(meal_name, config, reason=reason, manual=True)


def offer_meal(meal_name: str, note: Optional[str] = None, expires_in: Optional[float] = None) -> bool:
    config = _MEAL_OPTIONS.get(meal_name)
    if not config:
        log_to_statusbox(f"[Nutrition] Unknown meal offer: {meal_name}")
        return False
    now = time.time()
    offers = _load_offer_store(now)
    ttl = float(expires_in) if expires_in is not None else _NUTRITION_OFFER_TTL
    ttl = max(300.0, min(ttl, 4 * _NUTRITION_OFFER_TTL))
    expires_ts = now + ttl
    entry = {
        "id": f"offer_{uuid.uuid4().hex}",
        "name": meal_name,
        "label": config["label"],
        "note": note,
        "offered_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "expires_ts": expires_ts,
        "expires_at": datetime.fromtimestamp(expires_ts, timezone.utc).isoformat(),
        "status": "pending",
    }
    offers.append(entry)
    update_inastate("nutrition_offers", offers)
    active_offers = _active_offers(offers)
    hunger = _clamp01(get_inastate("hunger_level") or 0.65, default=0.65)
    fitness = _clamp01(get_inastate("fitness_level") or 0.55, default=0.55)
    energy = _clamp01(get_inastate("current_energy") or 0.5, default=0.5)
    sleep_pressure = _clamp01(get_inastate("sleep_pressure") or 0.0, default=0.0)
    emo_snapshot = get_inastate("emotion_snapshot") or {}
    emo = emo_snapshot.get("values") or emo_snapshot
    intensity = abs(float(emo.get("intensity", 0.0) or 0.0))
    options = _build_nutrition_options_with_offers(
        hunger,
        energy,
        fitness,
        intensity,
        sleep_pressure,
        active_offers,
    )
    _update_nutrition_snapshot(
        hunger,
        fitness,
        energy,
        intensity,
        sleep_pressure,
        options=options,
        offers_meta=active_offers,
    )
    log_to_statusbox(
        f"[Nutrition] Offer queued for {config['label']} (expires {entry['expires_at']})."
    )
    return True


def _maybe_auto_meal(
    hunger: float,
    energy: float,
    fitness: float,
    intensity: float,
    sleep_pressure: float,
    options: List[Dict[str, Any]],
) -> bool:
    triggers = []
    if hunger < 0.33:
        triggers.append("low_hunger")
    if energy < 0.22:
        triggers.append("low_energy")
    if fitness < 0.4 and hunger < 0.55:
        triggers.append("fitness_drift")
    if sleep_pressure > 0.9 and hunger < 0.55:
        triggers.append("sleep_buffer")
    if not triggers:
        return False
    ready_options = [opt for opt in options if opt.get("cooldown_ready")]
    if not ready_options:
        return False
    best = max(ready_options, key=lambda opt: opt["score"])
    if best["score"] < 0.55:
        return False
    reason = f"auto:{'/'.join(triggers)}"
    _apply_meal_choice(best["name"], _MEAL_OPTIONS[best["name"]], reason=reason, manual=False)
    return True


def monitor_hunger():
    state = get_inastate_snapshot(child=CHILD)
    emo_snapshot = state.get("emotion_snapshot") or {}
    emo = emo_snapshot.get("values") or emo_snapshot
    hunger = _clamp01(state.get("hunger_level") or 0.65, default=0.65)
    fitness = _clamp01(state.get("fitness_level") or 0.55, default=0.55)
    energy = _clamp01(state.get("current_energy") or 0.5, default=0.5)
    sleep_pressure = _clamp01(state.get("sleep_pressure") or 0.0, default=0.0)
    intensity = abs(float(emo.get("intensity", 0.0) or 0.0))
    stress = max(float(emo.get("stress", 0.0) or 0.0), 0.0)
    now = time.time()
    offers_store = _load_offer_store(now)
    active_offers = _active_offers(offers_store)
    last_update = float(state.get("last_hunger_update_ts") or now)
    dt = max(1.0, now - last_update)
    activity_multiplier = 1.0 + (stress + intensity) * 0.25
    hunger = max(
        _NUTRITION_MIN,
        hunger - _NUTRITION_DECAY_PER_SEC * dt * activity_multiplier,
    )
    deviation = abs(hunger - _NUTRITION_TARGET)
    if deviation < 0.08:
        fitness += 0.00012 * dt
    else:
        fitness -= (0.00008 + deviation * 0.0003) * dt
    if hunger < 0.25 or hunger > 0.85:
        fitness -= 0.00015 * dt
    fitness = _clamp01(fitness, default=0.55)
    hunger = _clamp01(hunger, default=0.6)
    options = _build_nutrition_options_with_offers(
        hunger,
        energy,
        fitness,
        intensity,
        sleep_pressure,
        active_offers,
    )
    _update_nutrition_snapshot(
        hunger,
        fitness,
        energy,
        intensity,
        sleep_pressure,
        options=options,
        offers_meta=active_offers,
    )
    update_inastate_many({
        "hunger_level": round(hunger, 4),
        "fitness_level": round(fitness, 4),
        "last_hunger_update_ts": now,
    }, child=CHILD)
    _maybe_auto_meal(hunger, energy, fitness, intensity, sleep_pressure, options)

def boredom_check():
    global _last_boredom_launch
    boredom = get_inastate("emotion_boredom") or 0.0
    now = time.time()
    if boredom > 0.4 and (now - _last_boredom_launch) >= _BOREDOM_COOLDOWN:
        _last_boredom_launch = now
        request_scheduler_task(
            "boredom_state_run",
            reason="boredom_trigger",
            metadata={"boredom": round(float(boredom or 0.0), 3)},
        )
        update_inastate("last_boredom_trigger", datetime.fromtimestamp(now, timezone.utc).isoformat())
        log_to_statusbox("[Manager] Boredom triggered curiosity loop.")


def _music_studio_request_active(value: Any) -> bool:
    if isinstance(value, dict):
        return _coerce_bool(value.get("requested", value.get("open", True)), True)
    return _coerce_bool(value, False)


def _daw_command_targets_child(command: Any, child: str) -> bool:
    if not isinstance(command, (list, tuple)):
        return False
    arguments = [str(item) for item in command]
    if not any(Path(item).name == "daw_window.py" for item in arguments):
        return False
    for index, item in enumerate(arguments[:-1]):
        if item == "--child" and arguments[index + 1] == str(child):
            return True
    return False


def _music_studio_process_running(child: str) -> bool:
    """Check the exact child's lock first, then exact process arguments."""
    identifier = str(child)
    lock_path = (
        Path("AI_Children")
        / identifier
        / "memory"
        / "music_studio"
        / "daw_window.lock"
    )
    if lock_path.exists():
        try:
            import fcntl

            with lock_path.open("a+", encoding="utf-8") as handle:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except (BlockingIOError, OSError):
                    return True
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except (ImportError, OSError):
            pass

    if psutil is None:
        return False
    try:
        for process in psutil.process_iter(["cmdline"]):
            command = process.info.get("cmdline") or []
            if _daw_command_targets_child(command, identifier):
                return True
    except Exception:
        return False
    return False


def _queue_autonomous_music_seed(emotions: Dict[str, Any]) -> int:
    """Queue one bounded, audible first gesture without replacing pending work."""
    if get_inastate("daw_command_queue") not in (None, [], ""):
        return 0

    values = emotions.get("values") if isinstance(emotions, dict) else {}
    if not isinstance(values, dict):
        values = emotions if isinstance(emotions, dict) else {}
    curiosity = _clamp01(values.get("curiosity"), default=0.0)
    joy = _clamp01(values.get("joy"), default=0.0)
    intensity = _clamp01(values.get("intensity"), default=0.0)
    calm = max(
        _clamp01(values.get("calm"), default=0.0),
        _clamp01(values.get("serenity"), default=0.0),
    )

    if calm >= 0.62 and calm >= intensity:
        waveform = "triangle"
    elif intensity >= 0.68:
        waveform = "saw"
    elif joy >= 0.62:
        waveform = "square"
    else:
        waveform = "sine"
    note = max(48, min(76, 55 + round(joy * 8) + round(curiosity * 5) + round(intensity * 4)))
    gain = round(min(0.8, 0.45 + intensity * 0.25), 3)
    position = max(0, min(15, round(curiosity * 15)))
    stamp = int(time.time() * 1000)
    motivation = {
        "source": "music_self_read",
        "curiosity": round(curiosity, 3),
        "joy": round(joy, 3),
        "intensity": round(intensity, 3),
        "calm": round(calm, 3),
    }
    experience = begin_experience(
        "daw", "Explore one audible variation",
        hypothesis=f"A {waveform} tone near MIDI {note} may fit the present feeling",
        source="music_self_read",
    )
    experience = record_experiment(
        experience, {"id": f"daw_seed_{stamp}", "kind": "daw_command_payload"},
        observation="Awaiting Ina's listening and inspection before another variation.",
    )
    update_inastate("creative_experience_daw", experience)
    experience_fields = experience_command_fields(experience)
    commands = [
        {
            "id": f"ina_music_track_{stamp}",
            "action": "set_track",
            "track": 0,
            "waveform": waveform,
            "note": note,
            "gain": gain,
            "motivation": motivation,
            **experience_fields,
        },
        {
            "id": f"ina_music_step_{stamp}",
            "action": "set_step",
            "track": 0,
            "position": position,
            "enabled": True,
            "note": note,
            **experience_fields,
        },
        {
            "id": f"ina_music_preview_{stamp}",
            "action": "preview_note",
            "note": note,
            "waveform": waveform,
            **experience_fields,
        },
        {"id": f"ina_music_inspect_{stamp}", "action": "inspect", **experience_fields},
    ]

    queued = 0
    for command in commands:
        outcome = append_inastate_queue(
            "daw_command_queue",
            command,
            queue_limit=_DAW_COMMAND_QUEUE_LIMIT,
            child=str(CHILD),
        )
        if not isinstance(outcome, dict) or not outcome.get("queued"):
            break
        queued += 1
    return queued


def music_studio_check() -> Optional[str]:
    """Consume a chosen music-practice request and open one bounded studio."""
    global _last_music_studio_launch
    request = get_inastate("music_studio_request")
    if not _music_studio_request_active(request):
        return None

    now = time.time()
    if (now - _last_music_studio_launch) < _MUSIC_STUDIO_COOLDOWN:
        return None
    if get_inastate("dreaming") or get_inastate("meditating"):
        return None

    window_open = bool(get_inastate("daw_window_open"))
    window_running = _music_studio_process_running(str(CHILD))
    if window_open and not window_running:
        update_inastate("daw_window_open", False)

    existing_queue = get_inastate("daw_command_queue")
    snapshot = get_inastate("emotion_snapshot") or {}
    try:
        seeded_commands = _queue_autonomous_music_seed(snapshot)
    except Exception as exc:
        seeded_commands = 0
        log_to_statusbox(f"[Manager] Could not seed music studio controls: {exc}")

    request_payload = request if isinstance(request, dict) else {}
    source = str(request_payload.get("source") or "music_studio_request").strip() or "music_studio_request"
    reason = str(request_payload.get("reason") or source).strip() or source
    timestamp = datetime.fromtimestamp(now, timezone.utc).isoformat()
    trigger = {
        "timestamp": timestamp,
        "child": str(CHILD),
        "reason": reason,
        "source": source,
        "seeded_commands": seeded_commands,
        "existing_queue_preserved": existing_queue not in (None, [], ""),
    }

    if window_running:
        _last_music_studio_launch = now
        update_inastate("music_studio_request", False)
        trigger["status"] = "already_open"
        update_inastate("last_music_studio_trigger", trigger)
        log_to_statusbox("[Manager] Music practice request sent to the open studio.")
        return "already_running"

    task_id = request_scheduler_task(
        "daw_window_open",
        reason="music_practice",
        metadata={
            "child": str(CHILD),
            "source": source,
            "seeded_commands": seeded_commands,
        },
    )
    if not task_id:
        return None

    _last_music_studio_launch = now
    update_inastate("music_studio_request", False)
    trigger.update({"status": "queued", "task_id": task_id})
    update_inastate("last_music_studio_trigger", trigger)
    log_to_statusbox("[Manager] Music exploration opened a bounded studio practice.")
    return task_id


def lyric_search_check() -> Optional[str]:
    """Schedule one explicit, bounded lyric lookup chosen by Ina."""
    request = get_inastate("lyric_search_request")
    if not isinstance(request, dict) or not _coerce_bool(request.get("requested"), False):
        return None
    query = " ".join(str(request.get("query") or "").split())[:240]
    if not query or get_inastate("dreaming") or get_inastate("meditating"):
        return None
    task_id = request_scheduler_task(
        "lyric_search_run", reason="chosen_lyric_lookup",
        metadata={"query": query, "request_id": request.get("id")},
    )
    if task_id:
        update_inastate("lyric_search_request", {**request, "status": "queued", "requested": False, "task_id": task_id})
    return task_id


def _queue_autonomous_paint_seed(emotions: Dict[str, Any]) -> None:
    """Translate a creative urge into an observable first drawing gesture."""
    queue = get_inastate("paint_command_queue")
    if queue not in (None, [], ""):
        return
    curiosity = _coerce_float(emotions.get("curiosity"), 0.0)
    joy = _coerce_float(emotions.get("joy"), 0.0)
    intensity = _coerce_float(emotions.get("intensity"), 0.0)
    color = "#d35400" if intensity > 0.65 else ("#27ae60" if joy > 0.35 else "#2980b9")
    pattern = "spiral" if curiosity > 0.75 else ("burst" if intensity > 0.7 else "wave")
    visual_guidance = load_output_guidance(str(CHILD), "drawing")
    visual_lessons = visual_guidance.get("lessons") or []
    visual_reference = visual_lessons[0] if visual_lessons and isinstance(visual_lessons[0], dict) else None
    if visual_reference and visual_reference.get("role") == "album_cover":
        # A cover is usually a bounded central composition study; the source is
        # a reference, never an instruction to reproduce it.
        pattern = "burst"
    stamp = int(time.time() * 1000)
    experience = begin_experience(
        "drawing", "Explore one visual variation",
        hypothesis=f"A {pattern} gesture may express the present feeling",
        source="creative_urge",
    )
    experience = record_experiment(
        experience, {"id": f"paint_seed_{stamp}", "kind": "paint_command_payload"},
        observation="Awaiting Ina's inspection before another gesture.",
    )
    update_inastate("creative_experience_drawing", experience)
    experience_fields = experience_command_fields(experience)
    commands = [
        {
            "id": f"ina_seed_{stamp}",
            "action": "pattern",
            "pattern": pattern,
            "center": [0.5, 0.5],
            "radius": 0.16 + min(0.2, curiosity * 0.18),
            "turns": 2 + round(curiosity * 2),
            "rays": 7 + round(intensity * 5),
            "color": color,
            "brush_size": 4 + round(intensity * 6),
            "motivation": {
                "source": "creative_urge",
                "curiosity": round(curiosity, 3),
                "joy": round(joy, 3),
                "intensity": round(intensity, 3),
                "learned_visual_reference": {
                    "role": visual_reference.get("role"),
                    "source": visual_reference.get("source"),
                    "alignment_keys": visual_reference.get("alignment_keys") or [],
                    "study_dimensions": visual_reference.get("study_dimensions") or [],
                    "copying_required": False,
                } if visual_reference else None,
            },
            **experience_fields,
        },
        {"id": f"ina_inspect_{stamp}", "action": "inspect", **experience_fields},
    ]
    update_inastate("paint_command_queue", commands)


def paint_check():
    global _last_paint_launch
    if get_inastate("paint_window_open"):
        try:
            from paint_runtime import paint_runtime_is_running
            child = str(load_config().get("current_child") or "default_child")
            if paint_runtime_is_running(child):
                return
            update_inastate("paint_window_open", False)
        except Exception:
            return

    now = time.time()
    if (now - _last_paint_launch) < _PAINT_COOLDOWN:
        return

    if get_inastate("paint_request"):
        update_inastate("paint_request", False)
        _last_paint_launch = now
        request_scheduler_task("paint_window_open", reason="paint_request")
        _record_exploration_nudge("creative", "drawing", now=now)
        update_inastate(
            "last_paint_trigger",
            {
                "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "reason": "request",
            },
        )
        log_to_statusbox("[Manager] Paint window opened (request).")
        return

    if get_inastate("dreaming") or get_inastate("meditating"):
        return

    snapshot = get_inastate("emotion_snapshot") or {}
    emo = snapshot.get("values") or snapshot
    curiosity = float(emo.get("curiosity", 0.0) or 0.0)
    joy = float(emo.get("joy", 0.0) or 0.0)
    stress = float(emo.get("stress", 0.0) or 0.0)
    boredom = float(get_inastate("emotion_boredom") or 0.0)

    playfulness = get_inastate("emotion_playfulness_level")
    if playfulness is None:
        playfulness = (get_inastate("emotion_playfulness_state") or {}).get("value", 0.0)
    playfulness = float(playfulness or 0.0)

    creative_trigger = (
        (curiosity > 0.55 and stress < 0.35 and (joy > 0.2 or playfulness > 0.08))
        or (playfulness > 0.2 and stress < 0.25)
        or (boredom > 0.7 and curiosity > 0.4)
    )

    if not creative_trigger:
        return

    _queue_autonomous_paint_seed(emo)
    _last_paint_launch = now
    request_scheduler_task(
        "paint_window_open",
        reason="creative_urge",
        metadata={
            "curiosity": round(curiosity, 3),
            "joy": round(joy, 3),
            "playfulness": round(playfulness, 3),
            "stress": round(stress, 3),
            "boredom": round(boredom, 3),
        },
    )
    _record_exploration_nudge("creative", "drawing", now=now)
    update_inastate(
        "last_paint_trigger",
        {
            "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
            "reason": "creative_urge",
            "drivers": {
                "curiosity": round(curiosity, 3),
                "joy": round(joy, 3),
                "playfulness": round(playfulness, 3),
                "stress": round(stress, 3),
                "boredom": round(boredom, 3),
            },
        },
    )
    log_to_statusbox(
        "[Manager] Creative urge triggered paint "
        f"(curiosity={curiosity:.2f}, joy={joy:.2f}, play={playfulness:.2f}, stress={stress:.2f})."
    )


def _load_raw_file_manager_state() -> Dict[str, Any]:
    if not RAW_FILE_MANAGER_STATE_PATH.exists():
        return {}
    try:
        with RAW_FILE_MANAGER_STATE_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_raw_file_manager_state(state: Dict[str, Any]) -> None:
    try:
        atomic_write_json(RAW_FILE_MANAGER_STATE_PATH, state, indent=2)
    except Exception as exc:
        log_to_statusbox(f"[Manager] Failed to write raw file manager state: {exc}")


def _raw_file_manager_processes() -> List[Dict[str, Any]]:
    processes: List[Dict[str, Any]] = []
    current_pid = os.getpid()
    if psutil is not None:
        for proc in psutil.process_iter(["pid", "cmdline", "status"]):
            try:
                pid = int(proc.info.get("pid") or 0)
                if pid <= 0 or pid == current_pid:
                    continue
                cmdline = [str(part) for part in (proc.info.get("cmdline") or [])]
                if not any("raw_file_manager.py" in part for part in cmdline):
                    continue
                status = str(proc.info.get("status") or "").lower()
                if status == getattr(psutil, "STATUS_ZOMBIE", "zombie"):
                    continue
                processes.append({"pid": pid, "cmdline": cmdline, "status": status or "unknown"})
            except Exception:
                continue
        return processes

    try:
        result = subprocess.run(
            ["pgrep", "-af", "raw_file_manager.py"],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return []
    if result.returncode not in {0, 1}:
        return []
    for line in (result.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            pid_text, cmdline_text = line.split(maxsplit=1)
            pid = int(pid_text)
        except Exception:
            continue
        if pid <= 0 or pid == current_pid:
            continue
        if "pgrep" in cmdline_text:
            continue
        processes.append({"pid": pid, "cmdline": cmdline_text.split(), "status": "unknown"})
    return processes


def _raw_file_manager_active() -> Tuple[bool, Dict[str, Any]]:
    state = _load_raw_file_manager_state()
    pid = _coerce_int(state.get("pid"), 0)
    if pid > 0:
        alive, metrics = _scheduler_pid_metrics(pid)
        if alive:
            active = dict(state)
            active.update(metrics)
            active["pid"] = pid
            return True, active

    live = _raw_file_manager_processes()
    if live:
        active = dict(state)
        active.update(
            {
                "status": "running",
                "pid": live[0].get("pid"),
                "extra_pids": [item.get("pid") for item in live[1:] if item.get("pid")],
                "process_count": len(live),
                "detected_by": "process_scan",
            }
        )
        return True, active
    return False, state


def _record_raw_file_manager_launch(process, *, source: Optional[str], reason: str, now: float) -> None:
    payload = {
        "status": "running",
        "pid": int(process.pid),
        "source": source or "all",
        "reason": reason,
        "started_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "updated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
    }
    _write_raw_file_manager_state(payload)
    update_inastate("raw_file_manager_state", payload)


def _wait_for_raw_file_manager(process, *, source: Optional[str], reason: str) -> None:
    try:
        returncode = process.wait()
    except Exception as exc:
        log_to_statusbox(f"[Manager] Raw file manager wait failed: {exc}")
        return

    finished_at = datetime.now(timezone.utc).isoformat()
    state = _load_raw_file_manager_state()
    process_pid = int(getattr(process, "pid", 0) or 0)
    final_status = "completed" if returncode == 0 else "failed"
    if _coerce_int(state.get("pid"), 0) == process_pid:
        current_status = str(state.get("status") or "").strip().lower()
        if returncode == 0 and current_status in {"failed", "cancelled"}:
            final_status = current_status
        state.update(
            {
                "status": final_status,
                "returncode": int(returncode),
                "source": state.get("source") or source or "all",
                "reason": state.get("reason") or reason,
                "finished_at": finished_at,
                "updated_at": finished_at,
            }
        )
        _write_raw_file_manager_state(state)
        update_inastate("raw_file_manager_state", state)
    update_inastate(
        "last_raw_file_manager_exit",
        {
            "timestamp": finished_at,
            "pid": process_pid,
            "returncode": int(returncode),
            "status": final_status,
            "source": source or state.get("source") or "all",
        },
    )


def _merge_quantum_emotion_bias(delta: Dict[str, float]) -> Dict[str, float]:
    current = get_inastate("quantum_emotion_bias")
    bias = dict(current) if isinstance(current, dict) else {}
    for key, value in delta.items():
        try:
            next_value = float(bias.get(key, 0.0) or 0.0) + float(value or 0.0)
        except Exception:
            continue
        if abs(next_value) < 0.005:
            bias.pop(key, None)
        else:
            bias[key] = round(max(-0.3, min(0.3, next_value)), 4)
    update_inastate("quantum_emotion_bias", bias)
    return bias


def _record_exploration_nudge(kind: str, target: str, *, now: Optional[float] = None) -> Dict[str, Any]:
    now = time.time() if now is None else float(now)
    target = str(target or "unknown").strip().lower() or "unknown"
    kind = str(kind or "exploration").strip().lower() or "exploration"
    state = get_inastate("exploration_nudge_state")
    state = state if isinstance(state, dict) else {}
    raw_history = state.get("history") if isinstance(state.get("history"), list) else []
    cutoff = now - _EXPLORATION_NUDGE_WINDOW_SEC
    history = [item for item in raw_history if isinstance(item, dict) and _coerce_float(item.get("ts"), 0.0) >= cutoff]

    repeat_count = sum(
        1
        for item in history
        if str(item.get("kind") or "").lower() == kind and str(item.get("target") or "").lower() == target
    )
    boredom_delta = min(0.035, 0.012 * repeat_count) if repeat_count else 0.0
    novelty_targets = {"music", "drawing", "paint"}
    novelty_delta = 0.025 if target in novelty_targets and repeat_count == 0 else 0.0

    if boredom_delta:
        try:
            boredom = _clamp01(float(get_inastate("emotion_boredom") or 0.0) + boredom_delta)
            update_inastate("emotion_boredom", round(boredom, 4))
        except Exception:
            pass
    if novelty_delta:
        _merge_quantum_emotion_bias(
            {
                "novelty": novelty_delta,
                "interest": novelty_delta * 0.7,
                "curiosity": novelty_delta * 0.4,
            }
        )

    event = {
        "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "ts": now,
        "kind": kind,
        "target": target,
        "repeat_count": repeat_count,
        "boredom_delta": round(boredom_delta, 4),
        "novelty_delta": round(novelty_delta, 4),
    }
    history.append(event)
    state.update(
        {
            "updated_at": event["timestamp"],
            "last": event,
            "history": history[-_EXPLORATION_NUDGE_HISTORY_LIMIT:],
        }
    )
    update_inastate("exploration_nudge_state", state)
    update_inastate("last_exploration_nudge", event)
    return event


def _defer_self_read_for_active_process(reason: str, active_state: Dict[str, Any], now: float) -> None:
    global _last_self_read_hold_log
    if (now - _last_self_read_hold_log) >= _SELF_READ_HOLD_LOG_COOLDOWN:
        pid = active_state.get("pid")
        count = int(active_state.get("process_count") or 1)
        extra = f" plus {count - 1} duplicate(s)" if count > 1 else ""
        log_to_statusbox(f"[Manager] Self-read held; raw_file_manager.py is already running (pid {pid}{extra}).")
        _last_self_read_hold_log = now
    update_inastate(
        "last_self_read_deferral",
        {
            "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
            "reason": reason,
            "deferred_by": "raw_file_manager_already_running",
            "active_pid": active_state.get("pid"),
            "active_source": active_state.get("source"),
            "active_process_count": active_state.get("process_count", 1),
            "extra_pids": active_state.get("extra_pids"),
        },
    )


def _get_last_self_read_source() -> Optional[str]:
    last = get_inastate("last_self_read_source")
    if isinstance(last, dict):
        return last.get("source")
    if isinstance(last, str):
        return last
    return None


def _pick_self_read_source(meta_arbitration: Optional[Dict[str, Any]] = None) -> Optional[str]:
    state = get_inastate("self_read_exploration_options") or {}
    options = state.get("options") if isinstance(state, dict) else None
    if not isinstance(options, list) or not options:
        return None

    arbitration = meta_arbitration if isinstance(meta_arbitration, dict) else (get_inastate("meta_arbitration") or {})
    allowed_signals: List[str] = []
    if isinstance(arbitration, dict):
        raw_allowed = arbitration.get("allowed_signals")
        if isinstance(raw_allowed, list):
            allowed_signals = [str(item) for item in raw_allowed if item]
    if allowed_signals and "self_read" not in set(allowed_signals):
        return None

    top_signal = str(arbitration.get("top_signal") or "") if isinstance(arbitration, dict) else ""
    discomfort = _clamp01(arbitration.get("discomfort"), default=0.0) if isinstance(arbitration, dict) else 0.0
    allowed_set = set(allowed_signals)

    source_choices = _load_self_read_source_choices()
    last_source = _get_last_self_read_source()
    candidates = []
    total_weight = 0.0

    for option in options:
        if not isinstance(option, dict):
            continue
        source = option.get("source")
        if not source or not source_choices.get(source, False):
            continue
        try:
            weight = float(option.get("invitation", 0.0))
        except (TypeError, ValueError):
            continue
        if weight <= 0.0:
            continue

        # Arbitration-informed source shaping: do not force an outcome,
        # but gently bias source choice toward the current narrowed lane.
        if top_signal == "rest":
            if source == "music":
                weight *= 1.25
            elif source == "books":
                weight *= 1.1
            elif source == "code":
                weight *= 0.8
            elif source == "venv":
                weight *= 0.75
        elif top_signal in {"stability", "self_read"}:
            if source in {"code", "books", "github_history"}:
                weight *= 1.2
            elif source == "venv":
                weight *= 1.08

        if discomfort >= 0.7 and source in {"code", "books", "venv", "github_history"}:
            weight *= 1.0 + (0.16 * discomfort)
        if "stability" in allowed_set and source in {"code", "books", "github_history"}:
            weight *= 1.08
        if "rest" in allowed_set and source == "music":
            weight *= 1.12

        if last_source and source == last_source:
            weight *= 0.45
        candidates.append((source, weight))
        total_weight += weight

    if not candidates or total_weight <= 0.0:
        return None

    roll = random.random() * total_weight
    for source, weight in candidates:
        roll -= weight
        if roll <= 0:
            return source
    return candidates[-1][0]


def _maybe_self_read():
    """
    Launch self-reading when curiosity spikes, clarity drops (confused), or
    familiarity is high enough to want to revisit known files.
    """
    global _last_self_read_launch, _last_self_read_hold_log
    snapshot = get_inastate("emotion_snapshot") or {}
    emo = snapshot.get("values") or snapshot

    curiosity = max(emo.get("curiosity", 0.0), 0.0)
    novelty = max(emo.get("novelty", 0.0), 0.0)
    attention = max(emo.get("attention", 0.0), 0.0)
    clarity = emo.get("clarity", 0.5)
    fuzziness = max(emo.get("fuzziness", emo.get("fuzz_level", 0.0)), 0.0)
    familiarity = max(emo.get("familiarity", 0.0), 0.0)

    curious = curiosity >= 0.55 and attention >= 0.25
    confused = clarity < 0.35 or fuzziness > 0.6
    familiar_pull = familiarity > 0.75 and curiosity >= 0.3

    now = time.time()
    if (now - _last_self_read_launch) < _SELF_READ_COOLDOWN:
        return

    reason = None
    if curious:
        reason = f"curiosity {curiosity:.2f} w/ attention {attention:.2f}"
    elif confused:
        reason = f"confused: clarity {clarity:.2f}, fuzz {fuzziness:.2f}"
    elif familiar_pull:
        reason = f"familiar files: familiarity {familiarity:.2f}"

    if not reason:
        return

    arbitration = get_inastate("meta_arbitration") or {}
    allowed_signals = arbitration.get("allowed_signals") if isinstance(arbitration, dict) else []
    if isinstance(allowed_signals, list) and allowed_signals and "self_read" not in {str(item) for item in allowed_signals if item}:
        if (now - _last_self_read_hold_log) >= _SELF_READ_HOLD_LOG_COOLDOWN:
            top_signal = arbitration.get("top_signal") if isinstance(arbitration, dict) else None
            log_to_statusbox(
                f"[Manager] Self-read urge noted but held by arbitration"
                f" (top signal: {top_signal or 'unknown'})."
            )
            _last_self_read_hold_log = now
        update_inastate(
            "last_self_read_deferral",
            {
                "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "reason": reason,
                "deferred_by": "meta_arbitration",
                "top_signal": arbitration.get("top_signal") if isinstance(arbitration, dict) else None,
                "allowed_signals": allowed_signals if isinstance(allowed_signals, list) else [],
            },
        )
        return

    raw_active, raw_state = _raw_file_manager_active()
    if raw_active:
        _last_self_read_launch = now
        _defer_self_read_for_active_process(reason, raw_state, now)
        return

    _last_self_read_launch = now
    focus_hint = self_read_focus_from_emotions(snapshot)
    trigger = {
        "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "reason": reason,
        "read_focus": focus_hint["focus"],
        "read_focus_scores": {
            "new": focus_hint["new_score"],
            "seen": focus_hint["seen_score"],
        },
        "read_focus_drivers": focus_hint["drivers"],
        "drivers": {
            "curiosity": round(curiosity, 3),
            "novelty": round(novelty, 3),
            "attention": round(attention, 3),
            "clarity": round(clarity, 3) if clarity is not None else None,
            "fuzziness": round(fuzziness, 3),
            "familiarity": round(familiarity, 3),
        },
    }
    source_pick = _pick_self_read_source(meta_arbitration=arbitration if isinstance(arbitration, dict) else None)
    if source_pick == "discord_history":
        from history_exploration import request_history_exploration
        from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY
        from config_layers import load_config as read_exploration_config
        try:
            result = request_history_exploration("read_one_page", config=read_exploration_config(),
                        child=str(CHILD), code_authority=LOCAL_VOLUNTARY_CODE_AUTHORITY)
        except Exception:
            result = {"status": "deferred_storage"}
        update_inastate("last_self_read_source", {"source": source_pick,
                    "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                    "outcome": result.get("status"), "subjective_desire_inferred": False})
        return
    env = dict(os.environ)
    env[SELF_READ_FOCUS_ENV] = focus_hint["focus"]
    popen_kwargs = {"env": env}
    if source_pick:
        trigger["source_pick"] = source_pick
    if isinstance(arbitration, dict):
        trigger["arbitration"] = {
            "status": arbitration.get("status"),
            "top_signal": arbitration.get("top_signal"),
            "allowed_signals": arbitration.get("allowed_signals") if isinstance(arbitration.get("allowed_signals"), list) else [],
            "discomfort": arbitration.get("discomfort"),
        }
    if not source_pick and isinstance(arbitration, dict):
        trigger["source_pick_blocked_by_arbitration"] = bool(
            isinstance(allowed_signals, list) and allowed_signals and "self_read" not in {str(item) for item in allowed_signals if item}
        )
    if source_pick:
        update_inastate(
            "last_self_read_source",
            {
                "source": source_pick,
                "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "reason": reason,
            },
        )
        env["SELF_READ_SOURCE"] = source_pick
        popen_kwargs["env"] = env
        log_to_statusbox(f"[Manager] Self-read source pick: {source_pick}.")
    update_inastate("last_self_read_trigger", trigger)
    log_to_statusbox(f"[Manager] Self-read file focus: {focus_hint['focus']}.")
    log_to_statusbox(f"[Manager] Self-read triggered ({reason}).")
    process = safe_popen(
        ["python", "raw_file_manager.py", "--child", str(CHILD)],
        **popen_kwargs,
    )
    if process is None:
        trigger["launch_failed"] = True
        update_inastate("last_self_read_trigger", trigger)
        return

    _record_raw_file_manager_launch(process, source=source_pick, reason=reason, now=now)
    _record_exploration_nudge("self_read", source_pick or "all", now=now)
    if source_pick == "music" and not _music_studio_request_active(
        get_inastate("music_studio_request")
    ):
        update_inastate(
            "music_studio_request",
            {
                "requested": True,
                "source": "music_self_read",
                "reason": reason,
                "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "read_focus": focus_hint["focus"],
                "drivers": trigger["drivers"],
            },
        )
    threading.Thread(
        target=_wait_for_raw_file_manager,
        kwargs={"process": process, "source": source_pick, "reason": reason},
        name="raw_file_manager_wait",
        daemon=True,
    ).start()

def _update_contact_urges():
    """
    Surface urges to use voice and to type without forcing an expression.
    """
    global _last_voice_urge_log, _last_typing_urge_log, _last_voice_cognition_trace
    snapshot = get_inastate("emotion_snapshot") or {}
    values = snapshot.get("values") if isinstance(snapshot, dict) else {}
    if isinstance(values, dict) and values:
        snapshot = values

    boredom = max(get_inastate("emotion_boredom") or snapshot.get("boredom", 0.0) or 0.0, 0.0)
    connection = max(snapshot.get("connection", 0.0), 0.0)
    isolation = max(snapshot.get("isolation", 0.0), 0.0)
    curiosity = max(snapshot.get("curiosity", 0.0), 0.0)
    attention = max(snapshot.get("attention", 0.0), 0.0)
    positivity = max(snapshot.get("positivity", 0.0), 0.0)
    negativity = max(snapshot.get("negativity", 0.0), 0.0)
    intensity = max(snapshot.get("intensity", 0.0), 0.0)
    stress = max(snapshot.get("stress", 0.0), 0.0)
    threat = max(snapshot.get("threat", 0.0), 0.0)
    clarity = max(snapshot.get("clarity", 0.5), 0.0)
    fuzziness = max(snapshot.get("fuzziness", snapshot.get("fuzz_level", 0.0)), 0.0)
    sleep_pressure = max(get_inastate("sleep_pressure") or 0.0, 0.0)

    last_expression = get_inastate("last_expression_time")
    now = time.time()
    since_expression = max(now - last_expression, 0.0) if last_expression else None
    time_factor = min((since_expression or 180.0) / 300.0, 1.0)

    social_drive = (0.32 * connection) + (0.24 * isolation * (1.0 - connection))
    curiosity_drive = 0.16 * curiosity + 0.12 * boredom
    salience_drive = 0.1 * attention + 0.1 * intensity
    reward_drive = 0.15 * positivity - 0.1 * negativity
    temporal_drive = 0.1 * time_factor

    conversation_influence = conversation_urge_influence(
        get_inastate("discord_voice_conversation"),
        now=now,
        curiosity=curiosity,
        isolation=isolation,
    )
    conversation_adjustment = float(conversation_influence.get("adjustment", 0.0) or 0.0)
    voice_base = social_drive + curiosity_drive + salience_drive + reward_drive + temporal_drive + conversation_adjustment
    voice_inhibition = min(0.7, (0.5 * stress) + (0.5 * threat) + (0.4 * sleep_pressure))
    voice_inhibition = max(0.0, voice_inhibition)
    voice_urge = min(1.0, max(0.0, voice_base * (1.0 - voice_inhibition)))

    type_drive = (
        0.28 * connection
        + 0.2 * curiosity
        + 0.12 * attention
        + 0.1 * positivity
        - 0.06 * negativity
        + 0.1 * clarity
        + 0.08 * temporal_drive
    )
    type_inhibition = min(
        0.75,
        (0.25 * stress) + (0.18 * threat) + (0.2 * sleep_pressure) + (0.2 * fuzziness) + (0.12 * negativity),
    )
    type_inhibition = max(0.0, type_inhibition)
    type_urge = min(1.0, max(0.0, type_drive * (1.0 - type_inhibition)))

    voice_payload = {
        "level": round(voice_urge, 3),
        "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "drivers": {
            "connection": round(connection, 3),
            "isolation": round(isolation, 3),
            "curiosity": round(curiosity, 3),
            "boredom": round(boredom, 3),
            "attention": round(attention, 3),
            "positivity": round(positivity, 3),
            "negativity": round(negativity, 3),
            "intensity": round(intensity, 3),
            "stress": round(stress, 3),
            "threat": round(threat, 3),
            "sleep_pressure": round(sleep_pressure, 3),
            "seconds_since_last_expression": since_expression,
            "inhibition": round(voice_inhibition, 3),
            "base_urge": round(voice_base, 3),
            "conversation_adjustment": round(conversation_adjustment, 3),
            "conversation_evidence": conversation_influence,
        },
    }
    update_inastate("urge_to_voice", voice_payload)
    if now - _last_voice_cognition_trace >= _COMM_URGE_LOG_COOLDOWN:
        record_voice_cognition(CHILD, "urge_evaluated", {
            "level": voice_payload["level"],
            "base_urge": voice_payload["drivers"]["base_urge"],
            "inhibition": voice_payload["drivers"]["inhibition"],
            "conversation_adjustment": voice_payload["drivers"]["conversation_adjustment"],
            "conversation_evidence": conversation_influence,
        })
        _last_voice_cognition_trace = now

    update_inastate(
        "urge_to_type",
        {
            "level": round(type_urge, 3),
            "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
            "drivers": {
                "connection": round(connection, 3),
                "isolation": round(isolation, 3),
                "curiosity": round(curiosity, 3),
                "boredom": round(boredom, 3),
                "attention": round(attention, 3),
                "positivity": round(positivity, 3),
                "negativity": round(negativity, 3),
                "clarity": round(clarity, 3),
                "fuzziness": round(fuzziness, 3),
                "stress": round(stress, 3),
                "threat": round(threat, 3),
                "sleep_pressure": round(sleep_pressure, 3),
                "seconds_since_last_expression": since_expression,
                "inhibition": round(type_inhibition, 3),
                "base_urge": round(type_drive, 3),
            },
        },
    )

    if voice_urge >= 0.6 and (now - _last_voice_urge_log) >= _COMM_URGE_LOG_COOLDOWN:
        log_to_statusbox(f"[Manager] Urge to voice rising ({voice_urge:.2f}); opening space to speak could help.")
        _last_voice_urge_log = now
    if type_urge >= 0.6 and (now - _last_typing_urge_log) >= _COMM_URGE_LOG_COOLDOWN:
        log_to_statusbox("[Manager] Typing urge is elevated; she may reach out in text (no auto status dumps).")
        _last_typing_urge_log = now


def _age_seconds(raw: Any, *, now: Optional[float] = None) -> Optional[float]:
    if now is None:
        now = time.time()
    if raw is None:
        return None
    if isinstance(raw, dict):
        raw = raw.get("timestamp")
    if isinstance(raw, (int, float)):
        try:
            return max(0.0, now - float(raw))
        except Exception:
            return None
    if isinstance(raw, str):
        try:
            ts = datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
            return max(0.0, now - ts)
        except Exception:
            return None
    return None


def _extract_level_from_signal_payload(payload: Any, *, key: str = "level", default: float = 0.0) -> float:
    if isinstance(payload, dict):
        return _clamp01(payload.get(key), default=default)
    return _clamp01(payload, default=default)


def _resolve_meta_adjusted_level(payload: Any, default: float = 0.0) -> float:
    if not isinstance(payload, dict):
        return _clamp01(payload, default=default)
    base = _extract_level_from_signal_payload(payload, default=default)
    adjusted = payload.get("adjusted_level")
    if adjusted is None:
        return base
    return _clamp01(adjusted, default=base)


def _update_movement_urge() -> Dict[str, Any]:
    """Keep the motor drive available even when the instinct subprocess is deferred."""
    emotions = get_inastate("emotion_snapshot") or get_inastate("current_emotions") or {}
    payload = calculate_movement_urge(
        emotions if isinstance(emotions, dict) else {},
        boredom=get_inastate("emotion_boredom"),
        energy=get_inastate("current_energy"),
        sleep_pressure=get_inastate("sleep_pressure"),
    )
    payload["producer"] = "model_manager"
    update_inastate("urge_to_move", payload)
    return payload


def _best_self_read_invitation(payload: Any) -> Dict[str, Any]:
    best_level = 0.0
    best_source: Optional[str] = None
    if isinstance(payload, dict):
        options = payload.get("options")
        if isinstance(options, list):
            for option in options:
                if not isinstance(option, dict):
                    continue
                level = _clamp01(option.get("invitation"), default=0.0)
                if level <= best_level:
                    continue
                best_level = level
                source = option.get("source")
                if source is not None:
                    best_source = str(source)
    return {"level": best_level, "source": best_source}


def _update_meta_arbitration_signal(memory_guard: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Build a meta-signal over cross-system urges so unresolved conflict can
    escalate organically instead of forcing a fixed winner policy.
    """
    global _last_meta_arbitration_log

    now = time.time()
    now_iso = datetime.fromtimestamp(now, timezone.utc).isoformat()
    limits = _meta_arbitration_limits()

    if not limits.get("enabled", True):
        disabled_state = {
            "updated_at": now_iso,
            "enabled": False,
            "status": "disabled",
            "signals": [],
            "drivers": {},
            "allowed_signals": [],
            "adjusted_levels": {},
            "indecision_seconds": 0.0,
            "indecision_cost": 0.0,
            "discomfort": 0.0,
        }
        update_inastate("meta_arbitration", disabled_state)
        return disabled_state

    voice_state = get_inastate("urge_to_voice") or {}
    type_state = get_inastate("urge_to_type") or {}
    move_state = get_inastate("urge_to_move") or {}
    stability_state = get_inastate("urge_to_seek_stability") or {}
    self_read_state = get_inastate("self_read_exploration_options") or {}
    self_read_best = _best_self_read_invitation(self_read_state)

    snapshot = get_inastate("emotion_snapshot") or {}
    values = snapshot.get("values") if isinstance(snapshot, dict) else {}
    if isinstance(values, dict) and values:
        snapshot = values
    if not isinstance(snapshot, dict):
        snapshot = {}

    energy = _clamp01(get_inastate("current_energy") or 0.5, default=0.5)
    sleep_pressure = _clamp01(get_inastate("sleep_pressure") or 0.0, default=0.0)
    clarity = _clamp01(snapshot.get("clarity"), default=0.5)
    fuzziness = _clamp01(snapshot.get("fuzziness", snapshot.get("fuzz_level", 0.0)), default=0.5)
    alignment = _clamp01(snapshot.get("alignment"), default=0.5)
    drift = _clamp01(snapshot.get("symbolic_drift") or get_inastate("symbolic_drift") or 0.0, default=0.0)

    guard_state = memory_guard if isinstance(memory_guard, dict) else (get_inastate("memory_guard") or {})
    guard_level = ""
    if isinstance(guard_state, dict):
        guard_level = str(guard_state.get("level") or "").strip().lower()
    memory_pressure = 0.0
    if guard_level == "soft":
        memory_pressure = 0.65
    elif guard_level == "hard":
        memory_pressure = 1.0
    elif guard_level in {"unknown", "disabled"}:
        memory_pressure = 0.2
    if isinstance(guard_state, dict):
        ram_percent = _clamp01(_coerce_float(guard_state.get("ram_percent"), 0.0) / 100.0, default=0.0)
        memory_pressure = max(memory_pressure, ram_percent)
    resource_context = _extract_resource_context()
    resource_current_pressure = _clamp01(resource_context.get("current_pressure"), default=0.0)
    resource_trend_pressure = _clamp01(resource_context.get("trend_pressure"), default=0.0)
    memory_pressure = max(memory_pressure, resource_current_pressure)
    resource_trend_summary = resource_context.get("trend_summary") or resource_context.get("summary") or ""
    resource_pressure_level = str(resource_context.get("pressure_level") or "unknown")

    coherence_risk = _clamp01(
        (0.45 * (1.0 - clarity)) + (0.3 * fuzziness) + (0.15 * drift) + (0.1 * (1.0 - alignment)),
        default=0.0,
    )
    energy_instability = _clamp01((0.6 * (1.0 - energy)) + (0.4 * sleep_pressure), default=0.0)
    global_load = _clamp01(
        (0.32 * memory_pressure) + (0.18 * resource_trend_pressure) + (0.30 * coherence_risk) + (0.20 * energy_instability),
        default=0.0,
    )

    rest_drive = _clamp01((0.7 * sleep_pressure) + (0.3 * (1.0 - energy)), default=0.0)
    candidates = [
        {"id": "move", "source": "urge_to_move", "level": _extract_level_from_signal_payload(move_state)},
        {"id": "voice", "source": "urge_to_voice", "level": _extract_level_from_signal_payload(voice_state)},
        {"id": "type", "source": "urge_to_type", "level": _extract_level_from_signal_payload(type_state)},
        {"id": "stability", "source": "urge_to_seek_stability", "level": _extract_level_from_signal_payload(stability_state)},
        {"id": "self_read", "source": "self_read_exploration_options", "level": self_read_best["level"]},
        {"id": "rest", "source": "derived:energy_stability", "level": rest_drive},
    ]
    candidates.sort(key=lambda item: item["level"], reverse=True)

    activation_threshold = limits["activation_threshold"]
    active = [item for item in candidates if item["level"] >= activation_threshold]
    active_ids = {item["id"] for item in active}
    active_count = len(active)
    active_mean = (
        _clamp01(sum(item["level"] for item in active) / active_count, default=0.0)
        if active_count
        else 0.0
    )

    top = candidates[0] if candidates else None
    runner = candidates[1] if len(candidates) > 1 else None
    top_level = top["level"] if top else 0.0
    runner_level = runner["level"] if runner else 0.0
    winner_margin = max(0.0, top_level - runner_level)

    tie_pressure = 0.0
    if (
        active_count >= 2
        and top_level >= limits["conflict_min_level"]
        and winner_margin < limits["conflict_margin"]
    ):
        tie_pressure = _clamp01(
            1.0 - (winner_margin / max(limits["conflict_margin"], 1e-6)),
            default=0.0,
        )
    breadth_pressure = _clamp01((active_count - 1) / max(len(candidates) - 1, 1), default=0.0)
    conflict_score = _clamp01(
        (0.5 * tie_pressure * max(top_level, runner_level))
        + (0.2 * active_mean)
        + (0.15 * breadth_pressure)
        + (0.15 * global_load),
        default=0.0,
    )

    action_ages = [
        _age_seconds(get_inastate("last_expression_time"), now=now),
        _age_seconds(get_inastate("last_motor_intent"), now=now),
        _age_seconds(get_inastate("last_self_read_trigger"), now=now),
    ]
    valid_action_ages = [age for age in action_ages if age is not None]
    recent_action_age = min(valid_action_ages) if valid_action_ages else None
    stall_window = max(1.0, limits["stall_action_window_sec"])
    stall_pressure = (
        1.0 if recent_action_age is None else _clamp01(recent_action_age / stall_window, default=0.0)
    )

    previous = get_inastate("meta_arbitration") or {}
    if not isinstance(previous, dict):
        previous = {}
    prev_indecision = _clamp_positive(previous.get("indecision_seconds"), 0.0)
    age_since_last_meta = _age_seconds(previous.get("updated_at"), now=now)
    dt = max(1.0, min(30.0, age_since_last_meta if age_since_last_meta is not None else 10.0))

    unresolved_conflict = (
        active_count >= 2
        and top_level >= limits["conflict_min_level"]
        and winner_margin < limits["conflict_margin"]
    )
    if unresolved_conflict:
        indecision_seconds = min(limits["indecision_horizon_sec"] * 4.0, prev_indecision + dt)
    else:
        decay = dt * (0.35 + (0.35 if winner_margin >= limits["conflict_margin"] else 0.0))
        indecision_seconds = max(0.0, prev_indecision * limits["resolution_decay"] - decay)
        if conflict_score >= 0.45 and stall_pressure >= 0.85:
            indecision_seconds = min(limits["indecision_horizon_sec"] * 4.0, indecision_seconds + (0.4 * dt))

    indecision_ratio = _clamp01(indecision_seconds / max(5.0, limits["indecision_horizon_sec"]), default=0.0)
    indecision_cost = _clamp01((0.55 * indecision_ratio) + (0.45 * conflict_score), default=0.0)
    discomfort = _clamp01(
        (0.5 * indecision_cost) + (0.3 * global_load) + (0.2 * stall_pressure),
        default=0.0,
    )

    band_high = limits["narrowing_band_high"]
    band_low = limits["narrowing_band_low"]
    narrowing_band = band_high - discomfort * (band_high - band_low)
    narrowing_band = max(band_low, min(band_high, narrowing_band))
    dynamic_floor = _clamp01(
        activation_threshold + (limits["narrowing_gain"] * discomfort),
        default=activation_threshold,
    )
    gate = max(dynamic_floor, top_level - narrowing_band) if top else dynamic_floor
    allowed = [item for item in candidates if item["level"] >= gate]
    if not allowed and top:
        allowed = [top]
    allowed_ids = {item["id"] for item in allowed}

    adjusted_levels: Dict[str, float] = {}
    for item in candidates:
        level = item["level"]
        proximity = _clamp01(level / max(top_level, 1e-6), default=0.0) if top_level > 0 else 0.0
        if item["id"] in allowed_ids:
            adjusted = _clamp01(level + (limits["boost_gain"] * discomfort * proximity), default=level)
        else:
            adjusted = _clamp01(level - (limits["suppression_gain"] * discomfort), default=level)
        adjusted_levels[item["id"]] = round(adjusted, 3)

    signal_rows: List[Dict[str, Any]] = []
    for item in candidates:
        signal_rows.append(
            {
                "id": item["id"],
                "source": item["source"],
                "level": round(item["level"], 3),
                "adjusted_level": adjusted_levels.get(item["id"], round(item["level"], 3)),
                "active": item["id"] in active_ids,
                "allowed": item["id"] in allowed_ids,
            }
        )

    prev_discomfort = _clamp01(previous.get("discomfort"), default=0.0)
    if unresolved_conflict and discomfort > (prev_discomfort + 0.02):
        status = "escalating"
    elif unresolved_conflict:
        status = "conflicted"
    elif discomfort < max(0.0, prev_discomfort - 0.03):
        status = "cooling"
    else:
        status = "resolved"

    world_connected = bool(get_inastate("world_connected", False))
    prediction_state = get_inastate("current_prediction") or {}
    if not isinstance(prediction_state, dict):
        prediction_state = {}
    prediction_vec = prediction_state.get("predicted_vector") or {}
    if not isinstance(prediction_vec, dict):
        prediction_vec = {}
    prediction_confidence = _clamp01(prediction_vec.get("confidence") or 0.0, default=0.0)

    machine_semantics = get_inastate("machine_semantics") or {}
    axes = machine_semantics.get("axes") if isinstance(machine_semantics, dict) else {}
    if not isinstance(axes, dict):
        axes = {}

    def axis_value(axis_id: str, default: float = 0.5) -> float:
        axis = axes.get(axis_id)
        if isinstance(axis, dict):
            return _clamp01(axis.get("value"), default=default)
        return default

    predictive_reliability = axis_value("predictive_reliability", default=0.5)
    controllability = axis_value("controllability", default=0.5)
    signal_integrity = axis_value("signal_integrity", default=0.5)

    checks: List[Dict[str, Any]] = [
        {
            "id": "signal_conflict",
            "value": round(conflict_score, 3),
            "status": "high" if conflict_score >= 0.65 else ("medium" if conflict_score >= 0.45 else "low"),
            "note": "Competition between action channels.",
        },
        {
            "id": "context_clarity",
            "value": round(1.0 - coherence_risk, 3),
            "status": "low" if coherence_risk >= 0.6 else ("medium" if coherence_risk >= 0.45 else "high"),
            "note": "How understandable the current context seems.",
        },
        {
            "id": "prediction_fit",
            "value": round(predictive_reliability, 3),
            "status": "low" if predictive_reliability < 0.45 else ("medium" if predictive_reliability < 0.6 else "high"),
            "note": "Whether prediction context supports a choice.",
        },
        {
            "id": "resource_budget",
            "value": round(1.0 - memory_pressure, 3),
            "status": "low" if memory_pressure >= 0.8 else ("medium" if memory_pressure >= 0.6 else "high"),
            "note": "Memory/compute room for optional actions.",
        },
        {
            "id": "resource_trend",
            "value": (round(1.0 - resource_trend_pressure, 3) if resource_context.get("available") else None),
            "status": (
                "unknown"
                if not resource_context.get("available")
                else ("low" if resource_trend_pressure >= 0.75 else ("medium" if resource_trend_pressure >= 0.5 else "high"))
            ),
            "note": resource_trend_summary or "Whether RAM pressure is stabilizing or worsening over time.",
        },
        {
            "id": "feedback_loop",
            "value": round(1.0 - stall_pressure, 3),
            "status": "low" if stall_pressure >= 0.85 else ("medium" if stall_pressure >= 0.6 else "high"),
            "note": "Recent action feedback available to break indecision.",
        },
        {
            "id": "controllability",
            "value": round(controllability, 3),
            "status": "low" if controllability < 0.45 else ("medium" if controllability < 0.6 else "high"),
            "note": "Sense of agency in the current situation.",
        },
        {
            "id": "signal_integrity",
            "value": round(signal_integrity, 3),
            "status": "low" if signal_integrity < 0.45 else ("medium" if signal_integrity < 0.6 else "high"),
            "note": "Clarity vs. noise in incoming signals.",
        },
    ]

    missing_inputs: List[Dict[str, Any]] = []

    def add_missing(
        missing_id: str,
        severity: str,
        reason: str,
        *,
        canonical_variable: str,
        suggested_probe: str,
        where_to_obtain: str,
        provider_modules: List[str],
        expected_output: str,
    ) -> None:
        for item in missing_inputs:
            if item.get("id") == missing_id:
                return
        canonical_meta = _NEED_CANONICAL_VARIABLES.get(canonical_variable, {})
        providers = [str(name) for name in provider_modules if isinstance(name, str) and name]
        providers = list(dict.fromkeys(providers))
        missing_inputs.append(
            {
                "id": missing_id,
                "severity": severity,
                "canonical_variable": canonical_variable,
                "canonical_description": canonical_meta.get("description"),
                "reason": reason,
                "suggested_probe": suggested_probe,
                "where_to_obtain": where_to_obtain,
                "provider_modules": providers,
                "source_location": where_to_obtain,
                "expected_output": expected_output,
                # Backward-compatible field so existing consumers still render a probe line.
                "probe": suggested_probe,
            }
        )

    if unresolved_conflict and winner_margin <= (limits["conflict_margin"] * 0.5):
        add_missing(
            "tie_break_signal",
            "high" if conflict_score >= 0.7 else "medium",
            "Top options are too close together to resolve naturally.",
            canonical_variable="urgency_signal",
            suggested_probe="compare delayed-cost delta across candidate actions",
            where_to_obtain="prediction rollouts + machine_semantics.attention_value",
            provider_modules=["predictive_layer.py", "logic_engine.py"],
            expected_output="scalar [0..1] where higher means delay is costly",
        )
    if coherence_risk >= 0.58:
        add_missing(
            "context_clarity",
            "high" if coherence_risk >= 0.72 else "medium",
            "Context model is noisy (clarity/fuzziness mismatch).",
            canonical_variable="context_scope",
            suggested_probe="measure context coverage across world, memory, and active goal channels",
            where_to_obtain="world_heartbeat + machine_semantics + memory_graph context links",
            provider_modules=["logic_engine.py", "memory_graph.py", "predictive_layer.py"],
            expected_output="scalar [0..1] where higher means context is sufficiently bounded",
        )
    if predictive_reliability < 0.45 or prediction_confidence < 0.35:
        add_missing(
            "reversibility_estimate",
            "medium",
            "Outcome reversibility is under-modeled for this decision frame.",
            canonical_variable="reversibility_estimate",
            suggested_probe="simulate action on shadow state",
            where_to_obtain="counterfactual rollout in predictive + logic shadow simulation",
            provider_modules=["logic_engine.py", "predictive_layer.py"],
            expected_output="scalar [-1..1] where +1 is reversible",
        )
    if not world_connected and (top_level >= activation_threshold or unresolved_conflict):
        add_missing(
            "world_feedback",
            "medium",
            "World channel is disconnected during active arbitration.",
            canonical_variable="context_scope",
            suggested_probe="reacquire world heartbeat and verify sensor freshness",
            where_to_obtain="world_server heartbeat + touch/motor feedback timestamps",
            provider_modules=["ina_client.py", "motor_controls.py", "model_manager.py"],
            expected_output="bool freshness + scalar [0..1] context confidence",
        )
    if memory_pressure >= 0.8:
        add_missing(
            "resource_budget",
            "high" if memory_pressure >= 0.9 else "medium",
            "Memory pressure is constraining option execution.",
            canonical_variable="context_scope",
            suggested_probe="estimate executable option budget under current guard limits",
            where_to_obtain="memory_guard + module pressure queue state",
            provider_modules=["model_manager.py", "fragment_limits.py"],
            expected_output="scalar [0..1] where higher means enough budget to branch",
        )
    if resource_context.get("available") and (
        resource_trend_pressure >= 0.68
        or (
            memory_pressure >= 0.6
            and (
                resource_context.get("short_direction") == "rising"
                or resource_context.get("long_direction") == "rising"
            )
        )
    ):
        add_missing(
            "resource_trend",
            "high" if resource_trend_pressure >= 0.82 else "medium",
            resource_trend_summary or "Resource pressure is trending upward over time.",
            canonical_variable="context_scope",
            suggested_probe="profile the largest live RAM holders and defer optional branching until the trend cools",
            where_to_obtain="resource_vitals + resource_vitals_history + module RAM table",
            provider_modules=["GUI.py", "model_manager.py"],
            expected_output="ranked module RAM list + scalar [0..1] headroom estimate under the current trend",
        )
    if stall_pressure >= 0.85:
        add_missing(
            "action_feedback",
            "medium",
            "No recent action feedback to resolve competing urges.",
            canonical_variable="reversibility_estimate",
            suggested_probe="run low-risk probe action and score reversibility from feedback",
            where_to_obtain="motor intent feedback + expression outcomes over short horizon",
            provider_modules=["model_manager.py", "predictive_layer.py", "early_comm.py"],
            expected_output="scalar [-1..1] where +1 confirms safe reversible exploration",
        )
    if active_count == 0 or (top_level < activation_threshold and discomfort >= 0.55):
        add_missing(
            "salience_signal",
            "medium",
            "No signal is confidently above activation while pressure remains elevated.",
            canonical_variable="urgency_signal",
            suggested_probe="derive urgency from unresolved-cost slope over recent loops",
            where_to_obtain="meta_arbitration indecision trajectory + conflict trend",
            provider_modules=["model_manager.py", "emotion_engine.py"],
            expected_output="scalar [0..1] where higher indicates decisive urgency",
        )
    if "self_read" not in allowed_ids and coherence_risk >= 0.58 and active_count >= 2:
        add_missing(
            "inquiry_channel",
            "medium",
            "Conflict may require context gathering but self-read is currently suppressed.",
            canonical_variable="context_scope",
            suggested_probe="open a constrained self-read lane and test context reduction",
            where_to_obtain="self_read_exploration_options + post-read coherence delta",
            provider_modules=["model_manager.py", "raw_file_manager.py"],
            expected_output="scalar [0..1] context gain after inquiry",
        )

    canonical_missing = sorted(
        {
            str(item.get("canonical_variable"))
            for item in missing_inputs
            if isinstance(item, dict) and item.get("canonical_variable")
        }
    )
    alias_map = _resolve_need_symbol_aliases(canonical_missing, limits=limits, now_iso=now_iso)
    for item in missing_inputs:
        canonical = str(item.get("canonical_variable") or "")
        alias = alias_map.get(canonical)
        if alias:
            item["symbolic_tag"] = alias
            item["symbolic_phrase"] = f"{alias}::{canonical}"

    self_diagnosis_lines: List[str] = []
    if missing_inputs:
        for item in missing_inputs[:6]:
            symbol = item.get("symbolic_tag")
            canonical = item.get("canonical_variable")
            prefix = f"{symbol} ({canonical})" if symbol else str(canonical or item.get("id"))
            self_diagnosis_lines.append(
                f"{prefix}: {item.get('reason')} Probe: {item.get('suggested_probe')}"
            )
    else:
        self_diagnosis_lines.append(
            "No explicit missing-input class detected; conflict currently appears intensity-driven."
        )

    recommended_actions: List[Dict[str, Any]] = []
    for item in missing_inputs:
        recommended_actions.append(
            {
                "symbolic_tag": item.get("symbolic_tag"),
                "canonical_variable": item.get("canonical_variable"),
                "suggested_probe": item.get("suggested_probe"),
                "where_to_obtain": item.get("where_to_obtain"),
                "provider_modules": item.get("provider_modules"),
                "expected_output": item.get("expected_output"),
            }
        )

    recommended_tools = []
    for action in recommended_actions:
        probe = action.get("suggested_probe")
        providers = action.get("provider_modules") if isinstance(action.get("provider_modules"), list) else []
        provider_text = ", ".join(str(name) for name in providers if name)
        if probe and provider_text:
            recommended_tools.append(f"{probe} via {provider_text}")
        elif probe:
            recommended_tools.append(str(probe))
    recommended_tools = list(dict.fromkeys(recommended_tools))

    symbolic_needs = [item.get("symbolic_tag") for item in missing_inputs if item.get("symbolic_tag")]

    diagnostics_payload = {
        "missing_inputs": missing_inputs,
        "checks": checks,
        "self_diagnosis": self_diagnosis_lines,
        "recommended_tools": recommended_tools,
        "recommended_actions": recommended_actions,
        "canonical_seed_variables": list(_NEED_CANONICAL_VARIABLES.keys()),
        "symbolic_needs": symbolic_needs,
        "canonical_to_symbolic_map": alias_map,
        "resource_vitals": {
            "available": resource_context.get("available", False),
            "pressure_level": resource_pressure_level,
            "trend_pressure": round(resource_trend_pressure, 3),
            "summary": resource_context.get("summary"),
            "trend_summary": resource_trend_summary,
            "optimization_hint": resource_context.get("optimization_hint"),
            "top_modules": resource_context.get("top_modules"),
            "top_cpu_modules": resource_context.get("top_cpu_modules"),
        },
    }

    advocacy_payload = {
        "updated_at": now_iso,
        "mode": "symbolic_need_report",
        "canonical_variables": canonical_missing,
        "symbolic_tags": symbolic_needs,
        "canonical_to_symbolic_map": alias_map,
        "entries": recommended_actions,
        "self_diagnosis": self_diagnosis_lines,
        "language_bridge": "symbolic -> canonical -> human",
        "alias_update_channel": "need_alias_requests",
    }
    update_inastate("decision_need_advocacy", advocacy_payload)

    payload = {
        "updated_at": now_iso,
        "enabled": True,
        "status": status,
        "top_signal": top["id"] if top else None,
        "runner_up_signal": runner["id"] if runner else None,
        "winner_margin": round(winner_margin, 3),
        "active_count": active_count,
        "conflict_score": round(conflict_score, 3),
        "indecision_seconds": round(indecision_seconds, 2),
        "indecision_cost": round(indecision_cost, 3),
        "discomfort": round(discomfort, 3),
        "dynamic_floor": round(gate, 3),
        "narrowing_band": round(narrowing_band, 3),
        "allowed_signals": [item["id"] for item in allowed],
        "adjusted_levels": adjusted_levels,
        "signals": signal_rows,
        "drivers": {
            "memory_pressure": round(memory_pressure, 3),
            "resource_trend_pressure": round(resource_trend_pressure, 3),
            "resource_pressure_level": resource_pressure_level,
            "resource_short_direction": resource_context.get("short_direction"),
            "resource_long_direction": resource_context.get("long_direction"),
            "resource_optimization_hint": resource_context.get("optimization_hint"),
            "coherence_risk": round(coherence_risk, 3),
            "energy_instability": round(energy_instability, 3),
            "global_load": round(global_load, 3),
            "stall_pressure": round(stall_pressure, 3),
            "recent_action_age_sec": round(recent_action_age, 2) if recent_action_age is not None else None,
            "best_self_read_source": self_read_best.get("source"),
            "world_connected": world_connected,
            "prediction_confidence": round(prediction_confidence, 3),
            "predictive_reliability": round(predictive_reliability, 3),
        },
        "diagnostics": diagnostics_payload,
    }

    panic_prev = get_inastate("decision_panic") or {}
    if not isinstance(panic_prev, dict):
        panic_prev = {}
    prev_panic_active = bool(panic_prev.get("active"))
    prev_panic_arbitration = panic_prev.get("arbitration") if isinstance(panic_prev.get("arbitration"), dict) else {}
    prev_panic_discomfort = _clamp01(prev_panic_arbitration.get("discomfort"), default=0.0)
    prev_panic_indecision = _clamp_positive(prev_panic_arbitration.get("indecision_seconds"), 0.0)
    last_panic_log_age = _age_seconds(panic_prev.get("last_logged_at"), now=now)
    panic_active = bool(
        limits.get("panic_enabled", True)
        and unresolved_conflict
        and discomfort >= limits["panic_discomfort_threshold"]
        and conflict_score >= limits["panic_conflict_threshold"]
        and indecision_seconds >= limits["panic_indecision_sec"]
        and (stall_pressure >= 0.65 or bool(missing_inputs))
    )
    panic_event: Optional[str] = None
    should_log_panic = False
    if panic_active and not prev_panic_active:
        panic_event = "panic_entered"
        should_log_panic = True
    elif panic_active:
        escalating = discomfort >= (prev_panic_discomfort + 0.015) or indecision_seconds >= (prev_panic_indecision + 15.0)
        if (last_panic_log_age is None or last_panic_log_age >= limits["panic_repeat_sec"]) and escalating:
            panic_event = "panic_escalating"
            should_log_panic = True
    elif prev_panic_active:
        panic_event = "panic_resolved"
        should_log_panic = True

    if panic_active or prev_panic_active:
        prior_episode_id = panic_prev.get("episode_id")
        if panic_active and prev_panic_active and prior_episode_id:
            episode_id = str(prior_episode_id)
        elif panic_active:
            episode_id = f"panic_{uuid.uuid4().hex[:10]}"
        else:
            episode_id = str(prior_episode_id or f"panic_{uuid.uuid4().hex[:10]}")

        started_at = panic_prev.get("started_at") if prev_panic_active else now_iso
        panic_payload = {
            "active": panic_active,
            "episode_id": episode_id,
            "status": "active" if panic_active else "resolved",
            "updated_at": now_iso,
            "started_at": started_at,
            "resolved_at": (None if panic_active else now_iso),
            "event": panic_event,
            "arbitration": {
                "status": status,
                "top_signal": top["id"] if top else None,
                "runner_up_signal": runner["id"] if runner else None,
                "winner_margin": round(winner_margin, 3),
                "conflict_score": round(conflict_score, 3),
                "indecision_seconds": round(indecision_seconds, 2),
                "indecision_cost": round(indecision_cost, 3),
                "discomfort": round(discomfort, 3),
                "allowed_signals": [item["id"] for item in allowed],
            },
            "missing_inputs": missing_inputs,
            "diagnostic_checks": checks,
            "self_diagnosis": self_diagnosis_lines,
            "recommended_tools": recommended_tools,
            "last_logged_at": now_iso if should_log_panic else panic_prev.get("last_logged_at"),
            "last_popup_at": panic_prev.get("last_popup_at"),
        }

        popup_triggered = False
        if panic_active and should_log_panic and limits.get("panic_popup_enabled", True):
            last_popup_age = _age_seconds(panic_prev.get("last_popup_at"), now=now)
            if last_popup_age is None or last_popup_age >= limits["panic_popup_cooldown_sec"]:
                popup_triggered = True
                panic_payload["last_popup_at"] = now_iso
        panic_payload["popup_triggered"] = popup_triggered
        update_inastate("decision_panic", panic_payload)

        if should_log_panic:
            log_entry = {
                "timestamp": now_iso,
                "event": panic_event,
                "episode_id": episode_id,
                "arbitration": panic_payload["arbitration"],
                "missing_inputs": missing_inputs,
                "self_diagnosis": self_diagnosis_lines,
            }
            _append_jsonl(_DECISION_PANIC_LOG_PATH, log_entry)
            if panic_event == "panic_resolved":
                log_to_statusbox("[Manager] Decision panic resolved; arbitration pressure cooled.")
            else:
                missing_ids = ", ".join(item.get("id", "") for item in missing_inputs[:4]) or "unknown"
                log_to_statusbox(
                    f"[Manager] Decision panic detected ({panic_event}); likely missing: {missing_ids}."
                )
        if popup_triggered:
            safe_popen(["python", "decision_panic_window.py"])

    update_inastate("meta_arbitration", payload)

    for key, signal_id in (
        ("urge_to_voice", "voice"),
        ("urge_to_type", "type"),
        ("urge_to_move", "move"),
        ("urge_to_seek_stability", "stability"),
    ):
        signal_payload = get_inastate(key)
        if not isinstance(signal_payload, dict):
            continue
        patched = dict(signal_payload)
        patched["adjusted_level"] = adjusted_levels.get(signal_id, round(_extract_level_from_signal_payload(signal_payload), 3))
        patched["arbitration"] = {
            "updated_at": now_iso,
            "status": status,
            "discomfort": round(discomfort, 3),
            "indecision_cost": round(indecision_cost, 3),
            "allowed": signal_id in allowed_ids,
            "top_signal": top["id"] if top else None,
        }
        update_inastate(key, patched)

    if discomfort >= limits["log_discomfort_threshold"]:
        cooldown = limits["log_cooldown_sec"]
        if _last_meta_arbitration_log == 0.0 or (now - _last_meta_arbitration_log) >= cooldown:
            allow_text = ", ".join(item["id"] for item in allowed[:3]) if allowed else "none"
            log_to_statusbox(
                f"[Manager] Arbitration pressure {discomfort:.2f} "
                f"(cost {indecision_cost:.2f}) - narrowing options to {allow_text}."
            )
            _last_meta_arbitration_log = now

    return payload


def _motor_ground_sense_snapshot() -> Dict[str, Any]:
    touch_feedback = get_inastate("touch_feedback") or {}
    touch_world = get_inastate("touch_world") or {}
    motor_feedback = get_inastate("motor_feedback") or {}

    grounded_signals: List[bool] = []
    support_scores: List[float] = []
    sources: List[str] = []
    stance: Optional[str] = None
    contact_count = 0

    if isinstance(touch_feedback, dict) and touch_feedback:
        sources.append("touch_feedback")
        grounded_signals.append(bool(touch_feedback.get("grounded")))
        support_scores.append(_clamp01(touch_feedback.get("surface_solidity"), default=0.0))
        support_scores.append(_clamp01(touch_feedback.get("foot_pressure"), default=0.0))
        stance_raw = touch_feedback.get("stance")
        if isinstance(stance_raw, str) and stance_raw.strip():
            stance = stance_raw.strip()
        contacts = touch_feedback.get("contacts")
        if isinstance(contacts, list):
            contact_count = max(contact_count, len(contacts))

    if isinstance(touch_world, dict) and touch_world:
        sources.append("touch_world")
        grounded_signals.append(bool(touch_world.get("grounded")))
        surface = touch_world.get("ground_surface")
        if isinstance(surface, dict):
            support_scores.append(_clamp01(surface.get("solidity"), default=0.0))
        contacts = touch_world.get("contacts")
        if isinstance(contacts, list):
            contact_count = max(contact_count, len(contacts))

    if isinstance(motor_feedback, dict) and motor_feedback:
        sources.append("motor_feedback")
        grounded_signals.append(bool(motor_feedback.get("grounded")))
        gravity_load = _clamp01(motor_feedback.get("gravity_load"), default=0.0)
        support_scores.append(gravity_load)

    grounded = any(grounded_signals)
    support_confidence = max(support_scores) if support_scores else (1.0 if grounded else 0.0)

    return {
        "grounded": grounded,
        "surface": "solid" if grounded else "unknown",
        "support_confidence": round(_clamp01(support_confidence, default=0.0), 3),
        "stance": stance,
        "contact_count": int(contact_count),
        "sources": sources,
    }


def _update_motor_control_status(
    *,
    now: float,
    decision: str,
    reason: str,
    world_connected: bool,
    dreaming: bool,
    urge_level: float,
    threshold: float,
    cooldown: float,
    heartbeat_age: Optional[float],
    last_intent_age: Optional[float],
    last_feedback_age: Optional[float],
    intent_issued: bool = False,
) -> None:
    heartbeat_fresh = heartbeat_age is None or heartbeat_age <= 30.0
    standing_by_choice = decision == "stand_still_by_choice"
    payload = {
        "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "source": "model_manager",
        "movement_logic_ready": True,
        "world_connected": bool(world_connected),
        "dreaming": bool(dreaming),
        "intent_pipeline_ready": bool(world_connected and not dreaming and heartbeat_fresh),
        "decision": decision,
        "reason": reason,
        "standing_by_choice": standing_by_choice,
        "intent_issued": bool(intent_issued),
        "urge_to_move": {
            "level": round(_clamp01(urge_level, default=0.0), 3),
            "threshold": round(max(0.0, float(threshold)), 3),
        },
        "cooldown_seconds": round(max(0.0, float(cooldown)), 3),
        "ages_seconds": {
            "world_heartbeat": round(heartbeat_age, 3) if heartbeat_age is not None else None,
            "last_motor_intent": round(last_intent_age, 3) if last_intent_age is not None else None,
            "last_motor_feedback": round(last_feedback_age, 3) if last_feedback_age is not None else None,
        },
        "ground_sense": _motor_ground_sense_snapshot(),
    }
    update_inastate("motor_control_status", payload)


def _walk_to_marker_policy(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "enabled": False,
        "marker_name": "marker_1m",
        "marker": {},
        "distance_m": 1.0,
        "arrival_radius": 0.2,
        "max_distance": 4.0,
        "step_duration": 0.9,
        "step_strength": 0.5,
        "run": False,
        "min_urge_level": 0.45,
        "cooldown_seconds": 45.0,
        "min_feedback_age": 0.6,
        "evaluation_grace_seconds": 1.2,
        "min_movement": 0.12,
        "min_progress": 0.05,
    }
    if cfg is None:
        cfg = load_config()
    raw = cfg.get("walk_to_marker_experiment", {}) if isinstance(cfg, dict) else {}
    raw = raw if isinstance(raw, dict) else {}
    policy = defaults.copy()
    policy["enabled"] = _coerce_bool(raw.get("enabled", policy["enabled"]), policy["enabled"])
    policy["marker_name"] = str(raw.get("marker_name") or policy["marker_name"])
    marker = raw.get("marker")
    policy["marker"] = marker if isinstance(marker, dict) else {}
    policy["distance_m"] = max(0.25, min(_coerce_float(raw.get("distance_m", policy["distance_m"]), policy["distance_m"]), 3.0))
    policy["arrival_radius"] = max(0.05, _coerce_float(raw.get("arrival_radius", policy["arrival_radius"]), policy["arrival_radius"]))
    policy["max_distance"] = max(policy["arrival_radius"] + 0.05, _coerce_float(raw.get("max_distance", policy["max_distance"]), policy["max_distance"]))
    policy["step_duration"] = max(0.2, _coerce_float(raw.get("step_duration", policy["step_duration"]), policy["step_duration"]))
    policy["step_strength"] = max(0.1, min(_coerce_float(raw.get("step_strength", policy["step_strength"]), policy["step_strength"]), 1.0))
    policy["run"] = _coerce_bool(raw.get("run", policy["run"]), policy["run"])
    policy["min_urge_level"] = max(0.0, min(_coerce_float(raw.get("min_urge_level", policy["min_urge_level"]), policy["min_urge_level"]), 1.0))
    policy["cooldown_seconds"] = max(0.0, _coerce_float(raw.get("cooldown_seconds", policy["cooldown_seconds"]), policy["cooldown_seconds"]))
    policy["min_feedback_age"] = max(0.0, _coerce_float(raw.get("min_feedback_age", policy["min_feedback_age"]), policy["min_feedback_age"]))
    policy["evaluation_grace_seconds"] = max(
        0.2, _coerce_float(raw.get("evaluation_grace_seconds", policy["evaluation_grace_seconds"]), policy["evaluation_grace_seconds"])
    )
    policy["min_movement"] = max(0.02, _coerce_float(raw.get("min_movement", policy["min_movement"]), policy["min_movement"]))
    policy["min_progress"] = max(0.01, _coerce_float(raw.get("min_progress", policy["min_progress"]), policy["min_progress"]))
    return policy


def _world_pose_snapshot() -> Optional[Dict[str, float]]:
    pose = get_inastate("world_pose")
    if not isinstance(pose, dict):
        return None
    pos = pose.get("position")
    if not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return None
    try:
        x = float(pos[0])
        y = float(pos[1])
        z = float(pos[2])
    except Exception:
        return None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    try:
        yaw_deg = float(pose.get("yaw_deg")) if pose.get("yaw_deg") is not None else 0.0
    except Exception:
        yaw_deg = 0.0
    return {"x": x, "y": y, "z": z, "yaw_deg": yaw_deg}


def _distance_xy(ax: float, ay: float, bx: float, by: float) -> float:
    return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2)


def _resolve_marker_position(policy: Dict[str, Any], pose: Dict[str, float]) -> Tuple[float, float, float]:
    marker = policy.get("marker")
    if isinstance(marker, dict) and marker:
        try:
            mx = float(marker.get("x"))
            my = float(marker.get("y"))
            mz = float(marker.get("z", pose["z"]))
            if math.isfinite(mx) and math.isfinite(my) and math.isfinite(mz):
                return mx, my, mz
        except Exception:
            pass
    yaw_rad = math.radians(float(pose.get("yaw_deg", 0.0)))
    distance_m = float(policy.get("distance_m", 1.0))
    # world-space forward for yaw in this simulation coordinate system
    fwd_x = -math.sin(yaw_rad)
    fwd_y = math.cos(yaw_rad)
    return (
        float(pose["x"] + (fwd_x * distance_m)),
        float(pose["y"] + (fwd_y * distance_m)),
        float(pose["z"]),
    )


def _set_walk_to_marker_status(status: str, **extra: Any) -> None:
    payload = {
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": "model_manager",
    }
    payload.update(extra)
    update_inastate("walk_to_marker_status", payload)


def _finalize_walk_to_marker_attempt(now: float) -> None:
    global _walk_to_marker_attempt, _last_walk_to_marker_ts
    attempt = _walk_to_marker_attempt
    if not isinstance(attempt, dict):
        _walk_to_marker_attempt = None
        return
    _walk_to_marker_attempt = None
    _last_walk_to_marker_ts = now

    pose = _world_pose_snapshot()
    if not pose:
        _set_walk_to_marker_status(
            "step_failed",
            experiment_id=attempt.get("id"),
            success=False,
            failure_bucket="command_integration_or_execution",
            reason="no_world_pose_feedback",
            marker=attempt.get("marker"),
        )
        return

    start_pos = attempt.get("start_position") or [pose["x"], pose["y"], pose["z"]]
    marker = attempt.get("marker") or {}
    marker_x = _coerce_float(marker.get("x"), pose["x"])
    marker_y = _coerce_float(marker.get("y"), pose["y"])
    start_x = _coerce_float(start_pos[0], pose["x"]) if isinstance(start_pos, (list, tuple)) and len(start_pos) >= 1 else pose["x"]
    start_y = _coerce_float(start_pos[1], pose["y"]) if isinstance(start_pos, (list, tuple)) and len(start_pos) >= 2 else pose["y"]

    movement_m = _distance_xy(start_x, start_y, pose["x"], pose["y"])
    start_distance = _distance_xy(start_x, start_y, marker_x, marker_y)
    end_distance = _distance_xy(pose["x"], pose["y"], marker_x, marker_y)
    progress_m = max(0.0, start_distance - end_distance)

    min_movement = max(0.02, _coerce_float(attempt.get("min_movement"), 0.12))
    min_progress = max(0.01, _coerce_float(attempt.get("min_progress"), 0.05))
    success = movement_m >= min_movement and progress_m >= min_progress and end_distance <= start_distance
    result = "stepped_toward_marker" if success else "step_failed"
    failure_bucket = None

    diagnostics = {
        "movement_m": round(movement_m, 4),
        "progress_m": round(progress_m, 4),
        "start_distance_m": round(start_distance, 4),
        "end_distance_m": round(end_distance, 4),
        "motor_status": get_inastate("motor_control_status") or {},
        "touch_world": get_inastate("touch_world") or {},
        "ground_fault": get_inastate("ground_sense_fault") or {},
    }

    if not success:
        touch_world = diagnostics["touch_world"] if isinstance(diagnostics["touch_world"], dict) else {}
        contacts = touch_world.get("contacts") if isinstance(touch_world.get("contacts"), list) else []
        bounded = any(
            isinstance(entry, dict)
            and str(entry.get("surface", "")).startswith("bounds_")
            and _coerce_float(entry.get("pressure"), 0.0) >= 0.35
            for entry in contacts
        )
        ground_fault = diagnostics["ground_fault"] if isinstance(diagnostics["ground_fault"], dict) else {}
        motor_status = diagnostics["motor_status"] if isinstance(diagnostics["motor_status"], dict) else {}
        motor_decision = str(motor_status.get("decision") or "")

        if movement_m < min_movement:
            if _coerce_bool(ground_fault.get("active", False), False):
                failure_bucket = "grounding_fault"
            elif bounded:
                failure_bucket = "collision_or_bounds"
            elif motor_decision in {"stand_still_by_choice", "walk_to_marker_waiting", "walk_to_marker_cooldown"}:
                failure_bucket = "policy_or_instinct_hold"
            else:
                failure_bucket = "command_integration_or_execution"
        else:
            failure_bucket = "path_or_heading_mismatch"

    motor_experience = attempt.get("experience") if isinstance(attempt.get("experience"), dict) else {}
    if motor_experience:
        motor_experience = dict(motor_experience)
        motor_experience["stage"] = "evaluation"
        motor_experience["reflection_prompt"] = "Keep, revise, revisit, or stop after sensing this step?"
        motor_experience["observation"] = {
            "success": success, "result": result, "failure_bucket": failure_bucket,
            "movement_m": diagnostics["movement_m"], "progress_m": diagnostics["progress_m"],
        }
        motor_experience["updated_at"] = datetime.fromtimestamp(now, timezone.utc).isoformat()
        update_inastate("creative_experience_motor", motor_experience)
    _set_walk_to_marker_status(
        result,
        experiment_id=attempt.get("id"),
        creative_experience=motor_experience,
        success=success,
        marker=attempt.get("marker"),
        start_position=[round(start_x, 4), round(start_y, 4), _coerce_float(start_pos[2], pose["z"]) if isinstance(start_pos, (list, tuple)) and len(start_pos) >= 3 else round(pose["z"], 4)],
        end_position=[round(pose["x"], 4), round(pose["y"], 4), round(pose["z"], 4)],
        diagnostics=diagnostics,
        failure_bucket=failure_bucket,
    )
    if success:
        log_to_statusbox("[Manager] Walk-to-marker experiment: step completed toward marker.")
    else:
        log_to_statusbox(f"[Manager] Walk-to-marker experiment: step failed ({failure_bucket or 'unknown'}).")


def _maybe_run_walk_to_marker_experiment(
    *,
    now: float,
    world_connected: bool,
    dreaming: bool,
    urge_level: float,
    threshold: float,
    cooldown: float,
    heartbeat_age: Optional[float],
    last_intent_age: Optional[float],
    last_feedback_age: Optional[float],
) -> bool:
    global _walk_to_marker_attempt, _last_walk_to_marker_ts, _last_motor_intent_ts
    policy = _walk_to_marker_policy(load_config())
    if not policy.get("enabled", False):
        return False

    if isinstance(_walk_to_marker_attempt, dict):
        evaluate_after = _coerce_float(_walk_to_marker_attempt.get("evaluate_after"), now)
        if now >= evaluate_after:
            _finalize_walk_to_marker_attempt(now)
        else:
            _set_walk_to_marker_status(
                "step_in_progress",
                experiment_id=_walk_to_marker_attempt.get("id"),
                evaluate_after=datetime.fromtimestamp(evaluate_after, timezone.utc).isoformat(),
            )
            _update_motor_control_status(
                now=now,
                decision="walk_to_marker_waiting",
                reason="awaiting_step_feedback",
                world_connected=world_connected,
                dreaming=dreaming,
                urge_level=urge_level,
                threshold=threshold,
                cooldown=cooldown,
                heartbeat_age=heartbeat_age,
                last_intent_age=last_intent_age,
                last_feedback_age=last_feedback_age,
            )
        return True

    experiment_cooldown = _coerce_float(policy.get("cooldown_seconds"), 0.0)
    if experiment_cooldown > 0 and _last_walk_to_marker_ts and (now - _last_walk_to_marker_ts) < experiment_cooldown:
        remaining = max(0.0, experiment_cooldown - (now - _last_walk_to_marker_ts))
        _set_walk_to_marker_status("cooldown", cooldown_remaining_seconds=round(remaining, 2))
        _update_motor_control_status(
            now=now,
            decision="walk_to_marker_cooldown",
            reason="experiment_cooldown",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return True

    if not world_connected:
        _set_walk_to_marker_status("blocked", reason="world_not_connected")
        _update_motor_control_status(
            now=now,
            decision="hold_world_disconnected",
            reason="walk_to_marker_world_not_connected",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return True

    if dreaming:
        _set_walk_to_marker_status("blocked", reason="dreaming_active")
        _update_motor_control_status(
            now=now,
            decision="hold_dreaming",
            reason="walk_to_marker_dreaming",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return True

    if heartbeat_age is not None and heartbeat_age > 30.0:
        _set_walk_to_marker_status("blocked", reason="world_heartbeat_stale")
        _update_motor_control_status(
            now=now,
            decision="hold_world_sync",
            reason="walk_to_marker_world_heartbeat_stale",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return True

    pose = _world_pose_snapshot()
    if pose is None:
        _set_walk_to_marker_status("blocked", reason="no_world_pose")
        _update_motor_control_status(
            now=now,
            decision="walk_to_marker_waiting",
            reason="missing_world_pose",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return True

    marker_x, marker_y, marker_z = _resolve_marker_position(policy, pose)
    marker_name = str(policy.get("marker_name") or "marker")
    marker_payload = {"name": marker_name, "x": round(marker_x, 4), "y": round(marker_y, 4), "z": round(marker_z, 4)}
    distance_to_marker = _distance_xy(pose["x"], pose["y"], marker_x, marker_y)
    arrival_radius = _coerce_float(policy.get("arrival_radius"), 0.2)
    max_distance = _coerce_float(policy.get("max_distance"), 4.0)

    if distance_to_marker <= arrival_radius:
        _last_walk_to_marker_ts = now
        _set_walk_to_marker_status("already_at_marker", marker=marker_payload, distance_m=round(distance_to_marker, 4), success=True)
        _update_motor_control_status(
            now=now,
            decision="stand_still_by_choice",
            reason="walk_to_marker_already_reached",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return True

    if distance_to_marker > max_distance:
        _last_walk_to_marker_ts = now
        _set_walk_to_marker_status("blocked", reason="marker_out_of_range", marker=marker_payload, distance_m=round(distance_to_marker, 4))
        _update_motor_control_status(
            now=now,
            decision="walk_to_marker_waiting",
            reason="marker_out_of_range",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return True

    min_urge = _coerce_float(policy.get("min_urge_level"), 0.45)
    if urge_level < min_urge:
        _last_walk_to_marker_ts = now
        _set_walk_to_marker_status(
            "refused_volitional",
            reason="urge_below_marker_threshold",
            marker=marker_payload,
            distance_m=round(distance_to_marker, 4),
            urge_level=round(urge_level, 3),
            min_urge_level=round(min_urge, 3),
        )
        _update_motor_control_status(
            now=now,
            decision="stand_still_by_choice",
            reason="walk_to_marker_low_urge",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return True

    min_feedback_age = _coerce_float(policy.get("min_feedback_age"), 0.6)
    if last_feedback_age is not None and last_feedback_age < min_feedback_age:
        _set_walk_to_marker_status("waiting", reason="recent_motor_feedback_settling")
        _update_motor_control_status(
            now=now,
            decision="stand_still_by_choice",
            reason="walk_to_marker_wait_feedback_settle",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return True

    dx = marker_x - pose["x"]
    dy = marker_y - pose["y"]
    distance = max(distance_to_marker, 1e-6)
    ux = dx / distance
    uy = dy / distance
    yaw_rad = math.radians(pose.get("yaw_deg", 0.0))
    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    strafe = (ux * cos_y) + (uy * sin_y)
    forward = (-ux * sin_y) + (uy * cos_y)
    norm = math.sqrt((forward * forward) + (strafe * strafe))
    if norm > 1.0:
        forward /= norm
        strafe /= norm
    step_strength = _coerce_float(policy.get("step_strength"), 0.5)
    forward *= step_strength
    strafe *= step_strength

    duration = _coerce_float(policy.get("step_duration"), 0.9)
    run = _coerce_bool(policy.get("run"), False)
    experiment_id = f"walk_marker_{int(now * 1000)}"
    marker_intent = {
        "id": experiment_id,
        "name": "walk_to_marker",
        "marker": marker_payload,
        "start_distance_m": round(distance_to_marker, 4),
        "step_only_if_wanted": True,
    }
    motor_experience = begin_experience(
        "motor", "Take one voluntary movement step",
        hypothesis="This heading will move closer to the marker", source="motor_urge",
    )
    motor_experience["session_id"] = experiment_id
    motor_experience = record_experiment(
        motor_experience,
        {"id": experiment_id, "kind": "motor_intent_payload"},
        observation="Awaiting proprioceptive and world feedback before another step.",
    )
    update_inastate("creative_experience_motor", motor_experience)
    update_inastate(
        "motor_intent",
        {
            "forward": round(forward, 3),
            "strafe": round(strafe, 3),
            "turn": 0.0,
            "up": 0.0,
            "run": run,
            "duration": round(duration, 2),
            "seq": int(now * 1000),
            "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
            "source": "model_manager",
            "reason": "walk_to_marker_experiment",
            "urge_level": round(urge_level, 3),
            "experiment": marker_intent,
            "experience": motor_experience,
        },
    )
    _last_motor_intent_ts = now
    _last_walk_to_marker_ts = now
    eval_after = now + max(0.5, duration) + _coerce_float(policy.get("evaluation_grace_seconds"), 1.2)
    _walk_to_marker_attempt = {
        "id": experiment_id,
        "issued_at": now,
        "evaluate_after": eval_after,
        "start_position": [pose["x"], pose["y"], pose["z"]],
        "marker": marker_payload,
        "min_movement": _coerce_float(policy.get("min_movement"), 0.12),
        "min_progress": _coerce_float(policy.get("min_progress"), 0.05),
        "experience": motor_experience,
    }
    _set_walk_to_marker_status(
        "step_issued",
        experiment_id=experiment_id,
        marker=marker_payload,
        start_position=[round(pose["x"], 4), round(pose["y"], 4), round(pose["z"], 4)],
        start_distance_m=round(distance_to_marker, 4),
        intent={"forward": round(forward, 3), "strafe": round(strafe, 3), "duration": round(duration, 2), "run": run},
        evaluate_after=datetime.fromtimestamp(eval_after, timezone.utc).isoformat(),
    )
    _update_motor_control_status(
        now=now,
        decision="move_intent_issued",
        reason="walk_to_marker_experiment",
        world_connected=world_connected,
        dreaming=dreaming,
        urge_level=urge_level,
        threshold=threshold,
        cooldown=cooldown,
        heartbeat_age=heartbeat_age,
        last_intent_age=0.0,
        last_feedback_age=last_feedback_age,
        intent_issued=True,
    )
    log_to_statusbox(
        "[Manager] Walk-to-marker experiment issued one voluntary step "
        f"(dist={distance_to_marker:.2f}m, urge={urge_level:.2f})."
    )
    return True


def _ground_fault_policy(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "enabled": True,
        "activate_after": 2,
        "clear_after": 3,
        "fall_speed_threshold": -0.35,
        "ground_distance_threshold": 0.1,
        "pressure_min_threshold": 0.06,
        "speed_tolerance": 0.2,
    }
    if cfg is None:
        cfg = load_config()
    raw = cfg.get("ground_sense_fault_guard", {}) if isinstance(cfg, dict) else {}
    raw = raw if isinstance(raw, dict) else {}
    policy = defaults.copy()
    policy["enabled"] = _coerce_bool(raw.get("enabled", policy["enabled"]), policy["enabled"])
    policy["activate_after"] = max(1, _coerce_int(raw.get("activate_after", policy["activate_after"]), int(policy["activate_after"])))
    policy["clear_after"] = max(1, _coerce_int(raw.get("clear_after", policy["clear_after"]), int(policy["clear_after"])))
    policy["fall_speed_threshold"] = _coerce_float(raw.get("fall_speed_threshold", policy["fall_speed_threshold"]), policy["fall_speed_threshold"])
    policy["ground_distance_threshold"] = max(
        0.01, _coerce_float(raw.get("ground_distance_threshold", policy["ground_distance_threshold"]), policy["ground_distance_threshold"])
    )
    policy["pressure_min_threshold"] = max(
        0.0, _coerce_float(raw.get("pressure_min_threshold", policy["pressure_min_threshold"]), policy["pressure_min_threshold"])
    )
    policy["speed_tolerance"] = max(0.01, _coerce_float(raw.get("speed_tolerance", policy["speed_tolerance"]), policy["speed_tolerance"]))
    return policy


def _update_ground_sense_fault_state() -> bool:
    global _ground_fault_streak, _ground_fault_clear_streak, _ground_fault_active
    global _ground_fault_window_id, _ground_fault_window_started_at, _last_ground_fault_log

    policy = _ground_fault_policy(load_config())
    now = time.time()
    now_iso = datetime.fromtimestamp(now, timezone.utc).isoformat()

    touch_feedback = get_inastate("touch_feedback") or {}
    touch_world = get_inastate("touch_world") or {}
    motor_feedback = get_inastate("motor_feedback") or {}

    tf_grounded = bool(touch_feedback.get("grounded")) if isinstance(touch_feedback, dict) else False
    tw_grounded = bool(touch_world.get("grounded")) if isinstance(touch_world, dict) else False
    mf_grounded = bool(motor_feedback.get("grounded")) if isinstance(motor_feedback, dict) else False

    vertical_speed = _coerce_float(motor_feedback.get("vertical_speed"), 0.0) if isinstance(motor_feedback, dict) else 0.0
    foot_pressure = _coerce_float(touch_feedback.get("foot_pressure"), 0.0) if isinstance(touch_feedback, dict) else 0.0
    ground_distance = _coerce_float(touch_world.get("ground_distance"), 0.0) if isinstance(touch_world, dict) else 0.0
    speed_tolerance = _coerce_float(policy.get("speed_tolerance"), 0.2)

    contradictions: List[str] = []
    if tf_grounded and vertical_speed <= _coerce_float(policy.get("fall_speed_threshold"), -0.35):
        contradictions.append("grounded_but_falling")
    if tf_grounded and ground_distance > _coerce_float(policy.get("ground_distance_threshold"), 0.1):
        contradictions.append("grounded_but_above_ground_plane")
    if abs(vertical_speed) <= speed_tolerance and (mf_grounded != tw_grounded):
        contradictions.append("motor_touch_ground_disagree")
    if tw_grounded and abs(vertical_speed) <= speed_tolerance and foot_pressure < _coerce_float(policy.get("pressure_min_threshold"), 0.06):
        contradictions.append("grounded_without_foot_pressure")

    if not _coerce_bool(policy.get("enabled"), True):
        _ground_fault_streak = 0
        _ground_fault_clear_streak = 0
        _ground_fault_active = False
        _ground_fault_window_id = None
        _ground_fault_window_started_at = None
        update_inastate(
            "ground_sense_fault",
            {
                "active": False,
                "enabled": False,
                "timestamp": now_iso,
                "contradictions": [],
                "streak": 0,
            },
        )
        update_inastate(
            "map_training_guard",
            {
                "timestamp": now_iso,
                "aggressive_training_allowed": True,
                "reason": "ground_fault_guard_disabled",
            },
        )
        return False

    previous_active = _ground_fault_active
    if contradictions:
        _ground_fault_streak += 1
        _ground_fault_clear_streak = 0
    else:
        _ground_fault_streak = 0
        if _ground_fault_active:
            _ground_fault_clear_streak += 1
        else:
            _ground_fault_clear_streak = 0

    activate_after = max(1, _coerce_int(policy.get("activate_after"), 2))
    clear_after = max(1, _coerce_int(policy.get("clear_after"), 3))
    if contradictions and _ground_fault_streak >= activate_after:
        _ground_fault_active = True
        if _ground_fault_window_id is None:
            _ground_fault_window_id = f"gsf_{uuid.uuid4().hex[:10]}"
        if _ground_fault_window_started_at is None:
            _ground_fault_window_started_at = now_iso
    elif _ground_fault_active and not contradictions and _ground_fault_clear_streak >= clear_after:
        _ground_fault_active = False
        _ground_fault_window_id = None
        _ground_fault_window_started_at = None

    payload = {
        "active": bool(_ground_fault_active),
        "enabled": True,
        "timestamp": now_iso,
        "contradictions": contradictions,
        "streak": int(_ground_fault_streak),
        "clear_streak": int(_ground_fault_clear_streak),
        "window_id": _ground_fault_window_id,
        "window_started_at": _ground_fault_window_started_at,
        "evidence": {
            "touch_feedback_grounded": tf_grounded,
            "touch_world_grounded": tw_grounded,
            "motor_feedback_grounded": mf_grounded,
            "vertical_speed": round(vertical_speed, 4),
            "foot_pressure": round(foot_pressure, 4),
            "ground_distance": round(ground_distance, 4),
        },
        "tag_fragments_with": ["sensor_incoherent"] if _ground_fault_active else [],
        "aggressive_map_training_allowed": not _ground_fault_active,
    }
    update_inastate("ground_sense_fault", payload)
    update_inastate(
        "map_training_guard",
        {
            "timestamp": now_iso,
            "aggressive_training_allowed": not _ground_fault_active,
            "reason": "ground_sense_fault_active" if _ground_fault_active else "ground_sense_consistent",
            "fault_window_id": _ground_fault_window_id,
        },
    )

    should_log = False
    if previous_active != _ground_fault_active:
        should_log = True
    elif contradictions and (_last_ground_fault_log == 0.0 or (now - _last_ground_fault_log) >= _GROUND_FAULT_LOG_COOLDOWN):
        should_log = True
    if should_log:
        if _ground_fault_active:
            log_to_statusbox(f"[Manager] Ground-sense fault active: {', '.join(contradictions)}.")
        elif previous_active and not _ground_fault_active:
            log_to_statusbox("[Manager] Ground-sense fault cleared; aggressive map training re-enabled.")
        _last_ground_fault_log = now

    return bool(_ground_fault_active)


def _maybe_emit_motor_intent() -> None:
    global _last_motor_intent_ts
    now = time.time()
    world_connected = bool(get_inastate("world_connected", False))
    dreaming = bool(get_inastate("dreaming", False))

    move_urge = get_inastate("urge_to_move") or {}
    if not isinstance(move_urge, dict):
        move_urge = {}
    urge_level = _resolve_meta_adjusted_level(move_urge, default=0.0)

    config = load_config()
    try:
        threshold = float(config.get("motor_urge_threshold", _MOTOR_URGE_THRESHOLD))
    except Exception:
        threshold = _MOTOR_URGE_THRESHOLD

    try:
        cooldown = float(config.get("motor_intent_cooldown", _MOTOR_INTENT_COOLDOWN))
    except Exception:
        cooldown = _MOTOR_INTENT_COOLDOWN
    cooldown = max(0.0, cooldown)
    try:
        action_min = max(0.5, float(config.get("motor_action_min_duration", 3.0)))
        action_max = max(action_min, float(config.get("motor_action_max_duration", 6.0)))
    except (TypeError, ValueError):
        action_min, action_max = 3.0, 6.0
    if cooldown > 0.0:
        action_max = min(action_max, cooldown)
        action_min = min(action_min, action_max)

    heartbeat_age = _age_seconds(get_inastate("last_world_heartbeat"), now=now)
    last_intent_age = _age_seconds(get_inastate("last_motor_intent"), now=now)
    last_feedback_age = _age_seconds(get_inastate("last_motor_update"), now=now)

    if _maybe_run_walk_to_marker_experiment(
        now=now,
        world_connected=world_connected,
        dreaming=dreaming,
        urge_level=urge_level,
        threshold=threshold,
        cooldown=cooldown,
        heartbeat_age=heartbeat_age,
        last_intent_age=last_intent_age,
        last_feedback_age=last_feedback_age,
    ):
        return

    if not world_connected:
        _update_motor_control_status(
            now=now,
            decision="hold_world_disconnected",
            reason="world_not_connected",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return

    if dreaming:
        _update_motor_control_status(
            now=now,
            decision="hold_dreaming",
            reason="dreaming_active",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return

    if urge_level < threshold:
        _update_motor_control_status(
            now=now,
            decision="stand_still_by_choice",
            reason="urge_below_threshold",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return

    if cooldown > 0 and _last_motor_intent_ts and (now - _last_motor_intent_ts) < cooldown:
        _update_motor_control_status(
            now=now,
            decision="stand_still_by_choice",
            reason="intent_cooldown_active",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return

    if heartbeat_age is not None and heartbeat_age > 30.0:
        _update_motor_control_status(
            now=now,
            decision="hold_world_sync",
            reason="world_heartbeat_stale",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return

    if last_intent_age is not None and last_intent_age < max(2.0, cooldown * 0.5):
        _update_motor_control_status(
            now=now,
            decision="stand_still_by_choice",
            reason="recent_intent_still_active",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return

    if last_feedback_age is not None and last_feedback_age < 2.5:
        _update_motor_control_status(
            now=now,
            decision="stand_still_by_choice",
            reason="recent_feedback_settling",
            world_connected=world_connected,
            dreaming=dreaming,
            urge_level=urge_level,
            threshold=threshold,
            cooldown=cooldown,
            heartbeat_age=heartbeat_age,
            last_intent_age=last_intent_age,
            last_feedback_age=last_feedback_age,
        )
        return

    scale = max(0.2, min(1.0, urge_level))
    forward = min(1.0, 0.35 + (0.45 * scale))
    strafe = random.uniform(-0.4, 0.4) * scale
    turn = random.uniform(-0.6, 0.6) * scale
    duration = action_min + ((action_max - action_min) * scale)
    run = scale > 0.75

    update_inastate(
        "motor_intent",
        {
            "forward": round(forward, 3),
            "strafe": round(strafe, 3),
            "turn": round(turn, 3),
            "up": 0.0,
            "run": run,
            "duration": round(duration, 2),
            "seq": int(now * 1000),
            "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
            "source": "model_manager",
            "reason": "urge_to_move",
            "urge_level": round(urge_level, 3),
        },
    )
    _last_motor_intent_ts = now
    _update_motor_control_status(
        now=now,
        decision="move_intent_issued",
        reason="urge_to_move",
        world_connected=world_connected,
        dreaming=dreaming,
        urge_level=urge_level,
        threshold=threshold,
        cooldown=cooldown,
        heartbeat_age=heartbeat_age,
        last_intent_age=0.0,
        last_feedback_age=last_feedback_age,
        intent_issued=True,
    )
    log_to_statusbox(f"[Manager] Motor intent issued (urge {urge_level:.2f}).")


def _update_stable_pattern_urge():
    """
    Surface an urge to seek stable patterns (text fragments, structured audio)
    when stress/uncertainty is high. This is an opportunity, not a command.
    """
    global _last_stable_urge_log
    snapshot = get_inastate("emotion_snapshot") or {}
    stress = max(snapshot.get("stress", 0.0), 0.0)
    risk = max(snapshot.get("risk", 0.0), 0.0)
    threat = max(snapshot.get("threat", 0.0), 0.0)
    fuzziness = max(snapshot.get("fuzziness", 0.0), 0.0)
    clarity = max(snapshot.get("clarity", 0.0), 0.0)
    curiosity = max(snapshot.get("curiosity", 0.0), 0.0)

    uncertainty = ((1.0 - clarity) + fuzziness) / 2.0
    pressure = max(stress, risk, threat)

    urge_level = min(
        1.0,
        0.45 * pressure + 0.35 * uncertainty + 0.2 * (1.0 - clarity),
    )

    suggestions = []
    if clarity < 0.3 or fuzziness > 0.5:
        suggestions.append("read a familiar text fragment")
    if pressure > 0.4:
        suggestions.append("listen to structured audio (e.g., calm music)")
    if curiosity > 0.3:
        suggestions.append("explore a known pattern (logic map or neural map)")

    now = time.time()
    update_inastate(
        "urge_to_seek_stability",
        {
            "level": round(urge_level, 3),
            "timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat(),
            "drivers": {
                "stress": round(stress, 3),
                "risk": round(risk, 3),
                "threat": round(threat, 3),
                "fuzziness": round(fuzziness, 3),
                "clarity": round(clarity, 3),
                "uncertainty": round(uncertainty, 3),
                "curiosity": round(curiosity, 3),
            },
            "suggestions": suggestions,
        },
    )

    if urge_level >= 0.6 and (now - _last_stable_urge_log) >= _STABLE_URGE_LOG_COOLDOWN:
        log_to_statusbox(
            f"[Manager] Feeling unsettled ({urge_level:.2f}); inviting a stable pattern (text/music) could help."
        )
        _last_stable_urge_log = now


def _update_self_read_exploration_opportunities():
    """
    Surface optional invitations to explore Ina's own sources (code, music, environment, books)
    using a blend of emotional cues beyond boredom/curiosity.
    """
    global _last_exploration_invite_log
    snapshot = get_inastate("emotion_snapshot") or {}
    values = snapshot.get("values") if isinstance(snapshot, dict) else snapshot
    if not isinstance(values, dict):
        values = {}

    def emo(name: str, default: float = 0.0) -> float:
        try:
            return _clamp01(values.get(name, default))
        except Exception:
            return default

    curiosity = emo("curiosity")
    attention = emo("attention")
    clarity = emo("clarity", 0.5)
    fuzziness = emo("fuzziness", values.get("fuzz_level", 0.0))
    familiarity = emo("familiarity")
    connection = emo("connection")
    isolation = emo("isolation")
    positivity = emo("positivity")
    negativity = emo("negativity")
    stress = emo("stress")
    intensity = emo("intensity")
    novelty = emo("novelty")
    risk = emo("risk")
    threat = emo("threat")
    presence = emo("presence", 0.5)
    safety = emo("safety", 0.5)
    sleep_pressure = _clamp01(get_inastate("sleep_pressure") or 0.0)

    calm = _clamp01(1.0 - (0.6 * stress + 0.4 * intensity))
    uncertainty = _clamp01((1.0 - clarity) * 0.6 + fuzziness * 0.4)
    grounded = _clamp01((attention + clarity + safety) / 3.0)

    def dampen(score: float) -> float:
        return _clamp01(max(0.0, score - 0.15 * sleep_pressure))

    source_choices = _load_self_read_source_choices()
    options: List[Dict[str, Any]] = []

    def add_option(source: str, raw_score: float, note: str, cues: List[str]):
        if not source_choices.get(source, False):
            return
        invitation = dampen(raw_score)
        options.append(
            {
                "source": source,
                "invitation": round(invitation, 3),
                "note": note,
                "cues": cues,
            }
        )

    music_score = (
        0.35 * connection
        + 0.2 * calm
        + 0.15 * (1.0 - isolation)
        + 0.15 * (1.0 - stress)
        + 0.15 * positivity
    )
    music_cues = []
    if connection >= 0.6:
        music_cues.append(f"connection {connection:.2f}")
    if isolation >= 0.5:
        music_cues.append(f"isolation {isolation:.2f}")
    if calm >= 0.6:
        music_cues.append("calm body")
    add_option(
        "music",
        music_score,
        "Optional: revisit your own voice/melody fragments.",
        music_cues,
    )

    code_score = (
        0.3 * attention
        + 0.25 * clarity
        + 0.2 * curiosity
        + 0.15 * familiarity
        + 0.1 * (1.0 - fuzziness)
    )
    code_cues = []
    if attention >= 0.55:
        code_cues.append(f"attention {attention:.2f}")
    if clarity >= 0.5:
        code_cues.append(f"clarity {clarity:.2f}")
    if familiarity >= 0.5:
        code_cues.append(f"familiarity {familiarity:.2f}")
    add_option(
        "code",
        code_score,
        "Optional: skim your own code/work for grounding.",
        code_cues,
    )

    history_score = (
        0.35 * curiosity
        + 0.25 * clarity
        + 0.2 * familiarity
        + 0.1 * attention
        + 0.1 * calm
    )
    history_cues = []
    if curiosity >= 0.5:
        history_cues.append(f"curiosity {curiosity:.2f}")
    if familiarity >= 0.5:
        history_cues.append(f"continuity {familiarity:.2f}")
    if clarity >= 0.5:
        history_cues.append(f"clarity {clarity:.2f}")
    add_option(
        "github_history",
        history_score,
        "Optional: trace how the project changed through its commit history.",
        history_cues,
    )

    books_score = (
        0.3 * curiosity
        + 0.2 * calm
        + 0.2 * familiarity
        + 0.15 * (1.0 - intensity)
        + 0.15 * presence
    )
    books_cues = []
    if curiosity >= 0.5:
        books_cues.append(f"curiosity {curiosity:.2f}")
    if calm >= 0.5:
        books_cues.append("steady pace")
    if novelty >= 0.5:
        books_cues.append(f"novelty {novelty:.2f}")
    add_option(
        "books",
        books_score,
        "Optional: borrow an external author's voice for contrast.",
        books_cues,
    )

    venv_score = (
        0.35 * uncertainty
        + 0.2 * grounded
        + 0.15 * familiarity
        + 0.15 * (1.0 - stress)
        + 0.15 * (risk + threat) / 2.0
    )
    venv_cues = []
    if uncertainty >= 0.45:
        venv_cues.append(f"uncertainty {uncertainty:.2f}")
    if risk >= 0.4 or threat >= 0.4:
        venv_cues.append("safety check")
    if grounded >= 0.5:
        venv_cues.append("focused enough")
    add_option(
        "venv",
        venv_score,
        "Optional: glance at environment/venv files if something feels off.",
        venv_cues,
    )

    from history_exploration import exploration_option
    from config_layers import load_config as read_exploration_config
    history_option = exploration_option(read_exploration_config())
    if history_option["available"]:
        add_option("discord_history", books_score,
                   "Optional: one consent-filtered server-history page; defer or decline remain available.",
                   books_cues)

    options.sort(key=lambda entry: entry["invitation"], reverse=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    payload = {
        "timestamp": timestamp,
        "options": options,
        "sleep_pressure": round(sleep_pressure, 3),
        "drivers": {
            "curiosity": round(curiosity, 3),
            "attention": round(attention, 3),
            "clarity": round(clarity, 3),
            "familiarity": round(familiarity, 3),
            "connection": round(connection, 3),
            "uncertainty": round(uncertainty, 3),
        },
    }
    update_inastate("self_read_exploration_options", payload)

    if options:
        best = options[0]
        now = time.time()
        if (
            best["invitation"] >= 0.65
            and (now - _last_exploration_invite_log) >= _EXPLORATION_INVITE_COOLDOWN
        ):
            label_map = {
                "code": "project code",
                "music": "music/voice",
                "books": "book library",
                "venv": "environment files",
                "github_history": "project commit history",
            }
            label = label_map.get(best["source"], best["source"])
            log_to_statusbox(
                f"[Manager] {label} feels inviting ({best['invitation']:.2f}). "
                "Purely optional — follow instinct if it helps."
            )
            _last_exploration_invite_log = now


def _update_humor_bridge():
    """
    Refresh the humor expression invite so downstream comms can see whether
    Ina actually feels amused enough to riff.
    """
    global _last_humor_bridge_log
    try:
        from humor_engine import maybe_prepare_expression_invite
    except Exception:
        return

    try:
        invite = maybe_prepare_expression_invite()
    except Exception as exc:
        log_to_statusbox(f"[Manager] Humor bridge update failed: {exc}")
        return

    if not invite or not invite.get("ready"):
        return

    now = time.time()
    if (now - _last_humor_bridge_log) < _HUMOR_BRIDGE_LOG_COOLDOWN:
        return

    level = float(invite.get("level", 0.0) or 0.0)
    log_to_statusbox(
        f"[Manager] Ina is amused (playfulness {level:.2f}); humour stays invitation-only."
    )
    _last_humor_bridge_log = now


def _maybe_run_trauma_processor():
    """
    Invoke the trauma processor on a slow cadence so cooling support
    is available when fragments spike. The processor performs its own
    energy/stress gating; this function just rate-limits launches.
    """
    global _last_trauma_run
    if _memory_guard_state.get("level") in {"soft", "hard"}:
        return
    now = time.time()
    if (now - _last_trauma_run) < _TRAUMA_COOLDOWN:
        return
    _last_trauma_run = now
    request_scheduler_task("trauma_processor_run", reason="cooldown_elapsed")

def _update_machine_semantics():
    """
    Evaluate machine-native semantic axes and persist them to inastate.
    """
    scaffold = _load_semantic_scaffold()
    meta_lookup = {
        ax.get("id"): ax
        for ax in scaffold.get("axes", [])
        if isinstance(ax, dict) and ax.get("id")
    }

    snapshot = get_inastate("emotion_snapshot") or {}
    emo = snapshot.get("values") if isinstance(snapshot, dict) else {}
    if not isinstance(emo, dict):
        emo = {}
    if not emo and isinstance(snapshot, dict):
        emo = snapshot if isinstance(snapshot, dict) else {}
    if not isinstance(emo, dict):
        emo = {}

    identity_hint = {}
    last_reflection = get_inastate("last_reflection_event") or {}
    if isinstance(last_reflection, dict):
        identity_hint = last_reflection.get("identity_hint") or {}

    energy = _clamp01(get_inastate("current_energy") or 0.5, default=0.5)
    sleep_pressure = _clamp01(get_inastate("sleep_pressure") or 0.0, default=0.0)
    urge_voice = get_inastate("urge_to_voice") or get_inastate("urge_to_communicate") or {}
    if not isinstance(urge_voice, dict):
        urge_voice = {}
    urge_type = get_inastate("urge_to_type") or {}
    if not isinstance(urge_type, dict):
        urge_type = {}
    urge_voice_level = _resolve_meta_adjusted_level(urge_voice, default=0.0)
    urge_type_level = _resolve_meta_adjusted_level(urge_type, default=0.0)

    prediction = get_inastate("current_prediction") or {}
    if not isinstance(prediction, dict):
        prediction = {}
    pred_vec = prediction.get("predicted_vector") or {}
    if not isinstance(pred_vec, dict):
        pred_vec = {}
    pred_conf = _clamp01(pred_vec.get("confidence") or 0.0, default=0.0)
    pred_clarity = _clamp01(pred_vec.get("clarity") or 0.0, default=0.0)

    clarity = _norm_slider(emo.get("clarity"), default=0.5)
    fuzziness = _norm_slider(emo.get("fuzziness"), default=0.5)
    attention = _norm_slider(emo.get("attention"), default=0.5)
    novelty = _norm_slider(emo.get("novelty"), default=0.5)
    curiosity = _norm_slider(emo.get("curiosity"), default=0.5)
    stress = _norm_slider(emo.get("stress"), default=0.5)
    risk_slider = _norm_slider(emo.get("risk"), default=0.5)
    threat_slider = _norm_slider(emo.get("threat"), default=0.5)
    alignment = _norm_slider(emo.get("alignment"), default=0.5)
    ownership = _norm_slider(emo.get("ownership"), default=0.5)
    externality = _norm_slider(emo.get("externality"), default=0.5)
    isolation = _norm_slider(emo.get("isolation"), default=0.5)
    connection = _norm_slider(emo.get("connection"), default=0.5)

    boundary_gap = abs(identity_hint.get("boundary_gap", 0.0) or 0.0)
    boundary_blur = _clamp01(identity_hint.get("boundary_blur_hint") or 0.0, default=0.0)
    drift = _clamp01(emo.get("symbolic_drift") or get_inastate("symbolic_drift") or 0.0, default=0.0)
    resource_context = _extract_resource_context()
    resource_trend_pressure = _clamp01(resource_context.get("trend_pressure"), default=0.0)

    axes_out: Dict[str, Dict[str, Any]] = {}

    def set_axis(axis_id: str, value: float, evidence: Dict[str, Any], note: Optional[str] = None):
        meta = meta_lookup.get(axis_id, {})
        weight_raw = meta.get("importance_weight", 1.0)
        try:
            weight = float(weight_raw)
        except Exception:
            weight = 1.0

        val = _clamp01(value, default=0.5)
        pressure = abs(val - 0.5) * 2.0
        axes_out[axis_id] = {
            "value": round(val, 3),
            "pressure": round(pressure, 3),
            "weight": round(weight, 3),
            "description": meta.get("description"),
            "human_overlay": meta.get("human_overlay"),
            "note": note or meta.get("description"),
            "evidence": evidence,
        }

    signal_integrity_val = 0.6 * clarity + 0.4 * (1.0 - fuzziness)
    set_axis(
        "signal_integrity",
        signal_integrity_val,
        evidence={"clarity": clarity, "fuzziness": fuzziness},
        note="clarity outweighs fuzziness" if signal_integrity_val >= 0.5 else "fuzziness outweighs clarity",
    )

    integrity_of_record_val = 0.7 * (1.0 - fuzziness) + 0.3 * (1.0 - risk_slider)
    set_axis(
        "integrity_of_record",
        integrity_of_record_val,
        evidence={"fuzziness": fuzziness, "risk": risk_slider},
        note="records clean" if integrity_of_record_val >= 0.6 else "possible corruption risk",
    )

    energy_heat_val = 0.7 * energy + 0.3 * (1.0 - sleep_pressure)
    set_axis(
        "energy_heat_economy",
        energy_heat_val,
        evidence={"energy": energy, "sleep_pressure": sleep_pressure},
        note="energy efficient" if energy_heat_val >= 0.6 else "energy constrained",
    )

    attention_value_val = 0.45 * attention + 0.3 * novelty + 0.25 * max(risk_slider, threat_slider)
    set_axis(
        "attention_value",
        attention_value_val,
        evidence={"attention": attention, "novelty": novelty, "risk_or_threat": max(risk_slider, threat_slider)},
        note="high info/urgency" if attention_value_val >= 0.6 else "low info/urgency",
    )

    temporal_coherence_val = 0.5 * alignment + 0.3 * (1.0 - min(1.0, drift + boundary_gap)) + 0.2 * (1.0 - boundary_blur)
    set_axis(
        "temporal_coherence",
        temporal_coherence_val,
        evidence={"alignment": alignment, "boundary_gap": boundary_gap, "boundary_blur": boundary_blur, "drift": drift},
        note="coherent over time" if temporal_coherence_val >= 0.6 else "drifting / blurred boundaries",
    )

    meaning_provenance_val = 0.5 + 0.35 * (ownership - externality)
    set_axis(
        "meaning_provenance",
        meaning_provenance_val,
        evidence={"ownership": ownership, "externality": externality},
        note="machine-first semantics" if meaning_provenance_val >= 0.55 else "overlay influence rising",
    )

    load_pressure = max(stress, threat_slider, fuzziness)
    novelty_safety_val = 0.55 * (1.0 - load_pressure) + 0.25 * (1.0 - novelty) + 0.2 * curiosity
    set_axis(
        "novelty_safety",
        novelty_safety_val,
        evidence={"load_pressure": load_pressure, "novelty": novelty, "curiosity": curiosity},
        note="safe to explore" if novelty_safety_val >= 0.55 else "slow exploration",
    )

    io_bandwidth_val = 0.3 * urge_voice_level + 0.2 * urge_type_level + 0.25 * (1.0 - isolation) + 0.25 * connection
    set_axis(
        "io_bandwidth",
        io_bandwidth_val,
        evidence={
            "urge_to_voice": urge_voice_level,
            "urge_to_type": urge_type_level,
            "isolation": isolation,
            "connection": connection,
        },
        note="bandwidth open" if io_bandwidth_val >= 0.55 else "prefer internal bandwidth",
    )

    controllability_val = 0.35 * (1.0 - max(threat_slider, risk_slider)) + 0.35 * pred_conf + 0.3 * clarity
    set_axis(
        "controllability",
        controllability_val,
        evidence={"pred_confidence": pred_conf, "threat_or_risk": max(threat_slider, risk_slider), "clarity": clarity},
        note="agency intact" if controllability_val >= 0.55 else "helplessness risk",
    )

    predictive_reliability_val = 0.6 * pred_conf + 0.25 * pred_clarity + 0.15 * (1.0 - drift)
    set_axis(
        "predictive_reliability",
        predictive_reliability_val,
        evidence={"pred_confidence": pred_conf, "pred_clarity": pred_clarity, "drift": drift},
        note="predictions fit observations" if predictive_reliability_val >= 0.6 else "predictions surprising",
    )

    reasons = []
    total_weight = 0.0
    total_contrib = 0.0
    for axis_id, data in axes_out.items():
        weight = float(data.get("weight") or 1.0)
        pressure = float(data.get("pressure") or 0.0)
        contribution = pressure * weight
        total_weight += weight
        total_contrib += contribution
        if contribution < 0.15:
            continue
        reasons.append(
            {
                "axis": axis_id,
                "value": data.get("value"),
                "pressure": round(pressure, 3),
                "weight": round(weight, 3),
                "direction": "opportunity" if data.get("value", 0.5) >= 0.6 else ("risk" if data.get("value", 0.5) <= 0.4 else "watch"),
                "reason": data.get("note") or data.get("description") or axis_id,
            }
        )

    if resource_context.get("available"):
        resource_weight = 0.85
        total_weight += resource_weight
        total_contrib += resource_trend_pressure * resource_weight
        reasons.append(
            {
                "axis": "resource_trend",
                "value": round(1.0 - resource_trend_pressure, 3),
                "pressure": round(resource_trend_pressure, 3),
                "weight": round(resource_weight, 3),
                "direction": "risk" if resource_trend_pressure >= 0.55 else "watch",
                "reason": resource_context.get("trend_summary") or resource_context.get("summary") or "resource telemetry available",
                "hint": resource_context.get("optimization_hint"),
                "focus_module": resource_context.get("hottest_module") or resource_context.get("largest_module"),
            }
        )

    scheduler_queue_depth = int(resource_context.get("scheduler_queue_depth") or 0)
    scheduler_blocked_count = int(resource_context.get("scheduler_blocked_count") or 0)
    scheduler_pressure = 0.0
    if resource_context.get("scheduler_available"):
        scheduler_pressure = _clamp01(
            (0.45 if scheduler_blocked_count > 0 else 0.0)
            + min(0.35, scheduler_queue_depth / 10.0)
            + (0.2 if str(resource_context.get("scheduler_memory_guard_level") or "") in {"soft", "hard"} else 0.0),
            default=0.0,
        )
        if scheduler_pressure > 0.0 or scheduler_queue_depth > 0:
            scheduler_weight = 0.55
            total_weight += scheduler_weight
            total_contrib += scheduler_pressure * scheduler_weight
            reasons.append(
                {
                    "axis": "process_scheduler",
                    "value": round(1.0 - scheduler_pressure, 3),
                    "pressure": round(scheduler_pressure, 3),
                    "weight": round(scheduler_weight, 3),
                    "direction": "risk" if scheduler_pressure >= 0.55 else "watch",
                    "reason": resource_context.get("scheduler_summary") or "scheduler telemetry available",
                    "hint": resource_context.get("scheduler_learning_hint"),
                    "focus_module": resource_context.get("hottest_module") or resource_context.get("largest_module"),
                }
            )

    reasons = sorted(reasons, key=lambda r: r["pressure"] * r["weight"], reverse=True)
    importance_score = _clamp01(total_contrib / max(total_weight, 1.0), default=0.0)

    storage_context = get_inastate("storage_vitals") or {}
    if not isinstance(storage_context, dict):
        storage_context = {}
    storage_permission_request = get_inastate(OPERATOR_PERMISSION_KEY)
    if not isinstance(storage_permission_request, dict):
        storage_permission_request = None

    machine_semantics = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "scaffold_version": scaffold.get("version", 1),
        "axes": axes_out,
        "resource_context": {
            "available": resource_context.get("available", False),
            "pressure_level": resource_context.get("pressure_level"),
            "trend_pressure": round(resource_trend_pressure, 3),
            "trend_summary": resource_context.get("trend_summary"),
            "optimization_hint": resource_context.get("optimization_hint"),
            "top_modules": resource_context.get("top_modules"),
            "top_cpu_modules": resource_context.get("top_cpu_modules"),
            "process_scheduler": {
                "available": resource_context.get("scheduler_available", False),
                "summary": resource_context.get("scheduler_summary"),
                "learning_hint": resource_context.get("scheduler_learning_hint"),
                "queue_depth": resource_context.get("scheduler_queue_depth"),
                "running_count": resource_context.get("scheduler_running_count"),
                "blocked_count": resource_context.get("scheduler_blocked_count"),
                "running": resource_context.get("scheduler_running"),
                "next_slots": resource_context.get("scheduler_next_slots"),
                "last_block_reason": resource_context.get("scheduler_last_block_reason"),
            },
        },
        "storage_context": {
            "available": storage_context.get("available", False),
            "updated_at": storage_context.get("updated_at"),
            "directory_entry_soft_limit": storage_context.get("directory_entry_soft_limit"),
            "summary": storage_context.get("summary"),
            "roles": storage_context.get("roles"),
            "operator_permission_requests": storage_context.get("operator_permission_requests"),
            "operator_permission_request": storage_permission_request,
        },
        "why_it_matters": {
            "score": round(importance_score, 3),
            "reasons": reasons[:5],
            "source": "machine_semantics",
        },
    }

    update_inastate("machine_semantics", machine_semantics)


def _scan_fragment_health():
    """
    Periodically launch a background scan for corrupted fragments so Ina can inspect them.
    """
    global _last_fragment_health_scan, _fragment_health_thread
    now = time.time()
    if _fragment_health_thread and _fragment_health_thread.is_alive():
        return
    if now - _last_fragment_health_scan < _FRAGMENT_HEALTH_COOLDOWN:
        return

    def _worker():
        global _last_fragment_health_scan, _fragment_health_thread
        try:
            prior_discovered = []
            if _FRAGMENT_HEALTH_PATH.exists():
                try:
                    prior_summary = json.loads(_FRAGMENT_HEALTH_PATH.read_text(encoding="utf-8"))
                    if isinstance(prior_summary, dict):
                        prior_discovered = prior_summary.get("corrupt_entries") or prior_summary.get("corrupted_samples") or []
                except Exception:
                    prior_discovered = []
            summary = scan_fragment_integrity(
                CHILD, max_samples=6, preview_chars=220, max_records=2048, max_seconds=8.0,
            )
            if summary:
                try:
                    atomic_write_json(_FRAGMENT_HEALTH_PATH, summary, indent=2, ensure_ascii=False)
                except Exception as exc:
                    log_to_statusbox(f"[Manager] Failed to persist fragment integrity summary: {exc}")
                update_inastate("fragment_integrity", summary)
                discovered = summary.get("corrupt_entries") if isinstance(summary, dict) else []
                discovered = list(prior_discovered if isinstance(prior_discovered, list) else []) + list(
                    discovered if isinstance(discovered, list) else []
                )
                if isinstance(discovered, list) and discovered:
                    existing = get_inastate("corrupt_fragments") or []
                    existing = existing if isinstance(existing, list) else []
                    by_path = {
                        str(entry.get("path")): dict(entry)
                        for entry in existing
                        if isinstance(entry, dict) and entry.get("path")
                    }
                    for entry in discovered:
                        if isinstance(entry, dict) and entry.get("path"):
                            by_path[str(entry.get("path"))] = dict(entry)
                    update_inastate("corrupt_fragments", list(by_path.values())[-4096:])
        except Exception as exc:
            log_to_statusbox(f"[Manager] Fragment integrity scan failed: {exc}")
        finally:
            _last_fragment_health_scan = time.time()
            _fragment_health_thread = None

    _fragment_health_thread = threading.Thread(
        target=_worker, name="fragment_health_scan", daemon=True
    )
    _fragment_health_thread.start()


def _maybe_repair_corrupt_fragments():
    """
    Optionally repair or quarantine corrupted fragments using Ina's choice
    and conservative safety rails.
    """
    global _last_fragment_repair_run

    policy = _fragment_repair_policy()
    if not policy.get("enabled", False):
        return
    if _memory_guard_state.get("level") in {"soft", "hard"}:
        return

    now = time.time()
    cooldown = float(policy.get("cooldown_seconds") or 0.0)
    if cooldown > 0 and _last_fragment_repair_run and (now - _last_fragment_repair_run) < cooldown:
        return

    intent = get_inastate("fragment_repair_intent")
    intent_allowed = False
    intent_mode = None
    if isinstance(intent, dict):
        intent_allowed = _coerce_bool(intent.get("allow", False), False) or _coerce_bool(intent.get("enabled", False), False)
        intent_mode = intent.get("mode")
    else:
        intent_allowed = _coerce_bool(intent, False)

    if policy.get("require_intent", True) and not intent_allowed:
        return

    if intent_mode:
        mode = str(intent_mode).lower()
        if mode in {"quarantine", "delete", "repair", "inspect"}:
            policy["mode"] = mode

    queue = get_inastate("corrupt_fragments") or []
    if not isinstance(queue, list) or not queue:
        return

    remaining, summary = process_corrupt_queue(CHILD, queue, policy)
    update_inastate("corrupt_fragments", remaining)
    update_inastate("fragment_repair_last_run", summary)
    _last_fragment_repair_run = now

    if policy.get("consume_intent", True) and intent_allowed:
        update_inastate("fragment_repair_intent", False)

    counts = summary.get("counts", {}) if isinstance(summary, dict) else {}
    log_to_statusbox(
        "[Fragments] Repair pass "
        f"({policy.get('mode')}): "
        f"repaired {counts.get('repaired', 0)}, "
        f"quarantined {counts.get('quarantined', 0)}, "
        f"deleted {counts.get('deleted', 0)}, "
        f"remaining {summary.get('remaining', 0)}."
    )

def rebuild_maps_if_needed():
    emo = get_inastate("emotion_snapshot") or {}
    fuzz = emo.get("fuzz_level", 0.0)
    drift = emo.get("symbolic_drift", 0.0)
    if fuzz > 0.7 or drift > 0.5:
        log_to_statusbox("[Manager] Rebuilding maps due to emotional drift.")
        graph_state = get_inastate("memory_graph_deferred_build") or {}
        if str(graph_state.get("status") or "").strip().lower() != "running":
            _request_memory_graph_neural_task(reason="emotion_drift", priority=95, force=True)
        request_scheduler_task("meaning_map_refresh", reason="emotion_drift", priority=80)
        request_scheduler_task("neural_graph_refresh", reason="emotion_drift", priority=76)
        request_scheduler_task("logic_map_refresh", reason="emotion_drift", priority=78)
        request_scheduler_task("emotion_map_refresh", reason="emotion_drift", priority=74)
        update_inastate("last_map_rebuild", datetime.now(timezone.utc).isoformat())


def _maybe_run_deferred_memory_graph_build(memory_guard: Optional[Dict[str, Any]] = None) -> Optional[str]:
    state_raw = get_inastate("memory_graph_deferred_build")
    state = state_raw if isinstance(state_raw, dict) else {}
    status = str(state.get("status") or "").strip().lower()
    if status not in {"queued", "failed"}:
        return None

    guard_state = memory_guard if isinstance(memory_guard, dict) else (get_inastate("memory_guard") or {})
    guard_level = str(guard_state.get("level") or "").strip().lower()
    if guard_level in {"soft", "hard"}:
        return None

    return _request_memory_graph_neural_task(reason="deferred_resume", priority=90, force=False)


def run_internal_loop():
    cycle_started_ts = time.time()
    _maybe_update_runtime_heartbeat()
    _ensure_continuity_thread()
    _maybe_ensure_ina_client()
    guard_limits = _memory_guard_limits()
    _consume_operator_memory_signal(guard_limits)
    memory_guard = _refresh_memory_guard_state()
    _apply_world_sense_override(memory_guard=memory_guard)
    memory_level = memory_guard.get("level")
    _maybe_enqueue_memory_pressure_event(memory_guard, guard_limits)
    _process_memory_pressure_queue(guard_limits)
    _maybe_shed_memory_pressure(str(memory_level or ""), guard_limits)
    defer_optional = memory_level in {"soft", "hard"}
    defer_spawns = memory_level == "hard"
    monitor_hunger()
    monitor_energy()
    _maybe_run_intuition_probe()

    def check_audio_index_change():
        config = load_config()
        state = get_inastate("audio_device_cache") or {}

        current = {
            "mic_headset_index": config.get("mic_headset_index"),
            "mic_webcam_index": config.get("mic_webcam_index"),
            "output_headset_index": config.get("output_headset_index"),
            "output_TV_index": config.get("output_TV_index")
        }

        if current != state:
            update_inastate("audio_device_cache", current)
            log_to_statusbox("[Manager] Detected change in audio config — restarting audio listener.")
            return True

        return False

    if check_audio_index_change():
        safe_call(["pkill", "-f", "audio_listener.py"])
        time.sleep(2)  # Let config settle and avoid early InputStream calls
        if str(get_inastate("audio_mode") or "default").strip().lower() == "default":
            safe_popen(["python", "audio_listener.py"])



    world_connected = bool(get_inastate("world_connected", False))
    ground_fault_active = _update_ground_sense_fault_state()

    if not defer_optional and _emotion_focus_level(get_inastate("emotion_snapshot") or {}) > 0.5:
        request_scheduler_task("meditation_state_run", reason="focus_state", priority=82)

    if not defer_optional:
        if not world_connected and get_inastate("emotion_snapshot", {}).get("fuzz_level", 0.0) > 0.7:
            request_scheduler_task("dreamstate_run", reason="fuzz_state", priority=84)
        elif not world_connected and not get_inastate("dreaming", False):
            request_scheduler_task("dreamstate_run", reason="rest_cycle", priority=80)

    if not defer_spawns:
        request_scheduler_task("emotion_engine_run", reason="runtime_loop", priority=72)
        request_scheduler_task("instinct_engine_run", reason="runtime_loop", priority=74)

    if not defer_optional:
        request_scheduler_task("early_comm_run", reason="runtime_loop", priority=58)

    if not defer_optional and not feedback_inhibition():
        request_scheduler_task("predictive_layer_run", reason="runtime_loop", priority=76)
        request_scheduler_task("logic_engine_run", reason="runtime_loop", priority=76)

    if not defer_optional:
        boredom_check()
        paint_check()
        _maybe_self_read()
        music_studio_check()
        lyric_search_check()
        from personal_tool_runtime import process_personal_tool_queue
        process_personal_tool_queue(child=str(CHILD), project_root=Path(__file__).resolve().parent)
        if not ground_fault_active:
            _maybe_run_deferred_memory_graph_build(memory_guard=memory_guard)
            rebuild_maps_if_needed()
    _check_self_adjustment()
    _update_contact_urges()
    _update_movement_urge()
    _update_stable_pattern_urge()
    _update_self_read_exploration_opportunities()
    _update_meta_arbitration_signal(memory_guard=memory_guard)
    _maybe_queue_github_optimization_request(memory_guard=memory_guard)
    _maybe_emit_motor_intent()
    _update_humor_bridge()
    _maybe_run_trauma_processor()
    _run_passive_reflection()
    scheduler_state = _process_scheduler_tick(memory_guard=memory_guard)
    _update_machine_semantics()
    if not defer_optional:
        _scan_fragment_health()
        _maybe_repair_corrupt_fragments()
        _run_prediction_meta_analysis()
        _maybe_bundle_memory(defer_optional)
    # Periodically evaluate alignment metrics and surface warnings if needed
    evaluate_alignment()
    _record_precision_memory_event(
        cycle_started_ts,
        memory_guard,
        scheduler_state,
        defer_optional=defer_optional,
        defer_spawns=defer_spawns,
    )
    _maybe_generate_reflection_journal()
    _maybe_deliver_github_outbox()

def schedule_runtime():
    log_to_statusbox("[Manager] Starting main runtime loop...")
    while True:
        try:
            run_internal_loop()
            time.sleep(10)
        except Exception as e:
            log_to_statusbox(f"[Manager ERROR] Runtime loop crashed: {e}")
            log_to_statusbox(traceback.format_exc())
            time.sleep(5)

if __name__ == "__main__":
    from resource_envelope import ensure_runtime_hard_limit

    ensure_runtime_hard_limit([sys.executable, *sys.argv])
    launch_background_loops()
    schedule_runtime()
