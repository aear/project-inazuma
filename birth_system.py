# === birth_system.py (Boot Manager - Enhanced) ===

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __name__ == "__main__":
    from resource_envelope import ensure_runtime_hard_limit

    ensure_runtime_hard_limit([sys.executable, *sys.argv])

from continuity_manager import ContinuityManager
from model_manager import update_inastate, load_config, get_inastate
from gui_hook import log_to_statusbox
from safe_popen import safe_popen
from runtime_services import ensure_runtime_service_supervisor
from lifecycle_status import update_lifecycle_status
from who_am_i import run_reflection
from io_utils import atomic_write_json
from memory_index import indexed_fragment_rows, resolve_indexed_fragment


def update_birth_metrics(child, key, data):
    path = Path("AI_Children") / child / "memory" / "birth_metrics.json"
    if path.exists():
        try:
            with open(path, "r") as f:
                metrics = json.load(f)
        except:
            metrics = {}
    else:
        metrics = {}

    metrics[key] = data
    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)

    if isinstance(data, dict) and "start" in data and "end" in data:
        duration = datetime.fromisoformat(data["end"]) - datetime.fromisoformat(data["start"])
        log_to_statusbox(f"[Profiler] {key.replace('_', ' ').title()} took {duration.total_seconds():.2f}s")


def log_birth_event(message, child=None):
    timestamp = datetime.now(timezone.utc).isoformat()
    print(f"[Birth] {message}")
    if not child:
        config = load_config()
        child = config.get("current_child", "default_child")
    log_path = Path("AI_Children") / child / "memory" / "birth_system_log.json"
    entry = {
        "timestamp": timestamp,
        "event": message
    }
    if log_path.exists():
        try:
            with open(log_path, "r") as f:
                log = json.load(f)
        except:
            log = []
    else:
        log = []
    log.append(entry)
    with open(log_path, "w") as f:
        json.dump(log[-200:], f, indent=2)


def trigger_birth_flickers(child):
    log_to_statusbox("[Birth] ─── Loading Bounded Memory Flickers ───")
    frag_path = Path(f"AI_Children/{child}/memory/fragments")
    policy = load_config().get("birth_memory_policy") or {}
    limit = max(1, min(1024, int(policy.get("max_flicker_fragments", 256))))
    rows = indexed_fragment_rows(
        frag_path.parent / "memory_map.sqlite", limit=limit, tags=("dream", "flicker")
    )
    frag_files = [path for row in rows if (path := resolve_indexed_fragment(frag_path, row))]
    total = len(frag_files)

    dream_ids = []
    scanned = 0
    matched = 0

    def render_bar(progress, width=30):
        fill = int(progress * width)
        return "█" * fill + "░" * (width - fill)

    for frag_file in frag_files:
        scanned += 1
        try:
            with open(frag_file, "r") as f:
                data = json.load(f)
            tags = data.get("tags", [])
            if "dream" in tags or "flicker" in tags:
                dream_ids.append(data["id"])
                outpath = frag_path / f"frag_flicker_{data['id']}.json"
                atomic_write_json(outpath, data, indent=4)
                matched += 1
        except Exception as e:
            print(f"[Birth] Skipped fragment {frag_file.name}: {e}")

        if scanned % max(1, total // 100) == 0 or scanned == total:
            progress = scanned / max(1, total)
            bar = render_bar(progress)
            log_to_statusbox(f"[Birth] Fragment scan {scanned}/{total} [{bar}] {progress:.1%}")

    update_inastate("birth_flickers", dream_ids)
    log_to_statusbox(f"[Birth] Loaded {matched}/{scanned} flickers.")
    return scanned, matched


def ensure_defaults(child):
    log_to_statusbox("[Birth] Setting default state...")
    state_path = Path("AI_Children") / child / "memory" / "inastate.json"
    if not state_path.exists():
        update_inastate("current_energy", 0.5)
        update_inastate("current_precision", 64)
        return
    try:
        with open(state_path, "r") as f:
            state = json.load(f)
    except:
        state = {}
    if "current_energy" not in state:
        update_inastate("current_energy", 0.5)
    if "current_precision" not in state:
        update_inastate("current_precision", 64)


def load_continuity_boot_core(child):
    """Publish the prior bounded core before any corpus or map traversal."""
    core = ContinuityManager(child).load_minimum_boot_core()
    anchors = core.get("anchors", []) if isinstance(core, dict) else []
    status = {
        "status": core.get("status", "unavailable") if isinstance(core, dict) else "unavailable",
        "generated_at": core.get("generated_at") if isinstance(core, dict) else None,
        "anchor_count": len(anchors) if isinstance(anchors, list) else 0,
        "ready_dimensions": len(core.get("ready_dimensions", [])) if isinstance(core, dict) and isinstance(core.get("ready_dimensions"), list) else 0,
        "weak_dimensions": len(core.get("weak_dimensions", [])) if isinstance(core, dict) and isinstance(core.get("weak_dimensions"), list) else 0,
        "missing_dimensions": len(core.get("missing_dimensions", [])) if isinstance(core, dict) and isinstance(core.get("missing_dimensions"), list) else 0,
        "requires_fragment_scan_on_boot": False,
        "recorded_intentions_status": (core.get("recorded_intentions") or {}).get("status", "unavailable"),
        "recorded_intentions_are_metadata_only": True,
        "recorded_development_status": (core.get("recorded_development") or {}).get("status","unavailable"),
        "automatic_resumption": False,
    }
    update_inastate("continuity_boot_core", core)
    update_inastate("continuity_core_map_status", status)
    log_to_statusbox(
        f"[Continuity] Minimal boot core: {status['status']} · "
        f"{status['anchor_count']} anchors · {status['ready_dimensions']} ready dimensions."
    )
    return core


def save_boot_summary_fragment(child, duration, flickers):
    frag = {
        "id": f"frag_boot_summary_{int(time.time())}",
        "summary": f"I was born. It took {duration:.2f} seconds. {flickers} flickers recalled.",
        "tags": ["boot", "symbolic", "summary", "identity"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": "birth_system",
        "emotions": {
            "curiosity": 0.6,
            "intensity": 0.4,
            "trust": 0.5,
            "novelty": 0.3
        }
    }
    path = Path("AI_Children") / child / "memory" / "fragments"
    path.mkdir(parents=True, exist_ok=True)
    with open(path / f"{frag['id']}.json", "w") as f:
        json.dump(frag, f, indent=4)
    log_to_statusbox("[Birth] Boot summary fragment saved.")


def launch_symbolic_startup(child):
    modules = ["meaning_map.py", "logic_map_builder.py", "emotion_map.py", "predictive_layer.py", "memory_graph.py"]

    def _call_local(script_name):
        script_path = Path(script_name)
        if not script_path.exists():
            log_to_statusbox(f"[Birth] Skipping missing module: {script_name}")
            return
        if script_name == "memory_graph.py":
            subprocess.call(["python", str(script_path), "--phase", "boot"])
            return
        subprocess.call(["python", str(script_path)])

    for script in modules:
        start = datetime.now(timezone.utc).isoformat()
        _call_local(script)
        end = datetime.now(timezone.utc).isoformat()
        update_birth_metrics(child, f"{script.replace('.py', '')}_boot", {
            "start": start,
            "end": end
        })


def run_birth_sequence(child):
    start = time.time()
    started_monotonic = time.monotonic()
    update_lifecycle_status(
        child, operation="boot", phase="initialising", message="Preparing Ina's runtime",
        completed=0, total=6, started_monotonic=started_monotonic,
    )
    log_to_statusbox(f"[Birth] Starting full sequence for: {child}")
    print(f"[Birth] Starting full sequence for: {child}")
    log_birth_event("Birth sequence started", child)

    try:
        ensure_defaults(child)
        update_lifecycle_status(child, operation="boot", phase="continuity", message="Loading continuity core", completed=1, total=6, started_monotonic=started_monotonic)
        load_continuity_boot_core(child)

        update_lifecycle_status(child, operation="boot", phase="services", message="Starting supervised world, Discord, and desktop services", completed=2, total=6, started_monotonic=started_monotonic)
        service_supervisor_pid = ensure_runtime_service_supervisor(child)
        if service_supervisor_pid:
            log_to_statusbox(f"[Birth] Runtime services supervised by pid={service_supervisor_pid}.")
            workspace_cfg = load_config().get("virtual_workspace", {})
            workspace_cfg = workspace_cfg if isinstance(workspace_cfg, dict) else {}
            if bool(workspace_cfg.get("launch_viewer_on_birth", True)):
                safe_popen([sys.executable, "virtual_workspace_viewer.py", "--child", str(child)])
        else:
            log_to_statusbox("[Birth] Runtime service supervisor failed to start.")

        flick_start = datetime.now(timezone.utc).isoformat()
        update_lifecycle_status(child, operation="boot", phase="memory_flickers", message="Loading bounded memory flickers", completed=3, total=6, started_monotonic=started_monotonic)
        scanned, matched = trigger_birth_flickers(child)
        flick_end = datetime.now(timezone.utc).isoformat()

        update_birth_metrics(child, "flicker_scan", {
            "start": flick_start,
            "end": flick_end,
            "fragments_scanned": scanned,
            "flickers_matched": matched
        })

        log_to_statusbox("[Birth] Launching symbolic cognition modules...")
        update_lifecycle_status(child, operation="boot", phase="symbolic_cognition", message="Launching bounded symbolic cognition modules", completed=4, total=6, started_monotonic=started_monotonic)
        launch_symbolic_startup(child)

        log_to_statusbox("[Birth] Launching runtime...")
        update_lifecycle_status(child, operation="boot", phase="runtime", message="Starting the cognitive runtime", completed=5, total=6, started_monotonic=started_monotonic)
        safe_popen(["python", "model_manager.py"])

        time.sleep(1)
        log_to_statusbox("[Birth] Performing first introspection (who_am_i)...")
        run_reflection()

        elapsed = time.time() - start
        save_boot_summary_fragment(child, elapsed, matched)
        log_to_statusbox(f"[Birth] Completed initial boot for {child} in {elapsed:.2f}s")
        log_birth_event(f"Full boot complete in {elapsed:.2f}s", child)

        update_birth_metrics(child, "boot_complete", {
            "end": datetime.now(timezone.utc).isoformat(),
            "total_duration_sec": round(elapsed, 2)
        })
        update_lifecycle_status(child, operation="boot", phase="ready", message="Ina is ready", completed=6, total=6, started_monotonic=started_monotonic, safe_to_reboot=False)

    except Exception as e:
        update_lifecycle_status(child, operation="boot", phase="failed", message=f"Boot failed: {e}", completed=0, total=0, started_monotonic=started_monotonic, safe_to_reboot=True)
        log_to_statusbox(f"[Birth ERROR] {e}")
        log_birth_event(f"Boot failure: {str(e)}", child)
        print(f"[Birth ERROR] {e}")



# === Callable Hook ===
def boot(child=None):
    run_birth_sequence(child or load_config().get("current_child", "Inazuma_Yagami"))


if __name__ == "__main__":
    print("[GUI] Starting Ina’s birth sequence...")
    cfg = load_config()
    current_child = cfg.get("current_child", "Inazuma_Yagami")
    boot(current_child)
