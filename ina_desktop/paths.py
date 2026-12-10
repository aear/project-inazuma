from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path


def memory_root(child: str) -> Path:
    return Path("AI_Children") / str(child) / "memory"


def workspace_root(child: str) -> Path:
    return memory_root(child) / "virtual_workspace"


def control_root(child: str) -> Path:
    # Status is rebuildable runtime state. Shared media and
    # deliberate captures keep their durable paths; no existing files move.
    from storage_layout import fast_runtime_path
    return fast_runtime_path(child, "status.json", workspace_root(child)/"status.json", subdir="desktop").parent


def _private_directory(path: Path) -> Path:
    """Never follow or repair an existing insecure runtime directory."""
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise PermissionError("desktop runtime directory must be owned by this user with mode 0700")
    return path


def runtime_root(child: str) -> Path:
    """Compact IPC names shared by server/viewer/client, separate from storage.

    Checkout + child identify an instance; PID and repository depth never appear
    in socket names. Moving a checkout creates a new instance, not a migration.
    No fallback is attempted for a present but unsafe runtime directory.
    """
    project = str(Path(__file__).resolve().parents[1])
    identity = hashlib.sha256((project + "\0" + str(child)).encode("utf-8")).hexdigest()[:24]
    raw = os.environ.get("XDG_RUNTIME_DIR")
    if raw:
        base = Path(raw)
        if not base.is_absolute() or base.resolve() != base:
            raise PermissionError("XDG_RUNTIME_DIR must be an absolute non-symlink directory")
        info = base.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o700):
            raise PermissionError("unsafe XDG_RUNTIME_DIR ownership or permissions")
        # Linux pathname sockets admit 107 bytes plus the terminating NUL.
        # Retain headroom rather than relying on character counts for Unicode.
        root = base / "ina-desktop" / identity
        if len(os.fsencode(root / "control.sock")) <= 100:
            return _private_directory(_private_directory(base / "ina-desktop") / identity)
    base = _private_directory(Path("/tmp") / ("ina-desktop-" + str(os.getuid())))
    return _private_directory(base / identity)


def status_path(child: str) -> Path:
    return control_root(child) / "status.json"


def socket_path(child: str) -> Path:
    return runtime_root(child) / "control.sock"


def lock_path(child: str) -> Path:
    return runtime_root(child) / "service.lock"


def viewer_lock_path(child: str) -> Path:
    return runtime_root(child) / "viewer.lock"


def share_root(child: str) -> Path:
    return workspace_root(child) / "share"


def display_number(child: str, base: int = 100, slots: int = 50) -> int:
    digest = hashlib.sha256(str(child).encode("utf-8")).digest()
    return int(base) + (int.from_bytes(digest[:2], "big") % max(1, int(slots)))
