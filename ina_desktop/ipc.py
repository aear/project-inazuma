"""Private desktop IPC ownership. No state-store access or background work."""
from __future__ import annotations

import errno
import fcntl
import os
from pathlib import Path
import socket
import stat


def acquire_lock(path: Path):
    """Open without following links; write PID only after exclusive ownership."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600):
            raise PermissionError("unsafe desktop lock file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode("ascii"))
        handle = os.fdopen(fd, "r+", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise
    return handle


def socket_identity(path: Path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise PermissionError("refusing to replace non-socket or foreign desktop endpoint")
    return (info.st_dev, info.st_ino)


def remove_socket(path: Path, identity) -> None:
    # A failed bind or a replacement endpoint is never ours to unlink.
    if identity is not None and socket_identity(path) == identity:
        path.unlink()


def bind_control_socket(path: Path):
    """Caller holds the instance lock. Only a refused, owned socket is stale."""
    previous = socket_identity(path)
    if previous is not None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.1)
            try:
                probe.connect(str(path))
            except OSError as exc:
                if exc.errno not in {errno.ECONNREFUSED, errno.ENOENT}:
                    raise
            else:
                raise OSError(errno.EADDRINUSE, "desktop endpoint is already active")
        remove_socket(path, previous)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    identity = None
    try:
        server.bind(str(path))
        identity = socket_identity(path)
        os.chmod(path, 0o600)
        server.listen(8)
        server.settimeout(1.0)
        return server, identity
    except BaseException:
        server.close()
        remove_socket(path, identity)
        raise
