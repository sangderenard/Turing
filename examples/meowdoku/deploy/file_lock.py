"""Exclusive nonblocking operating-system file locks shared by service processes."""
import contextlib
import os


def acquire_lock(path):
    """Exclusive, non-blocking OS lock on a file. Returns the open handle (the lock lives as long as it is open) or None."""
    handle = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def release_lock(handle):
    with contextlib.suppress(Exception):
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    with contextlib.suppress(Exception):
        handle.close()
