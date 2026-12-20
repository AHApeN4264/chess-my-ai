"""A process-scoped advisory lock; never delete the shared lock inode."""
import errno
import os


class JournalInUseError(OSError):
    pass


def acquire(path):
    handle = path.open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt

            # Windows byte-range locks may extend beyond EOF.
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise JournalInUseError(f'Review journal has an active owner: {path.stem}') from exc
        raise
    return handle
