"""Atomic artifacts and reentrant process/thread locks for local POSIX filesystems."""
from __future__ import annotations

import fcntl
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

_guard = threading.Lock()
_thread_locks: dict[str, threading.RLock] = {}
_held = threading.local()


def _after_fork():
    global _guard, _thread_locks, _held
    _guard = threading.Lock()
    _thread_locks = {}
    _held = threading.local()


os.register_at_fork(after_in_child=_after_fork)


@contextmanager
def file_lock(path: Path, *, blocking: bool = True):
    """Keep the lock file: unlinking it could allow two owners of different inodes."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    name = str(path)
    with _guard:
        lock = _thread_locks.setdefault(name, threading.RLock())
    if not lock.acquire(blocking=blocking):
        raise RuntimeError(f'Already running: {path}')
    held = getattr(_held, 'paths', None)
    if held is None:
        held = _held.paths = set()
    try:
        if name in held:
            yield
        else:
            with path.open('a+b') as file:
                try:
                    fcntl.flock(file.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
                except BlockingIOError as error:
                    raise RuntimeError(f'Already running: {path}') from error
                held.add(name)
                try:
                    yield
                finally:
                    held.remove(name)
                    fcntl.flock(file.fileno(), fcntl.LOCK_UN)
    finally:
        lock.release()


def serialized(path_for, *, blocking: bool = True):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with file_lock(path_for(*args, **kwargs), blocking=blocking):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def atomic_write(path: Path, writer) -> None:
    """Write + fsync a temporary file, replace the destination, then fsync its directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', suffix=path.suffix, dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        writer(temp)
        with temp.open('rb') as file:
            os.fsync(file.fileno())
        temp.replace(path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temp.unlink(missing_ok=True)


def write_text(path: Path, text: str) -> None:
    atomic_write(path, lambda temp: temp.write_text(text, encoding='utf-8'))


def write_json(path: Path, value, *, default=None) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False, default=default))


def write_parquet(path: Path, table) -> None:
    atomic_write(path, lambda temp: table.to_parquet(temp, index=False))


def write_csv(path: Path, table) -> None:
    atomic_write(path, lambda temp: table.to_csv(temp))
