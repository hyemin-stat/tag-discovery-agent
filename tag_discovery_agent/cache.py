"""Content-addressed stage caches. Credentials and endpoints are never persisted as identity.

A server may advertise revision/model_revision/checkpoint_sha in its /models entry.
A plain model alias, created timestamp or filesystem path is not a version guarantee.
Model identity is resolved once per process; keep deployments fixed during a run.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import uuid
import warnings
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import requests

from . import storage

_PROCESS_SCOPE = uuid.uuid4().hex


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, 'isoformat'):
        return value.isoformat()
    raise TypeError(f'Cannot fingerprint {type(value).__name__}')


def digest(value) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                     default=_json_default, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def implementation(*functions) -> str:
    """Fingerprint relevant implementation only, not unrelated modules or git commits."""
    return digest([inspect.getsource(function) for function in functions])


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return 'not-installed'


def frame_digest(frame, columns=None) -> str:
    """Hash values, ignoring file location, parquet encoding and row order."""
    if columns is not None:
        frame = frame[list(columns)]
    # Row hashes preserve duplicates while making source row order irrelevant.
    return digest({'columns': list(frame.columns),
                   'rows': sorted(digest(list(row)) for row in frame.itertuples(index=False, name=None))})


def array_digest(array) -> str:
    array = np.ascontiguousarray(array)
    return digest([str(array.dtype), array.shape, hashlib.sha256(array.tobytes()).hexdigest()])


def write_json(path: Path, value) -> None:
    """Replace a JSON file atomically and flush it to disk."""
    storage.write_json(path, value, default=_json_default)


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def model_identity(url: str, model: str, revision_env: str, key_env: str) -> dict:
    return _model_identity(url, model, os.environ.get(revision_env, '').strip(),
                           revision_env, key_env)


@lru_cache(maxsize=32)
def _model_identity(url: str, model: str, revision: str, revision_env: str, key_env: str) -> dict:
    if revision:
        return {'model': model, 'revision': revision}
    base = url.rsplit('/chat/completions', 1)[0].rsplit('/embeddings', 1)[0]
    key = os.environ.get(key_env)
    try:
        response = requests.get(base.rstrip('/') + '/models',
                                headers={'Authorization': f'Bearer {key}'} if key else {}, timeout=5)
        response.raise_for_status()
        for entry in response.json().get('data', []):
            if entry.get('id') == model:
                for field in ('revision', 'model_revision', 'checkpoint_sha'):
                    value = entry.get(field)
                    if isinstance(value, str) and value.strip():
                        return {'model': model, 'revision': value.strip()}
                stable = {key: value for key, value in entry.items() if key not in {'created', 'created_at', 'updated', 'updated_at'}}
                warnings.warn(f'{model}: immutable model revision unavailable; using the /models metadata fingerprint. Set {revision_env} to an immutable deployment/checkpoint version for stronger invalidation.', RuntimeWarning, stacklevel=2)
                return {'model': model, 'metadata_fingerprint': digest(stable)}
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        pass
    warnings.warn(f'{model}: immutable model revision unavailable; cache reuse is limited to this process. '
                  f'Set {revision_env} to an immutable deployment/checkpoint version for cross-run reuse.',
                  RuntimeWarning, stacklevel=2)
    # Hash URL only to separate unidentified servers within this process, not as a model version.
    return {'model': model, 'process_scope': _PROCESS_SCOPE, 'server_scope': digest(url)}


def source_stamp() -> tuple:
    """Cheap in-process refresh token, never used as a persisted data cache key."""
    from . import config
    stamps = []
    for name in ('articles.parquet', 'transactions.parquet'):
        path = (config.source_dir() / name).resolve()
        stat = path.stat()
        stamps.append((str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return (str(config.out_dir().resolve()), *stamps)


def memoize_inputs(token):
    """Bounded process cache invalidated when its declared input refresh token changes."""
    from functools import wraps

    def decorate(function):
        @lru_cache(maxsize=8)
        def cached(stamp, args, kwargs):
            return function(*args, **dict(kwargs))

        @wraps(function)
        def wrapped(*args, **kwargs):
            return cached(digest(token()), args, tuple(sorted(kwargs.items())))
        return wrapped
    return decorate
