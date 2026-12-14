"""feature 문자열을 임베딩해 상품 벡터를 만든다 (평가와 실패 사례 분석이 같이 쓴다).

상품 벡터 = normalize(feature 임베딩의 평균 − μ),  μ = 모든 상품의 평균 벡터
    μ 를 빼는 이유: 빼지 않으면 상품끼리 코사인이 평균 0.94 여서 상품이 구별되지 않는다.

문자열이 달라도 뜻이 가까우면 점수가 난다.
임베딩은 <TDA_OUT_DIR>/feature_embed/cache_v2/<모델·설정 해시>/ 에 캐시하고, 처음 보는 문자열만 서버에 보낸다.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import cache, config, storage

EMBEDDING_URL = os.environ.get("FEATURE_EMB_URL", "http://localhost:18001/v1/embeddings")
EMBEDDING_MODEL = os.environ.get("FEATURE_EMB_MODEL", "Qwen/Qwen3-Embedding-0.6B")
BATCH_SIZE, WORKERS = 128, 4
EPSILON = 1e-12                 # 0 으로 나누지 않게

_lock = threading.Lock()
_cache: dict = {}


def embedding_context() -> dict:
    return {"model": cache.model_identity(EMBEDDING_URL, EMBEDDING_MODEL,
                                         "FEATURE_EMB_MODEL_REVISION", "FEATURE_EMB_API_KEY"),
            "implementation": cache.implementation(_request), "dtype": "float32", "epsilon": EPSILON}


def _cache_dir() -> Path:
    context = embedding_context()
    folder = config.out_dir() / "feature_embed" / "cache_v2" / cache.digest(context)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "manifest.json").exists():
        cache.write_json(folder / "manifest.json", context)
    return folder


def _request(texts: list[str]) -> list[list[float]]:
    """Use response indices, validating completeness before caching any vector."""
    key = os.environ.get("FEATURE_EMB_API_KEY")
    response = requests.post(EMBEDDING_URL, json={"model": EMBEDDING_MODEL, "input": texts},
                             headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=600)
    response.raise_for_status()
    data = sorted(response.json()["data"], key=lambda item: item["index"])
    if [item["index"] for item in data] != list(range(len(texts))):
        raise ValueError("Embedding response indices do not match input")
    return [item["embedding"] for item in data]


def embed(texts: Iterable[str]) -> tuple[dict[str, int], np.ndarray]:
    """Per-text vectors partitioned only by embedding model and embedding settings."""
    texts = sorted(set(texts))
    folder = _cache_dir()
    with _lock, storage.file_lock(folder / ".embedding.lock"):
        values = _cache.setdefault(str(folder.resolve()), {})
        missing = []
        for text in texts:
            if text not in values:
                saved = cache.read_json(folder / (cache.digest(text) + ".json"))
                if saved is not None:
                    values[text] = saved["vector"]
                else:
                    missing.append(text)
        if missing:
            batches = [missing[i:i + BATCH_SIZE] for i in range(0, len(missing), BATCH_SIZE)]
            with ThreadPoolExecutor(WORKERS) as pool:
                raw = [v for batch in pool.map(_request, batches) for v in batch]
            new = np.asarray(raw, dtype=np.float32)
            if new.ndim != 2 or len(new) != len(missing) or not np.isfinite(new).all():
                raise ValueError("Invalid embedding shape or non-finite values")
            if values and new.shape[1] != len(next(iter(values.values()))):
                raise ValueError("Embedding dimension changed within the same model revision")
            new /= np.maximum(np.linalg.norm(new, axis=1, keepdims=True), EPSILON)
            for text, vector in zip(missing, new):
                cache.write_json(folder / (cache.digest(text) + ".json"), {"vector": vector.tolist()})
                values[text] = vector.tolist()
        # Only return requested vectors; unrelated cache entries cannot affect item means.
        vectors = np.asarray([values[text] for text in texts], dtype=np.float32) if texts else np.zeros((0, 0), np.float32)
        return {text: i for i, text in enumerate(texts)}, vectors


def embed_list(texts: list[str]) -> np.ndarray:
    """문자열 목록의 벡터를 같은 순서의 행렬로 돌려준다."""
    rows, vectors = embed(texts)
    return vectors[[rows[text] for text in texts]]


def normalize(vector: np.ndarray) -> np.ndarray:
    """벡터 하나를 길이 1로 만든다."""
    return vector / max(np.linalg.norm(vector), EPSILON)


def item_matrix(features: pd.Series, return_mean: bool = False):
    """상품마다의 feature 목록을 상품 벡터 행렬로 바꾼다.

    Args:
        features: 상품마다의 feature 목록.
        return_mean: True 면 (행렬, μ) 를 돌려준다.

    Returns:
        상품 수 × 차원 행렬. 행마다 길이가 1 이고, feature 가 없는 상품은 0 벡터다.
    """
    lists = [list(dict.fromkeys(f)) for f in features]
    rows, vectors = embed({text for texts in lists for text in texts})

    matrix = np.zeros((len(lists), vectors.shape[1]), np.float32)
    filled = np.zeros(len(lists), bool)
    for i, texts in enumerate(lists):
        if texts:
            matrix[i] = vectors[[rows[text] for text in texts]].mean(0)
            filled[i] = True

    mean = matrix[filled].mean(0)
    matrix[filled] -= mean
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), EPSILON)
    return (matrix, mean) if return_mean else matrix
