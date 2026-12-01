"""feature 문자열 임베딩과 상품 벡터 (2026-11-14). 평가·실패 사례 분석이 같이 쓴다.

상품 벡터 v_i = normalize( mean_{t ∈ features(i)} e_t − μ ),  e_t = Qwen3-Embedding(t) (L2 정규화)
  μ = 평가하는 features 집합의 상품 평균 벡터(mean_i mean_t e_t). 2026-11-14 중심화 추가:
  중심화 없이는 상품끼리 코사인 평균 0.94(이방성)로 변별력이 없었다. 상품 평균을 쓰는 이유 = 순위를 매기는 상품 분포의
  공통 방향을 빼고, agent 가 희귀 문자열을 늘려도 μ 가 흔들리지 않게.
→ 문자열이 달라도 뜻이 가까운 feature 끼리 점수가 난다 (multi-hot 은 문자열이 같아야만 났다).
캐시: Config().out_dir/feature_embed/<모델>/ keys.json + vecs.npy (문자열 → 벡터, 새 문자열만 추가로 임베딩)
"""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from .config import Config

EMB_URL = os.environ.get("FEATURE_EMB_URL", "http://localhost:18001/v1/embeddings")
EMB_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMB_BATCH, EMB_WORKERS = 128, 4
CENTER = True

_lock = threading.Lock()
_mem: dict = {}


def _dir():
    p = Config().out_dir / "feature_embed" / EMB_MODEL.split("/")[-1]
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load():
    if not _mem:
        d = _dir()
        keys = json.loads((d / "keys.json").read_text()) if (d / "keys.json").exists() else []
        vecs = np.load(d / "vecs.npy") if keys else np.zeros((0, 0), np.float32)
        _mem.update(keys=keys, idx={k: i for i, k in enumerate(keys)}, vecs=vecs)
    return _mem


def _post(texts):
    r = requests.post(EMB_URL, json={"model": EMB_MODEL, "input": texts}, timeout=600)
    r.raise_for_status()
    return [x["embedding"] for x in r.json()["data"]]


def embed(strings) -> tuple[dict, np.ndarray]:
    """문자열 목록 → (문자열→행 번호, 정규화된 벡터 행렬). 캐시에 없는 것만 서버에 보낸다."""
    m = _load()
    new = sorted({s for s in strings if s not in m["idx"]})
    if new:
        chunks = [new[i:i + EMB_BATCH] for i in range(0, len(new), EMB_BATCH)]
        with ThreadPoolExecutor(EMB_WORKERS) as ex:
            out = [v for vs in ex.map(_post, chunks) for v in vs]
        V = np.asarray(out, np.float32)
        V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        with _lock:
            m["vecs"] = V if m["vecs"].size == 0 else np.vstack([m["vecs"], V])
            for s in new:
                m["idx"][s] = len(m["keys"]); m["keys"].append(s)
            d = _dir()
            np.save(d / "vecs.npy", m["vecs"]); (d / "keys.json").write_text(json.dumps(m["keys"], ensure_ascii=False))
        print(f"  feature 임베딩 새로 {len(new):,}개 (캐시 {len(m['keys']):,})", flush=True)
    return m["idx"], m["vecs"]


def item_matrix(features: pd.Series, center: bool | None = None, return_mu: bool = False):
    """features(list) 열 → 상품 벡터 행렬 (n_items × dim, 행마다 L2=1). feature 가 없는 상품은 0 벡터.
    center: 상품 평균 μ 를 빼고 정규화 (기본 CENTER). return_mu=True 면 (X, μ) 를 돌려준다 (기여 분해용)."""
    center = CENTER if center is None else center
    lists = [list(dict.fromkeys(f)) for f in features]
    idx, E = embed({t for f in lists for t in f})
    X = np.zeros((len(lists), E.shape[1]), np.float32)
    has = np.zeros(len(lists), bool)
    for i, f in enumerate(lists):
        if f:
            X[i] = E[[idx[t] for t in f]].mean(0); has[i] = True
    mu = X[has].mean(0) if center else np.zeros(E.shape[1], np.float32)
    X[has] -= mu
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return (X, mu) if return_mu else X
