"""mini_eval: 적은 고객(M)·적은 후보로 프롬프트(=features) 전/후를 짝 비교하는 거르기용 평가 (2026-11-14).

고객 M 명(holdout_y1, 이력·정답 둘 다 있는 고객)마다 후보 = 정답 상품 전부 + 공유 오답 묶음에서 뽑은 오답 N_NEG 개.
공유 오답 묶음 = 1년차 인기 상위 POOL_POP 개(모델과 무관한 '어려운' 오답) + 무작위 POOL_RAND 개. 고객의 이력·정답 product_code 는 뺀다.
  어려운 오답을 비교 대상 모델의 상위 오답으로 고르면, 그 모델에게 불리한 오답만 모이므로(평균 회귀) 새 버전이 공짜로 이긴다 → 인기순으로 고른다.
점수: 평가와 같은 임베딩 모델(feature_embed.item_matrix, 중심 μ = 이 범위 상품 평균). 고객 AUC = 정답마다 (정답보다 낮은 오답 + 동점 0.5)/N_NEG 의 평균.
비교: 고객별 AUC(new) − AUC(ref), bootstrap 95% 구간, 좋아진·나빠진 고객 비율. 같은 고객·같은 후보로 두 버전을 잰다.
tag 를 다시 만들어야 하는 범위 = universe_codes(M 의 이력·정답 코드 + 공유 묶음 코드)뿐.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import content_rec_eval_v3 as ev
from .feature_embed import item_matrix

SPLIT = "holdout_y1"
N_NEG, POOL_POP, POOL_RAND = 19, 150, 150
MINI_N = 200            # 2026-11-15: 50명은 작은 프롬프트 효과의 방향을 못 맞춤(C2: 50명 5과제 +,+,−,+,− 인데 1,000명 유의 하락) → 200명
MAX_MINIS = 3           # 200명은 후보당 약 15~20분
N_BOOT = 2000


@lru_cache(maxsize=1)
def _base():
    S, pop = ev._split(SPLIT)
    ok = S.groupby("customer_id").role.agg(lambda r: {"hist", "truth"} <= set(r))
    code = ev._articles().product_code
    return S, pop, ok[ok].index.to_numpy(), code


def make_task(n_cust: int = MINI_N, seed: int = 0, exclude=()) -> dict:
    """고객·후보 고정. exclude = 쓰지 않을 고객(분석용·확인용 집합)."""
    S, pop, pool_c, code = _base()
    rng = np.random.default_rng(seed)
    cand_c = np.setdiff1d(pool_c, np.asarray(list(exclude), dtype=pool_c.dtype)) if len(exclude) else pool_c
    custs = sorted(rng.choice(cand_c, n_cust, replace=False).tolist())
    Sm = S[S.customer_id.isin(set(custs))]
    pop_part = list(pop[:POOL_POP])
    rest = np.setdiff1d(code.index.to_numpy(), pop_part)
    pool = pop_part + rng.choice(rest, POOL_RAND, replace=False).tolist()
    task = {}
    for c, g in Sm.groupby("customer_id"):
        own = set(g.code)
        hist = g[g.role == "hist"].article_id.tolist(); truth = g[g.role == "truth"].article_id.tolist()
        okp = [a for a in pool if code.get(a) not in own]
        hard = [a for a in okp[:POOL_POP] if a in set(pop_part)]
        easy = [a for a in okp if a not in set(pop_part)]
        nh = N_NEG // 2 + 1
        neg = rng.choice(hard, min(nh, len(hard)), replace=False).tolist() + rng.choice(easy, N_NEG - min(nh, len(hard)), replace=False).tolist()
        task[c] = dict(hist=hist, truth=truth, neg=neg)
    arts = sorted({a for t in task.values() for k in ("hist", "truth", "neg") for a in t[k]})
    return dict(customers=custs, task=task, articles=arts, universe_codes=sorted({code[a] for a in arts}), seed=seed)


def auc_per_customer(features: pd.DataFrame, task: dict) -> pd.Series:
    F = features[["article_id", "features"]].copy(); F["article_id"] = F.article_id.astype(str)
    F = F[F.article_id.isin(set(task["articles"]))].reset_index(drop=True)
    X = item_matrix(F.features)
    ix = pd.Series(np.arange(len(F)), index=F.article_id)
    out = {}
    for c, t in task["task"].items():
        h = [a for a in t["hist"] if a in ix.index]
        if not h:
            continue
        u = X[ix[h].to_numpy()].mean(0)
        sn = X[ix[[a for a in t["neg"] if a in ix.index]].to_numpy()] @ u
        st = X[ix[[a for a in t["truth"] if a in ix.index]].to_numpy()] @ u
        if len(st) == 0 or len(sn) == 0:
            continue
        out[c] = float((((st[:, None] > sn[None, :]) + 0.5 * (st[:, None] == sn[None, :])).mean(1)).mean())
    return pd.Series(out)


def compare(new: pd.DataFrame, ref: pd.DataFrame, task: dict) -> dict:
    a, b = auc_per_customer(new, task), auc_per_customer(ref, task)
    common = a.index.intersection(b.index)
    x = (a[common] - b[common]).to_numpy()
    idx = np.random.default_rng(0).integers(0, len(x), (N_BOOT, len(x)))
    lo, hi = np.quantile(x[idx].mean(1), [0.025, 0.975])
    return dict(n=len(x), auc_new=round(float(a[common].mean()), 4), auc_ref=round(float(b[common].mean()), 4),
                diff=round(float(x.mean()), 4), lo=round(float(lo), 4), hi=round(float(hi), 4),
                improved=round(float((x > 0).mean()), 3), worsened=round(float((x < 0).mean()), 3),
                verdict="향상" if lo > 0 else ("하락" if hi < 0 else "검출하지 못함"))
