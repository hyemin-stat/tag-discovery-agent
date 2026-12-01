"""content-based 내적 추천 평가 v3 (2026-11-14): 분할 3종 × 지표 @12/@100 비교.

분할 (모두 product_code 단위, 이력 코드의 상품은 후보·정답에서 제외 → '새 코드' 찾기만 평가):
  holdout_all : 전체 기간(2018-09-20~2020-09-22) 고객별 코드 20% 숨김 (이전 버전의 split.parquet 이 있을 때만. 없으면 건너뛴다)
  holdout_y1  : 1년차(2018-09-20~2019-09-19) 고객별 코드 20% 숨김         ← val 후보
  temporal    : 이력 = 1년차 구매, 정답 = 2년차(2019-09-20~2020-09-22) 새 코드 구매 ← test 후보
고객: 이력 코드 MIN_CODES 개 이상, 정답 1개 이상, 무작위 N_EVAL 명 (seed 7). holdout_y1 과 temporal 은 같은 고객 pool 에서 뽑는다.
상품 벡터: feature 문자열마다 Qwen3-Embedding → 평균 → L2 정규화 (feature_embed.item_matrix). 2026-11-14 multi-hot 에서 변경.
고객 벡터: 이력 상품 벡터 평균. 점수: 내적.
후보: features 전 상품. POP: 이력 기간 구매 고객 수 순위 (참고용 기준치, 대조군 아님).
대조군: 기준선(v1 features) CB. paired = 새 features CB − 기준선 CB, 같은 고객 짝 bootstrap.
지표: recall, hit, precision, map, ndcg @ K in (12, 100).

agent tool 용: evaluate(features_df, split) → dict(summary, paired, per_customer, truth_table, info)
           save_truth_table(r, path) → 정답 상품별 hit·후보 순위 + 상품 속성 parquet (val 만 agent 에 준다)
실행: python -m tagevo.content_rec_eval_v3
"""
from __future__ import annotations

import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.sparse import csr_matrix

from .feature_embed import EMB_MODEL, item_matrix

from .config import Config

VERSION = "v3"
Y1 = ("2018-09-20", "2019-09-19")
Y2 = ("2019-09-20", "2020-09-22")
# 2026-11-16: 다른 데이터로 돌릴 때 기간을 환경 변수로 바꾼다 (예: TAGEVO_Y1=2015-01-01,2015-12-31). 없으면 H&M 값 그대로
import os as _os
if _os.environ.get("TAGEVO_Y1"):
    Y1, Y2 = tuple(_os.environ["TAGEVO_Y1"].split(",")), tuple(_os.environ["TAGEVO_Y2"].split(","))
HIDE_FRAC, MIN_CODES = 0.2, 5
N_EVAL, SEED = 10000, 7
KS = (12, 100)
METRICS = ("recall", "hit", "precision", "map", "ndcg")
N_BOOT, BATCH = 2000, 500
SPLITS = ("holdout_all", "holdout_y1", "temporal")


def out_dir():
    p = Config().out_dir / "feature_baseline" / VERSION
    p.mkdir(parents=True, exist_ok=True)
    return p


@lru_cache(maxsize=1)
def _articles() -> pd.DataFrame:
    A = pd.read_parquet(Config().source_dir / "articles.parquet", columns=["article_id", "product_code"])
    A["article_id"] = A.article_id.astype(str)
    return A.set_index("article_id")


@lru_cache(maxsize=1)
def _tx() -> pd.DataFrame:
    T = ds.dataset(Config().source_dir / "transactions.parquet").to_table(columns=["t_dat", "customer_id", "article_id"]).to_pandas()
    T["t_dat"] = pd.to_datetime(T.t_dat)
    T["article_id"] = T.article_id.astype(str)
    T["code"] = _articles().product_code.reindex(T.article_id).to_numpy()
    return T


def _between(T, p):
    return T[(T.t_dat >= p[0]) & (T.t_dat <= p[1])][["customer_id", "article_id", "code"]].drop_duplicates(["customer_id", "article_id"])


@lru_cache(maxsize=None)
def _split(name: str):
    """(S[customer_id, article_id, code, role], pop 순위) — 분할은 parquet 로 고정."""
    T = _tx()
    period = (Y1[0], Y2[1]) if name == "holdout_all" else Y1
    pop = _between(T, period).article_id.value_counts().index.to_numpy()
    f = out_dir() / f"split_{name}.parquet"
    if name == "holdout_all":
        v2 = Config().out_dir / "feature_baseline" / "v2" / "split.parquet"
        if not v2.exists():
            raise FileNotFoundError(f"holdout_all 분할 파일이 없다: {v2} (이 저장소의 실행 경로는 holdout_y1·temporal 만 쓴다)")
        S = pd.read_parquet(v2); S = S[S.split == "val"].drop(columns="split")
        return S, pop
    if f.exists():
        return pd.read_parquet(f), pop
    h1 = _between(T, Y1)
    nc = h1.groupby("customer_id").code.nunique()
    if name == "temporal":
        h2 = _between(T, Y2)
        h1c = h1.groupby("customer_id").code.agg(set)
        ok = nc[nc >= MIN_CODES].index
        h2 = h2[h2.customer_id.isin(ok)]
        new = h2[[cd not in h1c[c] for c, cd in zip(h2.customer_id, h2.code)]]
        pool = np.array(sorted(set(new.customer_id)))
        pick = set(np.random.default_rng(SEED).choice(pool, N_EVAL, replace=False))
        S = pd.concat([h1[h1.customer_id.isin(pick)].assign(role="hist"),
                       new[new.customer_id.isin(pick)].assign(role="truth")], ignore_index=True)
    else:  # holdout_y1
        pool = np.array(sorted(nc[nc >= MIN_CODES].index))
        rng = np.random.default_rng(SEED)
        pick = set(rng.choice(pool, N_EVAL, replace=False))
        rows = []
        for c, g in h1[h1.customer_id.isin(pick)].groupby("customer_id"):
            codes = np.array(sorted(g.code.unique()))
            hide = set(rng.choice(codes, max(1, round(HIDE_FRAC * len(codes))), replace=False))
            rows.append(g.assign(role=np.where(g.code.isin(hide), "truth", "hist")))
        S = pd.concat(rows, ignore_index=True)
    S.to_parquet(f, index=False)
    print(f"분할 저장 {f}: pool {len(pool):,}, 채점 {N_EVAL:,}")
    return S, pop


def _score(custs, tops, lab):
    out = []
    for c, items in zip(custs, tops):
        truth = lab[c]; n = len(truth)
        hit = np.array([a in truth for a in items], float)
        row = dict(cust=c, n_truth=n)
        for k in KS:
            h = hit[:k]; disc = 1 / np.log2(np.arange(2, k + 2))
            prec = np.cumsum(h) / np.arange(1, k + 1)
            row.update({f"recall@{k}": h.sum() / n, f"hit@{k}": float(h.any()), f"precision@{k}": h.sum() / k,
                        f"map@{k}": (prec * h).sum() / min(n, k), f"ndcg@{k}": (h * disc).sum() / disc[:min(n, k)].sum()})
        out.append(row)
    return pd.DataFrame(out)


def _boot(x):
    idx = np.random.default_rng(SEED).integers(0, len(x), (N_BOOT, len(x)))
    return np.quantile(x[idx].mean(1), [0.025, 0.975])


def evaluate(features: pd.DataFrame, split: str = "holdout_y1", compare: bool = True,
             customers=None, universe_codes=None) -> dict:
    """customers: 채점 고객을 이 목록으로 제한. universe_codes: 후보(와 이력·정답)를 이 product_code 들로 제한 (dev 축소 평가).
    dev 축소 평가에서는 기준선 CSV 비교(compare)를 쓰지 않는다 — 같은 축소 조건의 기준선을 따로 평가해 비교할 것."""
    t0 = time.time()
    S, pop = _split(split)
    if customers is not None:
        S = S[S.customer_id.isin(set(customers))]
    if universe_codes is not None:
        S = S[S.code.isin(set(universe_codes))]
    A = _articles(); KMAX = max(KS)
    F = features[["article_id", "features"]].copy(); F["article_id"] = F.article_id.astype(str)
    if universe_codes is not None:
        F = F[A.product_code.reindex(F.article_id).isin(set(universe_codes)).to_numpy()].reset_index(drop=True)
    if customers is not None or universe_codes is not None:
        compare = False
    items = F.article_id.to_numpy()
    iidx = pd.Series(np.arange(len(items)), index=items)
    X = item_matrix(F.features)                                              # 상품 벡터 = feature 임베딩 평균, L2 정규화
    n_feat = len({t for f in F.features for t in f})
    code_items = pd.Series(np.arange(len(items))).groupby(A.product_code.reindex(items).to_numpy()).agg(list)

    hist = S[(S.role == "hist") & S.article_id.isin(iidx.index)]
    lab = S[S.role == "truth"].groupby("customer_id").article_id.agg(set)
    custs = sorted(set(hist.customer_id) & set(lab.index))
    cidx = pd.Series(np.arange(len(custs)), index=custs)
    H = csr_matrix((np.ones(len(hist), np.float32), (cidx[hist.customer_id].to_numpy(), iidx[hist.article_id].to_numpy())),
                   shape=(len(custs), len(items)))
    U = np.asarray(csr_matrix(H.multiply(1 / np.asarray(H.sum(1)))) @ X, dtype=np.float32)   # 고객 벡터 = 이력 평균
    hcodes = S[S.role == "hist"].groupby("customer_id").code.agg(set)

    tops, XT, trows = [], np.ascontiguousarray(X.T), []
    for s in range(0, len(custs), BATCH):
        Sc = U[s:s + BATCH] @ XT
        for r, c in enumerate(custs[s:s + BATCH]):
            Sc[r, [i for cd in hcodes[c] for i in code_items.get(cd, [])]] = -np.inf
        top = np.argpartition(-Sc, KMAX, axis=1)[:, :KMAX]
        o = np.argsort(-np.take_along_axis(Sc, top, 1), axis=1)
        top = np.take_along_axis(top, o, 1)
        tops += [items[t] for t in top]
        # 정답 상품별 후보 순위: rank = 1 + (점수가 더 높은 후보 수), n_tie = 같은 점수인 다른 후보 수
        for r, c in enumerate(custs[s:s + BATCH]):
            row = Sc[r]; n_cand = int(np.isfinite(row).sum())
            tr = [a for a in lab[c] if a in iidx.index]
            sc = row[iidx[tr].to_numpy()]
            gt = (row[None, :] > sc[:, None]).sum(1); eq = (row[None, :] == sc[:, None]).sum(1) - 1
            ts = set(items[top[r]]); t12 = set(items[top[r][:12]])
            trows += [dict(customer_id=c, article_id=a, score=float(v), rank=int(g) + 1, n_tie=int(e), n_cand=n_cand,
                           hit12=a in t12, hit100=a in ts, top1=items[top[r][0]]) for a, v, g, e in zip(tr, sc, gt, eq)]
    R_cb = _score(custs, tops, lab).assign(arm="CB")
    TT = pd.DataFrame(trows)
    TT["n_hist"] = np.asarray(H.sum(1)).ravel()[cidx[TT.customer_id].to_numpy()].astype(int)

    P = pop[pd.Index(pop).isin(iidx.index)][:20000]; Pc = A.product_code.reindex(P).to_numpy()   # 후보 안의 인기 순
    R_pop = _score(custs, [[a for a, cd in zip(P, Pc) if cd not in hcodes[c]][:KMAX] for c in custs], lab).assign(arm="POP")

    R = pd.concat([R_cb, R_pop], ignore_index=True)
    cols = [f"{m}@{k}" for k in KS for m in METRICS]
    summ = R.groupby("arm")[cols].mean().reindex(["CB", "POP"])          # POP 은 참고용 기준치, 대조군 아님
    paired = None
    bf = out_dir() / f"baseline_{split}_per_customer.csv"
    if compare and bf.exists():                                           # 대조군 = 기준선 features 의 CB
        base = pd.read_csv(bf, dtype={"cust": str}); base = base[base.arm == "CB"].set_index("cust")
        a = R_cb.set_index("cust"); common = a.index.intersection(base.index)
        paired = []
        for m in cols:
            x = np.round((a.loc[common, m] - base.loc[common, m]).to_numpy(), 12); lo, hi = _boot(x)   # CSV 왕복 오차 제거
            paired.append(dict(metric=m, new=a.loc[common, m].mean(), base=base.loc[common, m].mean(), diff=x.mean(),
                               lo=lo, hi=hi, verdict="향상" if lo > 0 else ("하락" if hi < 0 else "검출하지 못함")))
        paired = pd.DataFrame(paired)
    info = dict(split=split, n_cust=len(custs), n_items=len(items), vocab=n_feat, emb_model=EMB_MODEL,
                truth_median=float(lab[custs].map(len).median()), hist_median=float(np.median(np.asarray(H.sum(1)))),
                seconds=round(time.time() - t0, 1))
    return dict(summary=summ, paired=paired, per_customer=R, truth_table=TT, info=info)


def save_truth_table(r: dict, path) -> pd.DataFrame:
    """정답 상품별 hit·순위 표에 상품 속성과 고객 이력 종류 정보를 붙여 parquet 저장 (agent 입력용)."""
    TT = r["truth_table"].copy()
    A = pd.read_parquet(Config().source_dir / "articles.parquet",
                        columns=["article_id", "product_code", "prod_name", "product_type_name", "product_group_name",
                                 "garment_group_name", "colour_group_name", "detail_desc"])
    A["article_id"] = A.article_id.astype(str)
    TT = TT.merge(A, on="article_id", how="left")
    S, _ = _split(r["info"]["split"])
    h = S[S.role == "hist"].merge(A[["article_id", "product_type_name"]], on="article_id", how="left")
    htypes = h.groupby("customer_id").product_type_name.agg(set)
    TT["kind"] = ["known_type" if t in htypes.get(c, ()) else "new_type" for c, t in zip(TT.customer_id, TT.product_type_name)]
    TT["rank_pct"] = TT["rank"] / TT.n_cand
    TT.to_parquet(path, index=False)
    return TT


if __name__ == "__main__":
    # 기준선 (v1 features) 저장: 이후 tag 실험의 대조군
    F = pd.read_parquet(Config().out_dir / "feature_baseline" / "v1" / "features.parquet", columns=["article_id", "features"])
    pd.set_option("display.width", 220)
    for sp in SPLITS:
        if sp == "holdout_all" and not (Config().out_dir / "feature_baseline" / "v2" / "split.parquet").exists():
            continue
        r = evaluate(F, sp, compare=False)
        print(f"\n== {sp} ==", json.dumps(r["info"], ensure_ascii=False)); print(r["summary"].round(4).T)
        r["per_customer"].to_csv(out_dir() / f"baseline_{sp}_per_customer.csv", index=False)
        if sp == "holdout_y1":                                            # agent 입력은 val 만
            save_truth_table(r, out_dir() / f"baseline_{sp}_truth_table.parquet")
