"""get_failure_cases: 반복적으로 추천에 실패하는 상품(묶음)과 그 근거 (2026-11-14). val(holdout_y1) 만 본다.

1) 묶기: truth 표(정답 상품별 후보 순위)를 level(product_code / product_type / article)로 묶어
   n_truth(정답으로 숨겨진 횟수), 순위 백분위 중앙값, hit@100 비율. n_truth >= min_count 중 sort 기준 상위 n 개.
   sort = "rank"(순위가 가장 나쁜) / "volume"(놓친 정답 수가 가장 많은) / "worsened"(ref 보다 순위가 가장 많이 떨어진, ref 필요)
2) 묶음마다:
   - 상품 정보: 이름·메타·설명·현재 features (+ ref 가 있으면 features_ref)
   - 같이 산 상품: 이 상품이 정답으로 숨겨진 고객들의 이력에 많이 나온 product_code 상위 co_top 개 + 그 features
   - 사례마다 정답과 함께 팔린 상품 (2026-11-15 추가, co_cf 개): 평가 split 고객을 전부 뺀 1년차 거래에서
     정답 product_code 와 함께 구매된 정도(코사인 = 함께 산 고객 수 / sqrt(각 구매자 수의 곱), 함께 산 고객 CO_MIN 명 이상)가 큰 순.
     현재 버전(source)의 tag 가 있는 상품만 보여 주고, 지금 tag 로 본 정답과의 벡터 코사인을 붙인다.
     → '여러 고객이 같이 사는데 지금 tag 로는 먼 상품'이 보인다. tag 생성 LLM 에는 이 정보가 들어가지 않는다 (Agent 의 분석 재료일 뿐).
   - 사례 cases_per_group 건 (2026-11-15 개정):
       정답 상품(설명·features·순위), 경쟁 상품(정답보다 위에 온 오답 상위 n_comp 개, 평가와 같은 점수로 다시 계산),
       고객 이력 요약(전체 상품 종류 분포, 이력에 자주 나온 tag), 이력 중 정답과 가까운 상품·1위 경쟁 상품과 가까운 상품,
       점수 기여: 메타 몫 / tag 몫으로 나누고, tag 마다 기여와 '가까운 이력 tag 상위 3'
     (평가와 같은 임베딩 모델: v_i = normalize(mean_s e_s − μ), u = mean_h v_h,
      score = Σ_s (e_s − μ)·u / (|T_i|·‖mean e − μ‖) 를 feature s 별로 분해. 기여 합 = 평가 점수.
      기여는 고객 벡터 전체와의 값이다. '가까운 이력 tag' 는 읽기 돕는 이름표일 뿐 기여의 출처가 아니다.
      기여는 빼면 줄어드는 양이 아니다: tag 를 빼면 n·정규화가 바뀌어 다른 tag 몫도 바뀐다)

source = "baseline"(noun chunk 기준선) 또는 tag_llm prompt_id. ref = 비교 버전("baseline" 또는 prompt_id, 없으면 None).
dev = dev 범위 id (예: "c1000_p10000_s7"). 주면 그 dev 실행의 truth 표를 쓰고, μ·고객 이력도 dev 범위로 계산한다 (= dev 평가와 같은 조건).
dev 를 안 주면 전체 val 평가 결과를 쓴다.
"""
from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

from . import content_rec_eval_v3 as ev
from .feature_embed import embed, item_matrix
from .keybert_features import META_FIELDS, _val
from .tag_llm import root

SPLIT = "holdout_y1"
DESC_CHARS = 200
HIST_DESC = 120
CO_MIN = 5              # 함께 산 고객이 이 수 미만이면 '함께 팔린 상품'으로 보지 않는다


def _paths(source: str, dev: str | None):
    """(truth 표 경로, features 경로)."""
    fb = ev.Config().out_dir / "feature_baseline" / "v1" / "features.parquet"
    ff = fb if source == "baseline" else root() / source / "features.parquet"
    if dev:
        d = root() / "dev" / dev
        return (d / "baseline_truth_table.parquet" if source == "baseline" else d / source / "truth_table.parquet"), ff
    if source == "baseline":
        return ev.out_dir() / f"baseline_{SPLIT}_truth_table.parquet", ff
    return root() / source / f"eval_{SPLIT}" / "truth_table.parquet", ff


@lru_cache(maxsize=1)
def _articles():
    A = pd.read_parquet(ev.Config().source_dir / "articles.parquet",
                        columns=["article_id", "product_code", "prod_name", "product_type_name", "garment_group_name",
                                 "colour_group_name", "perceived_colour_value_name", "graphical_appearance_name", "detail_desc"])
    A["article_id"] = A.article_id.astype(str)
    return A.set_index("article_id")


@lru_cache(maxsize=1)
def _dev_spec(dev: str):
    return json.loads((root() / "dev" / dev / "spec.json").read_text())


@lru_cache(maxsize=6)
def _load(source: str, dev: str | None):
    """(truth 표, article→features, μ, 고객→이력 article 목록) — 평가와 같은 조건."""
    tp, fp = _paths(source, dev)
    T = pd.read_parquet(tp)
    F = pd.read_parquet(fp, columns=["article_id", "features"]); F["article_id"] = F.article_id.astype(str)
    S, _ = ev._split(SPLIT)
    if dev:
        sp = _dev_spec(dev); codes = set(sp["codes"])
        F = F[_articles().product_code.reindex(F.article_id).isin(codes).to_numpy()]
        S = S[S.customer_id.isin(set(sp["customers"])) & S.code.isin(codes)]
    F = F.reset_index(drop=True)
    feats = dict(zip(F.article_id, (list(f) for f in F.features)))
    X, mu = item_matrix(F.features, return_mu=True)                     # 평가와 같은 상품 벡터·중심 μ
    hist = S[(S.role == "hist") & S.article_id.isin(feats.keys())].groupby("customer_id").article_id.agg(list)
    truths = S[S.role == "truth"].groupby("customer_id").article_id.agg(list)
    ids = F.article_id.to_numpy(); codes = _articles().product_code.reindex(ids).to_numpy()
    return T, feats, mu, hist, dict(X=X, ids=ids, codes=codes, ix=pd.Series(np.arange(len(ids)), index=ids), truths=truths)


@lru_cache(maxsize=1)
def _copurchase():
    """함께 구매 통계 (code→열 번호, 고객×코드 희소행렬 csr·csc, 코드별 구매자 수).
    1년차 거래에서 평가 split(holdout_y1) 고객 전부를 뺀다 → 분석용·미니·확인·최종 고객의 구매(숨긴 정답 포함)가 들어가지 않는다."""
    from scipy.sparse import csr_matrix
    S, _ = ev._split(SPLIT)
    T = ev._between(ev._tx(), ev.Y1)
    T = T[~T.customer_id.isin(set(S.customer_id))][["customer_id", "code"]].dropna().drop_duplicates()
    cu = pd.factorize(T.customer_id)[0]; ci = pd.Categorical(T.code)
    X = csr_matrix((np.ones(len(T), np.float32), (cu, ci.codes)), shape=(cu.max() + 1, len(ci.categories)))
    return pd.Series(np.arange(len(ci.categories)), index=np.asarray(ci.categories)), X, X.tocsc(), np.asarray(X.sum(0)).ravel()


@lru_cache(maxsize=4)
@lru_cache(maxsize=4)
def _bought(dev: str):
    """(고객, article) → 1년차에 처음 산 달 'YYYY-MM' (분석용 고객만). 선호가 계절에 따라 다른지 보라고 실패 사례에 붙인다 (2026-11-15)."""
    T = ev._tx()
    T = T[(T.t_dat >= ev.Y1[0]) & (T.t_dat <= ev.Y1[1]) & T.customer_id.isin(set(_dev_spec(dev)["customers"]))]
    return T.groupby(["customer_id", "article_id"]).t_dat.min().dt.strftime("%Y-%m").to_dict()


def _feats_by_code(source: str):
    """product_code → (대표 article, 그 features). 그 버전의 tag 가 있는 코드만 (dev 범위 밖 상품도 포함)."""
    fp = _paths(source, None)[1]
    F = pd.read_parquet(fp); F["article_id"] = F.article_id.astype(str)
    if "has_tags" in F.columns:
        F = F[F.has_tags]
    F = F[F.article_id.isin(_articles().index)].sort_values("article_id")
    F["code"] = _articles().product_code.reindex(F.article_id).to_numpy()
    F = F.drop_duplicates("code")
    return {c: (a, list(f)) for c, a, f in zip(F.code, F.article_id, F.features)}


def co_purchased(code: str, source: str, k: int = 3) -> list[dict]:
    """code 와 함께 팔린 상품 상위 k (그 버전 tag 가 있는 것만). n_both = 둘 다 산 고객 수, n_target = 정답 구매자 수."""
    idx, Xr, Xc, n = _copurchase()
    if k <= 0 or code not in idx.index:
        return []
    j = int(idx[code]); buyers = Xc[:, j].indices
    if not len(buyers):
        return []
    c = np.asarray(Xr[buyers].sum(0)).ravel(); c[j] = 0
    cos = np.where(c >= CO_MIN, c / np.sqrt(np.maximum(n[j] * n, 1)), 0)
    fc, cats, out = _feats_by_code(source), idx.index.to_numpy(), []
    for i in np.argsort(-cos)[:200]:
        if cos[i] <= 0 or len(out) == k:
            break
        if cats[i] in fc:
            out.append(dict(code=cats[i], n_both=int(c[i]), n_target=int(n[j]), co=round(float(cos[i]), 3)))
    return out


def _emb(f):
    idx, E = embed(f)
    return E[[idx[t] for t in f]]


def _ivec(f, mu):                 # 평가와 같은 상품 벡터 (임베딩 평균 − μ, L2 정규화)
    m = _emb(f).mean(0) - mu
    return m / max(np.linalg.norm(m), 1e-12)


def _meta(a) -> set:
    r = _articles().loc[a]
    return {v for v in (_val(r[c]) for c in META_FIELDS) if v}


def _item(a, feats, short=False, feats_ref=None, desc=None):
    r = _articles().loc[a]
    d = dict(article_id=a, product_code=r.product_code, name=r.prod_name, type=r.product_type_name,
             colour=r.colour_group_name, features=feats.get(a, []))
    meta = _meta(a)
    d["tags"] = [x for x in d["features"] if x not in meta]             # 메타를 뺀 tag (프롬프트가 만든 부분)
    if feats_ref is not None:
        d["features_ref"] = feats_ref.get(a, [])
        d["tags_ref"] = [x for x in d["features_ref"] if x not in meta]
    if not short or desc:
        d.update(group=r.garment_group_name,
                 description=(r.detail_desc[:desc or DESC_CHARS] if isinstance(r.detail_desc, str) else ""))
    return d


def _contrib(u, hist_tags, a, feats, mu, k=6):
    """정답·경쟁 상품 점수를 feature 별로 분해. 메타 몫 / tag 몫, tag 마다 기여와 가까운 이력 tag 상위 3."""
    f = list(dict.fromkeys(feats.get(a, [])))
    if not f or u is None:
        return dict(score=0.0, meta=0.0, tags=0.0, top=[], meta_items=[])
    Es = _emb(f); m = Es.mean(0) - mu; nrm = max(np.linalg.norm(m), 1e-12)
    c = (Es - mu) @ u / (len(f) * nrm)                                # feature 별 기여, 합 = 점수
    meta = _meta(a); ism = np.array([x in meta for x in f])
    near = []
    if hist_tags:
        cos = Es @ _emb(hist_tags).T
        near = [[(hist_tags[j], round(float(cos[i, j]), 2)) for j in np.argsort(-cos[i])[:3]] for i in range(len(f))]
    tags = sorted([(f[i], float(c[i]), near[i] if near else []) for i in range(len(f)) if not ism[i]], key=lambda x: -x[1])
    return dict(score=round(float(c.sum()), 4), meta=round(float(c[ism].sum()), 4), tags=round(float(c[~ism].sum()), 4),
                meta_items=[(f[i], round(float(c[i]), 4)) for i in range(len(f)) if ism[i]],
                top=[dict(feature=t, contrib=round(v, 4), near=nb) for t, v, nb in tags[:k]])


def get_failure_cases(source: str = "baseline", dev: str | None = None, ref: str | None = None,
                      level: str = "product_code", kind: str | None = None, min_count: int = 5, n: int = 10,
                      sort: str = "rank", cases_per_group: int = 3, co_top: int = 8, hist_near: int = 4, hist_comp: int = 2,
                      hist_other: int = 2, n_comp: int = 3, co_cf: int = 3,
                      seed: int = 7) -> dict:
    T, feats, mu, hist, M = _load(source, dev)
    bought = _bought(dev) if dev else {}
    A = _articles()
    feats_ref = None
    if ref is not None:
        R, feats_ref, *_ = _load(ref, dev)
        T = T.merge(R[["customer_id", "article_id", "rank", "rank_pct"]].rename(columns={"rank": "rank_ref", "rank_pct": "rank_pct_ref"}),
                    on=["customer_id", "article_id"], how="left")
        T["delta_pct"] = T.rank_pct - T.rank_pct_ref                   # + 면 이 버전에서 순위가 나빠짐
    elif sort == "worsened":
        raise ValueError('sort="worsened" 는 ref 가 필요합니다')
    if kind:
        T = T[T.kind == kind]
    key = {"product_code": "product_code", "product_type": "product_type_name", "article": "article_id"}[level]
    agg = dict(n_truth=("rank", "size"), rank_pct_median=("rank_pct", "median"), hit100=("hit100", "mean"),
               n_customers=("customer_id", "nunique"))
    if ref is not None:
        agg.update(rank_pct_median_ref=("rank_pct_ref", "median"), delta_pct_median=("delta_pct", "median"))
    G = T.groupby(key).agg(**agg)
    G = G[G.n_truth >= min_count]
    G["missed"] = G.n_truth * (1 - G.hit100)
    by = {"rank": ["rank_pct_median", "n_truth"], "volume": ["missed", "rank_pct_median"],
          "worsened": ["delta_pct_median", "n_truth"]}[sort]
    G = G.sort_values(by, ascending=False)
    overall = dict(rows=len(T), hit100=round(float(T.hit100.mean()), 4), rank_pct_median=round(float(T.rank_pct.median()), 4),
                   groups_eligible=len(G))
    if ref is not None:
        overall.update(rank_pct_median_ref=round(float(T.rank_pct_ref.median()), 4),
                       share_improved=round(float((T.delta_pct < 0).mean()), 4), share_worsened=round(float((T.delta_pct > 0).mean()), 4))
    rng = np.random.default_rng(seed)
    groups = []
    for g, row in G.head(n).iterrows():
        Tg = T[T[key] == g]
        rep = Tg.article_id.value_counts().index[0]                       # 묶음 대표 상품
        custs = Tg.customer_id.unique()
        co = Counter(cd for c in custs for cd in {A.at[a, "product_code"] for a in hist.get(c, [])})   # 고객당 코드 1번
        co_items = []
        for code, cnt in co.most_common(co_top):
            a0 = A.index[A.product_code == code][0]
            co_items.append(dict(share=round(cnt / len(custs), 3), **_item(a0, feats, short=True)))
        cases = []
        X, ix, codes, ids = M["X"], M["ix"], M["codes"], M["ids"]
        first = Tg.drop_duplicates("customer_id")                          # 사례마다 다른 고객
        for i in rng.choice(len(first), min(cases_per_group, len(first)), replace=False):
            t = first.iloc[i]; h = [a for a in hist.get(t.customer_id, []) if a in ix.index]
            u = X[ix[h].to_numpy()].mean(0) if h else None              # 고객 벡터 (평가와 같음)
            tr = set(M["truths"].get(t.customer_id, []))
            hcodes = {A.at[a, "product_code"] for a in h}
            # 경쟁 상품: 평가와 같은 후보(이력 코드 제외)에서 정답이 아닌 상위 n_comp 개
            sc = X @ u if u is not None else np.zeros(len(ids))
            bad = np.isin(codes, list(hcodes)) | np.isin(ids, list(tr))
            sc_m = np.where(bad, -np.inf, sc)
            comp, seen_c = [], set()                                     # 디자인(product_code)당 하나 (색상 변형 중복 제외)
            for j in np.argsort(-sc_m)[:200]:
                if codes[j] not in seen_c:
                    seen_c.add(codes[j]); comp.append(ids[j])
                if len(comp) == n_comp:
                    break
            meta_all = set().union(*(_meta(a) for a in h)) if h else set()
            htags = list(dict.fromkeys(x for a in h for x in feats[a] if x not in meta_all))
            tag_cnt = Counter(x for a in h for x in dict.fromkeys(feats[a]) if x not in meta_all)
            types = Counter(A.at[a, "product_type_name"] for a in h)
            vt = X[ix[t.article_id]] if t.article_id in ix.index else None
            def hrow(j, cos):
                a = h[j]
                return dict(**_item(a, feats, short=True, desc=HIST_DESC), cos=None if cos is None else round(float(cos), 3),
                            bought=bought.get((t.customer_id, a)))

            def near_hist(v, k, skip=()):
                if v is None or not h:
                    return []
                s_ = X[ix[h].to_numpy()] @ v
                return [hrow(j, s_[j]) for j in np.argsort(-s_) if h[j] not in skip][:k]
            case = dict(customer_id=t.customer_id, n_hist=int(t.n_hist), truth_rank=int(t["rank"]), n_cand=int(t.n_cand),
                        truth=dict(**_item(t.article_id, feats, feats_ref=feats_ref), bought=bought.get((t.customer_id, t.article_id))))
            if ref is not None and pd.notna(t.rank_ref):
                case["truth_rank_ref"] = int(t.rank_ref)
            case.update(
                history_summary=dict(n_items=len(h), types=types.most_common(10),
                                     frequent_tags=[(x, n_) for x, n_ in tag_cnt.most_common(12) if n_ >= 2]),
                history_near_truth=near_hist(vt, hist_near),
                history_near_comp1=[],
                history_other=[],
                competitors=[dict(**_item(a, feats, short=True, desc=100), score=round(float(sc[ix[a]]), 4),
                                  contribution=_contrib(u, htags, a, feats, mu)) for a in comp],
                contribution_truth=_contrib(u, htags, t.article_id, feats, mu),
                top1_matches_eval=bool(comp and comp[0] == t.top1))
            cf = []                                                    # 정답과 함께 팔린 상품 (평가 밖 고객의 구매 기록)
            for nb in co_purchased(A.at[t.article_id, "product_code"], source, co_cf):
                a0, f0 = _feats_by_code(source)[nb["code"]]
                cf.append(dict(**_item(a0, {a0: f0}, short=True, desc=HIST_DESC), n_both=nb["n_both"], n_target=nb["n_target"],
                               in_history=nb["code"] in hcodes,
                               cos=None if vt is None else round(float(_ivec(list(dict.fromkeys(f0)), mu) @ vt), 3)))
            case["co_purchased"] = cf
            shown = {x["article_id"] for x in case["history_near_truth"]}
            if comp:
                case["history_near_comp1"] = near_hist(X[ix[comp[0]]], hist_comp, skip=shown)
                shown |= {x["article_id"] for x in case["history_near_comp1"]}
            rest = [j for j, a in enumerate(h) if a not in shown]          # 나머지 이력에서 고르게 (이력 전체 성향)
            if rest:
                pick = sorted(rng.choice(rest, min(hist_other, len(rest)), replace=False))
                case["history_other"] = [hrow(j, None) for j in pick]
            cases.append(case)
        gd = dict(group=str(g), n_truth=int(row.n_truth), n_customers=int(row.n_customers),
                  rank_pct_median=round(float(row.rank_pct_median), 4), hit100=round(float(row.hit100), 4))
        if ref is not None:
            gd.update(rank_pct_median_ref=round(float(row.rank_pct_median_ref), 4), delta_pct_median=round(float(row.delta_pct_median), 4))
        groups.append(dict(**gd, item=_item(rep, feats, feats_ref=feats_ref), co_purchased=co_items, cases=cases))
    return dict(source=source, ref=ref, dev=dev, split=SPLIT, level=level, kind=kind, sort=sort, overall=overall, groups=groups)


if __name__ == "__main__":
    import sys
    r = get_failure_cases(level=sys.argv[1] if len(sys.argv) > 1 else "product_code", n=1, cases_per_group=1, co_top=4)
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
