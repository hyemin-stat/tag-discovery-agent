"""고정 상품 평가 (2026-11-15): 상품을 고정하고 고객을 늘려, 후보 프롬프트끼리 같은 조건에서 비교한다. 거르기·점수순 기록용.

왜: LLM 비용은 상품 수에 붙고 구매 기록은 공짜다. 고객을 뽑는 미니 평가(200명, 상품 약 3천 개)는 구간이 ±0.012 였다.
    인기 상위 상품 K 개를 고정하면 tag 생성은 K 개뿐이고, 이력·정답이 그 안에 있는 고객 수천 명을 쓸 수 있다 (확인 실험: ±0.003, 순서는 기존 평가와 같음).

집합: tag_llm/fixed_sets/<name>/spec.json  {codes, customers}
  codes     = 1년차 구매자 수 상위 K 개 product_code (구매자 수는 평가 split 고객을 뺀 거래로 센다 = failure_cases._copurchase)
  customers = holdout_y1 평가 고객 중 exclude(최종·분석용·확인용 고객)를 빼고, 이력과 정답이 둘 다 codes 안에 하나 이상 있는 고객
점수: 평가와 같은 상품 벡터(feature_embed.item_matrix, μ = codes 의 article 평균). 고객 벡터 = codes 안 이력의 평균.
      고객 AUC = 정답마다 (정답보다 낮은 오답 + 동점 0.5) / 오답 수 의 평균. 오답 = codes 의 article 중 그 고객이 산 코드가 아닌 것 전부.
결과: tag_llm/fixed_sets/<name>/<prompt_id|baseline>/per_customer.csv

한계: 인기 상품 안에서의 순위라 최종 지표(균등 무작위 오답 AUC)와 크기가 다르다. 방향을 거르는 용도이고, 확인·최종 판정은 auc_eval 이 한다.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import content_rec_eval_v3 as ev
from . import failure_cases as FC
from . import mini_eval as ME
from . import tag_llm as TL
from .feature_embed import item_matrix

N_BOOT = 2000
DEFAULT = "fix2000"
SETS = {
    "fix2000": dict(k=2000, exclude_devs=("c300_p4000_s8_xc1000_p10000_s7", "c500_p5000_s7"), exclude_sets=("final2000",)),
}


def set_dir(name: str = DEFAULT):
    d = TL.root() / "fixed_sets" / name; d.mkdir(parents=True, exist_ok=True)
    return d


def make_set(name: str = DEFAULT) -> dict:
    f = set_dir(name) / "spec.json"
    if f.exists():
        return json.loads(f.read_text())
    from .auc_eval import customers_of
    cfg = SETS[name]
    idx, _, _, n = FC._copurchase()                                    # 평가 고객을 뺀 1년차 구매자 수
    ok = set(TL.product_inputs().product_code)
    codes = [c for c in idx.index[np.argsort(-n)] if c in ok][:cfg["k"]]
    ex = {c for d in cfg["exclude_devs"] for c in FC._dev_spec(d)["customers"]} | {c for s in cfg["exclude_sets"] for c in customers_of(s)}
    S, _, _, _ = ME._base()
    Su = S[~S.customer_id.isin(ex) & S.code.isin(set(codes))]
    has = Su.groupby("customer_id").role.agg(lambda r: {"hist", "truth"} <= set(r))
    spec = dict(name=name, k=cfg["k"], codes=sorted(codes), customers=sorted(has[has].index.tolist()),
                exclude_devs=list(cfg["exclude_devs"]), exclude_sets=list(cfg["exclude_sets"]))
    f.write_text(json.dumps(spec))
    return spec


@lru_cache(maxsize=2)
def _task(name: str = DEFAULT) -> dict:
    spec = make_set(name); codes = set(spec["codes"])
    A = TL.articles(); A = A[A.product_code.isin(codes)].sort_values("article_id").reset_index(drop=True)
    ix = pd.Series(np.arange(len(A)), index=A.article_id.astype(str)); acode = A.product_code.to_numpy()
    S, _, _, _ = ME._base()
    S = S[S.customer_id.isin(set(spec["customers"]))]
    own = S.groupby("customer_id").code.agg(lambda c: list(set(c)))        # 그 고객이 산 코드 전부 (집합 밖 포함)
    Su = S[S.article_id.astype(str).isin(ix.index)]
    rows = {}
    for c, g in Su.groupby("customer_id"):
        a = g.article_id.astype(str)
        h, t = ix[a[g.role == "hist"]].to_numpy(), ix[a[g.role == "truth"]].to_numpy()
        if len(h) and len(t):
            rows[c] = (h, t, ~np.isin(acode, own[c]))
    return dict(articles=A.article_id.astype(str).tolist(), rows=rows)


def auc_per_customer(features: pd.DataFrame, name: str = DEFAULT) -> pd.Series:
    task = _task(name)
    F = features[["article_id", "features"]].copy(); F["article_id"] = F.article_id.astype(str)
    X = item_matrix(F.set_index("article_id").features.reindex(task["articles"]).map(lambda f: list(f) if isinstance(f, (list, np.ndarray)) else []))
    out = {}
    for c, (h, t, neg) in task["rows"].items():
        s = X @ X[h].mean(0); sn = np.sort(s[neg]); st = s[t]
        out[c] = float(((np.searchsorted(sn, st, "left") + np.searchsorted(sn, st, "right")) / 2 / len(sn)).mean())
    return pd.Series(out)


def evaluate(prompt: str | None, name: str = DEFAULT, workers: int = TL.WORKERS) -> pd.Series:
    """prompt=None 이면 기준선(noun chunk). 고객별 AUC (있으면 캐시). 고정 상품의 tag 가 없으면 만든다."""
    pid = "baseline" if prompt is None else TL.prompt_id(prompt)
    f = set_dir(name) / pid / "per_customer.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"customer_id": str}).set_index("customer_id").auc
    if prompt is None:
        from .auc_eval import _baseline_features
        F = _baseline_features()
    else:
        gen = TL.run(prompt, make_set(name)["codes"], workers=workers)
        if gen["failed"]:
            print(f"[fixed_eval] {pid} tag 생성 실패 {gen['failed']}개 — 그 상품은 메타만으로 평가됨", flush=True)
        F = TL.build_features(prompt)
    a = auc_per_customer(F, name).rename("auc")
    f.parent.mkdir(exist_ok=True)
    a.rename_axis("customer_id").to_frame().to_csv(f)
    return a


def cached(pid: str, name: str = DEFAULT) -> pd.Series | None:
    """이미 채점한 결과만 읽는다 (없으면 None — tag 를 만들지 않는다)."""
    f = set_dir(name) / pid / "per_customer.csv"
    return pd.read_csv(f, dtype={"customer_id": str}).set_index("customer_id").auc if f.exists() else None


def paired(new: pd.Series, ref: pd.Series) -> dict:
    """mini_eval.compare 와 같은 모양 (도구·기록이 그대로 읽는다)."""
    k = new.index.intersection(ref.index)
    x = (new[k] - ref[k]).to_numpy()
    lo, hi = np.quantile(x[np.random.default_rng(0).integers(0, len(x), (N_BOOT, len(x)))].mean(1), [0.025, 0.975])
    return dict(n=len(x), auc_new=round(float(new[k].mean()), 4), auc_ref=round(float(ref[k].mean()), 4), diff=round(float(x.mean()), 4),
                lo=round(float(lo), 4), hi=round(float(hi), 4), improved=round(float((x > 0).mean()), 3), worsened=round(float((x < 0).mean()), 3),
                verdict="향상" if lo > 0 else ("하락" if hi < 0 else "검출하지 못함"))


def compare(prompt: str | None, ref_prompt: str | None, name: str = DEFAULT) -> dict:
    return paired(evaluate(prompt, name), evaluate(ref_prompt, name))


def missing_codes(pid: str, name: str = DEFAULT) -> int:
    """그 프롬프트의 tag 캐시에 없는 고정 상품 수 (= 새로 만들어야 하는 수)."""
    f = TL.root() / pid / "tags.jsonl"
    done = {json.loads(l)["product_code"] for l in f.open()} if f.exists() else set()
    return len(set(make_set(name)["codes"]) - done)
