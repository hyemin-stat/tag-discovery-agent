"""공유 오답 묶음 AUC 평가 (2026-11-15). 확인(500명)·최종(2,000명) 평가에 쓴다.

전체 후보 AUC(정답보다 낮은 후보 비율) 는 순위에 선형이라, 오답을 '균등 무작위'로 뽑은 표본 AUC 가 그 편향 없는 추정치다
(Krichene & Rendle, KDD 2020: 상위 K 지표와 달리 AUC 는 표본 평가와 일관). 그래서 전체 4.7만 상품의 tag 대신
고객 표본의 이력·정답 상품 + 공유 오답 묶음(n_pool 개)만 tag 가 있으면 된다.

집합(set): tag_llm/auc_sets/<name>/spec.json  {customers, pool(article_id), codes(tag 가 필요한 product_code)}
  - pool = 카탈로그 article 균등 무작위 (mini_eval 의 '인기 절반' 묶음과 다름 — 그쪽은 거르기용)
  - 고객마다 오답 = pool 중 그 고객의 이력·정답 product_code 가 아닌 것 전부
결과: tag_llm/auc_sets/<name>/<prompt_id|baseline>/per_customer.csv (customer_id, auc)
점수·중심 μ 는 mini_eval.auc_per_customer 와 같다 (feature_embed.item_matrix, μ = 집합 상품 평균).

정해 둔 집합:
  confirm500 = 확인 단계. 고객 = c500_p5000_s7 의 500명, pool 1,000
  final2000  = 최종 결론용. 고객 = Agent 가 본 적 없는 2,000명(dev1000·분석용 A 제외, 미니 과제도 이 고객을 뺀다), pool 1,000
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import content_rec_eval_v3 as ev
from . import mini_eval as ME
from . import tag_llm as TL

SPLIT = "holdout_y1"
N_POOL = 1000
N_BOOT = 2000
SETS = {
    "confirm500": dict(customers_from="c500_p5000_s7", n_pool=N_POOL, seed=21),
    "final2000": dict(n_cust=2000, exclude_devs=("c1000_p10000_s7", "c300_p4000_s8_xc1000_p10000_s7"), n_pool=N_POOL, seed=22),
}


def set_dir(name: str):
    d = TL.root() / "auc_sets" / name; d.mkdir(parents=True, exist_ok=True)
    return d


def _dev_customers(dev_id: str) -> list:
    return json.loads((TL.root() / "dev" / dev_id / "spec.json").read_text())["customers"]


def make_set(name: str) -> dict:
    f = set_dir(name) / "spec.json"
    if f.exists():
        return json.loads(f.read_text())
    cfg = SETS[name]
    S, _, ok_c, code = ME._base()
    rng = np.random.default_rng(cfg["seed"])
    if "customers_from" in cfg:
        custs = sorted(_dev_customers(cfg["customers_from"]))
    else:
        ex = {c for d in cfg["exclude_devs"] for c in _dev_customers(d)}
        cand = np.array(sorted(set(ok_c) - ex))
        custs = sorted(rng.choice(cand, cfg["n_cust"], replace=False).tolist())
    pool = sorted(rng.choice(code.index.to_numpy(), cfg["n_pool"], replace=False).tolist())   # article 균등 무작위
    Sm = S[S.customer_id.isin(set(custs))]
    codes = sorted(set(Sm.code) | {code[a] for a in pool})
    spec = dict(name=name, split=SPLIT, customers=custs, pool=pool, codes=codes, n_codes=len(codes), **{k: v for k, v in cfg.items() if k != "exclude_devs"},
                exclude_devs=list(cfg.get("exclude_devs", ())))
    f.write_text(json.dumps(spec))
    return spec


@lru_cache(maxsize=4)
def _task(name: str) -> dict:
    spec = make_set(name)
    S, _, _, code = ME._base()
    Sm = S[S.customer_id.isin(set(spec["customers"]))]
    task = {}
    for c, g in Sm.groupby("customer_id"):
        own = set(g.code)
        task[c] = dict(hist=g[g.role == "hist"].article_id.tolist(), truth=g[g.role == "truth"].article_id.tolist(),
                       neg=[a for a in spec["pool"] if code.get(a) not in own])
    arts = sorted({a for t in task.values() for k in ("hist", "truth", "neg") for a in t[k]})
    return dict(customers=spec["customers"], task=task, articles=arts)


def customers_of(name: str) -> set:
    return set(make_set(name)["customers"])


def _baseline_features() -> pd.DataFrame:
    return pd.read_parquet(ev.Config().out_dir / "feature_baseline" / "v1" / "features.parquet", columns=["article_id", "features"])


def evaluate(prompt: str | None, name: str, workers: int = TL.WORKERS) -> pd.Series:
    """prompt=None 이면 기준선(noun chunk). 고객별 AUC 를 저장하고 돌려준다 (있으면 캐시)."""
    pid = "baseline" if prompt is None else TL.prompt_id(prompt)
    f = set_dir(name) / pid / "per_customer.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"customer_id": str}).set_index("customer_id").auc
    spec = make_set(name)
    if prompt is None:
        F = _baseline_features()
    else:
        gen = TL.run(prompt, spec["codes"], workers=workers)
        if gen["failed"]:
            print(f"[auc_eval] {pid} tag 생성 실패 {gen['failed']}개 — 그 상품은 메타만으로 평가됨", flush=True)
        F = TL.build_features(prompt)
    a = ME.auc_per_customer(F, _task(name)).rename("auc")
    f.parent.mkdir(exist_ok=True)
    a.rename_axis("customer_id").to_frame().to_csv(f)
    return a


def paired(new: pd.Series, ref: pd.Series) -> dict:
    k = new.index.intersection(ref.index)
    x = (new[k] - ref[k]).to_numpy()
    b = x[np.random.default_rng(0).integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return dict(n=len(x), new=round(float(new[k].mean()), 4), ref=round(float(ref[k].mean()), 4), diff=round(float(x.mean()), 4),
                lo=round(float(lo), 4), hi=round(float(hi), 4), improved=round(float((x > 0).mean()), 3), worsened=round(float((x < 0).mean()), 3),
                verdict="향상" if lo > 0 else ("하락" if hi < 0 else "검출하지 못함"))


def compare(prompt: str | None, ref_prompt: str | None, name: str) -> dict:
    """prompt 대 ref_prompt (None = 기준선). 둘 다 같은 고객·같은 오답."""
    return paired(evaluate(prompt, name), evaluate(ref_prompt, name))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="final2000")
    ap.add_argument("--prompt-ids", nargs="*", default=[], help="평가할 prompt_id (tag_llm/<id>/prompt.txt)")
    a = ap.parse_args()
    from .env import load_env; load_env()
    sp = make_set(a.set); print(f"[{a.set}] 고객 {len(sp['customers'])}, 오답 묶음 {len(sp['pool'])}, tag 필요한 상품 코드 {sp['n_codes']}", flush=True)
    base = evaluate(None, a.set); print("기준선 AUC", round(float(base.mean()), 4), flush=True)
    for pid in a.prompt_ids:
        p = (TL.root() / pid / "prompt.txt").read_text()
        print(pid, "vs 기준선", compare(p, None, a.set), flush=True)
