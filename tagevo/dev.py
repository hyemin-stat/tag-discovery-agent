"""dev 축소 E2E (2026-11-14): 일부 val 고객과 그들의 상품 범위로만 tag 생성 → 평가 → 기준선 비교.

범위: holdout_y1 고객 중 n_cust 명(seed) + 그들의 이력·정답 product_code + 무작위 코드(쉬운 오답 후보)로 n_codes 개까지.
tag 는 범위 안 코드만 생성한다. 기준선(noun chunk)도 같은 고객·같은 범위로 다시 평가해 짝 비교.
점수 수준은 후보가 줄어 전체 평가와 비교할 수 없다. 기준선 대비 차이만 본다.
저장: Config().out_dir/tag_llm/dev/<dev_id>/
        spec.json, baseline_per_customer.csv, baseline_truth_table.parquet, best.json, log.jsonl
        <prompt_id>/ per_customer.csv, truth_table.parquet(첫 평가와 같은 형식), result.json
  truth 표는 failure_cases.get_failure_cases(source=prompt_id, dev=dev_id, ref="baseline"|best) 가 읽는다.
  best.json: 주 지표(recall@100)가 현재 best 대비 '향상'일 때만 갱신 (처음엔 기준선 대비).
  log.jsonl: append_log() 로 agent 반복 기록(바꾼 내용·근거·본 실패 사례 스냅샷·판정)을 남긴다.
실행: python -m tagevo.dev --n-cust 10 --n-codes 300
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import content_rec_eval_v3 as ev
from .tag_eval import PRIMARY, SHOW, _paired
from .tag_llm import PROMPT_V0, build_features, product_inputs, prompt_id, root, run

SPLIT = "holdout_y1"


def make_dev(n_cust: int, n_codes: int, seed: int = 7, exclude_devs: tuple = ()) -> dict:
    """exclude_devs: 고객이 겹치면 안 되는 다른 dev id 들 (예: 분석용 A 는 확인용 C 고객을 뺀다)."""
    name = f"c{n_cust}_p{n_codes}_s{seed}" + ("_x" + "-".join(exclude_devs) if exclude_devs else "")
    d = root() / "dev" / name; d.mkdir(parents=True, exist_ok=True)
    f = d / "spec.json"
    if f.exists():
        return json.loads(f.read_text()) | {"dir": str(d)}
    S, _ = ev._split(SPLIT)
    rng = np.random.default_rng(seed)
    ok = S.groupby("customer_id").role.agg(lambda r: {"hist", "truth"} <= set(r))
    ex = {c for x in exclude_devs for c in json.loads((root() / "dev" / x / "spec.json").read_text())["customers"]}
    pool = np.array(sorted(set(ok[ok].index) - ex))
    custs = sorted(rng.choice(pool, n_cust, replace=False).tolist())
    own = set(S[S.customer_id.isin(custs)].code)
    allc = np.array(sorted(set(product_inputs().product_code) - own))
    extra = rng.choice(allc, max(0, n_codes - len(own)), replace=False).tolist() if n_codes > len(own) else []
    spec = dict(split=SPLIT, n_cust=n_cust, seed=seed, exclude_devs=list(exclude_devs), customers=custs, codes=sorted(own | set(extra)),
                n_own_codes=len(own), n_extra_codes=len(extra))
    f.write_text(json.dumps(spec))
    return spec | {"dir": str(d)}


def _base_features():
    return pd.read_parquet(ev.Config().out_dir / "feature_baseline" / "v1" / "features.parquet", columns=["article_id", "features"])


def dev_dir(dev_id: str):
    return root() / "dev" / dev_id


def best(dev_id: str) -> dict | None:
    f = dev_dir(dev_id) / "best.json"
    return json.loads(f.read_text()) if f.exists() else None


def append_log(dev_id: str, record: dict) -> None:
    rec = dict(time=pd.Timestamp.now().isoformat(timespec="seconds"), **record)
    with (dev_dir(dev_id) / "log.jsonl").open("a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def run_dev(prompt: str = PROMPT_V0, n_cust: int = 1000, n_codes: int = 10000, seed: int = 7, workers: int = 8,
            exclude_devs: tuple = ()) -> dict:
    spec = make_dev(n_cust, n_codes, seed, tuple(exclude_devs)); dev_id = spec["dir"].split("/")[-1]; d = dev_dir(dev_id)
    kw = dict(customers=spec["customers"], universe_codes=spec["codes"])
    bf, bt = d / "baseline_per_customer.csv", d / "baseline_truth_table.parquet"
    if not (bf.exists() and bt.exists()):
        rb = ev.evaluate(_base_features(), SPLIT, **kw)
        rb["per_customer"].to_csv(bf, index=False); ev.save_truth_table(rb, bt)
    gen = run(prompt, spec["codes"], workers=workers)                  # 범위 안 코드만 tag 생성 (캐시 재사용)
    F = build_features(prompt)
    cov = float(F[F.product_code.isin(set(spec["codes"]))].has_tags.mean())
    r = ev.evaluate(F, SPLIT, **kw)
    pid = prompt_id(prompt); pd_ = d / pid; pd_.mkdir(exist_ok=True)
    r["per_customer"].to_csv(pd_ / "per_customer.csv", index=False)
    ev.save_truth_table(r, pd_ / "truth_table.parquet")
    rd = lambda p: pd.read_csv(p, dtype={"cust": str})
    new = rd(pd_ / "per_customer.csv")
    vs_base = _paired(new, rd(bf), SHOW)
    b = best(dev_id)
    vs_best = _paired(new, rd(d / b["prompt_id"] / "per_customer.csv"), SHOW) if b and b["prompt_id"] != pid else None
    refp = vs_best if vs_best is not None else vs_base
    prim = refp[refp.metric == PRIMARY].iloc[0]
    new_best = bool(prim.verdict == "향상" and cov >= 0.99)
    if new_best:
        (d / "best.json").write_text(json.dumps({"prompt_id": pid, PRIMARY: float(prim.new)}))
    out = dict(dev=dev_id, prompt_id=pid, n_cust=r["info"]["n_cust"], n_items=r["info"]["n_items"],
               n_codes=len(spec["codes"]), coverage_in_universe=cov, generation=gen, vocab=r["info"]["vocab"],
               summary=r["summary"].round(5).to_dict("index"), vs_baseline=vs_base.round(5).to_dict("records"),
               vs_best=None if vs_best is None else vs_best.round(5).to_dict("records"), best_before=b, new_best=new_best)
    (pd_ / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cust", type=int, default=1000); ap.add_argument("--n-codes", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prompt")
    ap.add_argument("--exclude-devs", nargs="*", default=[])
    a = ap.parse_args()
    pr = open(a.prompt).read() if a.prompt else PROMPT_V0
    print(json.dumps(run_dev(pr, a.n_cust, a.n_codes, a.seed, a.workers, tuple(a.exclude_devs)), ensure_ascii=False, indent=1, default=str))
