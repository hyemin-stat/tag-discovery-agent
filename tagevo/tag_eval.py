"""evaluate_tags: LLM tag 정책(프롬프트) 하나의 추천 성능 평가 (2026-11-14).

features = tag_llm.build_features(프롬프트) (메타 5칸 + LLM tags) → 상품 벡터 L2 정규화 → 고객 벡터 = 이력 평균 → 내적.
평가 = content_rec_eval_v3.evaluate(split="holdout_y1")  ← agent 는 val 만. test(temporal)는 final_test() 로 사람이 한 번.
비교 = 기준선(v1 features, noun chunk) / 현재 best, 같은 고객 짝 bootstrap. 주 지표 recall@100.

저장: Config().out_dir/tag_llm/<prompt_id>/eval_holdout_y1/ per_customer.csv, truth_table.parquet, result.json
best: Config().out_dir/tag_llm/best.json  (주 지표가 best 대비 '향상'일 때만 갱신)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import content_rec_eval_v3 as ev
from .tag_llm import PROMPT_V0, build_features, prompt_id, root

SPLIT = "holdout_y1"
PRIMARY = "recall@100"
SHOW = ["recall@100", "hit@100", "ndcg@100", "recall@12", "hit@12"]
MIN_COVERAGE = 0.99


def _paired(new: pd.DataFrame, base: pd.DataFrame, metrics) -> pd.DataFrame:
    a = new[new.arm == "CB"].set_index("cust"); b = base[base.arm == "CB"].set_index("cust")
    common = a.index.intersection(b.index); rows = []
    for m in metrics:
        x = np.round((a.loc[common, m] - b.loc[common, m]).to_numpy(), 12); lo, hi = ev._boot(x)
        rows.append(dict(metric=m, new=a.loc[common, m].mean(), ref=b.loc[common, m].mean(), diff=x.mean(), lo=lo, hi=hi,
                         verdict="향상" if lo > 0 else ("하락" if hi < 0 else "검출하지 못함")))
    return pd.DataFrame(rows)


def evaluate_tags(prompt: str = PROMPT_V0, allow_partial: bool = False) -> dict:
    pid = prompt_id(prompt)
    F = build_features(prompt)
    cov = float(F.has_tags.mean())
    if cov < MIN_COVERAGE and not allow_partial:
        return dict(prompt_id=pid, error=f"tag 생성이 끝나지 않음: article 커버리지 {cov:.1%} (< {MIN_COVERAGE:.0%}). tag_llm.run 먼저.")
    r = ev.evaluate(F, SPLIT, compare=False)
    d = root() / pid / f"eval_{SPLIT}"; d.mkdir(parents=True, exist_ok=True)
    R = r["per_customer"]; R.to_csv(d / "per_customer.csv", index=False)
    ev.save_truth_table(r, d / "truth_table.parquet")

    base = pd.read_csv(ev.out_dir() / f"baseline_{SPLIT}_per_customer.csv", dtype={"cust": str})
    R = pd.read_csv(d / "per_customer.csv", dtype={"cust": str})            # 기준선과 같은 CSV 왕복
    vs_base = _paired(R, base, SHOW)
    bf = root() / "best.json"
    best = json.loads(bf.read_text()) if bf.exists() else None
    vs_best = None
    if best and best["prompt_id"] != pid:
        bR = pd.read_csv(root() / best["prompt_id"] / f"eval_{SPLIT}" / "per_customer.csv", dtype={"cust": str})
        vs_best = _paired(R, bR, SHOW)
    ref = vs_best if vs_best is not None else vs_base
    prim = ref[ref.metric == PRIMARY].iloc[0]
    improved = prim.verdict == "향상"
    if improved and cov >= MIN_COVERAGE:
        bf.write_text(json.dumps(dict(prompt_id=pid, **{PRIMARY: float(prim.new)}), ensure_ascii=False))

    pop = r["summary"].loc["POP", PRIMARY]
    out = dict(prompt_id=pid, split=SPLIT, coverage=cov, n_cust=r["info"]["n_cust"], vocab=r["info"]["vocab"],
               mean_features=round(float(F.features.str.len().mean()), 2),
               vs_baseline=vs_base.round(5).to_dict("records"),
               vs_best=None if vs_best is None else vs_best.round(5).to_dict("records"),
               best_before=best, new_best=bool(improved and cov >= MIN_COVERAGE), pop_reference={PRIMARY: round(float(pop), 5)},
               seconds=r["info"]["seconds"])
    (d / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return out


def final_test(prompt: str) -> dict:
    """temporal test. agent 가 부르지 않는다 (사람이 마지막에 한 번)."""
    F = build_features(prompt)
    r = ev.evaluate(F, "temporal", compare=True)
    return dict(prompt_id=prompt_id(prompt), summary=r["summary"].round(5).to_dict("index"),
                vs_baseline=r["paired"].round(5).to_dict("records"))


if __name__ == "__main__":
    import sys
    res = evaluate_tags(allow_partial="--partial" in sys.argv)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
