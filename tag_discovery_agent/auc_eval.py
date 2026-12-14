"""최종 확인용 AUC 평가 (final2000). 프롬프트를 고를 때 쓰지 않은 고객 2,000명으로 잰다.

실행: python -m tag_discovery_agent.auc_eval [--prompt-ids ID ...]   (기준선과 비교한다. tag 가 없는 상품은 새로 만든다)

AUC    정답보다 점수가 낮은 오답의 비율 (점수가 같으면 절반). 고객마다 계산해 평균한다
오답   전체 상품에서 무작위로 뽑은 N_NEGATIVES 개 중 고객이 산 상품을 뺀 것. 무작위로 뽑은 오답으로 잰 AUC 는
       전체 상품으로 잰 AUC 의 편향 없는 추정치라(Krichene & Rendle, KDD 2020), 일부 상품의 tag 만 있으면 된다
저장   <TDA_OUT_DIR>/tag_llm/cache_v2/auc_sets/<집합 해시>/final2000/ 의 spec.json, scores/<평가 입력 해시>/per_customer.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import content_rec_eval_v3 as rec_eval
from . import cache, dev, devsets, feature_baseline_v1, tag_llm, storage
from .feature_embed import item_matrix

NAME = "final2000"
N_CUSTOMERS, N_NEGATIVES, SEED = 2000, 1000, 22
EXCLUDED_DEVS = (devsets.DEV_1000, devsets.DEV_A)
N_BOOTSTRAP = 2000


def paired_difference(new: pd.Series, reference: pd.Series) -> dict:
    """같은 고객끼리 점수를 빼서 평균 차이와 bootstrap 95% 구간을 구한다.

    Returns:
        n(고객 수), auc_new, auc_ref, diff, lo·hi(95% 구간), improved·worsened(오른·떨어진 고객 비율), verdict.
    """
    if (not new.index.is_unique or not reference.index.is_unique or len(new) < 2
            or set(new.index) != set(reference.index)):
        raise ValueError("Paired evaluation requires identical, unique customer sets with at least two customers")
    reference = reference.reindex(new.index)
    if not (np.isfinite(new.to_numpy()).all() and np.isfinite(reference.to_numpy()).all()):
        raise ValueError("Paired evaluation contains non-finite scores")
    diff = (new - reference).to_numpy()
    samples = np.random.default_rng(0).integers(0, len(diff), (N_BOOTSTRAP, len(diff)))
    low, high = np.quantile(diff[samples].mean(1), [0.025, 0.975])
    return {
        "n": len(diff),
        "complete": True,
        "auc_new": round(float(new.mean()), 4),
        "auc_ref": round(float(reference.mean()), 4),
        "diff": float(diff.mean()),
        "lo": float(low),
        "hi": float(high),
        "improved": round(float((diff > 0).mean()), 3),
        "worsened": round(float((diff < 0).mean()), 3),
        "verdict": "향상" if low > 0 else "하락" if high < 0 else "검출하지 못함",
    }


def truth_auc(negatives: np.ndarray, truths: np.ndarray) -> float:
    """고객 1명의 AUC: 정답마다 점수가 더 낮은 오답의 비율(같으면 절반)을 구해 평균한다."""
    if not len(negatives) or not len(truths) or not (np.isfinite(negatives).all() and np.isfinite(truths).all()):
        raise ValueError("AUC requires nonempty, finite truth and negative scores")
    negatives = np.sort(negatives)
    below = np.searchsorted(negatives, truths, "left")
    not_above = np.searchsorted(negatives, truths, "right")
    return float(((below + not_above) / 2 / len(negatives)).mean())


def read_scores(file: Path) -> pd.Series:
    """저장된 고객별 AUC."""
    return pd.read_csv(file, dtype={"customer_id": str}).set_index("customer_id").auc


def write_scores(file: Path, scores: pd.Series) -> None:
    """고객별 AUC 를 저장한다."""
    file.parent.mkdir(parents=True, exist_ok=True)
    if scores.empty or not scores.index.is_unique or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Refusing to save empty, duplicate or non-finite evaluation scores")
    storage.write_csv(file, scores.rename_axis("customer_id").to_frame("auc"))


# ---- 집합 ----

def _set_dir() -> Path:
    key = cache.digest({"split": rec_eval.split_key(), "products": rec_eval.product_codes().to_dict(),
                        "excluded": [dev.load_spec(d)["customers"] for d in EXCLUDED_DEVS],
                        "n_customers": N_CUSTOMERS, "n_negatives": N_NEGATIVES, "seed": SEED,
                        "implementation": cache.implementation(make_set), "numpy": np.__version__})
    return tag_llm.root() / "auc_sets" / key / NAME


def make_set() -> dict:
    """고객과 오답을 뽑는다. 이미 있으면 저장된 것을 읽는다.

    Returns:
        customers, pool(오답으로 쓸 article_id), codes(tag 가 필요한 product_code), n_codes 등.
    """
    file = _set_dir() / "spec.json"
    if file.exists():
        return json.loads(file.read_text())

    rng = np.random.default_rng(SEED)
    excluded = {customer for dev_id in EXCLUDED_DEVS for customer in dev.load_spec(dev_id)["customers"]}
    candidates = np.array(sorted(rec_eval.evaluable_customers() - excluded))
    customers = sorted(rng.choice(candidates, N_CUSTOMERS, replace=False).tolist())
    product_codes = rec_eval.product_codes()
    pool = sorted(rng.choice(product_codes.index.to_numpy(), N_NEGATIVES, replace=False).tolist())

    split = rec_eval.load_split()
    codes = sorted(set(split[split.customer_id.isin(customers)].code) | set(product_codes[pool]))
    spec = {
        "name": NAME,
        "split": "holdout_y1",
        "customers": customers,
        "pool": pool,
        "codes": codes,
        "n_codes": len(codes),
        "n_cust": N_CUSTOMERS,
        "n_pool": N_NEGATIVES,
        "seed": SEED,
        "exclude_devs": list(EXCLUDED_DEVS),
    }
    file.parent.mkdir(parents=True, exist_ok=True)
    cache.write_json(file, spec)
    return spec


def _load_task() -> dict[str, dict[str, list[str]]]:
    """고객 → 이력, 정답, 오답의 article_id."""
    spec = make_set()
    product_codes = rec_eval.product_codes()
    split = rec_eval.load_split()
    task = {}
    for customer, bought in split[split.customer_id.isin(spec["customers"])].groupby("customer_id"):
        own = set(bought.code)
        task[customer] = {
            "history": bought[bought.role == "hist"].article_id.tolist(),
            "truth": bought[bought.role == "truth"].article_id.tolist(),
            "negatives": [article for article in spec["pool"] if product_codes[article] not in own],
        }
    return task


# ---- 채점 ----

def _prepare_vectors(features: pd.DataFrame):
    """고객마다의 AUC."""
    task = _load_task()
    used = {article for lists in task.values() for articles in lists.values() for article in articles}
    features = features.assign(article_id=features.article_id.astype(str))
    features = features[features.article_id.isin(used)].sort_values("article_id").reset_index(drop=True)
    if set(features.article_id) != used or features.article_id.duplicated().any():
        raise ValueError("Evaluation features do not cover the complete task")
    vectors = item_matrix(features.features)
    row = pd.Series(np.arange(len(features)), index=features.article_id)

    return task, vectors, row


def _auc_per_customer(task, vectors, row) -> pd.Series:
    scores = {}
    for customer, lists in task.items():
        history, truth, negatives = (row.reindex(lists[key]).dropna().astype(int).to_numpy() for key in ("history", "truth", "negatives"))
        if not (len(history) and len(truth) and len(negatives)):
            raise ValueError("A customer has incomplete evaluation inputs")
        customer_vector = vectors[history].mean(0)
        scores[customer] = truth_auc(vectors[negatives] @ customer_vector, vectors[truth] @ customer_vector)
    return pd.Series(scores)


def evaluate(prompt: str | None) -> pd.Series:
    """고객별 AUC. 이미 잰 프롬프트는 저장된 값을 읽는다.

    Args:
        prompt: tag 생성 프롬프트. None 이면 기준선(noun chunk).
    """
    codes = make_set()["codes"]
    features = feature_baseline_v1.load_features() if prompt is None else tag_llm.make_features(prompt, codes)
    task, vectors, row = _prepare_vectors(features)
    fingerprint = {"vectors": cache.array_digest(vectors), "articles": row.index.tolist(), "task": task,
                   "implementation": cache.implementation(_auc_per_customer, truth_auc), "numpy": np.__version__}
    key = cache.digest(fingerprint)
    file = _set_dir() / "scores" / key / "per_customer.csv"
    if not file.exists():
        write_scores(file, _auc_per_customer(task, vectors, row))
        cache.write_json(file.parent / "manifest.json", {"cache_key": key, "vectors": fingerprint["vectors"],
                                                        "task": cache.digest(task)})
    return read_scores(file)


def main() -> None:
    """기준선과 프롬프트들의 AUC 를 비교해 출력한다."""
    parser = argparse.ArgumentParser(description="고를 때 쓰지 않은 고객 2,000명으로 프롬프트를 기준선과 비교한다.")
    parser.add_argument("--prompt-ids", nargs="*", default=[], help="평가할 prompt_id")
    args = parser.parse_args()

    spec = make_set()
    print(f"{NAME}: 고객 {len(spec['customers'])}, 오답 {len(spec['pool'])}, tag 가 필요한 상품 {spec['n_codes']}", flush=True)
    baseline = evaluate(None)
    print(f"기준선 AUC {baseline.mean():.4f}", flush=True)
    for pid in args.prompt_ids:
        print(f"{pid} 대 기준선: {paired_difference(evaluate(tag_llm.read_prompt(pid)), baseline)}", flush=True)


if __name__ == "__main__":
    main()
