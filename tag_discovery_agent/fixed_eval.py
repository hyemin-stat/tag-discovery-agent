"""후보 프롬프트를 채점하는 고정 평가 (fix2000).

tag 생성 비용은 상품 수에 비례하고 구매 기록은 공짜이므로, 상품을 인기 2,000개로 고정하고 고객을 많이 쓴다.

상품   1년차 구매자가 많은 순으로 2,000개 (평가 분할의 고객은 빼고 센다)
고객   이력과 정답이 둘 다 이 상품 안에 하나 이상 있는 고객 (분석용·확인용·final2000 고객 제외)
점수   고객마다의 AUC. 오답 = 2,000개 중 그 고객이 사지 않은 상품 전부
저장   <TDA_OUT_DIR>/tag_llm/cache_v2/fixed_sets/<집합 해시>/fix2000/ 의 spec.json, scores/<평가 입력 해시>/per_customer.csv

인기 상품 안에서의 순위라 전체 상품에서 잰 AUC 와 크기가 다르다. 후보끼리 비교하는 데만 쓴다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import cache, auc_eval, dev, devsets, failure_cases, tag_llm
from . import content_rec_eval_v3 as rec_eval
from .feature_embed import item_matrix

NAME = "fix2000"
N_PRODUCTS = 2000
EXCLUDED_DEVS = (devsets.DEV_A, devsets.DEV_C)


def _set_dir() -> Path:
    purchases = failure_cases.load_copurchases()
    key = cache.digest({"split": rec_eval.split_key(), "codes": purchases.codes,
                        "popularity": purchases.n_buyers, "n_products": N_PRODUCTS,
                        "taggable": sorted(tag_llm.articles().product_code.unique().tolist()),
                        "excluded": [dev.load_spec(d)["customers"] for d in EXCLUDED_DEVS],
                        "final_customers": auc_eval.make_set()["customers"],
                        "implementation": cache.implementation(make_set), "numpy": np.__version__})
    return tag_llm.root() / "fixed_sets" / key / NAME


def make_set() -> dict:
    """상품과 고객을 고른다. 이미 있으면 저장된 것을 읽는다.

    Returns:
        codes(product_code 목록), customers 등.
    """
    file = _set_dir() / "spec.json"
    if file.exists():
        return json.loads(file.read_text())

    purchases = failure_cases.load_copurchases()
    by_popularity = purchases.codes[np.argsort(-purchases.n_buyers)]
    taggable = set(tag_llm.product_inputs().product_code)
    codes = [code for code in by_popularity if code in taggable][:N_PRODUCTS]

    excluded = set(auc_eval.make_set()["customers"])
    for dev_id in EXCLUDED_DEVS:
        excluded |= set(dev.load_spec(dev_id)["customers"])
    split = rec_eval.load_split()
    split = split[~split.customer_id.isin(excluded) & split.code.isin(set(codes))]
    roles = split.groupby("customer_id").role.agg(set)

    spec = {
        "name": NAME,
        "k": N_PRODUCTS,
        "codes": sorted(codes),
        "customers": sorted(roles[roles.map(len) == 2].index.tolist()),
        "exclude_devs": list(EXCLUDED_DEVS),
        "exclude_sets": [auc_eval.NAME],
    }
    file.parent.mkdir(parents=True, exist_ok=True)
    cache.write_json(file, spec)
    return spec


def load_task() -> dict:
    """채점에 쓰는 상품과 고객.

    Returns:
        articles: 상품 번호 순서의 article_id.
        rows: 고객 → (이력 상품 번호, 정답 상품 번호, 상품마다 오답인지 여부).
    """
    spec = make_set()
    articles = tag_llm.articles()
    articles = articles[articles.product_code.isin(set(spec["codes"]))].sort_values("article_id")
    ids, codes = articles.article_id.tolist(), articles.product_code.to_numpy()
    number = pd.Series(np.arange(len(ids)), index=ids)

    split = rec_eval.load_split()
    split = split[split.customer_id.isin(set(spec["customers"]))]
    rows = {}
    for customer, bought in split.groupby("customer_id"):
        inside = bought[bought.article_id.isin(number.index)]
        history = number[inside[inside.role == "hist"].article_id].to_numpy()
        truth = number[inside[inside.role == "truth"].article_id].to_numpy()
        if len(history) and len(truth):
            rows[customer] = (history, truth, ~np.isin(codes, bought.code.unique().tolist()))
    return {"articles": ids, "rows": rows}


def item_vectors(features: pd.DataFrame) -> np.ndarray:
    """고정 상품의 벡터 (행 순서 = load_task 의 articles). features 가 없는 상품은 0 벡터다."""
    by_article = dict(zip(features.article_id.astype(str), features.features))
    return item_matrix(pd.Series([list(by_article.get(article, [])) for article in load_task()["articles"]]))


def evaluate(prompt: str) -> pd.Series:
    """고객별 AUC. 이미 잰 프롬프트는 저장된 값을 읽고, tag 가 없는 상품은 새로 만든다."""
    vectors = item_vectors(tag_llm.make_features(prompt, make_set()["codes"]))
    task = load_task()
    fingerprint = {"vectors": cache.array_digest(vectors), "task": task,
                   "implementation": cache.implementation(evaluate, auc_eval.truth_auc),
                   "numpy": np.__version__}
    key = cache.digest(fingerprint)
    file = _set_dir() / "scores" / key / "per_customer.csv"
    if not file.exists():
        scores = {}
        for customer, (history, truth, is_negative) in task["rows"].items():
            item_scores = vectors @ vectors[history].mean(0)
            scores[customer] = auc_eval.truth_auc(item_scores[is_negative], item_scores[truth])
        auc_eval.write_scores(file, pd.Series(scores))
        cache.write_json(file.parent / "manifest.json", {"cache_key": key, "vectors": fingerprint["vectors"],
                                                        "task": cache.digest(task)})
    return auc_eval.read_scores(file)


class ReferenceEvaluationError(RuntimeError):
    """No candidate comparison is valid while the reference is incomplete."""


def compare(prompt: str, reference: str) -> dict:
    """두 프롬프트를 같은 고객, 같은 상품에서 짝 비교한다 (auc_eval.paired_difference 의 결과)."""
    try:
        reference_scores = evaluate(reference)
    except tag_llm.TagAuthenticationError:
        raise
    except Exception as error:
        raise ReferenceEvaluationError(f"Reference evaluation failed: {error}") from error
    return auc_eval.paired_difference(evaluate(prompt), reference_scores)


def n_missing_tags(pid: str) -> int:
    """고정 상품 중 그 프롬프트의 tag 가 아직 없는 상품 수."""
    return len(set(make_set()["codes"]) - tag_llm.read_tags(pid).keys())
