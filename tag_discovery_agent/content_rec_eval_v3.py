"""content-based 추천: 고객 구매를 이력과 정답으로 나누고, 정답 상품이 몇 위에 오는지 계산한다.

분할 (holdout_y1)
    1년차에 상품을 MIN_CODES 개 이상 산 고객 N_CUSTOMERS 명을 뽑아, 고객마다 산 상품의 20% 를 정답으로 숨긴다
점수
    상품 벡터 = feature 임베딩 평균 (feature_embed.item_matrix)
    고객 벡터 = 이력 상품 벡터의 평균
    점수      = 고객 벡터 · 상품 벡터. 고객이 이미 산 상품은 후보에서 뺀다
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from . import cache, config, storage
from .feature_embed import item_matrix

YEAR1 = ("2015-01-01", "2015-12-31")
MIN_CODES = 5              # 1년차에 산 상품이 이보다 적은 고객은 뺀다
HIDDEN_SHARE = 0.2         # 정답으로 숨기는 비율
N_CUSTOMERS, SEED = 10000, 7
TOP_K = 100
BATCH_SIZE = 500           # 한 번에 점수를 계산하는 고객 수


# ---- 원본 데이터 ----

@cache.memoize_inputs(lambda: (cache.source_stamp(), YEAR1, MIN_CODES, HIDDEN_SHARE, N_CUSTOMERS, SEED))
def product_codes() -> pd.Series:
    """article_id → product_code."""
    table = pd.read_parquet(config.source_dir() / "articles.parquet", columns=["article_id", "product_code"])
    return table.assign(article_id=table.article_id.astype(str)).set_index("article_id").product_code


@cache.memoize_inputs(lambda: (cache.source_stamp(), YEAR1, MIN_CODES, HIDDEN_SHARE, N_CUSTOMERS, SEED))
def year1_transactions() -> pd.DataFrame:
    """1년차 거래 (date, customer_id, article_id, code)."""
    table = pd.read_parquet(config.source_dir() / "transactions.parquet", columns=["date", "customer_id", "article_id"])
    table["date"] = pd.to_datetime(table.date)
    table["article_id"] = table.article_id.astype(str)
    table["code"] = product_codes().reindex(table.article_id).to_numpy()
    return table[(table.date >= YEAR1[0]) & (table.date <= YEAR1[1])]


@cache.memoize_inputs(lambda: (cache.source_stamp(), YEAR1, MIN_CODES, HIDDEN_SHARE, N_CUSTOMERS, SEED))
def year1_purchases() -> pd.DataFrame:
    """1년차 구매 (customer_id, article_id, code). 같은 상품을 여러 번 사도 한 줄이다."""
    return year1_transactions()[["customer_id", "article_id", "code"]].drop_duplicates(["customer_id", "article_id"])


# ---- 이력과 정답 ----

@cache.memoize_inputs(lambda: (cache.source_stamp(), YEAR1, MIN_CODES, HIDDEN_SHARE, N_CUSTOMERS, SEED))
def load_split() -> pd.DataFrame:
    """이력과 정답을 나눈 표 (customer_id, article_id, code, role = hist 또는 truth). 처음 한 번 만들어 저장한다."""
    purchases = year1_purchases().sort_values(["customer_id", "article_id"]).reset_index(drop=True)
    key = cache.digest({"purchases": cache.frame_digest(purchases), "minimum": MIN_CODES,
                        "hidden_share": HIDDEN_SHARE, "customers": N_CUSTOMERS, "seed": SEED,
                        "implementation": cache.implementation(load_split), "numpy": np.__version__})
    file = config.out_dir() / "feature_baseline" / "cache_v2" / key / "split_holdout_y1.parquet"
    if file.exists():
        return pd.read_parquet(file)
    n_codes = purchases.groupby("customer_id").code.nunique()
    candidates = np.array(sorted(n_codes[n_codes >= MIN_CODES].index))
    rng = np.random.default_rng(SEED)
    chosen = set(rng.choice(candidates, N_CUSTOMERS, replace=False))

    parts = []
    for _, bought in purchases[purchases.customer_id.isin(chosen)].groupby("customer_id"):
        codes = np.array(sorted(bought.code.unique()))
        hidden = set(rng.choice(codes, max(1, round(HIDDEN_SHARE * len(codes))), replace=False))
        parts.append(bought.assign(role=np.where(bought.code.isin(hidden), "truth", "hist")))
    split = pd.concat(parts, ignore_index=True)

    file.parent.mkdir(parents=True, exist_ok=True)
    storage.write_parquet(file, split)
    print(f"분할 저장 {file}: 대상 고객 {len(candidates):,}명 중 {N_CUSTOMERS:,}명")
    return split


@cache.memoize_inputs(lambda: (cache.source_stamp(), YEAR1, MIN_CODES, HIDDEN_SHARE, N_CUSTOMERS, SEED))
def split_key() -> str:
    return cache.frame_digest(load_split())


def evaluable_customers() -> set[str]:
    """이력과 정답이 둘 다 있는 고객."""
    roles = load_split().groupby("customer_id").role.agg(set)
    return set(roles[roles.map(len) == 2].index)


# ---- 순위 ----

def rank_truths(features: pd.DataFrame, customers: list[str], codes: list[str]) -> pd.DataFrame:
    """정답 상품마다 후보 안에서의 순위를 계산한다.

    Args:
        features: 상품 features (article_id, features).
        customers: 채점할 고객.
        codes: 후보로 쓸 product_code. 이력과 정답도 이 안의 상품만 쓴다.

    Returns:
        정답 하나에 한 줄. rank 는 1 + 점수가 더 높은 후보 수, n_tie 는 점수가 같은 다른 후보 수, n_cand 는 후보 수.
        hit12·hit100 은 상위 12·100 안에 들었는지, top1 은 1위 상품, n_hist 는 이력 상품 수.
    """
    codes = set(codes)
    split = load_split()
    split = split[split.customer_id.isin(set(customers)) & split.code.isin(codes)]
    features = features.assign(article_id=features.article_id.astype(str))
    features = features[product_codes().reindex(features.article_id).isin(codes).to_numpy()].reset_index(drop=True)

    items = features.article_id.to_numpy()
    item_row = pd.Series(np.arange(len(items)), index=items)
    item_vectors = item_matrix(features.features)
    rows_of_code = pd.Series(np.arange(len(items))).groupby(product_codes().reindex(items).to_numpy()).agg(list)

    history = split[(split.role == "hist") & split.article_id.isin(items)]
    truths = split[split.role == "truth"].groupby("customer_id").article_id.agg(set)
    owned_codes = split[split.role == "hist"].groupby("customer_id").code.agg(set)
    customers = sorted(set(history.customer_id) & set(truths.index))
    customer_row = pd.Series(np.arange(len(customers)), index=customers)

    # 고객 벡터 = 이력 상품 벡터의 평균
    bought = csr_matrix((np.ones(len(history), np.float32),
                         (customer_row[history.customer_id].to_numpy(), item_row[history.article_id].to_numpy())),
                        shape=(len(customers), len(items)))
    n_history = np.asarray(bought.sum(1))
    customer_vectors = np.asarray(csr_matrix(bought.multiply(1 / n_history)) @ item_vectors, dtype=np.float32)
    item_vectors_t = np.ascontiguousarray(item_vectors.T)

    rows = []
    for start in range(0, len(customers), BATCH_SIZE):
        batch = customers[start:start + BATCH_SIZE]
        batch_scores = customer_vectors[start:start + BATCH_SIZE] @ item_vectors_t
        for customer, scores in zip(batch, batch_scores):
            scores[[row for code in owned_codes[customer] for row in rows_of_code.get(code, [])]] = -np.inf
            eligible = np.flatnonzero(np.isfinite(scores))
            ordered = eligible[np.lexsort((items[eligible], -scores[eligible]))]
            top = items[ordered[:TOP_K]]
            n_candidates = int(np.isfinite(scores).sum())
            for article in sorted(a for a in truths[customer] if a in item_row.index):
                score = scores[item_row[article]]
                rows.append({
                    "customer_id": customer,
                    "article_id": article,
                    "score": float(score),
                    "rank": int((scores > score).sum()) + 1,
                    "n_tie": int((scores == score).sum()) - 1,
                    "n_cand": n_candidates,
                    "hit12": article in top[:12],
                    "hit100": article in top,
                    "top1": top[0],
                    "n_hist": int(n_history[customer_row[customer], 0]),
                })
    return pd.DataFrame(rows)


def save_truth_table(ranks: pd.DataFrame, file: Path) -> None:
    """순위 표에 상품 속성을 붙여 저장한다 (실패 사례를 고를 때 읽는다).

    kind 는 정답의 장르가 고객 이력에 있으면 known_type, 없으면 new_type. rank_pct 는 순위 / 후보 수.
    """
    articles = pd.read_parquet(config.source_dir() / "articles.parquet", columns=[
        "article_id", "product_code", "title", "genre", "category", "media_format", "studio", "description"])
    articles["article_id"] = articles.article_id.astype(str)
    table = ranks.merge(articles, on="article_id", how="left")

    split = load_split()
    history = split[split.role == "hist"].merge(articles[["article_id", "genre"]], on="article_id", how="left")
    genres = history.groupby("customer_id").genre.agg(set)
    table["kind"] = ["known_type" if genre in genres.get(customer, ()) else "new_type"
                     for customer, genre in zip(table.customer_id, table.genre)]
    table["rank_pct"] = table["rank"] / table.n_cand
    storage.write_parquet(file, table)
