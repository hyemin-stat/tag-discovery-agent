"""추천이 실패한 사례를 찾고, 왜 실패했는지 볼 재료를 모은다.

1. 묶기     정답 상품의 순위표를 장르별로 묶고, 많이 놓친 묶음부터 고른다 (get_failure_cases)
2. 사례     묶음마다 고객 몇 명을 뽑아 다음을 모은다 (_build_case)
              정답 상품과 순위
              경쟁 상품: 정답이 아닌데 점수가 가장 높은 상품
              고객 이력: 정답과 가까운 것, 경쟁 1위와 가까운 것, 그 밖의 것
              함께 팔린 상품: 다른 고객들이 정답과 함께 산 상품
3. 기여도   정답과 경쟁 상품의 점수를 메타 몫과 tag 몫, tag 하나하나의 몫으로 나눈다 (score_contribution)

분석용 고객(devsets.DEV_A)만 본다. 상품 벡터와 점수는 평가와 똑같이 계산한다.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, csr_matrix

from . import cache, config, dev, devsets, tag_llm
from . import content_rec_eval_v3 as rec_eval
from .feature_embed import embed_list, item_matrix, normalize
from .features import META_FIELDS, clean_value

N_COMPETITORS = 3
N_CO_PURCHASED = 3         # 사례마다 보여 줄 함께 팔린 상품 수
N_HISTORY_NEAR_TRUTH, N_HISTORY_NEAR_COMPETITOR, N_HISTORY_OTHER = 4, 2, 2
MIN_CO_BUYERS = 5          # 함께 산 고객이 이보다 적으면 함께 팔린 상품으로 보지 않는다
MAX_SCAN = 200             # 경쟁 상품과 함께 팔린 상품을 찾을 때 훑는 상위 상품 수
DESCRIPTION_CHARS = {"truth": 200, "history": 120, "co_purchased": 120, "competitor": 100}

# 묶음을 고르는 순서: 이 칸들이 큰 묶음부터
SORT_COLUMNS = {
    "rank": ["rank_pct_median", "n_truth"],           # 순위가 가장 나쁜 묶음
    "volume": ["missed", "rank_pct_median"],          # 놓친 정답이 가장 많은 묶음
    "worsened": ["delta_pct_median", "n_truth"],      # 비교 프롬프트보다 순위가 가장 많이 나빠진 묶음
}


# ---- 데이터 ----

@cache.memoize_inputs(cache.source_stamp)
def load_articles() -> pd.DataFrame:
    """상품 속성 (index = article_id)."""
    table = pd.read_parquet(config.source_dir() / "articles.parquet",
                            columns=["article_id", "product_code", "title", *META_FIELDS, "description"])
    return table.assign(article_id=table.article_id.astype(str)).set_index("article_id")


@dataclass
class PromptResult:
    """프롬프트 하나로 분석용 고객에게 추천한 결과."""

    ranks: pd.DataFrame                   # 정답 상품의 순위표
    features: dict[str, list[str]]        # article_id → features
    items: np.ndarray                     # 상품 번호 → article_id
    codes: np.ndarray                     # 상품 번호 → product_code
    row: pd.Series                        # article_id → 상품 번호
    vectors: np.ndarray                   # 상품 벡터
    mean: np.ndarray                      # 상품 벡터를 만들 때 뺀 평균 μ
    history: dict[str, list[str]]         # 고객 → 이력 article_id
    truths: dict[str, list[str]]          # 고객 → 정답 article_id


def load_result(pid: str) -> PromptResult:
    """순위표, 상품 벡터, 고객 이력을 평가와 같은 조건으로 준비한다."""
    devsets.ensure_ranked(pid)
    spec = dev.load_spec(devsets.DEV_A)
    codes = set(spec["codes"])
    table = pd.read_parquet(tag_llm.features_file(pid), columns=["article_id", "features"])
    table = table[load_articles().product_code.reindex(table.article_id).isin(codes).to_numpy()].reset_index(drop=True)
    features = {article: list(f) for article, f in zip(table.article_id, table.features)}
    items = table.article_id.to_numpy()
    vectors, mean = item_matrix(table.features, return_mean=True)

    split = rec_eval.load_split()
    split = split[split.customer_id.isin(set(spec["customers"])) & split.code.isin(codes)]
    history = split[(split.role == "hist") & split.article_id.isin(features.keys())]
    truths = split[split.role == "truth"]
    return PromptResult(
        ranks=pd.read_parquet(dev.dev_dir(devsets.DEV_A) / pid / "truth_table.parquet"),
        features=features,
        items=items,
        codes=load_articles().product_code.reindex(items).to_numpy(),
        row=pd.Series(np.arange(len(items)), index=items),
        vectors=vectors,
        mean=mean,
        history=history.groupby("customer_id").article_id.agg(list).to_dict(),
        truths=truths.groupby("customer_id").article_id.agg(list).to_dict(),
    )


def _purchase_months() -> dict[tuple[str, str], str]:
    """(고객, article_id) → 처음 산 달 'YYYY-MM' (분석용 고객만)."""
    table = rec_eval.year1_transactions()
    table = table[table.customer_id.isin(set(dev.load_spec(devsets.DEV_A)["customers"]))]
    return table.groupby(["customer_id", "article_id"]).date.min().dt.strftime("%Y-%m").to_dict()


# ---- 함께 팔린 상품 ----

@dataclass
class CoPurchases:
    """평가 분할에 없는 고객들의 1년차 구매. 숨긴 정답이 새지 않도록 평가 고객은 모두 뺀다."""

    codes: np.ndarray                     # 열 번호 → product_code
    column: dict[str, int]                # product_code → 열 번호
    by_customer: csr_matrix               # 고객 × 상품 (샀으면 1)
    by_product: csc_matrix                # 같은 행렬을 상품 기준으로 저장한 것
    n_buyers: np.ndarray                  # 상품마다의 구매자 수


@cache.memoize_inputs(lambda: (cache.source_stamp(), rec_eval.split_key()))
def load_copurchases() -> CoPurchases:
    """함께 구매 통계를 만든다."""
    purchases = rec_eval.year1_purchases()
    evaluated = set(rec_eval.load_split().customer_id)
    purchases = purchases[~purchases.customer_id.isin(evaluated)][["customer_id", "code"]].dropna().drop_duplicates()
    customers = pd.factorize(purchases.customer_id)[0]
    products = pd.Categorical(purchases.code)
    matrix = csr_matrix((np.ones(len(purchases), np.float32), (customers, products.codes)),
                        shape=(customers.max() + 1, len(products.categories)))
    codes = np.asarray(products.categories)
    return CoPurchases(codes=codes, column={code: i for i, code in enumerate(codes)}, by_customer=matrix,
                       by_product=matrix.tocsc(), n_buyers=np.asarray(matrix.sum(0)).ravel())


def _tagged_products(pid: str) -> dict[str, tuple[str, list[str]]]:
    """product_code → (대표 article_id, features). 그 프롬프트의 tag 가 있는 상품만."""
    table = pd.read_parquet(tag_llm.features_file(pid))
    table = table[table.has_tags].sort_values("article_id").drop_duplicates("product_code")
    return {code: (article, list(f)) for code, article, f in zip(table.product_code, table.article_id, table.features)}


def co_purchased(code: str, available: dict, k: int = N_CO_PURCHASED) -> list[dict]:
    """code 와 함께 팔린 정도가 큰 상품 k 개.

    함께 팔린 정도 = 함께 산 고객 수 / sqrt(두 상품 구매자 수의 곱)

    Args:
        code: 기준 product_code.
        available: 보여 줄 수 있는 product_code 를 키로 가진 dict.
        k: 고를 수.

    Returns:
        상품마다 code, n_both(함께 산 고객 수), n_target(기준 상품의 구매자 수).
    """
    purchases = load_copurchases()
    if code not in purchases.column:
        return []
    target = purchases.column[code]
    buyers = purchases.by_product[:, target].indices
    n_both = np.asarray(purchases.by_customer[buyers].sum(0)).ravel()
    n_both[target] = 0
    strength = np.where(n_both >= MIN_CO_BUYERS,
                        n_both / np.sqrt(np.maximum(purchases.n_buyers[target] * purchases.n_buyers, 1)), 0)
    top = [i for i in np.argsort(-strength)[:MAX_SCAN] if strength[i] > 0 and purchases.codes[i] in available]
    return [{"code": purchases.codes[i], "n_both": int(n_both[i]), "n_target": int(purchases.n_buyers[target])} for i in top[:k]]


# ---- 기여도 ----

def _meta_values(article: str) -> set[str]:
    """상품의 메타 값 (features 중 프롬프트로 바꿀 수 없는 부분)."""
    row = load_articles().loc[article]
    return {value for value in (clean_value(row[field]) for field in META_FIELDS) if value}


def score_contribution(article: str, customer_vector: np.ndarray | None, history_tags: list[str], result: PromptResult,
                       n_tags: int = 6) -> dict:
    """상품 점수를 feature 마다의 몫으로 나눈다.

    상품 벡터가 feature 임베딩 평균에서 μ 를 빼고 정규화한 것이므로, 점수는 feature 별 몫의 합이 된다.

        점수 = Σ (e_f − μ) · u / (n · ‖평균 e − μ‖)       e_f = feature 임베딩, u = 고객 벡터, n = feature 수

    몫은 그 tag 를 뺐을 때 줄어드는 점수가 아니다. tag 를 빼면 n 과 정규화가 달라져 다른 tag 의 몫도 바뀐다.

    Args:
        article: 상품.
        customer_vector: 고객 벡터. 이력이 없으면 None.
        history_tags: 고객 이력 상품들의 tag.
        result: 프롬프트의 추천 결과.
        n_tags: top 에 담을 tag 수.

    Returns:
        score(점수), meta(메타 몫), tags(tag 몫), meta_items(메타 값마다의 몫),
        top(몫이 큰 tag 와, 읽는 데 참고할 가장 가까운 이력 tag 3개).
    """
    features = list(dict.fromkeys(result.features.get(article, [])))
    if not features or customer_vector is None:
        return {"score": 0.0, "meta": 0.0, "tags": 0.0, "top": [], "meta_items": []}

    embeddings = embed_list(features)
    length = max(np.linalg.norm(embeddings.mean(0) - result.mean), 1e-12)
    shares = (embeddings - result.mean) @ customer_vector / (len(features) * length)
    meta = _meta_values(article)
    is_meta = np.array([feature in meta for feature in features])

    top = []
    tag_rows = sorted(np.flatnonzero(~is_meta), key=lambda i: -shares[i])[:n_tags]
    closeness = embeddings @ embed_list(history_tags).T if history_tags else None
    for i in tag_rows:
        near = [] if closeness is None else [(history_tags[j], round(float(closeness[i, j]), 2)) for j in np.argsort(-closeness[i])[:3]]
        top.append({"feature": features[i], "contrib": round(float(shares[i]), 4), "near": near})
    return {
        "score": round(float(shares.sum()), 4),
        "meta": round(float(shares[is_meta].sum()), 4),
        "tags": round(float(shares[~is_meta].sum()), 4),
        "top": top,
        "meta_items": [(features[i], round(float(shares[i]), 4)) for i in np.flatnonzero(is_meta)],
    }


# ---- 사례 ----

def _describe(article: str, features: list[str], role: str) -> dict:
    """사례 글에 쓸 상품 정보. role 은 설명 길이를 정한다 (DESCRIPTION_CHARS 의 키)."""
    row = load_articles().loc[article]
    meta = _meta_values(article)
    return {
        "article_id": article,
        "product_code": row.product_code,
        "name": row.title,
        "type": row.genre,
        "tags": [feature for feature in features if feature not in meta],
        "description": row.description[:DESCRIPTION_CHARS[role]] if isinstance(row.description, str) else "",
    }


def _find_competitors(scores: np.ndarray, history: list[str], truths: list[str], result: PromptResult) -> list[str]:
    """고객이 산 상품과 정답을 뺀 나머지에서 점수가 높은 상품 (product_code 마다 하나)."""
    owned = load_articles().product_code[history].unique().tolist()
    excluded = np.isin(result.codes, owned) | np.isin(result.items, truths)
    found = {}
    for i in np.argsort(-np.where(excluded, -np.inf, scores))[:MAX_SCAN]:
        found.setdefault(result.codes[i], result.items[i])
        if len(found) == N_COMPETITORS:
            break
    return list(found.values())


def _build_case(truth_row: pd.Series, result: PromptResult, reference: PromptResult | None, tagged: dict,
                rng: np.random.Generator) -> dict:
    """고객 1명과 정답 1개의 실패 사례를 만든다.

    Args:
        truth_row: 순위표의 한 줄.
        result: 현재 프롬프트의 추천 결과.
        reference: 비교 프롬프트의 추천 결과. 없으면 None.
        tagged: _tagged_products 의 결과.
        rng: 이력에서 '그 밖의 것' 을 고르는 난수.
    """
    customer, truth = truth_row.customer_id, truth_row.article_id
    articles, months = load_articles(), _purchase_months()
    history = result.history.get(customer, [])
    history_rows = result.row[history].to_numpy()
    history_vectors = result.vectors[history_rows]
    customer_vector = history_vectors.mean(0) if history else None
    scores = result.vectors @ customer_vector if history else np.zeros(len(result.items))
    truth_vector = result.vectors[result.row[truth]] if truth in result.row.index else None

    history_meta = set().union(*(_meta_values(article) for article in history))
    history_tags = list(dict.fromkeys(f for article in history for f in result.features[article] if f not in history_meta))

    def history_item(i: int, closeness: float | None) -> dict:
        article = history[i]
        return {**_describe(article, result.features[article], "history"),
                "cos": None if closeness is None else round(float(closeness), 3), "bought": months.get((customer, article))}

    def nearest_history(vector: np.ndarray | None, k: int, skip: set[str]) -> list[dict]:
        if vector is None or not history:
            return []
        closeness = history_vectors @ vector
        order = [i for i in np.argsort(-closeness) if history[i] not in skip]
        return [history_item(i, closeness[i]) for i in order[:k]]

    truth_item = {**_describe(truth, result.features.get(truth, []), "truth"), "bought": months.get((customer, truth))}
    if reference:
        meta = _meta_values(truth)
        truth_item["tags_ref"] = [f for f in reference.features.get(truth, []) if f not in meta]

    competitors = _find_competitors(scores, history, result.truths.get(customer, []), result)
    near_truth = nearest_history(truth_vector, N_HISTORY_NEAR_TRUTH, skip=set())
    shown = {item["article_id"] for item in near_truth}
    near_competitor = []
    if competitors:
        near_competitor = nearest_history(result.vectors[result.row[competitors[0]]], N_HISTORY_NEAR_COMPETITOR, skip=shown)
        shown |= {item["article_id"] for item in near_competitor}

    owned_codes = set(articles.product_code[history])
    together = []
    for other in co_purchased(articles.product_code[truth], tagged):
        article, features = tagged[other["code"]]
        closeness = None
        if truth_vector is not None:
            vector = normalize(embed_list(list(dict.fromkeys(features))).mean(0) - result.mean)
            closeness = round(float(vector @ truth_vector), 3)
        together.append({**_describe(article, features, "co_purchased"), "n_both": other["n_both"], "n_target": other["n_target"],
                         "in_history": other["code"] in owned_codes, "cos": closeness})

    rest = [i for i, article in enumerate(history) if article not in shown]
    others = sorted(rng.choice(rest, min(N_HISTORY_OTHER, len(rest)), replace=False)) if rest else []

    case = {
        "customer_id": customer,
        "truth": truth_item,
        "truth_rank": int(truth_row["rank"]),
        "n_cand": int(truth_row.n_cand),
        "contribution_truth": score_contribution(truth, customer_vector, history_tags, result),
        "competitors": [{**_describe(article, result.features[article], "competitor"),
                         "contribution": score_contribution(article, customer_vector, history_tags, result)} for article in competitors],
        "history_summary": {"n_items": len(history), "types": Counter(articles.genre[history]).most_common(10)},
        "history_near_truth": near_truth,
        "history_near_comp1": near_competitor,
        "history_other": [history_item(i, None) for i in others],
        "co_purchased": together,
    }
    if reference and pd.notna(truth_row.rank_ref):
        case["truth_rank_ref"] = int(truth_row.rank_ref)
    return case


# ---- 묶음 ----

def _compare_ranks(ranks: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """비교 프롬프트의 순위를 붙인다. delta_pct 가 양수면 현재 프롬프트에서 순위가 나빠진 것이다."""
    columns = {"rank": "rank_ref", "rank_pct": "rank_pct_ref"}
    keys = ["customer_id", "article_id"]
    merged = ranks.merge(reference[[*keys, *columns]].rename(columns=columns), on=keys, how="left")
    return merged.assign(delta_pct=merged.rank_pct - merged.rank_pct_ref)


def _group_ranks(ranks: pd.DataFrame, sort: str, min_count: int) -> pd.DataFrame:
    """장르마다 정답 수, 순위, 놓친 수를 세고 sort 순서로 늘어놓는다."""
    stats = {"n_truth": ("rank", "size"), "rank_pct_median": ("rank_pct", "median"), "hit100": ("hit100", "mean"),
             "n_customers": ("customer_id", "nunique")}
    if "delta_pct" in ranks:
        stats |= {"rank_pct_median_ref": ("rank_pct_ref", "median"), "delta_pct_median": ("delta_pct", "median")}
    groups = ranks.groupby("genre").agg(**stats)
    groups = groups[groups.n_truth >= min_count]
    groups = groups.assign(missed=groups.n_truth * (1 - groups.hit100))
    return groups.sort_values(SORT_COLUMNS[sort], ascending=False)


def get_failure_cases(pid: str, ref_pid: str | None = None, sort: str = "volume", n_groups: int = 10, cases_per_group: int = 3,
                      min_count: int = 2, seed: int = 7) -> dict:
    """추천에 많이 실패한 장르를 고르고, 장르마다 사례를 뽑는다.

    Args:
        pid: 볼 프롬프트.
        ref_pid: 비교할 이전 프롬프트. 없으면 None.
        sort: 장르를 고르는 기준 (SORT_COLUMNS 의 키). worsened 는 ref_pid 가 있어야 한다.
        n_groups: 볼 장르 수.
        cases_per_group: 장르마다 뽑을 사례 수 (고객이 겹치지 않는다).
        min_count: 정답이 이보다 적은 장르는 뺀다.
        seed: 고객을 뽑는 seed.

    Returns:
        sort, overall(전체 요약), groups(장르마다의 요약과 cases).
    """
    result = load_result(pid)
    reference = load_result(ref_pid) if ref_pid else None
    ranks = _compare_ranks(result.ranks, reference.ranks) if reference else result.ranks
    by_genre = _group_ranks(ranks, sort, min_count)
    tagged = _tagged_products(pid)

    overall = {"rows": len(ranks), "hit100": round(float(ranks.hit100.mean()), 4),
               "rank_pct_median": round(float(ranks.rank_pct.median()), 4), "groups_eligible": len(by_genre)}
    if reference:
        overall |= {"rank_pct_median_ref": round(float(ranks.rank_pct_ref.median()), 4),
                    "share_improved": round(float((ranks.delta_pct < 0).mean()), 4),
                    "share_worsened": round(float((ranks.delta_pct > 0).mean()), 4)}

    rng = np.random.default_rng(seed)
    groups = []
    for genre, stats in by_genre.head(n_groups).iterrows():
        one_per_customer = ranks[ranks.genre == genre].drop_duplicates("customer_id")
        chosen = rng.choice(len(one_per_customer), min(cases_per_group, len(one_per_customer)), replace=False)
        group = {"group": str(genre), "n_truth": int(stats.n_truth), "n_customers": int(stats.n_customers),
                 "rank_pct_median": round(float(stats.rank_pct_median), 4), "hit100": round(float(stats.hit100), 4)}
        if reference:
            group |= {"rank_pct_median_ref": round(float(stats.rank_pct_median_ref), 4),
                      "delta_pct_median": round(float(stats.delta_pct_median), 4)}
        group["cases"] = [_build_case(one_per_customer.iloc[i], result, reference, tagged, rng) for i in chosen]
        groups.append(group)
    return {"sort": sort, "overall": overall, "groups": groups}
