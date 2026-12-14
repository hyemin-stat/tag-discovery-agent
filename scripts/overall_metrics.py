"""고정 평가(fix2000)에서 프롬프트들을 여러 지표로 비교한다. 이미 만든 tag 만 쓴다 (tag 생성 없음).

실행: python scripts/overall_metrics.py [이름=prompt_id ...]
  예: python scripts/overall_metrics.py best=fba8c1c0aae2

항상 함께 재는 것
  기본 정보만   장르·매체·제작사·등급만 쓴다 (설명과 tag 없음)
  기준선        기본 정보 + 설명의 noun chunk (LLM 없음)
  v0            기본 정보 + 출발 프롬프트로 만든 tag

정답을 나눠 보는 구간
  전체          모든 정답
  같은 종류     고객의 이력에 있는 장르의 정답
  cross-sell    고객의 이력에 없는 장르의 정답

지표는 고객마다 계산해 평균한다. AUC 동점은 0.5점, 순위 지표 동점은 article_id 순서로 처리한다.
장르별 지표도 전체 후보의 순위를 유지하며, 해당 장르의 정답만 관련 상품으로 집계한다.
고객별 값은 <TDA_OUT_DIR>/tag_llm/reports/overall_metrics.parquet 에 저장한다.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from tag_discovery_agent import feature_baseline_v1, fixed_eval, tag_llm, storage
from tag_discovery_agent.features import product_features

META_ONLY, BASELINE, V0 = "기본 정보만", "기준선", "v0"
TOP_KS = (10, 50, 100)
METRICS = ["AUC", "MRR", "MAP"] + [f"{name}@{k}" for name in ("Hit", "Recall", "NDCG") for k in TOP_KS]
N_BOOTSTRAP = 2000


# ---- 상품 features ----

def meta_only_features() -> pd.DataFrame:
    """상품마다 기본 정보 칸의 값만 모은다 (빈 값과 중복은 뺀다)."""
    articles = tag_llm.articles()
    features = [product_features(row) for row in articles.itertuples(index=False)]
    return pd.DataFrame({"article_id": articles.article_id, "features": features})


def prompt_features(prompt_id: str) -> pd.DataFrame:
    """그 프롬프트로 만들어 둔 tag 를 읽는다. 고정 상품의 tag 가 빠져 있으면 멈춘다."""
    missing = fixed_eval.n_missing_tags(prompt_id)
    if missing:
        sys.exit(f"{prompt_id}: 고정 상품 중 {missing}개의 tag 가 없다")
    return tag_llm.build_features(tag_llm.read_prompt(prompt_id))


def load_features(prompt_ids: dict[str, str]) -> dict[str, pd.DataFrame]:
    """비교할 대상의 이름 → 상품 features 표."""
    features = {
        META_ONLY: meta_only_features(),
        BASELINE: feature_baseline_v1.load_features(),
        V0: prompt_features(tag_llm.prompt_id(tag_llm.PROMPT_V0)),
    }
    for name, prompt_id in prompt_ids.items():
        features[name] = prompt_features(prompt_id)
    return features


# ---- 고객 1명의 지표 ----

def rank_metrics(positions: np.ndarray, auc: np.ndarray) -> dict[str, float]:
    """정답들의 순위로 지표를 계산한다.

    Args:
        positions: 전체 후보에서 계산한 정답의 1부터 시작하는 순위 (구간 내 재순위화 금지).
        auc: 정답마다의 AUC.
    """
    positions = np.sort(np.asarray(positions))
    n = len(positions)
    if not n or not np.isfinite(positions).all() or (positions < 1).any() or len(auc) != n:
        raise ValueError("Ranking metrics require valid global positions and matching AUC values")
    order = np.arange(1, n + 1)

    result = {"AUC": auc.mean(), "MRR": 1 / positions[0], "MAP": (order / positions).mean()}
    for k in TOP_KS:
        hit = positions <= k
        dcg = (1 / np.log2(1 + positions[hit])).sum()
        ideal_dcg = (1 / np.log2(2 + np.arange(min(n, k)))).sum()
        result[f"Hit@{k}"] = float(hit.any())
        result[f"Recall@{k}"] = hit.mean()
        result[f"NDCG@{k}"] = dcg / ideal_dcg
    return result


def score_customers(name: str, vectors: np.ndarray, customers: dict, genres: np.ndarray) -> tuple[list[dict], float]:
    """모든 고객의 지표를 구간별로 계산한다.

    Args:
        name: 비교 대상 이름.
        vectors: 상품 벡터.
        customers: 고객 → (이력 상품 번호, 정답 상품 번호, 오답 여부 배열).
        genres: 상품 번호 순서의 장르.

    Returns:
        (고객·구간마다 한 행, 오답과 점수가 같은 정답의 비율).
    """
    rows, tie_rates = [], []
    for customer, (history, truth, is_negative) in customers.items():
        scores = vectors @ vectors[history].mean(0)
        negatives = np.sort(scores[is_negative])
        n_below = np.searchsorted(negatives, scores[truth], "left")
        n_not_above = np.searchsorted(negatives, scores[truth], "right")
        n_tied = n_not_above - n_below

        if not len(negatives) or not len(truth) or not np.isfinite(scores).all():
            raise ValueError("Incomplete or non-finite recommendation scores")
        # Keep all truths in the ranking, including truths outside the selected genre.
        # Deterministic ties: item index is article_id order in fixed_eval.load_task().
        candidate_mask = is_negative.copy()
        candidate_mask[truth] = True
        candidates = np.flatnonzero(candidate_mask)
        order = candidates[np.lexsort((candidates, -scores[candidates]))]
        rank = np.zeros(len(scores), dtype=int)
        rank[order] = np.arange(1, len(order) + 1)
        positions = rank[truth]
        auc = (n_below + n_not_above) / 2 / len(negatives)
        tie_rates.append((n_tied > 0).mean())

        same_genre = np.isin(genres[truth], list(set(genres[history])))
        segments = {"전체": np.ones(len(truth), bool), "같은 종류": same_genre, "cross-sell": ~same_genre}
        for segment, chosen in segments.items():
            if chosen.any():
                rows.append({"prompt": name, "customer": customer, "segment": segment, "n_truth": int(chosen.sum()),
                             **rank_metrics(positions[chosen], auc[chosen])})
    return rows, float(np.mean(tie_rates))


# ---- 출력 ----

def print_row(name: str, cells) -> None:
    """표 한 줄을 출력한다."""
    print(f"|{name}|" + "|".join(cells) + "|")


def difference_cell(difference: np.ndarray, samples: np.ndarray) -> str:
    """평균 차이를 적고, bootstrap 95% 구간이 0을 벗어나면 * 를 붙인다."""
    low, high = np.quantile(difference[samples].mean(1), [0.025, 0.975])
    mark = "*" if low > 0 or high < 0 else ""
    return f"{difference.mean():+.4f}{mark}"


def print_segment(segment: str, table: pd.DataFrame, names: list[str], rng: np.random.Generator) -> None:
    """구간 하나의 평균 표와, v0·기준선 대비 차이 표를 출력한다."""
    v0 = table[table.prompt == V0]
    print(f"\n## {segment} | 고객 {len(v0)} 정답 {v0.n_truth.sum()}")
    print_row("프롬프트", METRICS)
    means = table.groupby("prompt")[METRICS].mean()
    for name in names:
        print_row(name, [f"{value:.4f}" for value in means.loc[name]])

    wide = table.pivot(index="customer", columns="prompt", values=METRICS)      # 같은 고객끼리 짝지어 뺀다
    samples = rng.integers(0, len(wide), (N_BOOTSTRAP, len(wide)))
    for reference in (V0, BASELINE):
        print(f"# {reference} 대비 차이 (* = 95% 구간이 0을 벗어남)")
        for name in names:
            if name in (reference, META_ONLY):
                continue
            print_row(name, [difference_cell((wide[m][name] - wide[m][reference]).to_numpy(), samples) for m in METRICS])


def parse_args() -> dict[str, str]:
    """명령줄의 '이름=prompt_id' 들을 읽는다."""
    parser = argparse.ArgumentParser(description="고정 평가에서 프롬프트들을 여러 지표로 비교한다.")
    parser.add_argument("prompts", nargs="*", metavar="이름=prompt_id")
    prompt_ids = {}
    for text in parser.parse_args().prompts:
        name, separator, prompt_id = text.partition("=")
        if not (name and separator and prompt_id):
            parser.error(f"'{text}' 는 이름=prompt_id 형식이 아니다")
        if name in (META_ONLY, BASELINE, V0):
            parser.error(f"'{name}' 은 이미 쓰는 이름이다")
        prompt_ids[name] = prompt_id
    return prompt_ids


def main() -> None:
    """비교 대상을 모두 채점하고 표를 출력·저장한다."""
    features = load_features(parse_args())
    names = list(features)

    task = fixed_eval.load_task()
    articles = tag_llm.articles().set_index("article_id")
    genres = articles.genre.reindex(task["articles"]).to_numpy()

    rows, tie_rates = [], {}
    for name in names:
        vectors = fixed_eval.item_vectors(features[name])
        scored, tie_rate = score_customers(name, vectors, task["rows"], genres)
        rows += scored
        tie_rates[name] = round(tie_rate, 3)
    table = pd.DataFrame(rows)

    report = tag_llm.root() / "reports" / "overall_metrics.parquet"
    report.parent.mkdir(exist_ok=True)
    storage.write_parquet(report, table)

    print("오답과 동점인 정답 비율", tie_rates)
    rng = np.random.default_rng(0)
    for segment, segment_table in table.groupby("segment", sort=False):
        print_segment(segment, segment_table, names, rng)


if __name__ == "__main__":
    main()
