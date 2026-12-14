"""개발용 고객 집합의 이름과 설정, 그리고 분석용 집합에서 프롬프트의 순위표를 준비하는 함수.

DEV_1000   다른 집합에서 뺄 고객 1,000명
DEV_A      분석용: agent 가 실패 사례를 뽑아 보는 고객 300명 (DEV_1000 고객 제외)
DEV_C      확인용: 고정 평가(fixed_eval)에서 뺄 고객 500명
"""
from __future__ import annotations

import pandas as pd

from . import content_rec_eval_v3 as rec_eval
from . import cache, config, dev, tag_llm, feature_embed, storage

DEV_1000 = "c1000_p10000_s7"
DEV_A = "c300_p4000_s8_xc1000_p10000_s7"
DEV_C = "c500_p5000_s7"

DEV_1000_SPEC = {"n_cust": 1000, "n_codes": 10000, "seed": 7}
A_SPEC = {"n_cust": 300, "n_codes": 4000, "seed": 8, "exclude_devs": (DEV_1000,)}
C_SPEC = {"n_cust": 500, "n_codes": 5000, "seed": 7}


@storage.serialized(lambda pid: tag_llm.root() / pid / ".ranks.lock")
def ensure_ranked(pid: str) -> None:
    """현재 벡터·분할·메타에 맞는 분석용 순위표를 준비한다.

    순위표에 필요한 상품 중 tag 가 없는 것은 새로 만든다. 실패 사례는 이 순위표에서 고른다.
    """
    prompt = tag_llm.read_prompt(pid)
    if tag_llm.prompt_id(prompt) != pid:
        raise ValueError("Prompt artifact belongs to another tag model/configuration; start a new run with its prompt text")
    spec = dev.make_dev(**A_SPEC)
    features = tag_llm.make_features(prompt, spec["codes"])
    used = features[features.article_id.isin(rec_eval.product_codes()[rec_eval.product_codes().isin(spec["codes"])].index)]
    vectors = feature_embed.item_matrix(used.features)
    articles = pd.read_parquet(config.source_dir() / "articles.parquet", columns=[
        "article_id", "product_code", "title", "genre", "category", "media_format", "studio", "description"])
    split = rec_eval.load_split()
    selected_split = split[split.customer_id.isin(spec["customers"])]
    articles = articles[articles.article_id.astype(str).isin(selected_split.article_id)]
    key = cache.digest({"vectors": cache.array_digest(vectors), "articles": used.article_id.tolist(),
                        "split": cache.frame_digest(selected_split),
                        "codes": spec["codes"], "metadata": cache.frame_digest(articles),
                        "top_k": rec_eval.TOP_K, "numpy": feature_embed.np.__version__,
                        "implementation": cache.implementation(rec_eval.rank_truths, rec_eval.save_truth_table)})
    folder = dev.dev_dir(DEV_A) / pid
    file = folder / "ranks" / key / "truth_table.parquet"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        rec_eval.save_truth_table(rec_eval.rank_truths(features, spec["customers"], spec["codes"]), file)
    # Existing readers use this materialized view; fingerprinted originals remain immutable.
    folder.mkdir(parents=True, exist_ok=True)
    storage.write_parquet(folder / "truth_table.parquet", pd.read_parquet(file))
    cache.write_json(folder / "rank_manifest.json", {"cache_key": key})
