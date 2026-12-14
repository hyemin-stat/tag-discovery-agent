"""기준선 features 를 만든다 (LLM 없음).

실행: python -m tag_discovery_agent.feature_baseline_v1

대상       거래가 1건이라도 있는 모든 상품
features   메타 값(장르, 매체, 제작사, 등급) + 설명의 spaCy noun chunk 전부
저장       <TDA_OUT_DIR>/feature_baseline/cache_v2/<입력 해시>/ 의 features.parquet, meta.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from . import cache, config, storage
from .features import META_FIELDS, SPACY_MODEL, _split_chunk, clean_value, noun_chunks, product_features

VERSION = "v1"


@cache.memoize_inputs(lambda: (cache.source_stamp(), cache.package_version("spacy"), cache.package_version(SPACY_MODEL)))
def features_file() -> Path:
    """기준선 features 파일의 경로."""
    articles = pd.read_parquet(config.source_dir() / "articles.parquet",
                               columns=["article_id", *META_FIELDS, "description"])
    sold = pd.read_parquet(config.source_dir() / "transactions.parquet", columns=["article_id"])
    articles = articles[articles.article_id.astype(str).isin(set(sold.article_id.astype(str)))]
    key = cache.digest({"articles": cache.frame_digest(articles),
                        "implementation": cache.implementation(build, noun_chunks, _split_chunk, product_features, clean_value),
                        "spacy": cache.package_version("spacy"), "model": cache.package_version(SPACY_MODEL)})
    return config.out_dir() / "feature_baseline" / "cache_v2" / key / "features.parquet"


def load_features() -> pd.DataFrame:
    """저장된 기준선 features 를 읽는다 (article_id, features)."""
    file = features_file()
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        storage.write_parquet(file, build())
    return pd.read_parquet(file, columns=["article_id", "features"])


def build() -> pd.DataFrame:
    """거래가 있는 상품의 메타, 설명, features 표를 만든다."""
    sold = pd.read_parquet(config.source_dir() / "transactions.parquet", columns=["article_id"]).article_id
    articles = pd.read_parquet(config.source_dir() / "articles.parquet", columns=["article_id", *META_FIELDS, "description"])
    articles["article_id"] = articles.article_id.astype(str)
    articles = articles[articles.article_id.isin(set(sold.astype(str)))].reset_index(drop=True)

    descriptions = articles.description.dropna().astype(str).unique().tolist()      # 같은 설명은 한 번만 분석한다
    chunks = dict(zip(descriptions, noun_chunks(descriptions)))
    articles["features"] = [product_features(row, chunks.get(row.description, [])) for row in articles.itertuples(index=False)]
    return articles


def main() -> None:
    """features 를 만들어 저장하고 요약을 출력한다."""
    started = time.time()
    articles = build()
    file = features_file()
    file.parent.mkdir(parents=True, exist_ok=True)
    storage.write_parquet(file, articles)

    counts = articles.features.str.len()
    meta = {
        "version": VERSION,
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "articles": len(articles),
        "spacy_model": SPACY_MODEL,
        "meta_fields": META_FIELDS,
        "desc_field": "description",
        "method": "meta values as-is + all spaCy noun chunks of description (no filter)",
        "features_per_article": {"mean": round(float(counts.mean()), 2), "min": int(counts.min()), "max": int(counts.max())},
        "seconds": round(time.time() - started, 1),
    }
    cache.write_json(file.parent / "meta.json", meta)
    print(file)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
