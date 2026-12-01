"""initial feature baseline v1 (2026-11-14).

대상: H&M 거래 이력이 1건이라도 있는 모든 상품.
features = [product_type, garment_group, colour_group, perceived_colour_value, graphical_appearance] 원본 값
           + detail_desc 의 spaCy(en_core_web_sm) noun chunk 전부 (KeyBERT 순위·자르기 없음, 필터 없음)
저장: Config().out_dir/feature_baseline/v1/features.parquet
      칸 = article_id, 원본 메타 5칸, detail_desc(원문 그대로), features(list)

실행: python -m tagevo.feature_baseline_v1
"""
from __future__ import annotations

import json
import time

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import Config
from .keybert_features import DESC_FIELD, META_FIELDS, SPACY_MODEL, _val, noun_chunks

VERSION = "v1"


def out_dir():
    p = Config().out_dir / "feature_baseline" / VERSION
    p.mkdir(parents=True, exist_ok=True)
    return p


def transacted_ids() -> set[str]:
    t = pq.read_table(Config().source_dir / "transactions.parquet", columns=["article_id"])
    return set(map(str, pc.unique(t.column("article_id")).to_pylist()))


def build() -> pd.DataFrame:
    A = pd.read_parquet(Config().source_dir / "articles.parquet", columns=["article_id", *META_FIELDS, DESC_FIELD])
    A["article_id"] = A["article_id"].astype(str)
    A = A[A.article_id.isin(transacted_ids())].reset_index(drop=True)

    # 같은 설명은 한 번만 파싱
    uniq = A[DESC_FIELD].dropna().astype(str).unique().tolist()
    chunk_of = dict(zip(uniq, noun_chunks(uniq)))

    feats = []
    for r in A.itertuples(index=False):
        d = getattr(r, DESC_FIELD)
        f = []
        for x in [*(_val(getattr(r, c)) for c in META_FIELDS), *chunk_of.get(d if isinstance(d, str) else None, [])]:
            if x and x not in f:
                f.append(x)
        feats.append(f)
    A["features"] = feats
    return A


if __name__ == "__main__":
    t = time.time()
    df = build()
    p = out_dir() / "features.parquet"
    df.to_parquet(p, index=False)
    n = df.features.str.len()
    meta = {"version": VERSION, "created": pd.Timestamp.now().isoformat(timespec="seconds"),
            "articles": len(df), "spacy_model": SPACY_MODEL, "meta_fields": META_FIELDS, "desc_field": DESC_FIELD,
            "method": "meta values as-is + all spaCy noun chunks of detail_desc (no KeyBERT, no filter)",
            "features_per_article": {"mean": round(float(n.mean()), 2), "min": int(n.min()), "max": int(n.max())},
            "seconds": round(time.time() - t, 1)}
    (out_dir() / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(p)
    print(json.dumps(meta, ensure_ascii=False))
