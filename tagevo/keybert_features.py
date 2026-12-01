"""상품 메타 → 특징 목록. {"article_id": id, "features": [...]}

- 그대로 쓰는 칸: product_type_name, garment_group_name, colour_group_name, perceived_colour_value_name, graphical_appearance_name
- detail_desc 는 spaCy noun chunk 를 후보로 뽑고, KeyBERT 가 설명과 가까운 순서로 고른다
  (n-gram 후보는 문장 경계를 넘는 조각·순서만 바뀐 중복이 생겨 버림, 2026-11-14)

실행: python -m tagevo.keybert_features [article_id ...]
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from .config import Config

META_FIELDS = ["product_type_name", "garment_group_name", "colour_group_name",
               "perceived_colour_value_name", "graphical_appearance_name"]
DESC_FIELD = "detail_desc"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPACY_MODEL = "en_core_web_sm"
TOP_N = 5
DROP_POS = {"DET", "PRON", "PUNCT"}   # 'a', 'the', 'its' 등은 chunk 에서 뺀다

_kw = None
_nlp = None


def _model():
    global _kw
    if _kw is None:
        from keybert import KeyBERT
        _kw = KeyBERT(model=EMBED_MODEL)
    return _kw


def _spacy():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load(SPACY_MODEL, disable=["ner", "lemmatizer"])
    return _nlp


def noun_chunks(texts: list[str]) -> list[list[str]]:
    """설명마다 noun chunk (소문자, 관사·대명사 제거, 순서 유지·중복 제거).
    하이픈은 붙여 두고('high-waisted'), 다른 구두점은 공백으로, 'and/or' 로 이은 chunk 는 나눈다."""
    out = []
    for doc in _spacy().pipe(texts):
        cs = []
        for ch in doc.noun_chunks:
            parts, cur = [], ""
            for t in ch:
                if t.pos_ == "CCONJ":
                    parts.append(cur)
                    cur = ""
                elif t.text == "-":
                    cur = cur.rstrip() + "-"
                elif t.pos_ == "PUNCT":
                    cur += " "
                elif t.pos_ not in DROP_POS:
                    cur += t.text.lower() + t.whitespace_
            parts.append(cur)
            for c in parts:
                c = " ".join(c.split()).strip("- ")
                if c and c not in cs:
                    cs.append(c)
        out.append(cs)
    return out


def _val(v) -> str | None:
    s = None if v is None or pd.isna(v) else str(v).strip()
    return None if not s or s in ("nan", "None", "Unknown") else s


def load_articles(ids=None) -> pd.DataFrame:
    A = pd.read_parquet(Config().source_dir / "articles.parquet",
                        columns=["article_id", *META_FIELDS, DESC_FIELD])
    A["article_id"] = A["article_id"].astype(str)
    return A if ids is None else A[A.article_id.isin([str(i) for i in ids])]


def desc_keywords(texts: list[str]) -> list[list[str]]:
    """설명마다 noun chunk 후보를 KeyBERT 로 순위 매겨 TOP_N 개. 빈 설명은 빈 목록.
    extract_keywords(candidates=) 는 내부 CountVectorizer 를 다시 거쳐 여러 단어 후보·하이픈 단어·불용어('top')를
    떨어뜨리므로, KeyBERT 의 임베딩 백엔드로 문서–후보 cosine 을 직접 잰다 (KeyBERT 기본 순위와 같은 계산)."""
    import numpy as np
    chunks = noun_chunks([t or "" for t in texts])
    flat = sorted({c for cs in chunks for c in cs})
    if not flat:
        return [[] for _ in texts]
    emb = _model().model
    D = emb.embed([t or "" for t in texts])
    C = dict(zip(flat, emb.embed(flat)))
    out = []
    for d, cs in zip(D, chunks):
        if not cs:
            out.append([])
            continue
        M = np.stack([C[c] for c in cs])
        sim = M @ d / (np.linalg.norm(M, axis=1) * np.linalg.norm(d) + 1e-12)
        out.append([cs[i] for i in np.argsort(-sim)[:TOP_N]])
    return out


def extract(A: pd.DataFrame) -> list[dict]:
    kws = desc_keywords([_val(t) or "" for t in A[DESC_FIELD]])
    rows = []
    for (_, r), kw in zip(A.iterrows(), kws):
        feats = []
        for f in [*(_val(r[c]) for c in META_FIELDS), *kw]:
            if f and f not in feats:
                feats.append(f)
        rows.append({"article_id": r["article_id"], "features": feats})
    return rows


if __name__ == "__main__":
    ids = sys.argv[1:] or None
    A = load_articles(ids)
    if ids is None:
        A = A.head(1)
    for row in extract(A):
        print(json.dumps(row, ensure_ascii=False))
