"""상품 메타 칸과 설명을 feature 문자열로 바꾼다 (기준선, tag 생성, 실패 사례가 같이 쓴다)."""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

META_FIELDS = ["genre", "media_format", "studio", "age_rating"]   # features 에 그대로 넣는 메타 칸 (프롬프트로 바꿀 수 없다)
SPACY_MODEL = "en_core_web_sm"
DROPPED_POS = {"DET", "PRON", "PUNCT"}                            # 'a', 'the', 'its' 등은 chunk 에서 뺀다

_nlp = None


def _load_spacy():
    """spaCy 모델을 처음 한 번만 읽는다."""
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load(SPACY_MODEL, disable=["ner", "lemmatizer"])
    return _nlp


def noun_chunks(texts: list[str]) -> list[list[str]]:
    """설명마다 noun chunk 목록을 뽑는다 (소문자, 관사·대명사 제거, 순서 유지, 중복 제거).

    하이픈은 붙여 두고('black-and-white'), 다른 구두점은 공백으로 바꾸고, 'and/or' 로 이은 chunk 는 나눈다.
    """
    result = []
    for doc in _load_spacy().pipe(texts):
        phrases = {}                                   # 순서를 지키는 집합으로 쓴다
        for chunk in doc.noun_chunks:
            for part in _split_chunk(chunk):
                phrase = " ".join(part.split()).strip("- ")
                if phrase:
                    phrases[phrase] = None
        result.append(list(phrases))
    return result


def _split_chunk(chunk) -> list[str]:
    """noun chunk 하나를 접속사에서 나누고 필요 없는 단어를 뺀다."""
    parts, current = [], ""
    for token in chunk:
        if token.pos_ == "CCONJ":
            parts.append(current)
            current = ""
        elif token.text == "-":
            current = current.rstrip() + "-"
        elif token.pos_ == "PUNCT":
            current += " "
        elif token.pos_ not in DROPPED_POS:
            current += token.text.lower() + token.whitespace_
    return [*parts, current]


def clean_value(value) -> str | None:
    """메타 값을 문자열로 바꾼다. 빈 값과 'Unknown' 은 None."""
    text = "" if value is None or pd.isna(value) else str(value).strip()
    return None if text in ("", "nan", "None", "Unknown") else text


def product_features(row, phrases: Iterable[str] = ()) -> list[str]:
    """상품 하나의 features = 메타 값 + phrases (빈 값과 중복은 뺀다).

    Args:
        row: META_FIELDS 를 속성으로 가진 상품 한 줄.
        phrases: 뒤에 붙일 문자열 (기준선은 noun chunk, 프롬프트는 tag).
    """
    values = [*(clean_value(getattr(row, field)) for field in META_FIELDS), *phrases]
    return list(dict.fromkeys(v for v in values if v))
