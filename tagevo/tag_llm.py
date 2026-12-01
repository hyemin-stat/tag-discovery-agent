"""LLM tag 생성 (정책 = 프롬프트). 2026-11-14 v0 (같은 날 수정: tag 최대 5개, "겹침"→"뜻이 비슷한" 임베딩 평가에 맞춤).

단위: product_code (색상 변형은 설명이 같으므로 한 번만 생성).
입력: product_code 별 type·group·appearance + detail_desc + spaCy noun chunk (직접 추출).
출력: JSON {"items": [{product_code, type, group, appearance, tags}]} = 입력 스키마에서 description 빼고 noun_chunks → tags
상품 features = 기준선과 같은 메타 5칸(article 별 원본 값) + 그 product_code 의 LLM tags  (noun chunk 자리를 tags 로 바꿈)

저장: Config().out_dir/tag_llm/<prompt 해시 12자>/ prompt.txt, tags.jsonl(생성 캐시), failed.json, features.parquet
실행: python -m tagevo.tag_llm [--limit N] [--prompt FILE] [--workers 8]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

import pandas as pd
import requests

from .config import Config
from .keybert_features import DESC_FIELD, META_FIELDS, _val, noun_chunks

LLM_URL = os.environ.get("TAG_LLM_URL", "http://localhost:18000/v1/chat/completions")
LLM_MODEL = os.environ.get("TAG_LLM_MODEL", "Qwen/Qwen3.8-27B-FP8")      # vLLM 등 OpenAI 호환 서버에 올린 모델 이름
BATCH, WORKERS, TOK_PER_ITEM, MAX_TRY = 10, 8, 150, 3
# 2026-11-15: tag 생성만 외부 모델로 돌릴 때 (미니 평가를 빨리 하려고). 예: TAG_LLM_BACKEND=openai:gpt-6-luna
#   모델이 다르면 같은 프롬프트라도 tag 가 달라지므로 prompt_id 에 모델 이름을 섞어 캐시·점수를 따로 둔다 (Qwen 결과와 비교하지 않는다).
LOCAL_URL, LOCAL_MODEL = LLM_URL, os.environ.get("TAG_LOCAL_MODEL", LLM_MODEL)          # TAG_LOCAL_MODEL: 분석 모델만 따로 정할 때. 분석·후보 작성(staged.py)은 tag 생성 backend 와 무관하게 로컬 Qwen 을 쓴다
BACKEND = os.environ.get("TAG_LLM_BACKEND", "")
if BACKEND.startswith("openai:"):
    LLM_URL, LLM_MODEL, WORKERS = "https://api.openai.com/v1/chat/completions", BACKEND.split(":", 1)[1], int(os.environ.get("TAG_LLM_WORKERS", 32))

PROMPT_V0 = """You write product tags for a fashion recommender.
The recommender represents each product by its tags and each customer by the tags of products they bought,
then recommends products whose tags are similar in meaning to the customer's tags (tags are compared by meaning,
not by exact wording). Good tags therefore describe properties that a customer who liked one product would also
look for in another product.

For each product below, write at most 5 tags.
- Each tag is a short natural-language phrase (2 to 8 words), in English, lower case.
- Use only information given in the product text. Do not invent facts.
- Do not write a tag that is only a colour; colour is added separately.
- Prefer phrases that separate this product from similar products over phrases true of almost every product.

Return only JSON: {"items": [{"product_code": ..., "type": ..., "group": ..., "appearance": ..., "tags": [...]}, ...]}
Copy product_code, type, group and appearance exactly from the input.

Products:
{products}"""
if os.environ.get("TAG_DOMAIN") == "amz_movies":      # 2026-11-16: 다른 데이터용 v0 (domain_amz_movies.py). 없으면 H&M v0 그대로
    from .domain_amz_movies import PROMPT_V0

OUTPUT_SCHEMA = {
    "type": "object", "required": ["items"], "additionalProperties": False,
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "required": ["product_code", "type", "group", "appearance", "tags"], "additionalProperties": False,
        "properties": {"product_code": {"type": "string"}, "type": {"type": "string"}, "group": {"type": "string"},
                       "appearance": {"type": "string"},
                       "tags": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "string"}}}}}}}

META_IN = {"type": "product_type_name", "group": "garment_group_name", "appearance": "graphical_appearance_name"}


def root():
    p = Config().out_dir / "tag_llm"
    p.mkdir(parents=True, exist_ok=True)
    return p


def prompt_id(prompt: str) -> str:
    return hashlib.sha256((prompt + (f"\n@@{LLM_MODEL}" if BACKEND else "")).encode()).hexdigest()[:12]


@lru_cache(maxsize=1)
def articles() -> pd.DataFrame:
    """거래 있는 상품(기준선 features 와 같은 집합)의 article 별 메타."""
    cfg = Config()
    A = pd.read_parquet(cfg.source_dir / "articles.parquet", columns=["article_id", "product_code", *META_FIELDS, DESC_FIELD])
    A["article_id"] = A.article_id.astype(str)
    ids = pd.read_parquet(cfg.out_dir / "feature_baseline" / "v1" / "features.parquet", columns=["article_id"]).article_id
    return A[A.article_id.isin(set(ids))].reset_index(drop=True)


def product_inputs() -> pd.DataFrame:
    """product_code 별 입력 1줄 (대표 article = 가장 작은 article_id). noun chunk 는 설명에서 직접 뽑고 캐시."""
    f = root() / "inputs.parquet"
    if f.exists():
        return pd.read_parquet(f)
    P = articles().sort_values("article_id").groupby("product_code").first().reset_index()
    P["description"] = [d if isinstance(d, str) else "" for d in P[DESC_FIELD]]
    uniq = P.description.unique().tolist()
    ch = dict(zip(uniq, noun_chunks(uniq)))
    P["noun_chunks"] = P.description.map(ch)
    P = P[["product_code", *META_IN.values(), "description", "noun_chunks"]]
    P.to_parquet(f, index=False)
    return P


def render(P: pd.DataFrame) -> str:
    return "\n".join(json.dumps(dict(product_code=r.product_code, type=r.product_type_name, group=r.garment_group_name,
                                     appearance=r.graphical_appearance_name, description=r.description,
                                     noun_chunks=list(r.noun_chunks)), ensure_ascii=False)
                     for r in P.itertuples(index=False))


def generate(P: pd.DataFrame, prompt: str = PROMPT_V0, temperature: float = 0.0) -> tuple[dict, str, str]:
    """한 묶음 생성 → ({items, missing}, 보낸 프롬프트, 원 응답)."""
    msg = prompt.replace("{products}", render(P))
    fmt = {"type": "json_schema", "json_schema": {"name": "tags", "schema": OUTPUT_SCHEMA}}
    if BACKEND.startswith("openai:"):
        r = requests.post(LLM_URL, headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
                          json={"model": LLM_MODEL, "max_completion_tokens": 4 * TOK_PER_ITEM * len(P),
                                "messages": [{"role": "user", "content": msg}], "response_format": fmt}, timeout=600)
    else:
        r = requests.post(LLM_URL, json={"model": LLM_MODEL, "temperature": temperature, "max_tokens": TOK_PER_ITEM * len(P),
                                         "messages": [{"role": "user", "content": msg}],
                                         "chat_template_kwargs": {"enable_thinking": False}, "response_format": fmt},
                          timeout=600)
    r.raise_for_status()
    out = r.json()["choices"][0]["message"]["content"]
    src = P.set_index("product_code")
    items, seen = [], set()
    for it in json.loads(out)["items"]:
        c = it["product_code"]
        if c not in src.index or c in seen:          # 보내지 않은 코드·같은 코드 두 번째 답은 버린다
            continue
        seen.add(c)
        for k, col in META_IN.items():               # 메타 칸은 입력 값으로 고정
            if it[k] != src.at[c, col]:
                it.setdefault("meta_changed", []).append(k); it[k] = src.at[c, col]
        it["tags"] = list(dict.fromkeys(t.strip().lower() for t in it["tags"] if t.strip()))
        items.append(it)
    return {"items": items, "missing": sorted(set(P.product_code) - {i["product_code"] for i in items})}, msg, out


def run(prompt: str = PROMPT_V0, codes=None, batch: int = BATCH, workers: int = WORKERS) -> dict:
    """전 product_code (또는 codes) 생성. 캐시(tags.jsonl)에 있는 코드는 건너뛴다. 빠진 코드는 MAX_TRY 번까지 다시 보낸다."""
    d = root() / prompt_id(prompt); d.mkdir(exist_ok=True)
    (d / "prompt.txt").write_text(prompt)
    P = product_inputs()
    if codes is not None:
        P = P[P.product_code.isin(set(codes))]
    cache = d / "tags.jsonl"
    done = {json.loads(l)["product_code"] for l in cache.open()} if cache.exists() else set()
    todo = [c for c in P.product_code if c not in done]
    lock, t0, n_ok, n_call = threading.Lock(), time.time(), 0, 0
    print(f"[{prompt_id(prompt)}] 대상 {len(P):,} / 캐시 {len(P) - len(todo):,} / 생성 {len(todo):,}", flush=True)
    Pi = P.set_index("product_code", drop=False)
    for attempt in range(1, MAX_TRY + 1):
        if not todo:
            break
        chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]
        miss = []

        def work(cs):
            try:
                res, _, _ = generate(Pi.loc[cs], prompt)
                return res["items"], res["missing"]
            except Exception as e:                    # 묶음 실패 → 전부 다시
                return [], list(cs)
        with ThreadPoolExecutor(workers) as ex, cache.open("a") as fh:
            for fut in as_completed([ex.submit(work, cs) for cs in chunks]):
                items, m = fut.result()
                with lock:
                    for it in items:
                        fh.write(json.dumps(it, ensure_ascii=False) + "\n")
                    fh.flush(); miss += m; n_ok += len(items); n_call += 1
                    if n_call % 100 == 0:
                        el = time.time() - t0
                        print(f"  시도{attempt} 호출 {n_call:,} 완료 {n_ok:,} ({el / 60:.1f}분, {n_ok / el:.1f}개/초)", flush=True)
        todo = miss
        batch = max(1, batch // 2)                    # 다시 보낼 때는 묶음을 줄인다
    (d / "failed.json").write_text(json.dumps(todo))
    info = dict(prompt_id=prompt_id(prompt), n=len(P), failed=len(todo), minutes=round((time.time() - t0) / 60, 1))
    print(info, flush=True)
    return info


def build_features(prompt: str = PROMPT_V0) -> pd.DataFrame:
    """article 별 features = 메타 5칸 원본 값 + product_code 의 LLM tags (기준선과 같은 구성, chunk 자리만 tags)."""
    d = root() / prompt_id(prompt)
    tags = {}
    for l in (d / "tags.jsonl").open():
        it = json.loads(l); tags[it["product_code"]] = it["tags"]
    A = articles()
    feats = []
    for r in A.itertuples(index=False):
        f = []
        for x in [*(_val(getattr(r, c)) for c in META_FIELDS), *tags.get(r.product_code, [])]:
            if x and x not in f:
                f.append(x)
        feats.append(f)
    F = pd.DataFrame({"article_id": A.article_id, "product_code": A.product_code, "features": feats,
                      "has_tags": A.product_code.isin(tags.keys())})
    F.to_parquet(d / "features.parquet", index=False)
    return F


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", help="프롬프트 파일 (없으면 PROMPT_V0)")
    ap.add_argument("--limit", type=int, help="앞에서 N 개 product_code 만 (시험용)")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    pr = open(a.prompt).read() if a.prompt else PROMPT_V0
    codes = product_inputs().product_code.sample(a.limit, random_state=7).tolist() if a.limit else None
    run(pr, codes, workers=a.workers)
    F = build_features(pr)
    print(f"features: article {len(F):,}, tags 있는 article {F.has_tags.mean():.1%}, 평균 feature 수 {F.features.str.len().mean():.2f}")
