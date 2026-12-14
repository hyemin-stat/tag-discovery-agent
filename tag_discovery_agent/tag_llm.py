"""프롬프트로 상품 tag 를 만든다.

입력       상품마다 장르, 매체, 관람 등급, 설명, 설명의 noun chunk
출력       상품마다 tag 최대 5개
features   메타 값 + tag (기준선의 noun chunk 자리에 tag 가 들어간다)
저장       <TDA_OUT_DIR>/tag_llm/cache_v2/<prompt_id>/ 의 prompt.txt, tag_records/(생성 캐시), failed.json, features.parquet

실행: python -m tag_discovery_agent.tag_llm [--prompt 파일] [--limit N] [--workers N]   (전체 상품의 tag 를 만든다)

환경 변수
    TAG_LLM_URL, TAG_LLM_MODEL   OpenAI 호환 chat completions 서버와 모델 이름
    TAG_LOCAL_MODEL              분석·후보 작성에만 다른 모델을 쓸 때 (steps.py)
    TAG_LLM_BACKEND              tag 생성만 OpenAI 모델로 돌릴 때 (예: openai:gpt-6-luna). OPENAI_API_KEY 가 필요하다
    TAG_LLM_WORKERS              OpenAI 로 돌릴 때의 동시 요청 수 (기본 32)
"""
from __future__ import annotations

import argparse
import json
import os
import time
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from . import cache, config, storage
from .features import META_FIELDS, SPACY_MODEL, _split_chunk, noun_chunks, product_features

# 분석·후보 작성 LLM (steps.py, agent.py 가 쓴다)
LOCAL_URL = os.environ.get("TAG_LLM_URL", "http://localhost:18000/v1/chat/completions")
_DEFAULT_MODEL = os.environ.get("TAG_LLM_MODEL", "Qwen/Qwen3.8-27B-FP8")
LOCAL_MODEL = os.environ.get("TAG_LOCAL_MODEL", _DEFAULT_MODEL)

# tag 를 만드는 LLM
BACKEND = os.environ.get("TAG_LLM_BACKEND", "")
USE_OPENAI = BACKEND.startswith("openai:")
if USE_OPENAI:
    LLM_URL = "https://api.openai.com/v1/chat/completions"
    LLM_MODEL = BACKEND.split(":", 1)[1]
    WORKERS = int(os.environ.get("TAG_LLM_WORKERS", 32))
else:
    LLM_URL, LLM_MODEL, WORKERS = LOCAL_URL, _DEFAULT_MODEL, 8

BATCH_SIZE = 10            # 요청 하나에 넣는 상품 수
TOKENS_PER_ITEM = 150      # 상품 하나의 출력 한도
MAX_ATTEMPTS = 3           # 답이 빠진 상품을 다시 보내는 횟수

PROMPT_V0 = """You write product tags for a movie and TV recommender.
The recommender represents each product by its tags and each customer by the tags of products they bought,
then recommends products whose tags are similar in meaning to the customer's tags (tags are compared by meaning,
not by exact wording). Good tags therefore describe properties that a customer who liked one product would also
look for in another product.

For each product below, write at most 5 tags.
- Each tag is a short natural-language phrase (2 to 8 words), in English, lower case.
- Use only information given in the product text. Do not invent facts.
- Prefer phrases that separate this product from similar products over phrases true of almost every product.

Return only JSON: {"items": [{"product_code": ..., "genre": ..., "media_format": ..., "age_rating": ..., "tags": [...]}, ...]}
Copy product_code, genre, media_format and age_rating exactly from the input.

Products:
{products}"""

COPIED_FIELDS = ["genre", "media_format", "age_rating"]      # LLM 이 입력에서 그대로 옮겨 적는 칸
OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["items"],
    "additionalProperties": False,
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["product_code", *COPIED_FIELDS, "tags"],
                "additionalProperties": False,
                "properties": {
                    "product_code": {"type": "string"},
                    **{field: {"type": "string"} for field in COPIED_FIELDS},
                    "tags": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "string"}},
                },
            },
        },
    },
}


class TagAuthenticationError(RuntimeError):
    """Configuration failure; retrying batches cannot repair authentication."""


class IncompleteTagsError(RuntimeError):
    def __init__(self, pid: str, required: int, missing: list[str]):
        self.details = {"prompt_id": pid, "required": required, "valid": required - len(missing),
                        "missing": len(missing), "status": "incomplete"}
        super().__init__(f"{pid}: {len(missing)} of {required} required products have missing/invalid tags; evaluation stopped")


def valid_tags(tags) -> bool:
    return (isinstance(tags, list) and 1 <= len(tags) <= 5
            and all(isinstance(tag, str) and bool(tag.strip()) for tag in tags))


def require_tags(pid: str, codes: Iterable[str]) -> dict:
    required = set(codes)
    tags = read_tags(pid)
    missing = sorted(code for code in required if not valid_tags(tags.get(code)))
    if missing:
        raise IncompleteTagsError(pid, len(required), missing)
    return {"status": "complete", "required": len(required), "valid": len(required), "missing": 0}


# ---- 저장 위치 ----

def root() -> Path:
    """tag 생성과 평가 결과를 모아 두는 폴더."""
    folder = config.out_dir() / "tag_llm" / "cache_v2"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def generation_context() -> dict:
    return {
        "model": cache.model_identity(LLM_URL, LLM_MODEL, "TAG_MODEL_REVISION",
                                      "OPENAI_API_KEY" if USE_OPENAI else "TAG_LOCAL_API_KEY"),
        "backend": "openai" if USE_OPENAI else "local",
        "tokens_per_item": TOKENS_PER_ITEM,
        "temperature": None if USE_OPENAI else 0.0,
        "schema": OUTPUT_SCHEMA,
        "implementation": cache.implementation(_request, generate, _render),
    }


def prompt_id(prompt: str) -> str:
    """Stable artifact id within a tag model/configuration; no analysis/embedding dependencies."""
    return cache.digest({"prompt": prompt, "generation": generation_context()})[:24]


def read_prompt(pid: str) -> str:
    file = root() / pid / "prompt.txt"
    if not file.exists():
        # Old prompts remain usable as text, but old tags/scores are never imported automatically.
        file = config.out_dir() / "tag_llm" / pid / "prompt.txt"
    return file.read_text()


def _input_hashes(products: pd.DataFrame) -> dict[str, str]:
    return {json.loads(line)["product_code"]: cache.digest(line) for line in _render(products).splitlines()}


def read_tags(pid: str) -> dict[str, list[str]]:
    """Read only records matching the current model and all inputs in their original batch."""
    folder = root() / pid
    # Read-only compatibility for prior v2 records; new records are individually atomic.
    records = {}
    legacy = folder / "tags.jsonl"
    if legacy.exists():
        for line in legacy.read_text().splitlines():
            try:
                item = json.loads(line)
                records[item["product_code"]] = item
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    for file in (folder / "tag_records").glob("*.json"):
        item = cache.read_json(file)
        if isinstance(item, dict) and "product_code" in item:
            records[item["product_code"]] = item
    if not records:
        return {}
    hashes = _input_hashes(product_inputs())
    context = cache.digest(generation_context())
    return {code: item["tags"] for code, item in records.items()
            if item.get("generation_key") == context and code in item.get("input_hashes", {})
            and valid_tags(item.get("tags"))
            and all(hashes.get(c) == h for c, h in item["input_hashes"].items())}


# ---- 입력 ----

@cache.memoize_inputs(cache.source_stamp)
def articles() -> pd.DataFrame:
    """거래가 있는 상품(기준선 features 와 같은 집합)의 메타와 설명."""
    table = pd.read_parquet(config.source_dir() / "articles.parquet",
                            columns=["article_id", "product_code", *META_FIELDS, "description"])
    table["article_id"] = table.article_id.astype(str)
    sold = pd.read_parquet(config.source_dir() / "transactions.parquet", columns=["article_id"]).article_id.astype(str)
    return table[table.article_id.isin(set(sold))].sort_values("article_id").reset_index(drop=True)


@cache.memoize_inputs(lambda: (cache.source_stamp(), cache.package_version("spacy"), cache.package_version(SPACY_MODEL)))
def product_inputs() -> pd.DataFrame:
    """tag 생성 LLM 에 넣을 상품 표 (product_code 마다 한 줄). 처음 한 번 만들어 저장한다."""
    products = articles().sort_values("article_id").groupby("product_code").first().reset_index()
    key = cache.digest({
        "products": cache.frame_digest(products, ["product_code", *COPIED_FIELDS, "description"]),
        "extractor": cache.implementation(noun_chunks, _split_chunk),
        "spacy": cache.package_version("spacy"), "model": cache.package_version(SPACY_MODEL),
    })
    file = root() / "inputs" / key / "inputs.parquet"
    if file.exists():
        return pd.read_parquet(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    products["description"] = [d if isinstance(d, str) else "" for d in products.description]
    descriptions = products.description.unique().tolist()
    products["noun_chunks"] = products.description.map(dict(zip(descriptions, noun_chunks(descriptions))))
    products = products[["product_code", *COPIED_FIELDS, "description", "noun_chunks"]]
    storage.write_parquet(file, products)
    return products


def _render(products: pd.DataFrame) -> str:
    """상품마다 JSON 한 줄로 적는다."""
    lines = []
    for row in products.itertuples(index=False):
        item = {"product_code": row.product_code, **{field: getattr(row, field) for field in COPIED_FIELDS},
                "description": row.description, "noun_chunks": list(row.noun_chunks)}
        lines.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(lines)


# ---- 생성 ----

def _request(message: str, n_products: int) -> str:
    """tag 생성 LLM 을 한 번 부르고 답을 글로 돌려준다."""
    max_tokens = TOKENS_PER_ITEM * n_products
    body = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": message}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "tags", "schema": OUTPUT_SCHEMA}},
    }
    headers = None
    if USE_OPENAI:
        body["max_completion_tokens"] = 4 * max_tokens
        headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    else:
        body |= {"temperature": 0.0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
        key = os.environ.get("TAG_LOCAL_API_KEY")
        if key:
            headers = {"Authorization": f"Bearer {key}"}
    response = requests.post(LLM_URL, headers=headers, json=body, timeout=600)
    if response.status_code in (401, 403):
        raise TagAuthenticationError("Tag server rejected credentials (401/403); check API key and access permissions")
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def request_key(products: pd.DataFrame, prompt: str) -> str:
    return cache.digest({"generation": generation_context(),
                         "message": prompt.replace("{products}", _render(products)), "n_products": len(products)})


@storage.serialized(lambda products, prompt: root() / "requests" / request_key(products, prompt) / ".lock")
def generate(products: pd.DataFrame, prompt: str) -> list[dict]:
    """상품 한 묶음의 tag 를 만든다.

    보내지 않은 상품과 두 번 나온 상품의 답은 버린다. 옮겨 적는 칸이 입력과 다르면 입력 값으로 되돌리고 meta_changed 에 적는다.

    Returns:
        상품마다 {product_code, 옮겨 적은 칸, tags}. LLM 이 빠뜨린 상품은 들어 있지 않다.
    """
    message = prompt.replace("{products}", _render(products))
    context = generation_context()
    request_key = cache.digest({"generation": context, "message": message, "n_products": len(products)})
    request_file = root() / "requests" / request_key / "response.json"
    saved = cache.read_json(request_file)
    answer = saved["answer"] if saved else _request(message, len(products))
    source = products.set_index("product_code")
    items, seen = {}, set()
    for item in json.loads(answer)["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("product_code"), str):
            continue
        code = item["product_code"]
        if code not in source.index:
            continue
        if code in seen:
            items.pop(code, None)
            continue
        seen.add(code)
        if not valid_tags(item.get("tags")):
            continue
        for field in COPIED_FIELDS:
            if item.get(field) != source.at[code, field]:
                item.setdefault("meta_changed", []).append(field)
                item[field] = source.at[code, field]
        item["tags"] = list(dict.fromkeys(tag.strip().lower() for tag in item["tags"] if tag.strip()))
        items[code] = item
    if set(items) == set(source.index) and all(1 <= len(item["tags"]) <= 5 for item in items.values()):
        cache.write_json(request_file, {"request_key": request_key, "generation": context, "answer": answer})
    input_hashes = _input_hashes(products)
    return [{**item, "request_key": request_key, "generation_key": cache.digest(context),
             "input_hashes": input_hashes} for item in items.values()]


@storage.serialized(lambda prompt=PROMPT_V0, codes=None, workers=WORKERS: root() / prompt_id(prompt) / ".tags.lock")
def run(prompt: str = PROMPT_V0, codes: Iterable[str] | None = None, workers: int = WORKERS) -> dict:
    """상품들의 유효한 tag 를 개별 JSON 파일로 저장한다. 이미 있는 상품은 건너뛴다.

    답이 빠진 상품은 묶음을 절반으로 줄여 MAX_ATTEMPTS 번까지 다시 보낸다.

    Args:
        prompt: tag 생성 프롬프트.
        codes: tag 를 만들 product_code. None 이면 전체 상품.
        workers: 동시 요청 수.

    Returns:
        prompt_id, n(대상 상품 수), failed(끝내 만들지 못한 수), minutes.
    """
    pid = prompt_id(prompt)
    folder = root() / pid
    folder.mkdir(exist_ok=True)
    storage.write_text(folder / "prompt.txt", prompt)
    cache.write_json(folder / "manifest.json", {"prompt": prompt, "generation": generation_context()})

    products = product_inputs()
    if codes is not None:
        products = products[products.product_code.isin(set(codes))]
    if workers < 1:
        raise ValueError("workers must be positive")
    by_code = products.set_index("product_code", drop=False)
    stop = threading.Event()
    done = read_tags(pid)
    todo = [code for code in products.product_code if code not in done]
    print(f"[{pid}] 대상 {len(products):,} / 캐시 {len(products) - len(todo):,} / 생성 {len(todo):,}", flush=True)

    def generate_batch(batch: list[str]) -> tuple[list[dict], list[str]]:
        """(만든 tag, 빠진 상품). 요청이 실패하면 묶음 전체를 빠진 것으로 본다."""
        if stop.is_set():
            return [], batch
        try:
            items = generate(by_code.loc[batch], prompt)
        except TagAuthenticationError:
            stop.set()
            raise
        except Exception as error:  # noqa: BLE001
            # Keep diagnostics without leaking request headers or payloads.
            cache.write_json(folder / "errors" / (cache.digest(batch) + ".json"),
                             {"products": len(batch), "error_type": type(error).__name__})
            return [], batch
        answered = {item["product_code"] for item in items}
        return items, sorted(set(batch) - answered)

    started, n_calls, n_items, batch_size = time.time(), 0, 0, BATCH_SIZE
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if not todo:
            break
        if attempt > 1:
            time.sleep(min(2 ** (attempt - 1), 8))
        batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
        todo = []
        with ThreadPoolExecutor(workers) as pool:
            for future in as_completed([pool.submit(generate_batch, batch) for batch in batches]):
                try:
                    items, missing = future.result()
                except TagAuthenticationError:
                    cache.write_json(folder / "generation_error.json", {
                        "status": "failed", "error": "authentication", "attempt": attempt,
                    })
                    raise
                for item in items:
                    cache.write_json(folder / "tag_records" / (cache.digest(item["product_code"]) + ".json"), item)
                todo += missing
                n_items += len(items)
                n_calls += 1
                if n_calls % 100 == 0:
                    seconds = time.time() - started
                    print(f"  시도{attempt} 호출 {n_calls:,} 완료 {n_items:,} ({seconds / 60:.1f}분, {n_items / seconds:.1f}개/초)", flush=True)
        todo.sort()
        batch_size = max(1, batch_size // 2)

    cache.write_json(folder / "failed.json", todo)
    info = {"prompt_id": pid, "n": len(products), "failed": len(todo), "minutes": round((time.time() - started) / 60, 1)}
    print(info, flush=True)
    return info


# ---- features ----

def features_file(pid: str) -> Path:
    """그 프롬프트의 상품 features 파일."""
    return root() / pid / "features.parquet"


def build_features(prompt: str = PROMPT_V0) -> pd.DataFrame:
    """상품마다 메타 값 + tag 를 모아 features.parquet 에 저장한다. tag 가 없는 상품은 메타 값만 들어간다.

    Returns:
        article_id, product_code, features, has_tags 표.
    """
    pid = prompt_id(prompt)
    tags = read_tags(pid)
    products = articles()
    features = pd.DataFrame({
        "article_id": products.article_id,
        "product_code": products.product_code,
        "features": [product_features(row, tags.get(row.product_code, [])) for row in products.itertuples(index=False)],
        "has_tags": products.product_code.isin(tags.keys()),
    })
    features_file(pid).parent.mkdir(parents=True, exist_ok=True)
    storage.write_parquet(features_file(pid), features)
    return features


def make_features(prompt: str, codes: Iterable[str], workers: int = WORKERS) -> pd.DataFrame:
    """codes 중 tag 가 없는 상품의 tag 를 만들고, 전체 상품의 features 를 돌려준다."""
    codes = list(codes)
    info = run(prompt, codes, workers=workers)
    try:
        coverage = require_tags(info["prompt_id"], codes)
    except IncompleteTagsError as error:
        cache.write_json(root() / info["prompt_id"] / "coverage.json", error.details)
        raise
    cache.write_json(root() / info["prompt_id"] / "coverage.json", coverage)
    return build_features(prompt)


def main() -> None:
    """명령줄에서 전체 상품(또는 일부)의 tag 를 만든다."""
    parser = argparse.ArgumentParser(description="프롬프트 하나로 상품 tag 를 만든다.")
    parser.add_argument("--prompt", type=Path, help="프롬프트 파일 (없으면 v0)")
    parser.add_argument("--limit", type=int, help="무작위로 고른 N 개 상품만 (시험용)")
    parser.add_argument("--workers", type=int, default=WORKERS, help="동시 요청 수 (기본 %(default)s)")
    args = parser.parse_args()

    prompt = args.prompt.read_text() if args.prompt else PROMPT_V0
    codes = product_inputs().product_code.sample(args.limit, random_state=7).tolist() if args.limit else None
    requested = product_inputs().product_code.tolist() if codes is None else codes
    features = make_features(prompt, requested, workers=args.workers)
    print(f"상품 {len(features):,}개, tag 있는 상품 {features.has_tags.mean():.1%}, 평균 feature 수 {features.features.str.len().mean():.2f}")


if __name__ == "__main__":
    main()
