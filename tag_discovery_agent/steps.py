"""tool 이 부르는 LLM 단계. 앞 단계가 적은 결과를 다음 단계의 입력으로 넘긴다.

load_cases    실패 사례를 골라 글로 만든다 (사례 하나 = 분석 호출 한 번)
call          LLM 을 한 번 부르고 입력, 생각, 출력을 파일에 남긴다
consolidate   사례 분석에서 나온 가설을 전략으로 묶는다
preview       후보 프롬프트로 상품 몇 개의 tag 를 미리 만들어 본다

지침은 skills/tag-discovery-agent/SKILL.md 의 절을 잘라 쓴다 (guides). 어떤 단계를 언제 부를지는 agent 가 정한다.

환경 변수
    TAG_LOCAL_API_KEY          LLM 서버가 key 를 요구할 때
    TAG_LOCAL_MAX_TOKENS       생각과 출력을 합친 한도 (기본 12000)
    TAG_LOCAL_MAX_TOKENS_HYP   입력이 큰 단계(가설 묶기, 조합)의 한도 (기본 32000)
    생각이 긴 모델은 한도에서 출력이 잘린다 (finish_reason=length). 그때 위 두 값을 올린다
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import requests

from . import cache, failure_cases, prompt_tools, tag_llm, tracing

SKILL_FILE = Path(__file__).parent / "skills" / "tag-discovery-agent" / "SKILL.md"
MAX_TOKENS = int(os.environ.get("TAG_LOCAL_MAX_TOKENS", 12000))
MAX_TOKENS_HYP = int(os.environ.get("TAG_LOCAL_MAX_TOKENS_HYP", 32000))
TEMPERATURE = 0.6
WORKERS = 6                # 동시에 부르는 분석 호출 수
MAX_PREVIEW = 20           # 미리 볼 상품 수 상한

CONTEXT = """You are a researcher improving the LLM prompt that writes product tags for a movie and TV recommender.
How the recommender computes scores (facts about the system; do not assume anything beyond them):
- Each tag, and each fixed metadata value, is embedded as one whole phrase by a sentence-embedding model (a transformer).
  A phrase's vector is NOT the average of its word vectors, so the effect of a tag's length or wording on similarity
  cannot be derived by reasoning; it is only known when measured.
- A product's vector is the mean of its phrase vectors (metadata values + tags), minus the mean product vector, then normalized.
- A customer's vector is the mean of the vectors of the products the customer already bought.
- The tag-writing LLM sees each product's genre, media format and age rating together with its description,
  so a rule in the prompt may apply to only some kinds of products (for example, a rule conditioned on the genre).
- Score = dot product of the customer vector and the product vector. Products with higher scores are recommended.
- The recommendation score being optimized is, per customer, the share of other products that rank below the product the
  customer bought but was randomly held out from their history (AUC), averaged over customers. A target does not need to overtake the top competitor to count:
  any move up the ranking improves the score. Each failure case shows only one customer and the single highest competitor.
- A prompt change rewrites the tags of the history products too, so it moves the customer vector, and with it the score of
  the target and of every competitor. How far a prompt change can move a ranking cannot be read off a single case.
The objective is a tag-writing prompt whose tags achieve a higher recommendation score than the current one.
What can be changed is the prompt, not individual tags: a changed prompt rewrites the tags of every product
(targets, history products, co-purchased products and competitors alike).
This is one step of a multi-step process. Do only the task of this step; later steps receive only what you write in the output."""


# ---- 지침 ----

def _skill_part(start: str, end: str | None = None) -> str:
    """SKILL.md 에서 start 로 시작하는 줄부터 end 로 시작하는 줄 앞까지 자른다. end 가 없으면 끝까지."""
    lines = SKILL_FILE.read_text().splitlines()

    def find(prefix: str, begin: int) -> int:
        for i in range(begin, len(lines)):
            if lines[i].startswith(prefix):
                return i
        raise ValueError(f"{SKILL_FILE} 에 '{prefix}' 로 시작하는 줄이 없다 (steps.guides 의 절 이름과 맞출 것)")

    first = find(start, 0)
    last = find(end, first + 1) if end else len(lines)
    return "\n".join(lines[first:last]).strip()


def guides() -> dict[str, str]:
    """단계마다 쓰는 지침: case(사례 분석), hyp(가설 묶기), cand(후보 작성)."""
    return {
        "case": "\n\n".join([_skill_part("## 2.", "### Across-case synthesis"),
                             _skill_part("### Semantic Concept Induction", "#### D.")]),
        "hyp": "\n\n".join([_skill_part("### Across-case synthesis", "## 3."),
                            _skill_part("## 3.", "### Semantic Concept Induction"),
                            _skill_part("#### D.", "## 4.")]),
        "cand": "\n\n".join([_skill_part("## 근거 원칙", "## 2."),
                             _skill_part("## 4.")]),
    }


# ---- 출력 형식 (칸은 SKILL.md 의 B, C, E 목록을 따른다) ----

def _object(properties: dict) -> dict:
    """모든 칸이 필수인 JSON object 의 schema."""
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _array(items: dict, **limits) -> dict:
    return {"type": "array", **limits, "items": items}


TEXT = {"type": "string"}
MECHANISM = {"type": "string", "enum": ["latent_semantic_attribute", "preference_bridging_attribute", "discriminative_attribute",
                                        "extraction_refinement"]}

# 사례 분석. 기대 효과를 적는 칸은 두지 않는다 (효과는 채점으로만 안다)
CASE_SCHEMA = _object({
    "relationships": _array(_object({
        "concept": TEXT,
        "product_evidence": TEXT,
        "history_products_it_applies_to": _array(TEXT),       # 이력 전체의 공통점을 억지로 찾지 않게, 해당하는 상품만 적는다
        "scope": {"type": "string", "enum": ["same_category_as_target", "across_categories", "co_purchased_only", "target_only"]},
        "already_represented_by_tags_or_metadata": TEXT,
        "competitor_also_exhibits": TEXT,
    })),
    "concrete_detail_issues": _array(TEXT),
    "hypotheses": _array(_object({
        "mechanism": MECHANISM,
        "observed_evidence": TEXT,
        "proposed_prompt_change": TEXT,
        "why_existing_features_insufficient": TEXT,
        "uncertainty_or_counterevidence": TEXT,
    })),
    "observations_outside_tags": TEXT,                        # 순위나 고객 이력처럼 tag 로 바꿀 수 없는 요인
})

# 가설 묶기. 근거는 다시 쓰게 하지 않고(출력이 한도를 넘는다) merged_from 으로 코드가 붙인다
HYP_SCHEMA = _object({
    "hypotheses": _array(_object({
        "id": TEXT,
        "strategy": TEXT,                                     # 전략 이름
        "mechanism": MECHANISM,
        "single_prompt_change": TEXT,                         # 프롬프트 수정 하나
        "merged_from": _array(TEXT),                          # 합친 가설의 번호 (예: "R1/Comedy/1#2")
    })),
    "not_forwarded": _array(_object({"hypothesis": TEXT, "from": _array(TEXT), "reason": TEXT})),
})

CAND_SCHEMA = _object({"rule_change": TEXT, "prompt": TEXT, "preview_product_codes": _array(TEXT, maxItems=MAX_PREVIEW)})
PREVIEW_SCHEMA = _object({"reading": TEXT, "tags_changed_as_intended": {"type": "boolean"}})


# ---- LLM 호출 ----

def _request(user: str, name: str, schema: dict, max_tokens: int) -> dict:
    """분석 LLM 을 한 번 부른다.

    Returns:
        finish_reason, usage, thinking, output(읽은 JSON), raw(JSON 이 아닐 때의 원문).
    """
    key = os.environ.get("TAG_LOCAL_API_KEY")
    body = {
        "model": tag_llm.LOCAL_MODEL,
        "temperature": TEMPERATURE,
        "max_tokens": max_tokens,
        "frequency_penalty": 0,
        "messages": [{"role": "user", "content": user}],
        "chat_template_kwargs": {"enable_thinking": True},
        "response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema}},
    }
    response = requests.post(tag_llm.LOCAL_URL, json=body, headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=1800)
    response.raise_for_status()
    answer = response.json()
    choice = answer["choices"][0]
    message, finish_reason = choice["message"], choice.get("finish_reason")
    text = message.get("content") or ""
    try:
        output, raw = json.loads(text), None
    except json.JSONDecodeError:
        output, raw = {"_error": f"출력이 JSON 이 아님 (finish_reason {finish_reason})"}, text
    return {
        "finish_reason": finish_reason,
        "usage": answer.get("usage"),
        "thinking": message.get("reasoning") or message.get("reasoning_content") or "",
        "output": output,
        "raw": raw,
    }


def file_name(text: str) -> str:
    """파일 이름에 쓸 수 없는 글자를 _ 로 바꾼다."""
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def call(run_dir: Path, name: str, instruction: str, material: str, schema: dict, max_tokens: int = MAX_TOKENS) -> dict:
    """LLM 단계 하나를 실행하고 run_dir/calls/<입력 해시>/<name>.json 에 기록한다. 같은 입력의 성공 기록만 재사용한다.

    Args:
        run_dir: 세션의 기록 폴더.
        name: 호출 이름.
        instruction: 이 단계의 지침.
        material: 이 단계의 재료.
        schema: 출력 형식.
        max_tokens: 생각과 출력을 합친 한도.

    Returns:
        LLM 이 낸 JSON. 실패하면 {"_error": 이유}.
    """
    user = f"{CONTEXT}\n\n# Instructions for this step\n{instruction}\n\n# Material\n{material}"
    identity = cache.model_identity(tag_llm.LOCAL_URL, tag_llm.LOCAL_MODEL,
                                    "TAG_ANALYSIS_MODEL_REVISION", "TAG_LOCAL_API_KEY")
    fingerprint = {"model": identity, "user": user, "schema": schema, "schema_name": name.split("_")[0],
                   "max_tokens": max_tokens, "temperature": TEMPERATURE,
                   "implementation": cache.implementation(_request)}
    key = cache.digest(fingerprint)
    file = run_dir / "calls" / key / f"{name}.json"
    saved = cache.read_json(file)
    if saved and "_error" not in saved["output"]:
        return saved["output"]
    started = time.time()
    span = tracing.start_llm_span(name, tag_llm.LOCAL_MODEL, user)
    try:
        answer = _request(user, name.split("_")[0], schema, max_tokens)
    except Exception as error:  # noqa: BLE001  한 호출의 실패로 세션을 멈추지 않는다
        answer = {"thinking": "", "output": {"_error": f"{type(error).__name__}: {error}"}}
    tracing.end_llm_span(span, answer["thinking"], answer["output"], answer.get("usage"))

    record = {"cache_key": key, "model_identity": identity, "name": name, "seconds": round(time.time() - started, 1), "input": user, **answer}
    cache.write_json(file, record)
    return answer["output"]


# ---- 실패 사례 고르기 ----

# 장르 원문이 700가지가 넘어 큰 묶음으로 바꿔 비교한다. 위에서부터 처음 맞는 묶음을 쓴다
GENRE_GROUPS = {
    "Anime": r"anime|manga",
    "Kids, Family & Animation": r"kid|famil|child|preschool|animat|disney|barbie|youth",
    "Sci-Fi & Fantasy": r"sci|fantasy",
    "Horror": r"horror",
    "Western": r"western",
    "Military & War": r"\bwar\b|military|vietnam",
    "Mystery, Thriller & Crime": r"myster|thriller|suspense|crime|mafia|\bmob\b",
    "Comedy": r"comed",
    "Romance": r"roman|love",
    "Action & Adventure": r"action|adventure|martial",
    "Music & Performing Arts": r"music|concert|\brock\b|\bpop\b|perform|r&b|country|classical|soundtrack|opera|ballet",
    "Documentary & Special Interest": r"documentar|special interest|exercise|fitness|sport|faith|christian|biograph|histor|unscripted|reality|talk show",
    "Drama": r"drama",
}
POOL_GROUPS, POOL_CASES = 30, 3        # 사례를 고를 후보: 놓친 정답이 많은 장르 30개에서 3명씩
MAX_PER_GROUP = 2                      # 한 장르에서 고르는 사례 수 상한
MAX_META_GAP = 0.02                    # tag_gap: 경쟁 1위와 메타 몫 차이가 이보다 크면 뺀다
NEAR_MISS_RANKS = (100, 400)           # near_miss: 정답 순위가 101~400위


def genre_group(genre: str) -> str | None:
    """장르의 큰 묶음. 어느 것에도 안 맞으면(Television, DVD Movie 등) None."""
    return next((name for name, pattern in GENRE_GROUPS.items() if re.search(pattern, str(genre).lower())), None)


def _is_new_genre(case: dict) -> bool:
    """정답의 장르 묶음이 고객 이력에 없는가."""
    group = genre_group(case["truth"]["type"])
    return group is not None and group not in {genre_group(genre) for genre, _ in case["history_summary"]["types"]}


def _score_gaps(case: dict) -> tuple[float, float]:
    """경쟁 1위와 정답의 점수 차를 (메타 몫, tag 몫) 으로 나눈 것. 양수면 경쟁 상품이 높다."""
    winner, truth = case["competitors"][0]["contribution"], case["contribution_truth"]
    return winner["meta"] - truth["meta"], winner["tags"] - truth["tags"]


def _load_worst_cases(pid: str, ref_pid: str | None) -> tuple[list[dict], set[str]]:
    """순위가 가장 나쁜 장르, 많이 놓친 장르, 이전 프롬프트보다 나빠진 장르에서 2명씩 본다."""
    cases, names, seen = [], set(), set()
    for sort in ("rank", "volume", "worsened") if ref_pid else ("rank", "volume"):
        result = failure_cases.get_failure_cases(pid, ref_pid, sort=sort, n_groups=2, cases_per_group=2)
        for group in result["groups"]:
            for number, case in enumerate(group["cases"], 1):
                key = (group["group"], case["truth"]["product_code"], case["truth_rank"])
                if key in seen:
                    continue
                seen.add(key)
                case_id = f"{sort}/{group['group']}/{number}"
                cases.append(_case_entry(result, group, case, case_id))
                names |= _product_names(case)
    return cases, names


def _case_entry(result: dict, group: dict, case: dict, case_id: str) -> dict:
    return {"id": case_id, "text": prompt_tools.case_text(result, group, case, case_id), "target": case["truth"]["product_code"]}


def _product_names(case: dict) -> set[str]:
    """사례에 나온 상품 이름 (후보 프롬프트에 들어가면 안 되는 말)."""
    items = [case["truth"], *case["competitors"], *case["history_near_truth"], *case["history_near_comp1"], *case["co_purchased"]]
    return {item["name"] for item in items}


def load_cases(pid: str, ref_pid: str | None, view: str, n_cases: int, seen_targets: set[str], seed: int) -> tuple[list[dict], set[str], dict]:
    """실패 사례를 골라 분석할 글로 만든다.

    view 가 고르는 사례
        tag_gap     경쟁 1위와 메타 몫은 비슷한데 tag 몫에서 크게 진 사례
        new_genre   정답의 장르가 고객 이력에 없는 사례 (tag 몫 차이가 큰 순)
        near_miss   정답이 101~400위인 사례 (순위가 좋은 순)
        worst       순위가 가장 나쁜 장르, 많이 놓친 장르, 나빠진 장르의 사례

    메타 몫과 tag 몫의 차이는 고르는 데만 쓰고 사례 글에는 넣지 않는다.

    Args:
        pid: 현재 best 의 prompt_id.
        ref_pid: 비교할 이전 프롬프트. 없으면 None.
        view: 볼 실패 종류.
        n_cases: 고를 사례 수 (worst 는 쓰지 않는다).
        seen_targets: 이미 본 정답 상품. 다시 고르지 않는다 (worst 는 쓰지 않는다).
        seed: 고객을 뽑는 seed. 바꾸면 같은 장르에서 다른 고객의 사례가 나온다.

    Returns:
        사례 목록(id, text, target), 사례에 나온 상품 이름, 고른 과정의 요약(worst 는 빈 dict).
    """
    if view == "worst":
        return *_load_worst_cases(pid, ref_pid), {}

    result = failure_cases.get_failure_cases(pid, ref_pid, sort="volume", n_groups=POOL_GROUPS, cases_per_group=POOL_CASES, seed=seed)
    pool = []
    for group in result["groups"]:
        for number, case in enumerate(group["cases"], 1):
            if case["competitors"]:
                meta_gap, tag_gap = _score_gaps(case)
                pool.append({"group": group, "case": case, "id": f"{group['group']}/{number}", "meta_gap": meta_gap, "tag_gap": tag_gap})

    similar_meta = [x for x in pool if abs(x["meta_gap"]) <= MAX_META_GAP]
    if view == "new_genre":
        eligible = sorted((x for x in pool if _is_new_genre(x["case"])), key=lambda x: -x["tag_gap"])
    elif view == "near_miss":
        low, high = NEAR_MISS_RANKS
        eligible = sorted((x for x in pool if low < x["case"]["truth_rank"] <= high), key=lambda x: x["case"]["truth_rank"])
    else:
        eligible = sorted(similar_meta, key=lambda x: -x["tag_gap"])

    cases, names, targets, per_group = [], set(), set(), Counter()
    for x in eligible:
        target, genre = x["case"]["truth"]["product_code"], x["group"]["group"]
        if target in seen_targets or target in targets or per_group[genre] >= MAX_PER_GROUP or len(cases) >= n_cases:
            continue
        targets.add(target)
        per_group[genre] += 1
        cases.append(_case_entry(result, x["group"], x["case"], x["id"]))
        names |= _product_names(x["case"])

    selection = {
        "select": view,
        "pool": len(pool),
        "eligible": len(eligible),
        "meta_gap_ok": len(similar_meta),
        "skipped_seen": sum(x["case"]["truth"]["product_code"] in seen_targets for x in eligible),
        "seed": seed,
        "co_cf": failure_cases.N_CO_PURCHASED,
    }
    return cases, names, selection


# ---- 가설 → 전략 ----

CONSOLIDATE_TASK = (
    "\n\n# Task\nThe material lists {n_hypotheses} hypotheses written from {n_cases} failure cases "
    "(`ref` = case id # number within that case). "
    "Consolidate ALL of them into prompt-improvement STRATEGIES. The hypotheses are narrow (one tag or one detail each); "
    "a strategy is one level more general: it states what aspect of which kind of product the tags should express, "
    "and it gathers every hypothesis that is an instance of that aspect, also across cases. "
    "Name each strategy in a short phrase (`strategy`) and write it as ONE coherent prompt change (`single_prompt_change`) "
    "that covers the hypotheses it gathers; the specific tags in the hypotheses become illustrations of the rule, not separate rules. "
    "Expect far fewer strategies than hypotheses. Keep two strategies separate only when they concern different aspects or different kinds of products. "
    "Preserve every actionable hypothesis inside some strategy; do not drop one because its effect seems small or uncertain "
    "(effects are measured by evaluation, not estimated here). "
    "List in `merged_from` the `ref` of every hypothesis it contains; every `ref` in the material must appear in exactly one "
    "forwarded hypothesis or in `not_forwarded`. "
    "`not_forwarded` is only for entries that propose no executable prompt change, with the reason. Give each forwarded hypothesis a short id (H1, H2, ...)."
)


def consolidate(run_dir: Path, analyses: list[dict], guide: str, name: str) -> dict:
    """사례 분석의 가설을 전략으로 묶는다. LLM 에는 가설만 주고, 근거는 여기서 다시 붙인다.

    Args:
        run_dir: 세션의 기록 폴더.
        analyses: 사례 분석 목록 (case, hypotheses).
        guide: 묶는 단계의 지침.
        name: 호출 이름.

    Returns:
        HYP_SCHEMA 형식의 결과. 전략마다 supporting_cases(근거 사례)와 sources(원래 가설)를 붙이고,
        어느 전략에도 들어가지 않은 가설은 unaccounted 에 적는다. 실패하면 _error 가 있다.
    """
    by_ref = {f"{a['case']}#{number}": h for a in analyses for number, h in enumerate(a.get("hypotheses", []), 1)}
    fields = ("mechanism", "proposed_prompt_change", "observed_evidence")
    material = json.dumps([{"ref": ref, **{field: h[field] for field in fields}} for ref, h in by_ref.items()], ensure_ascii=False, indent=1)
    task = CONSOLIDATE_TASK.format(n_hypotheses=len(by_ref), n_cases=len(analyses))
    result = call(run_dir, name, guide + task, material, HYP_SCHEMA, max_tokens=MAX_TOKENS_HYP)

    used = {ref for x in result.get("not_forwarded") or [] for ref in x.get("from", [])}
    for strategy in result.get("hypotheses") or []:
        refs = [ref for ref in strategy.get("merged_from", []) if ref in by_ref]
        used |= set(refs)
        strategy["supporting_cases"] = sorted({ref.rsplit("#", 1)[0] for ref in refs})
        strategy["sources"] = [{"ref": ref, **by_ref[ref]} for ref in refs]
    result["unaccounted"] = sorted(set(by_ref) - used)
    return result


# ---- 미리 보기 ----

def preview(prompt: str, codes: list[str], best_pid: str) -> str:
    """상품 몇 개의 tag 를 후보 프롬프트로 만들어 현재 tag 와 나란히 적는다. 상품이 없으면 빈 글."""
    products = tag_llm.product_inputs()
    products = products[products.product_code.isin({str(code).strip() for code in codes})]
    if products.empty:
        return ""
    new = {item["product_code"]: item["tags"] for item in tag_llm.generate(products, prompt)}
    current = tag_llm.read_tags(best_pid)
    return "\n".join(f"[{row.product_code}] {row.genre}: {row.description[:160]}\n"
                     f"  current: {current.get(row.product_code, [])}\n"
                     f"  new    : {new.get(row.product_code, '(no answer)')}" for row in products.itertuples(index=False))
