"""단계별 세션 (2026-11-15): 한 번의 긴 생각에 모든 것을 맡기지 않고, 앞 단계의 '적어 낸 결과'를 입력으로 받는 LLM 호출로 나눈다.

왜: tool 을 쓰는 agent 한 세션은 실패 사례 6~12개·지난 시도·지침 전체를 한 스텝의 생각(4만~6만 자)에서 처리하다 맴돌았다
    (같은 사례를 반복해 읽고 '가설 3개'를 여덟 번 다시 씀, 스텝 사이에 결론이 이어지지 않음).

단계 (지침은 skills/tag-prompt-evolution/SKILL.md 의 해당 절을 그대로 잘라 넣는다 — 지침을 고치면 여기도 바뀐다):
  1 사례 분석   사례 1개 = 호출 1번. 발견한 관계와 가설을 모두 적는다 (사례 단위의 최종 판정으로 버리지 않는다).
                지침: 2절(Across-case synthesis 앞까지) + Semantic Concept Induction A~C
  2 가설 통합   사례 분석 전부 → 호출 1번. 중복은 완전히 합치고 결합할 수 있는 것은 결합해, 실행 가능한 가설을 모두 보존한다 (개수 제한 없음).
                넘기지 않는 것은 프롬프트 수정 제안이 없는 항목뿐이고 이유를 적는다. 기대 효과는 어느 단계에서도 적지 않는다 (미니 평가가 잰다).
                지침: Across-case synthesis + 3절 머리말 + Semantic Concept Induction D~E
  3 후보·미리 보기  가설 1개 = 후보 1개 (수정 사항 하나만). 코드가 프롬프트 검사와 미리 보기를 하고,
                미리 보기가 '의도한 대로 tag 가 바뀌었는가'를 호출 1번으로 읽어 기록한다 (거르지 않는다). 지침: 근거 원칙 + 4절
  4 미니 평가   프롬프트 검사를 통과한 후보 전부를 현재 best 와 같은 고객·같은 상품에서 짝 비교 (fixed_eval.compare)
  4b 조합      개별 평가에서 best 보다 높았던 전략만 합친 후보(POS)와 전략 전부를 합친 후보(ALL)를 만들어 같은 방식으로 잰다
  5 선택       코드가 미니 평가 결과로 고른다 (LLM 판단 없음). best 보다 높은(차이 > 0) 후보 중 차이가 가장 큰 것, 없으면 best 유지
지난 시도 기록은 3 단계에만 준다 (가설 단계에서 아이디어를 지난 시도와 대조해 버리던 것을 구조로 막는다).

기록: tag_llm/staged/<run_id>/ 에 호출마다 입력·생각·출력(json), result.json 에 가설별 처리 결과(평가하지 않은 가설과 그 이유 포함).
      PHOENIX_ENDPOINT 가 있으면 Phoenix 에도 호출마다 한 건 (tracing.py).
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from . import failure_cases as FC
from . import tag_llm as TL
from . import prompt_tools as T
from . import tracing

SKILL_MD = Path(__file__).parent / "skills" / "tag-prompt-evolution" / "SKILL.md"
MAX_TOKENS = int(__import__("os").environ.get("TAG_LOCAL_MAX_TOKENS", 12000))           # 생각 + 출력. 정상 사례 분석은 5,000~8,200토큰 (staged6). 잘림의 원인은 상한이 아니라 정규식 제약이었다
MAX_TOKENS_HYP = int(__import__("os").environ.get("TAG_LOCAL_MAX_TOKENS_HYP", 32000))       # 가설 단계는 입력(사례 분석 전부)이 커서 생각이 길다: 8000 에서 출력이 잘림 (2026-11-15)
#   2026-11-16: 16000 에서도 잘림(영화 지식 허용 계열 1바퀴, 가설 49개 → 전략 15개, 생각 5만 자 + 출력 1만 자). 원래 계열 1바퀴도 15,860 으로 한도 직전이었다. 서버 문맥 262k
# 생각이 긴 모델은 위 두 한도에서 출력이 잘린다 (finish_reason=length → 가설 0개). 환경 변수 TAG_LOCAL_MAX_TOKENS·TAG_LOCAL_MAX_TOKENS_HYP 로 올린다
TEMPERATURE = 0.6
WORKERS = 6                  # 공유 vLLM: 동시 요청 8개 이하
MECHANISMS = ["latent_semantic_attribute", "preference_bridging_attribute", "discriminative_attribute", "extraction_refinement"]


def _local_headers() -> dict:
    """분석·후보 작성용 LLM 서버가 API key 를 요구하면 환경 변수 TAG_LOCAL_API_KEY 로 준다. 없으면 인증 헤더 없이 부른다."""
    k = __import__("os").environ.get("TAG_LOCAL_API_KEY")
    return {"Authorization": "Bearer " + k} if k else {}

CONTEXT = """You are a researcher improving the LLM prompt that writes product tags for a fashion recommender.
How the recommender computes scores (facts about the system; do not assume anything beyond them):
- Each tag, and each fixed metadata value, is embedded as one whole phrase by a sentence-embedding model (a transformer).
  A phrase's vector is NOT the average of its word vectors, so the effect of a tag's length or wording on similarity
  cannot be derived by reasoning; it is only known when measured.
- A product's vector is the mean of its phrase vectors (metadata values + tags), minus the mean product vector, then normalized.
- A customer's vector is the mean of the vectors of the products the customer already bought.
- The tag-writing LLM sees each product's type, group and graphical appearance together with its description,
  so a rule in the prompt may apply to only some kinds of products (for example, a rule conditioned on the product type).
- Score = dot product of the customer vector and the product vector. Products with higher scores are recommended.
- The recommendation score being optimized is, per customer, the share of other products that rank below the product the
  customer actually bought next (AUC), averaged over customers. A target does not need to overtake the top competitor to count:
  any move up the ranking improves the score. Each failure case shows only one customer and the single highest competitor.
- A prompt change rewrites the tags of the history products too, so it moves the customer vector, and with it the score of
  the target and of every competitor. How far a prompt change can move a ranking cannot be read off a single case.
The objective is a tag-writing prompt whose tags achieve a higher recommendation score than the current one.
What can be changed is the prompt, not individual tags: a changed prompt rewrites the tags of every product
(targets, history products, co-purchased products and competitors alike).
This is one step of a multi-step process. Do only the task of this step; later steps receive only what you write in the output."""


_BUCKET = lambda g: g            # 상품 종류를 큰 묶음으로 (H&M 은 그대로, 영화 데이터는 장르 13묶음)
_ADAPT = lambda s: s            # 2026-11-16: 다른 데이터로 돌릴 때 H&M 전용 표현과 지침 파일을 바꾼다 (domain_amz_movies.py)
if __import__("os").environ.get("TAG_DOMAIN") == "amz_movies":
    from .domain_amz_movies import SKILL_MD, adapt as _ADAPT, genre_bucket as _BUCKET
    CONTEXT = _ADAPT(CONTEXT)


# ---------------------------------------------------------------- 지침 자르기
def skill_part(start: str, end: str | None) -> str:
    L = SKILL_MD.read_text().splitlines()
    i = next((k for k, l in enumerate(L) if l.startswith(start)), None)
    if i is None:
        raise ValueError(f"SKILL.md 에 '{start}' 로 시작하는 줄이 없음 (staged.py 의 절 이름을 맞출 것)")
    j = next((k for k in range(i + 1, len(L)) if end and L[k].startswith(end)), len(L))
    if end and j == len(L):
        raise ValueError(f"SKILL.md 에 '{end}' 로 시작하는 줄이 없음")
    return "\n".join(L[i:j]).strip()


def guides() -> dict:
    return dict(
        case=skill_part("## 2.", "### Across-case synthesis") + "\n\n" + skill_part("### Semantic Concept Induction", "#### D."),
        hyp=skill_part("### Across-case synthesis", "## 3.") + "\n\n" + skill_part("## 3.", "### Semantic Concept Induction")
            + "\n\n" + skill_part("#### D.", "## 4."),
        cand=skill_part("## 근거 원칙", "## Workflow") + "\n\n" + skill_part("## 4.", "## 5."),
    )


# ---------------------------------------------------------------- LLM 호출 1번 (입력·생각·출력을 파일과 Phoenix 에 남긴다)
def call(run_dir: Path, name: str, instruction: str, material: str, schema: dict, max_tokens: int = MAX_TOKENS) -> dict:
    f = run_dir / f"{name}.json"
    if f.exists() and "_error" not in (old := json.loads(f.read_text()))["output"]:      # 같은 run_id 로 다시 돌리면 끝난 호출은 다시 하지 않는다
        return old["output"]
    user = f"{CONTEXT}\n\n# Instructions for this step\n{_ADAPT(instruction)}\n\n# Material\n{material}"
    body = {"model": TL.LOCAL_MODEL, "temperature": TEMPERATURE, "max_tokens": max_tokens, "frequency_penalty": 0,
            "messages": [{"role": "user", "content": user}], "chat_template_kwargs": {"enable_thinking": True},
            "response_format": {"type": "json_schema", "json_schema": {"name": name.split("_")[0], "schema": schema}}}
    t = time.time()
    span = _span(name, user)
    try:
        r = requests.post(TL.LOCAL_URL, json=body, headers=_local_headers(), timeout=1800); r.raise_for_status()
        j = r.json(); ch = j["choices"][0]; msg = ch["message"]
        think, text = msg.get("reasoning") or msg.get("reasoning_content") or "", msg.get("content") or ""
        try:
            out = json.loads(text)
        except json.JSONDecodeError:
            out = {"_error": f"출력이 JSON 이 아님 (finish_reason {ch.get('finish_reason')})"}
        rec = dict(name=name, seconds=round(time.time() - t, 1), finish_reason=ch.get("finish_reason"), usage=j.get("usage"),
                   input=user, thinking=think, output=out, raw=text if "_error" in out else None)
    except Exception as e:  # noqa: BLE001
        out = {"_error": f"{type(e).__name__}: {e}"}
        rec = dict(name=name, seconds=round(time.time() - t, 1), input=user, thinking="", output=out)
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    _span_end(span, rec)
    return out


_PARENT = {"span": None}       # 지금 단계의 Phoenix span (LLM 호출 span 의 부모). 실행 하나 = trace 하나


def _child(name: str, kind: str, parent=None, **attrs):
    """parent(없으면 지금 단계) 아래에 span 을 연다. Phoenix 가 없으면 None."""
    tp = tracing.provider()
    if tp is None:
        return None
    try:
        from opentelemetry import trace
        p = parent if parent is not None else _PARENT["span"]
        s = tp.get_tracer("tagevo.staged").start_span(
            name, context=trace.set_span_in_context(p) if p is not None else None)
        s.set_attribute("openinference.span.kind", kind)
        for k, v in attrs.items():
            s.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else json.dumps(v, ensure_ascii=False, default=str))
        return s
    except Exception:  # noqa: BLE001
        return None


def _close(span, output=None) -> None:
    if span is None:
        return
    try:
        if output is not None:
            span.set_attribute("output.value", output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, indent=1, default=str))
        span.end()
        tracing.flush()          # 단계가 끝날 때마다 보낸다 (중간에 멈춰도 그때까지는 보인다)
    except Exception:  # noqa: BLE001
        pass


def _stage(root, name: str, **attrs):
    _PARENT["span"] = _child(name, "CHAIN", parent=root, **attrs)
    return _PARENT["span"]


def _span(name: str, user: str):
    return _child(name, "LLM", **{"input.value": user, "llm.model_name": TL.LOCAL_MODEL,
                                  "llm.input_messages.0.message.role": "user", "llm.input_messages.0.message.content": user})


def _span_end(span, rec: dict) -> None:
    if span is None:
        return
    try:
        out = json.dumps(rec.get("output"), ensure_ascii=False, indent=1)
        span.set_attribute("output.value", out)
        span.set_attribute("llm.output_messages.0.message.role", "assistant")
        span.set_attribute("llm.output_messages.0.message.content", "[thinking]\n" + (rec.get("thinking") or "") + "\n\n[output]\n" + out)
        u = rec.get("usage") or {}
        span.set_attribute("llm.token_count.prompt", u.get("prompt_tokens", 0)); span.set_attribute("llm.token_count.completion", u.get("completion_tokens", 0))
        span.end()
        tracing.flush()          # 호출이 끝나는 대로 Phoenix 에 보인다
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------- 출력 형식 (칸은 SKILL.md 의 B·C·E 목록을 따른다)
def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


S = {"type": "string"}
# 2026-11-15 결정: 기대 효과(점수·방향)는 미리 알 수 없으므로 적게 하지 않는다. 효과는 미니 평가가 잰다
HYP_FIELDS = {"mechanism": {"type": "string", "enum": MECHANISMS}, "observed_evidence": S, "proposed_prompt_change": S,
              "why_existing_features_insufficient": S, "uncertainty_or_counterevidence": S}
CASE_SCHEMA = _obj({
    "relationships": {"type": "array", "items": _obj({
        "concept": S, "product_evidence": S,
        # 2026-11-15: 'connects_target_and_history' 칸이 정답과 이력 전체의 공통점을 찾게 몰았다 (스키니 진과 푸시업 비키니를 '몸매 보정 의도'로 묶음)
        #             → 이 관계가 실제로 해당하는 이력 상품만 적게 한다 (없어도 된다)
        "history_products_it_applies_to": {"type": "array", "items": S},
        "scope": {"type": "string", "enum": ["same_category_as_target", "across_categories", "co_purchased_only", "target_only"]},
        "already_represented_by_tags_or_metadata": S, "competitor_also_exhibits": S})},
    "concrete_detail_issues": {"type": "array", "items": S},
    "hypotheses": {"type": "array", "items": _obj(HYP_FIELDS)},
    "observations_outside_tags": S,            # 순위·고객 이력 등 tag 밖의 요인 (가설을 지우는 판정이 아니라 함께 적는 관찰)
})
HYP_SCHEMA = _obj({
    "hypotheses": {"type": "array", "items": _obj({
        # 2026-11-15 결정: 2단계는 사례 분석 전부가 아니라 가설만 받는다. 출력도 수정안과 출처만 쓴다
        #   (근거·불확실성은 1단계 기록에 있고 코드가 merged_from 으로 다시 붙인다. 전부 다시 쓰게 하면 가설 41개에서 출력 한도를 넘었다)
        "id": S, "strategy": S,                 # 전략 이름 (어떤 상품군의 무엇을 표현하게 하는가)
        "mechanism": {"type": "string", "enum": MECHANISMS},
        "single_prompt_change": S,              # 이 가설을 시험하는 프롬프트 수정 하나 (독립적인 수정 여러 개를 섞지 않는다)
        "merged_from": {"type": "array", "items": S}})},          # 합쳐진 1단계 가설의 번호 (예: "Pyjama set/3#2")
    "not_forwarded": {"type": "array", "items": _obj({"hypothesis": S, "from": {"type": "array", "items": S}, "reason": S})},
})
CAND_SCHEMA = _obj({"rule_change": S, "prompt": S, "preview_product_codes": {"type": "array", "maxItems": T.MAX_PREVIEW, "items": S}})
PREVIEW_SCHEMA = _obj({"reading": S, "tags_changed_as_intended": {"type": "boolean"}})


# ---------------------------------------------------------------- 재료
# tools._failure_text 머리말의 CO-PURCHASED 설명 (공구매를 끈 대조군에서는 이 문장도 뺀다. tools.py 는 고치지 않는다)
_CO_LEGEND = " CO-PURCHASED = 다른 고객들이 정답과 함께 많이 산 상품 (평가에 쓰지 않는 고객의 구매 기록, 괄호 = 지금 tags 로 본 정답과의 가까움)."


def _case_entry(r: dict, g: dict, c: dict, cid: str, co_cf: int = 3) -> dict:
    text = T._failure_text({**r, "groups": [{**g, "cases": [c]}]})
    if co_cf <= 0:                   # 2026-11-25 공구매 OFF 대조군: 사례 글에 공구매 정보가 한 글자도 남지 않아야 한다
        text = text.replace(_CO_LEGEND, "")
        if "CO-PURCHASED" in text or "함께 구매" in text:
            raise RuntimeError(f"co_cf=0 인데 사례 {cid} 글에 공구매 정보가 남아 있음 (tools._failure_text 의 문구가 바뀌었는지 확인)")
    return dict(id=cid, text=text.replace("### 사례 1", f"### 사례 {cid}"), target=c["truth"]["product_code"],
                names={x["name"] for x in [c["truth"], *c["competitors"], *c["history_near_truth"], *c["history_near_comp1"], *c.get("co_purchased", [])]})


def load_cases(slot: dict, select: str = "tag_gap", level: str = "product_type", n: int = 2, cases_per_group: int = 2, min_count: int = 2,
               n_cases: int = 12, pool_groups: int = 30, pool_cases: int = 3, meta_gap_max: float = 0.02,
               exclude_targets: set | None = None, seed: int = 7, near_rank: tuple = (100, 400), co_cf: int = 3) -> tuple[list[dict], set, list[dict]]:
    """실패 사례를 사례 1개 단위의 글로 나눈다. (사례 목록, 본 상품 이름, 고른 기준 기록).
    co_top=0: 묶음 머리의 '이 묶음 정답 고객들이 많이 산 상품' 한 줄만 뺀다. 사례별 CO-PURCHASED(함께 팔린 상품)는 그대로 들어간다.
    select="worst"   순위가 가장 나쁜 묶음·놓친 정답이 많은 묶음·ref 보다 나빠진 묶음에서 n 묶음 × cases_per_group (처음 방식).
                     상의만 산 고객의 슬리퍼 같은 극단 사례가 모여 'tag 로는 안 된다'는 결론이 반복됐다.
    select="tag_gap" 놓친 정답이 많은 묶음 pool_groups 개에서 사례를 모은 뒤, 경쟁 1위와의 점수 차 중 메타 몫 차이가 작고(|차이| ≤ meta_gap_max)
                     tag 몫 차이가 큰 사례 n_cases 개 (같은 정답 상품은 한 번, 묶음당 2개까지). 차이 숫자는 고르는 데만 쓰고 사례 글에는 넣지 않는다.
    select="new_genre" (2026-11-16) 같은 pool 에서 정답의 종류(영화 데이터는 장르 묶음)가 그 고객 이력의 종류에 없는 사례만 (cross-sell 실패).
                     메타 몫 조건은 걸지 않는다(종류가 다르면 메타 몫이 원래 다르다). tag 몫 차이가 큰 순.
    select="near_miss" (2026-11-16) 같은 pool 에서 정답 순위가 near_rank 구간(기본 101~400위)인 사례만, 순위가 좋은 순 (조금만 오르면 상위 100 안).
    exclude_targets (2026-11-16, worst 제외): 앞 바퀴에서 이미 본 정답 상품 코드. 여기 있는 정답은 건너뛴다 (새 가설을 찾으려고 새 사례만 본다).
    seed: 묶음 안에서 사례(고객)를 뽑는 난수. 바퀴마다 다르게 주면 같은 묶음에서도 다른 고객의 사례가 나온다.
    co_cf (2026-11-25): 사례마다 보여 줄 '정답과 함께 팔린 상품' 수 (기본 3 = 이전과 같다). 0 이면 CO-PURCHASED 블록과 그 설명 문장을 뺀다.
                     사례를 고르는 기준은 공구매를 보지 않으므로, 다른 인자가 같으면 0 과 3 에서 같은 사례가 뽑힌다."""
    ref = slot.get("ref_pid") if slot.get("ref_pid") != slot["best_pid"] else None
    cases, seen, picked = [], set(), []
    if select == "worst":
        for sort in ("rank", "volume") + (("worsened",) if ref else ()):
            r = FC.get_failure_cases(source=slot["best_pid"], dev=slot["dev_A"], ref=ref, level=level, sort=sort, n=n,
                                     cases_per_group=cases_per_group, co_top=0, min_count=min_count, co_cf=co_cf)
            for g in r["groups"]:
                for k, c in enumerate(g["cases"], 1):
                    key = (g["group"], c["truth"]["product_code"], c["truth_rank"])
                    if key not in seen:
                        seen.add(key); cases.append(_case_entry(r, g, c, f"{sort}/{g['group']}/{k}", co_cf))
    else:
        r = FC.get_failure_cases(source=slot["best_pid"], dev=slot["dev_A"], ref=ref, level=level, sort="volume", n=pool_groups,
                                 cases_per_group=pool_cases, co_top=0, min_count=min_count, seed=seed, co_cf=co_cf)
        pool = []; exclude_targets = set(exclude_targets or ()); n_skip = 0
        for g in r["groups"]:
            for k, c in enumerate(g["cases"], 1):
                if not c["competitors"]:
                    continue
                t, w = c["contribution_truth"], c["competitors"][0]["contribution"]
                tb = _BUCKET(c["truth"]["type"]); hb = {_BUCKET(ty) for ty, _ in c["history_summary"]["types"]}
                pool.append(dict(g=g, c=c, k=k, meta_gap=w["meta"] - t["meta"], tag_gap=w["tags"] - t["tags"], new_genre=tb is not None and tb not in hb))
        per = {}
        if select == "new_genre":
            order = sorted((x for x in pool if x["new_genre"]), key=lambda x: -x["tag_gap"])
        elif select == "near_miss":
            order = sorted((x for x in pool if near_rank[0] < x["c"]["truth_rank"] <= near_rank[1]), key=lambda x: x["c"]["truth_rank"])
        else:
            order = sorted((x for x in pool if abs(x["meta_gap"]) <= meta_gap_max), key=lambda x: -x["tag_gap"])
        n_ok = len(order)
        for x in order:
            code, grp = x["c"]["truth"]["product_code"], x["g"]["group"]
            if code in exclude_targets:
                n_skip += 1; continue
            if code in seen or per.get(grp, 0) >= 2 or len(cases) >= n_cases:
                continue
            seen.add(code); per[grp] = per.get(grp, 0) + 1
            cid = f"{grp}/{x['k']}"
            cases.append(_case_entry(r, x["g"], x["c"], cid, co_cf))
            picked.append(dict(id=cid, target=code, rank=x["c"]["truth_rank"], n_cand=x["c"]["n_cand"], meta_gap=round(float(x["meta_gap"]), 3), tag_gap=round(float(x["tag_gap"]), 3)))
        picked.insert(0, dict(select=select, pool=len(pool), eligible=n_ok, meta_gap_ok=sum(abs(x["meta_gap"]) <= meta_gap_max for x in pool), skipped_seen=n_skip, seed=seed, co_cf=co_cf))
    names = set().union(*(c.pop("names") for c in cases)) if cases else set()
    return cases, names, picked


def _preview(prompt: str, codes: list[str], best_pid: str) -> str:
    P = TL.product_inputs(); P = P[P.product_code.isin({str(c).strip() for c in codes})]
    if P.empty:
        return ""
    res, _, _ = TL.generate(P, prompt)
    new = {it["product_code"]: it["tags"] for it in res["items"]}
    old = T._tags_of(best_pid, set(P.product_code))
    return "\n".join(f"[{r.product_code}] {r.product_type_name}: {r.description[:160]}\n  current: {old.get(r.product_code, [])}\n  new    : {new.get(r.product_code, '(no answer)')}"
                     for r in P.itertuples(index=False))


def _name(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", x).strip("_")


# ---------------------------------------------------------------- 세션
def consolidate(d, analyses: list, G: dict, name: str = "hypotheses") -> dict:
    """2단계: 1단계 가설만 (사례 이름·번호·종류·수정안·근거) 받아 중복은 합치고 결합할 수 있는 것은 결합한다. 실행 가능한 가설은 모두 보존."""
    src = {f"{a['case']}#{k}": h for a in analyses for k, h in enumerate(a.get("hypotheses", []), 1)}
    material = json.dumps([{"ref": r, "mechanism": h["mechanism"], "proposed_prompt_change": h["proposed_prompt_change"],
                            "observed_evidence": h["observed_evidence"]} for r, h in src.items()], ensure_ascii=False, indent=1)
    inst = (G["hyp"] + f"\n\n# Task\nThe material lists {len(src)} hypotheses written from {len(analyses)} failure cases "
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
            "`not_forwarded` is only for entries that propose no executable prompt change, with the reason. Give each forwarded hypothesis a short id (H1, H2, ...).")
    H = call(d, name, inst, material, HYP_SCHEMA, max_tokens=MAX_TOKENS_HYP)
    used = set()
    for h in H.get("hypotheses") or []:
        refs = [r for r in h.get("merged_from", []) if r in src]; used |= set(refs)
        h["supporting_cases"] = sorted({r.rsplit("#", 1)[0] for r in refs})
        h["sources"] = [dict(ref=r, **src[r]) for r in refs]                 # 근거·불확실성은 1단계 기록을 그대로 붙인다
    used |= {r for x in H.get("not_forwarded") or [] for r in x.get("from", [])}
    H["unaccounted"] = sorted(set(src) - used)                               # 어디에도 들어가지 않은 1단계 가설 (보존 확인용)
    return H


def run(slot: dict, *, digest: str | None = None, run_id: str | None = None, mini: bool = True, mini_max: int | None = None, hyp_only: bool = False, **case_args) -> dict:
    """slot 필수: dev_A, dev_C, best_pid, best_prompt, ref_pid. mini=False 면 미리 보기까지만 한다.
    mini_max: 미니 평가할 후보 수 상한 (앞에서부터). None 이면 전부. 빨리 끝까지 볼 때만 쓴다 — 같은 run_id 로 다시 돌리면 나머지를 이어서 평가한다."""
    from . import fixed_eval as FE
    from .history import _rule_diff, log_digest
    run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
    d = TL.root() / "staged" / run_id; d.mkdir(parents=True, exist_ok=True)
    G = guides(); ts = [time.time()]
    root = _child(f"staged {run_id}", "CHAIN", **{"input.value": {"best_pid": slot["best_pid"], "ref_pid": slot.get("ref_pid"), "mini": mini, "run_dir": str(d)}})
    digest = digest if digest is not None else log_digest(slot["dev_C"])
    best = None if slot["best_pid"] == "baseline" else slot["best_prompt"]

    # 1 사례 분석: 관계와 가설을 모두 적는다
    cases, names, picked = load_cases(slot, **case_args)
    (d / "cases.json").write_text(json.dumps(dict(picked=picked, ids=[c["id"] for c in cases]), ensure_ascii=False, indent=1))
    st = _stage(root, "1 case analysis", **{"input.value": [c["id"] for c in cases]})
    inst1 = (G["case"] + "\n\n# Task\nAnalyze the ONE failure case in the material, following the instructions above. "
             "Record every relationship the product evidence supports, and every hypothesis as a concrete prompt change (`proposed_prompt_change`). "
             "Do not filter, rank, or predict the effect of hypotheses here, and do not drop one because it is seen in only this case: "
             "everything you record is passed to a later step that sees all cases, and effects are measured by evaluation, not estimated. "
             "An entry in `hypotheses` must propose a prompt change; observations about ranking, customer history or metadata "
             "that propose no change go in `observations_outside_tags`.")
    with ThreadPoolExecutor(WORKERS) as ex:
        A = list(ex.map(lambda c: call(d, "case_" + _name(c["id"]), inst1, c["text"], CASE_SCHEMA), cases))
    failed = [c["id"] for c, a in zip(cases, A) if "_error" in a]          # 실패한 사례 분석은 다음 단계에 넘기지 않고 기록한다
    analyses = [{"case": c["id"], **a} for c, a in zip(cases, A) if "_error" not in a]
    _close(st, analyses)
    ts.append(time.time())

    # 2 가설 통합: 중복은 합치고 결합할 수 있는 것은 결합. 실행 가능한 가설은 모두 보존
    st = _stage(root, "2 hypotheses")
    H = consolidate(d, analyses, G)
    hyps = H.get("hypotheses") or []
    for k, h in enumerate(hyps, 1):
        h["id"] = f"H{k}"
    _close(st, H)
    ts.append(time.time())
    if hyp_only:                 # 2026-11-16: 가설·전략까지만 보고 멈춘다 (같은 run_id 로 hyp_only 없이 다시 돌리면 후보 작성부터 이어서 한다)
        _close(root, {"hypotheses": hyps}); tracing.flush()
        return dict(run_id=run_id, dir=str(d), n_cases=len(cases), failed_cases=failed, analyses=analyses, hypotheses=hyps, not_forwarded=H.get("not_forwarded") or [], picked=picked)

    # 3 가설마다 후보 1개 + 프롬프트 검사 + 미리 보기 + '의도대로 바뀌었는가' 확인
    by_id = {c["id"]: c for c in cases}
    seen_names = {x.lower() for x in names}

    def candidate(h: dict) -> dict:
        sup = [by_id[c] for c in h.get("supporting_cases", []) if c in by_id][:3]
        material = (f"## Hypothesis\n{json.dumps(h, ensure_ascii=False, indent=1)}\n\n## Current best prompt (id {slot['best_pid']})\n```\n{slot['best_prompt']}\n```\n\n"
                    f"## Earlier attempts with their scores\n{digest}\n\n## Supporting failure cases\n" + "\n\n".join(c["text"] for c in sup))
        inst = (G["cand"] + "\n\n# Task\nWrite ONE candidate prompt: the current best prompt with only this hypothesis's single change applied. "
                "Do not add any other independent modification. "
                "Write general rules only: no product names, product codes, or phrases copied from the failure cases. "
                "Keep the '{products}' placeholder and the output JSON format instruction exactly as they are. "
                "Also choose the product codes to preview (the 'code' values in the cases).")
        c, bad = {}, []
        for attempt in (1, 2):
            c = call(d, f"candidate_{h['id']}_{attempt}", inst + ("" if not bad else "\n\n# The previous prompt was rejected by the prompt check\n- " + "\n- ".join(bad)),
                     material, CAND_SCHEMA)
            bad = [c["_error"]] if "_error" in c else T.check_prompt(c.get("prompt", ""), seen_names)
            if not bad:
                break
        out = dict(id=h["id"], hypothesis=h, rule_change=c.get("rule_change"), prompt=c.get("prompt"), check=bad, status="candidate", reason="")
        if bad:
            return {**out, "status": "not_evaluated", "reason": "프롬프트 검사 실패: " + "; ".join(bad)}
        if c["prompt"] == slot["best_prompt"]:
            return {**out, "status": "not_evaluated", "reason": "후보 프롬프트가 현재 best 와 같음"}
        out.update(prompt_id=TL.prompt_id(c["prompt"]), diff=_rule_diff(slot["best_prompt"], c["prompt"]))
        try:
            out["preview"] = _preview(c["prompt"], c.get("preview_product_codes") or [x["target"] for x in sup], slot["best_pid"])
        except Exception as e:  # noqa: BLE001  2026-11-16: 미리 보기 tag 생성이 JSON 이 아닌 답으로 실패해 실행 전체가 죽었다. 미리 보기는 기록용이므로 건너뛰고 평가는 한다
            out["preview"] = ""; out["preview_error"] = f"{type(e).__name__}: {e}"
        if not out["preview"]:
            return out
        pv = call(d, f"preview_{h['id']}",
                  G["cand"] + "\n\n# Task\nRead the preview and decide only whether the tags changed as the hypothesis intended "
                  "(the intended representation change is visible, without unrelated damage to the tags). "
                  "This is not a judgment of recommendation performance; performance is measured separately in the next step.",
                  f"## Hypothesis\n{json.dumps(h, ensure_ascii=False, indent=1)}\n\n## Changed rules (- removed, + added)\n{out['diff']}\n\n## Preview\n{out['preview']}",
                  PREVIEW_SCHEMA)
        out["preview_check"] = pv              # 기록만 한다. 2026-11-15 결정: 가설이 된 것은 미리 보기로 거르지 않고 모두 미니 평가한다
        return out
    st = _stage(root, "3 candidates and preview")
    with ThreadPoolExecutor(3) as ex:                              # 후보 작성 3개 동시 (각자 호출 1번씩) + 미리 보기 생성
        cands = list(ex.map(candidate, hyps))
    dup = {}
    for c in cands:                                                # 같은 프롬프트가 두 번 나오면 한 번만 평가
        if c["status"] == "candidate" and dup.setdefault(c["prompt_id"], c["id"]) != c["id"]:
            c.update(status="not_evaluated", reason=f"{dup[c['prompt_id']]} 와 같은 프롬프트")
    _close(st, [{k: c.get(k) for k in ("id", "prompt_id", "status", "reason", "rule_change", "diff", "preview", "preview_check")} for c in cands])
    ts.append(time.time())

    # 4 미니 평가: 통과한 후보 전부를 현재 best 와 같은 고객·같은 상품에서 짝 비교 (vLLM 을 순서대로 쓴다)
    todo = sorted((c for c in cands if c["status"] == "candidate"), key=lambda c: -len(c["hypothesis"].get("supporting_cases") or []))   # 근거 사례가 많은 가설부터
    st = _stage(root, "4 mini eval", **{"input.value": [c["id"] for c in todo]})
    if mini:
        for c in todo[mini_max:] if mini_max is not None else []:
            c.update(status="not_evaluated", reason=f"이번 실행은 미니 평가를 앞의 {mini_max}개만 함 (mini_max). 같은 run_id 로 mini_max 없이 다시 돌리면 이어서 평가")
        def measure(c: dict) -> None:
            sp = _child(f"mini_eval {c['id']} {c['prompt_id']}", "TOOL", **{"input.value": {"hypothesis": c["hypothesis"]["single_prompt_change"], "changed_rules": c["diff"], "vs": slot["best_pid"]}})
            try:
                c["mini"] = FE.compare(c["prompt"], best)
                c["status"] = "evaluated"
            except Exception as e:  # noqa: BLE001
                c.update(status="not_evaluated", reason=f"미니 평가 오류: {type(e).__name__}: {e}")
            _close(sp, c.get("mini") or c["reason"])
            (d / "progress.json").write_text(json.dumps([{k: c.get(k) for k in ("id", "prompt_id", "status", "mini", "reason")} for c in cands], ensure_ascii=False, indent=1))
        for c in todo[:mini_max]:
            measure(c)
        # 4b 조합 (2026-11-15): 전략 하나씩의 효과는 작고 서로 다른 상품군을 다루므로, 합친 후보도 만들어 같은 방식으로 잰다.
        #   POS = 개별 미니 평가에서 best 보다 높았던 전략만, ALL = 프롬프트가 만들어진 전략 전부. 선택은 아래에서 개별 후보와 함께 점수로 한다
        pos = [c for c in cands if c["status"] == "evaluated" and c["mini"]["diff"] > 0]
        allc = [c for c in cands if c["status"] == "evaluated"]
        for cid, members in (("POS", pos), ("ALL", allc)):
            if len(members) < 2 or (cid == "ALL" and len(allc) == len(pos)):
                continue
            h = dict(id=cid, mechanism="combination", supporting_cases=[], merged_from=[m["id"] for m in members],
                     single_prompt_change=f"{len(members)} strategies combined ({', '.join(m['id'] for m in members)})")
            material = (f"## Current best prompt (id {slot['best_pid']})\n```\n{slot['best_prompt']}\n```\n\n## Strategies to implement ({len(members)})\n"
                        + "\n".join(f"- [{m['id']}] {m['hypothesis']['single_prompt_change']}" for m in members))
            inst = (G["cand"] + "\n\n# Task\nWrite ONE prompt: the current best prompt extended with rules that implement ALL of the strategies in the material. "
                    "Organize the rules as (1) rules for every product and (2) rules that apply only to certain kinds of products "
                    "(the tag writer sees each product's type, group and graphical appearance). Merge rules that say the same thing, including with rules "
                    "already in the current best prompt, and resolve conflicts; do not drop a strategy. "
                    "Write general rules only: no product names or product codes. "
                    "Keep the '{products}' placeholder and the output JSON format instruction exactly as they are.")
            c, bad = {}, []
            for attempt in (1, 2):
                c = call(d, f"combo_{cid}_{attempt}", inst + ("" if not bad else "\n\n# The previous prompt was rejected by the prompt check\n- " + "\n- ".join(bad)),
                         material, CAND_SCHEMA, max_tokens=MAX_TOKENS_HYP)
                bad = [c["_error"]] if "_error" in c else T.check_prompt(c.get("prompt", ""), seen_names)
                if not bad:
                    break
            out = dict(id=cid, hypothesis=h, rule_change=c.get("rule_change"), prompt=c.get("prompt"), check=bad, status="candidate", reason="")
            if bad:
                out.update(status="not_evaluated", reason="프롬프트 검사 실패: " + "; ".join(bad))
            elif c["prompt"] in {x.get("prompt") for x in cands} | {slot["best_prompt"]}:
                out.update(status="not_evaluated", reason="이미 있는 프롬프트와 같음")
            else:
                out.update(prompt_id=TL.prompt_id(c["prompt"]), diff=_rule_diff(slot["best_prompt"], c["prompt"]))
            cands.append(out)
            if out["status"] == "candidate":
                measure(out)
    else:
        for c in todo:
            c.update(status="not_evaluated", reason="이번 실행은 미니 평가를 하지 않음 (mini=False)")
    _close(st, [{k: c.get(k) for k in ("id", "prompt_id", "status", "mini", "reason")} for c in cands])
    ts.append(time.time())

    # 5 선택: 미니 평가 결과로만. 향상(구간 하한 > 0) 중 차이가 가장 큰 것, 없으면 best 유지
    # 2026-11-15 결정: 형식적인 업무라 신뢰구간은 보지 않는다. 차이 > 0 이면 향상으로 보고 가장 큰 것을 고른다
    up = sorted((c for c in cands if c["status"] == "evaluated" and c["mini"]["diff"] > 0), key=lambda c: -c["mini"]["diff"])
    chosen = up[0] if up else None
    table = [dict(id=c["id"], mechanism=c["hypothesis"]["mechanism"], change=c["hypothesis"]["single_prompt_change"], prompt_id=c.get("prompt_id"),
                  status=c["status"], mini=c.get("mini"), reason=c["reason"]) for c in cands]
    note = (f"{chosen['id']} 선택: {chosen['hypothesis']['single_prompt_change']} — 미니 평가 {chosen['mini']['diff']:+.4f} "
            f"[{chosen['mini']['lo']:+.4f}, {chosen['mini']['hi']:+.4f}] (현재 best 대비, 고객 {chosen['mini']['n']}명)") if chosen else \
           (f"단계 오류로 후보를 만들지 못함: {H.get('_error')}" if H.get("_error") else "미니 평가에서 현재 best 보다 높은(차이 > 0) 후보가 없어 현재 best 를 유지")
    names_t = ("cases", "hypotheses", "candidates", "mini")
    res = dict(run_id=run_id, dir=str(d), minutes={k: round((ts[i + 1] - ts[i]) / 60, 1) for i, k in enumerate(names_t)},
               n_cases=len(cases), failed_cases=failed, analyses=analyses, hypotheses=hyps, not_forwarded=H.get("not_forwarded") or [], error=H.get("_error"),
               candidates=cands, table=table, prompt=chosen["prompt"] if chosen else slot["best_prompt"],
               prompt_id=chosen["prompt_id"] if chosen else slot["best_pid"], unchanged=chosen is None, note=note)
    (d / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    _close(root, {"note": note, "table": table, "not_forwarded": res["not_forwarded"]})
    tracing.flush()
    return res


def loop(start_prompt: str, ref_prompt: str, rounds: int = 2, prefix: str | None = None, digest: str = "",
         seen_targets: set | None = None, start_round: int = 1, **case_args) -> list[dict]:
    """바깥 반복 (2026-11-15): run() 한 번 = 한 바퀴. 고른 프롬프트를 다음 바퀴의 best 로 삼아 실패 사례부터 다시 한다. 향상이 없으면 멈춘다.
    ref_prompt = 첫 바퀴에서 '이전 버전'으로 비교할 프롬프트 (그 뒤로는 직전 best). digest = 이전 시도와 점수 (후보 작성 단계에만 준다).
    2026-11-16: 앞 바퀴에서 본 정답 상품은 다음 바퀴 실패 사례에서 건너뛰고(seen_targets 로 이전 실행에서 본 것도 넘길 수 있다),
    사례를 뽑는 난수도 바퀴마다 바꾼다 (첫 바퀴 = 7 로 이전과 같다). start_round: 이어서 돌릴 때 바퀴 번호의 시작 (run_id·난수에 쓴다)."""
    from . import devsets as L
    prefix = prefix or time.strftime("%Y%m%d_%H%M%S"); best, ref, hist = start_prompt, ref_prompt, []
    out = TL.root() / "staged" / f"{prefix}_loop.json"
    seen = set(seen_targets or ())
    for r in range(start_round, start_round + rounds):
        pid, ref_pid = TL.prompt_id(best), TL.prompt_id(ref)
        for p in (ref_pid, pid):
            L.ensure_evaluated(L.A_SPEC, L.DEV_A, p)
        slot = dict(dev_A=L.DEV_A, dev_C=L.DEV_C, best_pid=pid, best_prompt=best, ref_pid=ref_pid)
        res = run(slot, digest=digest or "(none)", run_id=f"{prefix}_r{r}", **{"exclude_targets": set(seen), "seed": 6 + r, **case_args})
        seen |= {x["target"] for x in json.loads((Path(res["dir"]) / "cases.json").read_text())["picked"] if "target" in x}
        lines = [f"- [{t['mini']['diff']:+.4f}] {t['id']}: {t['change']}" if t.get("mini") else f"- [not measured: {t['reason'][:80]}] {t['id']}: {t['change']}" for t in res["table"]]
        digest += f"\n### Round {r} (differences are against that round's best, {pid})\n" + "\n".join(lines) + f"\nResult: {res['note']}\n"
        hist.append(dict(round=r, run_id=res["run_id"], start_pid=pid, prompt_id=res["prompt_id"], unchanged=res["unchanged"], note=res["note"], minutes=res["minutes"],
                         n_hypotheses=sum(len(a.get("hypotheses", [])) for a in res["analyses"]), table=res["table"]))
        out.write_text(json.dumps(hist, ensure_ascii=False, indent=1))
        print(f"[loop] round {r}: {res['note']}", flush=True)
        if res.get("error"):     # 2026-11-16: 단계 오류를 '개선 없음'으로 보고 멈추던 것을, 오류로 멈추게 한다 (같은 prefix 로 다시 돌리면 끝난 호출은 재사용)
            raise RuntimeError(f"round {r} 단계 오류: {res['error']} — {res['dir']}")
        if res["unchanged"]:
            break
        ref, best = best, res["prompt"]
    return hist
