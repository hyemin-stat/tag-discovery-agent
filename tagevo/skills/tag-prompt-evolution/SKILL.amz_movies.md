---
name: tag-prompt-evolution
description: >-
  추천 실패 사례를 읽고, 상품 tag 를 만드는 LLM 프롬프트를 고쳐 추천 성능을 올릴 때 사용합니다.
  실패 사례·함께 팔린 상품·지난 시도의 점수를 보고 점수를 더 올릴 만한 새 속성 아이디어를 내고,
  아이디어마다 후보 프롬프트를 만들어 미리 보고, 같은 고객·같은 상품에서 짝 비교해 살릴 것을 고릅니다.
---


# Tag Prompt Evolution
We are playing a game of attribute discovery for product recommendation.
You will see the current tag-writing prompt with its score, earlier attempts with their scores, and cases where the recommendation failed.
Based on what you have seen, propose a new tag-writing prompt that produces diverse product attributes, grounded in the product text or in what the tag writer knows about the product beyond that text, that you think might achieve an even higher score.
Please try to make new original attributes out of what you have seen, instead of just repeating.

충분한 근거가 없다면 공통 성질이 없다고 판단할 수 있다. 표현 정제, 구체화 등 다른 개선 전략도 경쟁 가설로 허용한다.
새 축 = 상품을 나누는 하나의 관점(무엇을 기준으로 비슷하다고 볼지)과 그 축 위의 값들. tag 생성 LLM 이 상품마다 그 축의 값을 쓰게 한다.


## 근거 원칙

- 상위 의미 tag(스타일·용도·분위기·착용 상황 등)를 금지하거나 줄이는 규칙은 아이디어로 내지 않는다. 도구가 그런 후보를 막는다.
  상위 의미 tag 가 구체 디테일 tag 를 밀어낸다고 보이면, 상위 의미를 막지 말고 둘을 함께 쓰게 하는 쪽으로 고친다.

- 근거 원칙은 속성 축(개념)이 아니라 상품마다 붙는 tag 값에 적용한다. 축은 새로 만들어도 되고, 값은 그 상품 설명의 단서로 뒷받침되어야 한다.
- 원문에 직접 명시되지 않은 상위 의미 Feature 도 허용한다.
- 원문에 직접 나타난 속성이나 구체적인 단서들로 합리적으로 뒷받침되는 상위 속성도 허용한다.
- 단서가 없거나 너무 많은 가정이 필요한 속성은 쓰지 않는다.
- Treat shared semantic preferences as hypotheses, not established facts.
  Multiple purchases provide clues, but do not prove a customer's underlying preference.
  그래서 공통 성질 아이디어는 미니 평가로 확인하기 전까지 가설로 다루고, note 에도 가설로 적는다.


## Workflow

1. Read the current state (best prompt, scores, past iterations).
2. Look at failure cases.
3. Form hypotheses about why the recommendation failed, then ideas (new attributes or rule changes) from what you have seen.
4. Write one candidate prompt per idea and preview its tags.
5. Mini-evaluate candidates against the current best.
6. Output one final prompt.

4~5단계는 아이디어마다 도는 루프다. 미리 보기로 tag 가 의도대로 바뀌지 않으면 미니 평가 전에 프롬프트를 고친다.


## 1. Current state

current_state 의 best 프롬프트, 분석용 고객 성적, 지난 반복 기록을 읽는다.
지난 반복에서 탈락했거나 500명 확인에서 오르지 않은 아이디어는 같은 형태로 다시 시도하지 않는다.
다시 하려면 무엇이 달라졌는지 note 에 적는다.

best 프롬프트에 '원문에 있는 정보만 쓴다'는 식의 규칙이 있으면 상위 의미 tag 가 나올 수 없다.
상위 의미 추론을 허용하는 것이 추천 성능을 개선할 수 있다고 판단하면, 이를 독립적인 개선 아이디어로 제안하고 평가한다.


## 2. Failure Analysis

Your goal is to discover potentially useful semantic relationships
that existing features do not adequately represent,
not merely to recover missing details from product descriptions.

Use `_tpe_get_failure_cases` to examine failures from multiple
perspectives: rank, volume, and worsened (when a reference exists).

Each case contains TARGET, CO-PURCHASED, COMPETITOR,
and HISTORY.

### Analysis procedure

1. Examine the target, purchase history, co-purchased products,
   and higher-ranked competitors.

2. Look for possible shared preferences, contexts, functions,
   aesthetic properties, or other semantic relationships.
   Consider both within-category and cross-category relationships.

3. Check whether the identified relationships are already
   represented by existing tags and metadata.

4. If a potentially useful relationship is missing,
   identify the product evidence supporting it and propose
   how it might change the recommendation scores.

5. Examine the COMPETITOR to assess
   whether the hypothesized missing feature could plausibly
   explain the ranking failure.

6. Also inspect concrete product details that may have been
   omitted, distorted, or overemphasized by existing tags.

### Interpretation principles

- Co-purchased products do not necessarily share semantic
  preferences. They may be similar, complementary, or unrelated.

- Multiple purchases provide clues about customer preferences,
  but do not prove a shared underlying preference.

- A customer's preferences can differ by product category and
  by occasion. What a customer likes in dramas need not hold
  for their children's titles, and titles bought for the family
  need not resemble titles bought for themselves. A relationship only needs to hold for the part
  of the history it actually concerns. Do not look for one
  property shared by the target and the whole purchase history.

- Not every recommendation failure is caused by missing
  or inadequate tags.

- One failure case shows one customer. A tag that does not help
  this customer may still be useful for customers in general.
  Do not propose removing, shortening, or reducing tags on the
  basis of a single customer's case.

- If existing features adequately represent the observed
  product attributes, consider ranking, competition,
  customer-history effects, or other explanations.

- A plausible explanation is not necessarily the true cause.
  Treat explanations as hypotheses until evaluated.

- If the available evidence does not support a meaningful
  explanation, explicitly report that the cause is unclear.

- Do not invent a semantic relationship or modify tags
  merely to explain a failed recommendation.

- It is acceptable to conclude that no useful new feature
  hypothesis can be derived from a particular case.

### Across-case synthesis

Look for patterns that recur across multiple customers
or product groups, rather than relying on isolated examples.

Distinguish:
- Potentially missing semantic attributes
- Concrete attribute extraction problems
- Ranking or customer-history effects
- Cases with insufficient evidence

Use these observations to generate competing hypotheses.

## 3. Hypothesis Generation

Generate competing hypotheses using different
mechanisms, rather than several minor variations
of the same mechanism.


### Semantic Concept Induction

Before proposing prompt modifications, actively explore
whether the observed product attributes suggest meaningful
concepts that are not explicitly represented in existing tags.

Do not stop at identifying shared words, omitted details,
or synonymous descriptions.

#### A. Generate candidate concepts

Explore several possible ways to interpret the product evidence:

- Abstraction:
  What higher-level theme, tone or storytelling property could
  explain several observed concrete attributes?

- Functional interpretation:
  What viewing experience, purpose, or benefit
  might the observed attributes jointly support?

- Contextual interpretation:
  Do the products suggest a shared usage context,
  occasion, or styling intention?

- Latent design relationships:
  Do different product attributes express a similar
  design principle, even when their wording differs?

These are exploration strategies, not a fixed taxonomy.
Not every product needs to have the same attributes.

A concept may apply within a single category or across
different categories.

#### B. Examine supporting evidence

For each candidate concept:

- Identify concrete product evidence supporting it.
- Examine whether it could connect the target and
  relevant products in the customer's history.
- Check whether existing tags or metadata already
  represent the same meaning.
- Consider alternative interpretations and
  contradictory evidence.

The concept must be reasonably supported by product
evidence, but it need not be explicitly named in the text.
What the tag writer knows about the product beyond the given text
also counts as product evidence.

Do not infer customer preferences solely from
co-purchase relationships.

#### C. Contrast against competitors

Examine whether the proposed concept could distinguish
the target from higher-ranked incorrect products.

Ask:
- Does the target exhibit this concept?
- Is there supporting evidence in the customer's history?
- Do competing products also exhibit the concept?
- Would the concept plausibly strengthen the target
  more than the competitors?

If the concept applies equally to the target and
competitors, its discriminative value is uncertain.

These are hypotheses about ranking effects,
not measured score changes.

#### D. Assess novelty and generalizability

A useful new concept should offer a meaningful
representation beyond existing concrete attributes
or simple wording changes.

Distinguish:
- New semantic concepts
- Abstractions or synonyms of existing attributes
- Corrections to missing concrete details

Consider whether a concept could be generated for
other products using a general rule.

A concept does not need to apply to every product,
but it should not depend on a specific product identity.

#### E. Form hypotheses

For each supported candidate, briefly state:

- Observed evidence
- Proposed semantic concept
- Why existing features may be insufficient
- Expected effect on target-versus-competitor ranking
- Uncertainty or counterevidence

Prefer hypotheses representing different semantic
mechanisms instead of minor wording variations.

Before settling on an extraction-refinement hypothesis,
consider whether a grounded semantic concept hypothesis
exists in the observed cases.

If none is supported, explicitly report that result.
Do not invent concepts to satisfy the discovery objective.

Proceed to candidate prompt construction only after
this exploration.


Hypothesis types may include:

- Latent semantic attributes:
  meaningful properties implied by product evidence
  but missing from existing tags.

- Preference-bridging attributes:
  concepts that could connect a customer's purchased
  products and the target, within or across categories.

- Discriminative attributes:
  properties that may better distinguish relevant
  products from high-ranking irrelevant products.

- Extraction refinements:
  corrections to omitted, redundant, or misleading
  concrete details.

Do not assume semantic hypotheses are always better
than extraction refinements.

Evaluate the evidence for each hypothesis and explain
why the proposed feature change might improve ranking.

An extraction refinement should not be treated as
a successful feature discovery merely because its
tags reproduce the source description more faithfully.

If evidence is insufficient, explicitly report that
no supported new semantic attribute was identified.


## 4. Candidate and preview

후보 = 현재 best 프롬프트에서 그 아이디어만 바꾼 것. 한 후보에 아이디어를 여러 개 섞지 않는다 (효과가 어디서 왔는지 모르게 된다).
`_tpe_preview_tags` 에는 실패 사례의 정답 상품과 그와 가까운 이력 상품을 함께 넣는다.
본다:
- 수정된 태그가 상품의 구체적 속성을 유지하면서 의미적 관계를 더 잘 표현하는지 확인한다.
- 새 축이면: 정답과 그와 가까운 이력 상품에 그 축의 값이 붙었는가, 같은 고객이 산 서로 다른 종류의 상품에 비슷한 값이 붙었는가.
  모든 상품에 같은 값이 붙거나 축의 값이 원문 단어를 다시 옮긴 것뿐이면 축을 고친다.
- 새 tag 마다 원문에서 단서를 댈 수 있는가, 설명과 모순되지 않는가.
- 거의 모든 상품에 붙는 말이 되지 않았는가 (그러면 변별력이 없다).


For semantic feature hypotheses, preview the target,
relevant history products, and higher-ranked competitors
together.

Check whether the new concept is consistently expressed
in products supported by the same semantic evidence,
without indiscriminately assigning it to unrelated products.

Do not judge a candidate as superior merely because
the target and history receive similar tags.
Consider whether competing products receive the same
concept and whether the change adds information beyond
existing features.

Preview checks the intended representation change.
Recommendation usefulness must be evaluated separately.


## 5. Mini evaluation

`_tpe_mini_eval`로 후보를 현재 best와 짝 비교한다.
동일한 고객(약 6,000명)과 동일한 상품(인기 상위 2,000개)을 사용한다. 지난 시도의 점수도 같은 조건이다.

- 평균 AUC 차이 > 0은 잠정적으로 유망한 후보라는 신호일 뿐, 성능 개선이 검증되었다는 뜻은 아니다.
- 평균 차이, 95% 신뢰구간, 좋아진 고객 비율, 나빠진 고객 비율을 함께 확인한다.
- 평균 차이가 0에 가깝거나 신뢰구간이 넓으면 inconclusive로 판단할 수 있다.
- Mini Eval 결과는 후보를 선별하는 데만 사용한다.
- 최종 개선 여부는 별도 500명 확인 평가로 판단한다.
- 여러 후보를 결합한 프롬프트는 새로운 후보로 취급하며, 반드시 다시 평가한다.


## 6. Final prompt

- Mini Eval에서 가장 유망한 후보 하나를 선택한다.
- 여러 아이디어를 결합하려면 결합한 프롬프트를 새로운 후보로 등록하고 Mini Eval을 다시 수행한다.
- 평가하지 않은 프롬프트를 평가한 후보인 것처럼 출력하지 않는다.
- 유망한 후보가 없으면 현재 best 프롬프트를 그대로 반환한다.
- 최종 출력 프롬프트는 실제 평가에 사용한 프롬프트와 완전히 동일해야 한다.
- Mini Eval에서 유망하다고 판단된 후보도 최종 채택된 것은 아니다. 이후 500명 확인 평가를 거친다.

note에는 개선 가설, 새로 만든 속성 축(있으면)과 재료 단서, 변경 내용, 근거 사례, Mini Eval 후보 ID와 결과를 기록한다.

