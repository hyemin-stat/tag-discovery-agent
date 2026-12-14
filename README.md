# Tag Discovery Agent

Discovering task-relevant semantic item features (tags) through recommendation failure analysis and performance feedback.

## Overview

영화·TV 상품의 tag를 만드는 LLM 프롬프트를, 추천이 실패한 사례를 근거로 LLM agent가 스스로 고쳐 나가게 하는 실험 코드입니다. 프롬프트가 바뀌면 tag가 바뀌고, 그에 따라 content-based 추천 순위가 바뀝니다. 그 변화를 같은 고객·같은 상품에서 짝 비교해(고객별 AUC, bootstrap 95% 구간) 프롬프트를 고릅니다.

[LangGraph](https://github.com/langchain-ai/langgraph) agent(`tag_discovery_agent/agent.py`)가 tool을 불러 한 바퀴를 돕니다.

| tool | 하는 일 |
|---|---|
| `_tpe2_analyze_failures` | 실패 사례를 뽑아 분석하고 가설을 돌려준다 |
| `_tpe2_consolidate` | 가설을 전략(프롬프트 수정 하나)으로 묶는다 |
| `_tpe2_evaluate_strategies` | 전략마다 후보 프롬프트를 쓰고 현재 프롬프트와 짝 비교한다 |
| `_tpe2_combine` | 고른 전략들을 한 프롬프트로 합쳐 잰다 |
| `_tpe2_adopt` | 오른 후보를 새 출발점으로 삼는다 |
| `_tpe2_open` | 사례, 분석, 후보 프롬프트의 원문을 연다 |

agent는 어떤 실패를 볼지, 무엇을 합칠지, 언제 멈출지를 측정값을 보고 정합니다. 지침은 `tag_discovery_agent/skills/tag-discovery-orchestration/SKILL.md`에 있습니다.

## Installation

Python 3.11 이상, Linux 또는 macOS (Windows는 WSL).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m spacy download en_core_web_sm
cp .env.example .env                    # 서버 주소와 key 를 채운다
```

OpenAI 호환 서버 두 개가 필요합니다: chat completions(thinking, `json_schema`, tool 호출 지원; 실험은 vLLM + Qwen)와 임베딩(`Qwen/Qwen3-Embedding-0.6B`). 설정 변수는 `.env.example`에 설명해 두었습니다.

데이터는 포함하지 않습니다. [Amazon Reviews 2023](https://amazon-reviews-2023.github.io)의 Movies & TV에서 5-core rating 파일(`Movies_and_TV.csv`)과 메타 파일(`meta_Movies_and_TV.jsonl`)을 이용 조건에 따라 받습니다.

## Quick Start

```bash
python scripts/build_amz_movies.py <Movies_and_TV.csv> <meta_Movies_and_TV.jsonl>   # ./data/movies 에 parquet 2개
python -m tag_discovery_agent.feature_baseline_v1  # 기준선 features
python scripts/setup_sets.py                       # 분할과 평가 집합
python scripts/run_agent.py myrun                  # agent 세션 1회 (최대 3바퀴)
python scripts/overall_metrics.py best=<prompt_id> # AUC·MRR·Hit·Recall·NDCG
```

결과와 캐시는 `./outputs/movies/`에, agent 기록은 `tag_llm/cache_v2/agent/<run_id>/`에 남습니다.

## Evaluation

- 고객마다 1년차 구매 상품의 20%를 무작위로 숨기고, 숨긴 상품의 순위로 평가합니다 (시간순 다음 구매 예측이 아닙니다).
- 후보는 현재 프롬프트와 같은 고객·같은 상품에서 고객별 AUC로 짝 비교합니다. **평균 차이의 bootstrap 95% 구간 하한이 0보다 클 때만** 채택합니다.
- 후보 선택에 쓴 고객과 별도인 고객 2,000명으로 최종 확인합니다.

```bash
python -m tag_discovery_agent.auc_eval --prompt-ids <final_prompt_id>
```

결과와 캐시는 입력 내용의 해시로 구분해 저장하므로, 같은 입력의 tag·임베딩·점수는 다시 만들지 않습니다.

## License

MIT License. See [LICENSE](LICENSE).
