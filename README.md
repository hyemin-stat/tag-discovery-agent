# tag-prompt-evolution

상품 tag를 만드는 LLM 프롬프트를, 추천이 실패한 사례를 근거로 LLM이 스스로 고쳐 나가게 하는 실험 코드입니다. 프롬프트가 바뀌면 tag가 바뀌고, tag가 바뀌면 상품 벡터와 content-based 추천 순위가 바뀝니다. 그 순위 변화를 같은 고객·같은 상품에서 짝 비교해 프롬프트를 고릅니다.

공개 데이터 두 가지(H&M Personalized Fashion Recommendations, Amazon Reviews 2023 Movies & TV)로 실험했습니다.

## 추천 방식과 기준선

- 상품 features = 메타 5칸(상품 종류, 색 등) + tag. 메타는 프롬프트로 바꿀 수 없고, tag만 바뀝니다.
- 상품 벡터 = features 문자열 임베딩의 평균에서 상품 전체 평균을 뺀 뒤 정규화한 것 (`tagevo/feature_embed.py`).
- 고객 벡터 = 이력 상품 벡터의 평균. 점수 = 내적.
- 기준선은 tag 자리에 상품 설명의 spaCy noun chunk를 그대로 넣은 것입니다 (`tagevo/feature_baseline_v1.py`). LLM을 쓰지 않습니다.

## 한 바퀴가 도는 순서 (`tagevo/staged.py`)

한 번의 긴 생각에 전부 맡기지 않고, 앞 단계가 적어 낸 결과를 다음 단계의 입력으로 넘기는 LLM 호출로 나눴습니다.

1. **사례 분석**: 현재 프롬프트의 실패 사례(정답 상품, 고객 이력, 오답 1위, 함께 팔린 상품)를 사례 하나당 호출 한 번으로 읽고 가설을 적습니다.
2. **가설 통합**: 사례 분석 전부를 받아 중복을 합치고 실행 가능한 전략으로 정리합니다.
3. **후보 작성과 미리 보기**: 전략 하나당 수정 사항 하나만 담은 후보 프롬프트를 만듭니다. 코드가 형식을 검사하고, 몇 개 상품의 tag를 미리 만들어 봅니다.
4. **고정 평가**: 후보 전부를 현재 프롬프트와 같은 고객·같은 상품(인기 상위 2,000개 코드)에서 고객별 AUC로 짝 비교합니다 (`tagevo/fixed_eval.py`).
5. **조합과 선택**: 오른 전략만 합친 후보와 전부 합친 후보를 같은 방식으로 재고, 차이가 0보다 큰 후보 중 가장 큰 것을 고릅니다. 이 선택은 코드가 하고 LLM 판단은 들어가지 않습니다.

`staged.loop()`가 고른 프롬프트를 다음 바퀴의 출발점으로 삼아 반복하고, 오른 후보가 없으면 멈춥니다. 각 단계에 주는 지침은 `tagevo/skills/tag-prompt-evolution/SKILL.md`에서 해당 절을 잘라 씁니다.

## 폴더

| 경로 | 내용 |
|---|---|
| `tagevo/staged.py` | 단계별 실행(`run`)과 바깥 반복(`loop`) |
| `tagevo/tag_llm.py` | tag 생성. 프롬프트 해시(`prompt_id`)별로 tag를 캐시 |
| `tagevo/failure_cases.py`, `prompt_tools.py` | 실패 사례 뽑기, LLM이 읽을 글로 바꾸기, 후보 프롬프트 검사 |
| `tagevo/fixed_eval.py`, `auc_eval.py`, `mini_eval.py` | 고정 상품 평가, 공유 오답 AUC 평가 |
| `tagevo/content_rec_eval_v3.py`, `dev.py`, `tag_eval.py` | 분할(holdout, 시간 분할), 개발용 고객 집합, 순위 지표 |
| `tagevo/feature_baseline_v1.py`, `keybert_features.py`, `feature_embed.py` | 기준선 features, 임베딩 |
| `tagevo/domain_amz_movies.py` | 영화 데이터용 문구 |
| `scripts/` | 데이터 준비, 평가 집합 만들기, 반복 실행, 지표 표 |

## 준비

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env    # 서버 주소와 key 를 채운다
```

모델 서버 두 개가 필요합니다. 주소는 `.env`에서 바꿉니다.

- OpenAI 호환 chat completions 서버. 실험에서는 vLLM에 Qwen 계열 모델을 올려 썼습니다. thinking과 `json_schema` 응답 형식을 지원해야 합니다.
- OpenAI 호환 임베딩 서버. 모델 이름은 `Qwen/Qwen3-Embedding-0.6B`로 고정돼 있습니다.

분석 모델을 tag 생성 모델과 따로 정하려면 `TAG_LOCAL_MODEL`을 씁니다. 생각이 긴 모델은 기본 출력 한도에서 답이 잘려 가설이 하나도 안 나올 수 있으니, 그때는 `TAG_LOCAL_MAX_TOKENS`와 `TAG_LOCAL_MAX_TOKENS_HYP`를 올립니다(예: 32000, 48000).

tag 생성만 OpenAI 모델로 돌리려면 `TAG_LLM_BACKEND=openai:<모델>`과 `OPENAI_API_KEY`를 넣습니다. 이때는 `prompt_id`에 모델 이름이 섞여 캐시와 점수가 따로 쌓입니다.

## 실행

H&M (Kaggle에서 `articles.csv`, `transactions_train.csv`를 받은 뒤):

```bash
python scripts/prepare_hm.py <CSV 폴더>            # ./data/hm 에 parquet 2개
python -m tagevo.feature_baseline_v1               # 기준선 features
python scripts/setup_sets.py                       # 분할과 평가 집합 (LLM 호출 없음)
python scripts/run_loop.py myrun 2                 # v0 프롬프트에서 2바퀴
# 빨리 끝까지 돌려 보기: python scripts/run_loop.py smoke 1 --n-cases 3 --mini-max 2
python scripts/overall_metrics.py best=<prompt_id> # 고정 평가의 AUC·MRR·Hit·Recall·NDCG
python scripts/temporal.py 1500 best=<prompt_id>   # 시간 분할 test (신상품 포함)
```

Amazon Reviews 2023 Movies & TV는 원본을 H&M과 같은 모양으로 바꾼 뒤 환경 변수만 걸면 같은 명령으로 돕니다.

```bash
python scripts/build_amz_movies.py <Movies_and_TV.csv> <meta_Movies_and_TV.jsonl>
source scripts/amz_movies.env.sh
python -m tagevo.feature_baseline_v1 && python scripts/setup_sets.py
python scripts/run_loop.py amz 3
```

결과와 캐시는 `TAGEVO_OUT_DIR/tag_llm/` 아래에 쌓입니다. 단계별 LLM 호출의 입력·생각·출력은 `staged/<run_id>/`에 json으로 남고, 같은 이름으로 다시 돌리면 끝난 호출은 재사용합니다.

## 결과

숫자는 모두 고정 평가(fix2000)의 고객 평균 AUC이고, tag 생성은 `gpt-6-luna`, 분석과 후보 작성은 로컬 Qwen입니다. 실행은 조건마다 한 번씩입니다.

**Amazon Movies & TV** (고객 2,887명, 정답 4,108건). `run_loop.py`와 같은 경로로 v0에서 출발했습니다.

| 프롬프트 | AUC | 직전 대비 차이 [95% 구간] |
|---|---|---|
| 메타만 (tag 없음) | 0.7444 | |
| 기준선 (noun chunk) | 0.7220 | |
| v0 | 0.7497 | |
| 1바퀴 | 0.7597 | +0.0100 [+0.0060, +0.0140] |
| 2바퀴 | 0.7602 | +0.0005 [−0.0027, +0.0038] |
| 3바퀴 | 0.7612 | +0.0010 [−0.0021, +0.0041] |

**H&M**

| 프롬프트 | AUC |
|---|---|
| 메타만 (tag 없음) | 0.6762 |
| 기준선 (noun chunk) | 0.6799 |
| v0 | 0.6831 |
| 오른 전략 5개 조합 | 0.6905 |
| 가설 41개 전부 조합 | 0.6908 |

H&M의 두 조합 프롬프트는 `staged.run()`의 단계를 손으로 이어 돌리고 조합한 결과입니다. 출발점도 v0가 아니라 이 저장소에 없는 이전 방식으로 얻은 중간 프롬프트(AUC 0.6871)였습니다. 그래서 `run_loop.py`를 그대로 돌려 같은 숫자가 나온다고 보장하지 않습니다.

### 읽을 때 주의할 점

- 실질 개선은 두 데이터 모두 첫 바퀴에서만 났습니다. 그 뒤 바퀴의 차이는 구간이 0을 포함합니다.
- H&M에서는 AUC만 올랐습니다. MRR, Hit@K, Recall@K, NDCG@K는 기준선과 비슷하거나 낮았습니다. 영화 데이터에서는 Hit·Recall·NDCG도 v0 대비 대부분 올랐습니다.
- H&M에서 점수를 움직인 것은 설명에 없는 착용 맥락·계절·범주 tag를 더하는 계열 하나였고, 표현을 다듬는 계열은 ±0.001 안이었습니다.
- 선택 규칙이 "차이가 0보다 크면 채택"이라, 여러 바퀴를 돌리면 흔들림이 쌓일 수 있습니다. 같은 프롬프트를 다시 생성했을 때의 흔들림은 재지 않았습니다.
- 시간 분할 test는 여러 프롬프트로 여러 번 봤습니다. 프롬프트 선택에는 쓰지 않았지만, 한 번만 본 test의 숫자로 읽으면 안 됩니다.
- 구매 기록이 있는 상품에서는 협업 필터링이 content-based보다 훨씬 높습니다. 이 방식의 쓸모는 구매 기록이 적은 상품 쪽에 있습니다.

## 참고

구별력 있는 자연어 속성을 LLM이 반복해서 만들어 낸다는 발상은 LLM-Mutate (Chiquier, Mall, Vondrick, ECCV 2024)를 참고했습니다. 방법은 그 논문과 다릅니다.
