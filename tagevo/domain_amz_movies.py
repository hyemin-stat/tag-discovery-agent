"""다른 데이터(Amazon Reviews 2023 Movies & TV)로 돌릴 때 바뀌는 문구 (2026-11-16).

켜는 법: 환경 변수 TAG_DOMAIN=amz_movies. 없으면 이 파일은 쓰이지 않고 H&M 문구·prompt_id 는 그대로다.
데이터: scripts/build_amz_movies.py 가 만든 H&M 모양 parquet. 칸 이름은 H&M 것이고 뜻만 다르다:
    type(product_type_name) = 장르, group(garment_group_name) = 매체(DVD·Blu-ray·Prime Video·VHS), appearance(graphical_appearance_name) = 관람 등급
함께 넣는 환경 변수 (scripts/amz_movies.env.sh):
    TAGEVO_SOURCE_DIR, TAGEVO_OUT_DIR(결과·캐시를 H&M 과 분리), TAGEVO_Y1, TAGEVO_Y2
"""
from pathlib import Path

# tag_llm.PROMPT_V0 의 영화판. 규칙은 H&M v0 와 같고 바꾼 곳은 세 군데:
#   'fashion recommender' → 'movie and TV recommender', 색 전용 tag 금지 줄 삭제(색 칸이 없다), 입력 칸의 뜻 한 줄 추가
PROMPT_V0 = """You write product tags for a movie and TV recommender.
The recommender represents each product by its tags and each customer by the tags of products they bought,
then recommends products whose tags are similar in meaning to the customer's tags (tags are compared by meaning,
not by exact wording). Good tags therefore describe properties that a customer who liked one product would also
look for in another product.

For each product below, write at most 5 tags.
- Each tag is a short natural-language phrase (2 to 8 words), in English, lower case.
- Use only information given in the product text. Do not invent facts.
- Prefer phrases that separate this product from similar products over phrases true of almost every product.

In the input, type is the genre, group is the media format and appearance is the age rating.

Return only JSON: {"items": [{"product_code": ..., "type": ..., "group": ..., "appearance": ..., "tags": [...]}, ...]}
Copy product_code, type, group and appearance exactly from the input.

Products:
{products}"""

SKILL_MD = Path(__file__).parent / "skills" / "tag-prompt-evolution" / "SKILL.amz_movies.md"

_REPLACE = [
    ("a fashion recommender", "a movie and TV recommender"),
    ("type, group and graphical appearance", "type (the genre), group (the media format) and appearance (the age rating)"),
]


def adapt(text: str) -> str:
    """staged.py 의 CONTEXT·단계 지시문에 있는 H&M 전용 표현만 바꾼다 (재료 = 사례·프롬프트 글은 건드리지 않는다)."""
    for a, b in _REPLACE:
        text = text.replace(a, b)
    return text


# 장르 큰 묶음 (2026-11-16). 원본 장르가 717가지라 'Action'·'ACTION'·'Action & Adventure' 가 따로 잡힌다.
# 위에서부터 처음 맞는 묶음. 어느 것에도 안 맞으면 None (Television, DVD Movie, 사람 이름 등 = 불명)
import re as _re
_BUCKETS = [("Anime", r"anime|manga"), ("Kids, Family & Animation", r"kid|famil|child|preschool|animat|disney|barbie|youth"),
            ("Sci-Fi & Fantasy", r"sci|fantasy"), ("Horror", r"horror"), ("Western", r"western"), ("Military & War", r"\bwar\b|military|vietnam"),
            ("Mystery, Thriller & Crime", r"myster|thriller|suspense|crime|mafia|\bmob\b"), ("Comedy", r"comed"), ("Romance", r"roman|love"),
            ("Action & Adventure", r"action|adventure|martial"), ("Music & Performing Arts", r"music|concert|\brock\b|\bpop\b|perform|r&b|country|classical|soundtrack|opera|ballet"),
            ("Documentary & Special Interest", r"documentar|special interest|exercise|fitness|sport|faith|christian|biograph|histor|unscripted|reality|talk show"),
            ("Drama", r"drama")]


def genre_bucket(g) -> str | None:
    s = str(g).lower()
    return next((b for b, rx in _BUCKETS if _re.search(rx, s)), None)
