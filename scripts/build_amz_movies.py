"""Amazon Reviews 2023 의 Movies & TV(5-core)를 이 코드가 읽는 parquet 2개로 바꾼다.

실행: python scripts/build_amz_movies.py <Movies_and_TV.csv> <meta_Movies_and_TV.jsonl> [출력 폴더 = ./data/movies]

입력 (https://amazon-reviews-2023.github.io)
    Movies_and_TV.csv          5-core rating 파일 (user_id, parent_asin, rating, timestamp[ms])
    meta_Movies_and_TV.jsonl   상품 메타 (기간 안에 리뷰가 있는 상품만 쓴다)

출력
    transactions.parquet   date(리뷰 작성일, UTC), customer_id, article_id, rating
    articles.parquet       article_id, product_code, title, genre, category, media_format, age_rating, studio, description
    build_info.json        기간, 남은 수, 거른 수

범위
    기간   2015-01-01 ~ 2016-12-31 (1년차 = 2015, 2년차 = 2016)
    구매   리뷰 1건 = 구매 1건 (별점과 무관하다)
    상품   제목이 있고, 설명이 MIN_DESCRIPTION 자 이상이고, 장르를 알 수 있는 상품만. 나머지 상품의 리뷰도 버린다

article_id 와 product_code 는 둘 다 parent_asin 이다 (평가 코드가 두 이름을 모두 쓴다).
average_rating·rating_number 는 2023년 시점 값이라, 미래 정보가 새지 않도록 넣지 않는다.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from tag_discovery_agent import storage

START, END = "2015-01-01", "2016-12-31"
YEAR2_START = "2016-01-01"
MIN_DESCRIPTION = 50       # 설명이 이보다 짧은 상품은 버린다
MAX_DESCRIPTION = 600      # 설명은 이 길이에서 자른다

GENRE_HEADER = "Genre for Featured Categories"
NOT_GENRE = {                # categories 에 섞여 있지만 장르가 아닌 말
    "Movies & TV", "Movies", "TV", "All Titles", "Feature",
    "Featured Categories", GENRE_HEADER, "Studio Specials", "Independently Distributed", "Today's Deals",
    "Blu-ray", "DVD", "Boxed Sets", "Fully Loaded DVDs",
}


# ---- 메타 1건에서 칸 하나씩 뽑기 ----

def first_text(value) -> str | None:
    """값(목록이면 첫 항목)을 문자열로 바꾼다. 비어 있으면 None."""
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None or value == "":
        return None
    return str(value).strip()


def get_genre(meta: dict) -> str | None:
    """장르 1개를 찾는다. 아래 순서로 보고, 찾은 말이 장르가 아니면 None.

    1. details.Genre 의 첫 항목
    2. categories 에서 'Genre for Featured Categories' 바로 다음 항목
    3. categories 의 첫 항목 (Prime Video 는 [Drama, ...] 형식이다)
    """
    details = meta.get("details") or {}
    categories = meta.get("categories") or []

    genre = first_text(details.get("Genre"))
    if genre:
        genre = re.split(r"[/,]", genre)[0].strip()
    if not genre and GENRE_HEADER in categories:
        after_header = categories[categories.index(GENRE_HEADER) + 1:]
        genre = after_header[0] if after_header else None
    if not genre and categories:
        genre = categories[0]

    return genre if genre and genre not in NOT_GENRE else None


def get_media_format(meta: dict) -> str:
    """Prime Video / Blu-ray / VHS / DVD 중 하나. details, 제목, categories 에서 찾는다."""
    if meta.get("main_category") == "Prime Video":
        return "Prime Video"
    details = meta.get("details") or {}
    places = [details.get("Media Format"), details.get("Format"), meta.get("title"), *(meta.get("categories") or [])]
    text = " ".join(str(place) for place in places).lower()
    for media_format in ("Blu-ray", "VHS", "DVD"):
        if media_format.lower() in text:
            return media_format
    return "Unknown"


def get_age_rating(meta: dict) -> str:
    """MPAA 등급에서 괄호 앞부분 (G, PG, PG-13, R, NC-17 ...). NR·Unrated 는 'Not Rated'."""
    rating = first_text((meta.get("details") or {}).get("MPAA rating"))
    if not rating:
        return "Unknown"
    rating = rating.split("(")[0].strip()
    return "Not Rated" if rating in ("NR", "Unrated") else rating


def get_studio(meta: dict) -> str:
    """제작사. 없으면 'Unknown'."""
    return first_text((meta.get("details") or {}).get("Studio")) or "Unknown"


def get_description(meta: dict) -> str:
    """설명 문단을 이어 붙이고 공백을 정리한 뒤, MAX_DESCRIPTION 자 안의 단어 경계에서 자른다."""
    paragraphs = [p for p in (meta.get("description") or []) if isinstance(p, str)]
    text = " ".join(" ".join(p.split()) for p in paragraphs).strip()
    if len(text) > MAX_DESCRIPTION:
        text = text[:MAX_DESCRIPTION].rsplit(" ", 1)[0]
    return text


# ---- 표 만들기 ----

def read_reviews(path: Path) -> pd.DataFrame:
    """기간 안의 리뷰만 읽는다."""
    reviews = pd.read_csv(path)
    reviews["date"] = pd.to_datetime(reviews.timestamp, unit="ms").dt.normalize()
    return reviews[(reviews.date >= START) & (reviews.date <= END)]


def read_articles(path: Path, reviewed: set[str]) -> tuple[pd.DataFrame, Counter]:
    """리뷰가 있는 상품의 메타를 읽어 상품 표를 만든다.

    Args:
        path: 메타 jsonl 파일.
        reviewed: 기간 안에 리뷰가 있는 parent_asin.

    Returns:
        (상품 표, 건수). 건수의 키는 with_meta, short_or_no_title, no_genre.
    """
    rows, counts = [], Counter()
    with path.open() as lines:
        for line in lines:
            meta = json.loads(line)
            asin = meta["parent_asin"]
            if asin not in reviewed:
                continue
            counts["with_meta"] += 1

            title = (meta.get("title") or "").strip()
            description = get_description(meta)
            if not title or len(description) < MIN_DESCRIPTION:
                counts["short_or_no_title"] += 1
                continue

            genre = get_genre(meta)
            if not genre:
                counts["no_genre"] += 1
                continue

            rows.append({
                "article_id": asin,
                "product_code": asin,
                "title": title,
                "genre": genre,
                "category": meta.get("main_category") or "Unknown",
                "media_format": get_media_format(meta),
                "age_rating": get_age_rating(meta),
                "studio": get_studio(meta),
                "description": description,
            })
    return pd.DataFrame(rows).drop_duplicates("article_id"), counts


def make_transactions(reviews: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    """상품 표에 있는 상품의 리뷰를 구매 기록 형식으로 바꾼다."""
    kept = reviews[reviews.parent_asin.isin(articles.article_id)]
    kept = kept.rename(columns={"user_id": "customer_id", "parent_asin": "article_id"})
    kept = kept[["date", "customer_id", "article_id", "rating"]]
    return kept.sort_values(["date", "customer_id"]).reset_index(drop=True)


def summarize(reviews: pd.DataFrame, articles: pd.DataFrame, transactions: pd.DataFrame, counts: Counter) -> dict:
    """build_info.json 에 남길 요약을 만든다."""
    year1 = transactions[transactions.date < YEAR2_START].drop_duplicates(["customer_id", "article_id"])
    items_per_customer = year1.groupby("customer_id").size()
    return {
        "period": (START, END),
        "reviews_in_period": len(reviews),
        "items_in_period": reviews.parent_asin.nunique(),
        "items_with_meta": counts["with_meta"],
        "dropped_short_or_no_title": counts["short_or_no_title"],
        "dropped_no_genre": counts["no_genre"],
        "articles": len(articles),
        "transactions": len(transactions),
        "customers": transactions.customer_id.nunique(),
        "y1_customers_5plus": int((items_per_customer >= 5).sum()),
        "genres": articles.genre.nunique(),
        "top_genres": articles.genre.value_counts().head(15).to_dict(),
        "media_format": articles.media_format.value_counts().to_dict(),
        "age_rating": articles.age_rating.value_counts().to_dict(),
        "desc_len_median": int(articles.description.str.len().median()),
    }


def parse_args() -> argparse.Namespace:
    """명령줄 인자를 읽는다."""
    parser = argparse.ArgumentParser(description="Amazon Movies & TV 원본을 parquet 2개로 바꾼다.")
    parser.add_argument("reviews", type=Path, help="Movies_and_TV.csv")
    parser.add_argument("meta", type=Path, help="meta_Movies_and_TV.jsonl")
    parser.add_argument("out", type=Path, nargs="?", default=Path("./data/movies"), help="출력 폴더 (기본 ./data/movies)")
    return parser.parse_args()


def main() -> None:
    """원본을 읽어 상품 표와 구매 기록을 저장한다."""
    args = parse_args()
    out = args.out.expanduser()

    reviews = read_reviews(args.reviews.expanduser())
    articles, counts = read_articles(args.meta.expanduser(), set(reviews.parent_asin))
    transactions = make_transactions(reviews, articles)
    articles = articles[articles.article_id.isin(transactions.article_id)].reset_index(drop=True)

    out.mkdir(parents=True, exist_ok=True)
    storage.write_parquet(out / "articles.parquet", articles)
    storage.write_parquet(out / "transactions.parquet", transactions)

    info = json.dumps(summarize(reviews, articles, transactions, counts), ensure_ascii=False, indent=1)
    storage.write_text(out / "build_info.json", info)
    print(info)


if __name__ == "__main__":
    main()
