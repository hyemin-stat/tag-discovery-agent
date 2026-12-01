"""Amazon Reviews 2023 Movies & TV(5-core)를 H&M 원본과 같은 모양의 parquet 2개로 바꾼다.

실행: python scripts/build_amz_movies.py <Movies_and_TV.csv> <meta.jsonl> [출력 폴더 = ./data/amz_movies]

입력 (Amazon Reviews 2023, https://amazon-reviews-2023.github.io)
    RAW5   5-core rating_only 파일 Movies_and_TV.csv   (user_id, parent_asin, rating, timestamp[ms])
    META   meta_Movies_and_TV.jsonl (전체 메타여도 된다. 기간 안에 리뷰가 있는 상품만 읽는다)
출력
    transactions.parquet  t_dat(리뷰 작성일, UTC), customer_id, article_id(=parent_asin), rating
    articles.parquet      H&M 칸 이름을 그대로 쓰고 뜻을 영화 값으로 채운다 (아래 칸 대응)
    build_info.json       거른 수

범위
    기간   2015-01-01 ~ 2016-12-31 리뷰만 (1년차 = 2015, 2년차 = 2016. content_rec_eval_v3 의 Y1·Y2 를 환경 변수 TAGEVO_Y1·TAGEVO_Y2 로 맞춘다)
    상품   설명(description)이 MIN_DESC 자 이상이고 장르를 알 수 있는 상품만. 그 밖의 상품의 리뷰는 버린다
    구매   리뷰 1건 = 구매 1건 (별점과 무관. 별점은 rating 칸에 남긴다)

칸 대응 (H&M 이름 → 영화 값)
    article_id = product_code   parent_asin (변형이 이미 parent 로 묶여 있다 → 상품 1개 = 코드 1개)
    prod_name                   title
    product_type_name           장르 1개: details.Genre 의 첫 항목 → categories 의 'Genre for Featured Categories' 다음 칸
                                → categories[0] (Prime Video 형식: [Drama, ...]) 순으로 찾는다
    product_group_name          main_category (Movies & TV / Prime Video)
    garment_group_name          매체: Blu-ray / DVD / VHS / Prime Video (details 의 Media Format·Format, 제목, categories 에서 찾는다)
    graphical_appearance_name   관람 등급: details 'MPAA rating' 의 괄호 앞 (G, PG, PG-13, R, NC-17, X). NR·Unrated 는 'Not Rated'
    colour_group_name           배급사: details.Studio
    perceived_colour_value_name (없음 → 'Unknown')
    detail_desc                 description 을 이어 붙여 DESC_CHARS 자에서 단어 경계로 자른 것 (제목·출연진은 넣지 않는다)
누수: average_rating·rating_number 는 2023 시점 값이라 넣지 않는다.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

RAW5, META = (Path(a).expanduser() for a in sys.argv[1:3]) if len(sys.argv) >= 3 else (None, None)
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "./data/amz_movies").expanduser()
PERIOD = ("2015-01-01", "2016-12-31")
MIN_DESC, DESC_CHARS = 50, 600
NOT_GENRE = {"Movies & TV", "Featured Categories", "Genre for Featured Categories", "Studio Specials", "Blu-ray", "DVD", "Boxed Sets",
             "Independently Distributed", "Today's Deals", "Movies", "TV", "All Titles", "Fully Loaded DVDs", "Feature"}


def _first(v) -> str | None:
    if isinstance(v, list):
        v = v[0] if v else None
    return str(v).strip() if v not in (None, "") else None


def genre(m: dict) -> str | None:
    D, c = m.get("details") or {}, m.get("categories") or []
    g = _first(D.get("Genre"))
    if g:
        g = re.split(r"[/,]", g)[0].strip()
    if not g and "Genre for Featured Categories" in c:
        i = c.index("Genre for Featured Categories")
        g = c[i + 1] if i + 1 < len(c) else None
    if not g and c and c[0] != "Movies & TV":
        g = c[0]
    return g if g and g not in NOT_GENRE else None


def medium(m: dict) -> str:
    D = m.get("details") or {}
    text = " ".join(str(x) for x in (D.get("Media Format"), D.get("Format"), m.get("title"), " ".join(m.get("categories") or [])))
    if m.get("main_category") == "Prime Video":
        return "Prime Video"
    for k in ("Blu-ray", "VHS", "DVD"):
        if k.lower() in text.lower():
            return k
    return "Unknown"


def rating(m: dict) -> str:
    r = _first((m.get("details") or {}).get("MPAA rating"))
    if not r:
        return "Unknown"
    r = r.split("(")[0].strip()
    return "Not Rated" if r in ("NR", "Unrated") else r


def desc(m: dict) -> str:
    d = " ".join(" ".join(x.split()) for x in (m.get("description") or []) if isinstance(x, str)).strip()
    if len(d) > DESC_CHARS:
        d = d[:DESC_CHARS].rsplit(" ", 1)[0]
    return d


def main() -> None:
    if RAW5 is None:
        sys.exit(__doc__)
    R = pd.read_csv(RAW5)
    R["t_dat"] = pd.to_datetime(R.timestamp, unit="ms").dt.normalize()
    R = R[(R.t_dat >= PERIOD[0]) & (R.t_dat <= PERIOD[1])]
    in_period = set(R.parent_asin)
    rows, n_meta, n_short, n_nogenre = [], 0, 0, 0
    for l in META.open():
        m = json.loads(l)
        if m["parent_asin"] not in in_period:
            continue
        n_meta += 1
        d = desc(m)
        if len(d) < MIN_DESC or not (m.get("title") or "").strip():
            n_short += 1; continue
        g = genre(m)
        if not g:
            n_nogenre += 1; continue
        rows.append(dict(article_id=m["parent_asin"], product_code=m["parent_asin"], prod_name=m["title"].strip(),
                         product_type_name=g, product_group_name=m.get("main_category") or "Unknown",
                         garment_group_name=medium(m), graphical_appearance_name=rating(m),
                         colour_group_name=_first((m.get("details") or {}).get("Studio")) or "Unknown",
                         perceived_colour_value_name="Unknown", detail_desc=d))
    A = pd.DataFrame(rows).drop_duplicates("article_id")
    T = R[R.parent_asin.isin(set(A.article_id))].rename(columns={"user_id": "customer_id", "parent_asin": "article_id"})
    T = T[["t_dat", "customer_id", "article_id", "rating"]].sort_values(["t_dat", "customer_id"]).reset_index(drop=True)
    A = A[A.article_id.isin(set(T.article_id))].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    A.to_parquet(OUT / "articles.parquet", index=False); T.to_parquet(OUT / "transactions.parquet", index=False)
    y1 = T[T.t_dat < "2016-01-01"].drop_duplicates(["customer_id", "article_id"])
    info = dict(period=PERIOD, reviews_in_period=len(R), items_in_period=len(in_period), items_with_meta=n_meta,
                dropped_short_or_no_title=n_short, dropped_no_genre=n_nogenre, articles=len(A), transactions=len(T),
                customers=int(T.customer_id.nunique()), y1_customers_5plus=int((y1.groupby("customer_id").size() >= 5).sum()),
                genres=int(A.product_type_name.nunique()), top_genres=A.product_type_name.value_counts().head(15).to_dict(),
                medium=A.garment_group_name.value_counts().to_dict(), rating=A.graphical_appearance_name.value_counts().to_dict(),
                desc_len_median=int(A.detail_desc.str.len().median()))
    (OUT / "build_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
