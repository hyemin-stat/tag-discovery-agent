"""Kaggle 'H&M Personalized Fashion Recommendations' 의 CSV 를 이 코드가 읽는 parquet 2개로 바꾼다.

실행: python scripts/prepare_hm.py <CSV 폴더> [출력 폴더 = ./data/hm]
입력: articles.csv, transactions_train.csv (https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
출력: articles.parquet (모든 칸 문자열, article_id 의 앞자리 0 유지), transactions.parquet (t_dat 날짜, 나머지 문자열, price 실수)
"""
import sys
from pathlib import Path

import pandas as pd

if len(sys.argv) < 2:
    sys.exit(__doc__)
src = Path(sys.argv[1]).expanduser()
out = Path(sys.argv[2] if len(sys.argv) > 2 else "./data/hm").expanduser()
out.mkdir(parents=True, exist_ok=True)
A = pd.read_csv(src / "articles.csv", dtype=str)
A.to_parquet(out / "articles.parquet", index=False)
T = pd.read_csv(src / "transactions_train.csv", dtype=str)
T["t_dat"] = pd.to_datetime(T.t_dat).dt.date
T["price"] = T.price.astype(float)
T.to_parquet(out / "transactions.parquet", index=False)
print(f"articles {len(A):,} | transactions {len(T):,} → {out}")
