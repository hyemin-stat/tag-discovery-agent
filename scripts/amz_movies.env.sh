# Amazon Reviews 2023 Movies & TV 로 돌릴 때의 환경 (source 해서 쓴다). 결과·캐시는 TAGEVO_OUT_DIR 아래에만 쌓인다 (H&M 결과와 분리)
export TAG_DOMAIN=amz_movies
export TAGEVO_SOURCE_DIR=${TAGEVO_SOURCE_DIR:-./data/amz_movies}
export TAGEVO_OUT_DIR=${TAGEVO_OUT_DIR:-./outputs/amz_movies}
export TAGEVO_Y1=2015-01-01,2015-12-31
export TAGEVO_Y2=2016-01-01,2016-12-31
