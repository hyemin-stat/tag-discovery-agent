"""추천 실패 사례를 근거로 상품 tag 프롬프트를 고쳐 나가는 LangGraph agent."""
from .env import load_env

load_env()      # 다른 모듈이 불릴 때 환경 변수를 읽으므로, 패키지를 부르는 순간 .env 부터 읽는다
