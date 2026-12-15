# -*- coding: utf-8 -*-
"""개인 운용 시스템(모의) 설정값 — v0·v1·v2 가 같은 숫자를 쓰도록 한곳에 모은다.

근거는 quant-strategy-lab/검증된_신호_장부.md (1장 통과 신호, 6장 검증 규칙).
주문 기능은 없다. 결과는 05_운용시스템/결과/ 에 파일로만 남는다.
"""
import os
from pathlib import Path

# 노트북 경로(환경변수 QUANT_HOME 으로 바꿀 수 있음)
QUANT_HOME = Path(os.environ.get("QUANT_HOME", r"C:\Users\arlo0\OneDrive\바탕 화면\취업\quant"))
SYSTEM_HOME = Path(os.environ.get("SYSTEM_HOME", Path(__file__).resolve().parent))
OUT_DIR = SYSTEM_HOME / "결과"

# ---------------- 공통 ----------------
START = "2001-01-01"          # 200일선·52주 구름 계산에 앞쪽 1년+ 필요
HOLD_WEEKS = 4                # 4주마다 리밸런싱(장부 26번과 같은 주기)
COST_ONE_WAY = 0.003          # 편도 0.3%(수수료·세금·슬리피지, 장부 26번 가정)
LIQ_MIN_WEEKLY_AMT = 5e9      # 주간 거래대금 52주 평균(최근 4주 제외) 50억 원 이상 (장부 6장 16번)
CUT = 0.20                    # 신호마다 나쁜 쪽 20% 제외

# 신호 목록: (장부 번호, 이름, 나쁜 쪽)
#   'high' = 값이 높을수록 나쁨 → 상위 20% 제외 / 'low' = 값이 낮을수록 나쁨 → 하위 20% 제외
SIGNALS = [
    (1, "회전율(20일 거래대금/시총)", "high"),
    (2, "60일 변동성", "high"),
    (3, "200일선 대비 위치", "low"),
    (26, "구름 상단/40주선", "high"),
]

# ---------------- v1 ----------------
V1 = dict(
    regime_ma=200,            # 시장(시총가중 유니버스 지수)이 200일선 아래면
    regime_exposure=0.5,      #   주식 비중 50%, 나머지 현금
    keep_cut=0.10,            # 이미 들고 있는 종목은 나쁜 쪽 10% 안에 들어갈 때만 판다(새로 살 때는 20%)
    capital=10_000_000,       # 모의 장부 원금(원)
)

# ---------------- v2 ----------------
V2 = dict(
    vol_target=0.15,          # 연 변동성 목표 15%
    vol_lookback=60,          # 최근 60거래일 실현 변동성으로 맞춤
    max_exposure=1.0,         # 레버리지 없음
    dd_brake=0.20,            # 고점 대비 −20%면
    dd_exposure=0.5,          #   다음 날부터 비중 절반
    dd_release_ma=100,        # 모의 장부 가치가 100일 평균 위로 올라오면 해제
    n_random=200,             # 무작위 대조 횟수
    block_years=3,            # 3년 블록
    monitor_years=3,          # 신호 감시: 최근 3년 상위−하위 방향
    cash_rate=0.0,            # 현금 이자(보수적으로 0)
)
