# -*- coding: utf-8 -*-
"""bb_lib.py 의 xs_stats 비용 계산 고침 (2026-11-23, 대기열 1-2 실행 중 발견)

원래: 비용 뒤 롱숏 = 롱숏 − 2 × 회전율 × 편도 비용
  - 회전율(turn) = 상위 분위에서 하루에 바뀐 종목 비율(나간 것 = 들어온 것)
  - 바뀐 비율만큼 '팔고(편도 1번) 사야(편도 1번)' 하므로 한 다리 비용 = 2 × 회전율 × 편도, 두 다리(롱·숏)면 4 × 회전율 × 편도
  - 원래 식은 두 다리 × 한 번만 세어 비용을 절반으로 잡았다
고침: 비용 뒤 롱숏 = 롱숏 − 4 × 회전율 × 편도 비용 (하위 분위 회전율이 상위와 같다고 가정 — 원래와 같은 가정)
나머지 함수는 bb_lib 그대로 가져다 씀. 원본 bb_lib.py 는 고치지 않음.
"""
import numpy as np

from bb_lib import *  # noqa: F401,F403


def xs_stats(sp, ic, cost_bps=0.0, turn=0.0):
    sp_n = sp - 4 * turn * cost_bps / 1e4      # 롱·숏 두 다리 × (팔기+사기) × 회전율 × 편도 비용
    yrs = len(sp) / 252
    return {"일평균 롱숏(bp)": sp.mean() * 1e4, "연율 롱숏": sp.mean() * 252, "롱숏 샤프": sp.mean() / sp.std() * np.sqrt(252),
            "t값": sp.mean() / sp.std() * np.sqrt(len(sp)), "평균 IC": ic.mean(), "IC t": ic.mean() / ic.std() * np.sqrt(len(ic)),
            "상위 분위 일 회전율": turn, f"비용 {cost_bps:.0f}bp 뒤 연율": sp_n.mean() * 252,
            f"비용 {cost_bps:.0f}bp 뒤 샤프": sp_n.mean() / sp_n.std() * np.sqrt(252), "일수": len(sp), "연수": round(yrs, 1)}


if __name__ == "__main__":
    # 점검: 매일 두 다리를 전부 바꾸면(회전율 1) 편도 25bp 에서 하루 비용 = 4 × 25bp = 100bp
    import pandas as pd
    import bb_lib as B0
    sp = pd.Series(np.zeros(252) + 1e-9)
    ic = pd.Series(np.random.default_rng(0).normal(size=252))
    old = B0.xs_stats(sp, ic, 25, 1.0)["비용 25bp 뒤 연율"] / 252 * 1e4
    new = xs_stats(sp, ic, 25, 1.0)["비용 25bp 뒤 연율"] / 252 * 1e4
    print(f"하루 비용(bp): 원래 {old:.1f}, 고침 {new:.1f}, 직접 계산 100.0")
