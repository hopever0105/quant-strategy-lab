# -*- coding: utf-8 -*-
"""E11 1단계: 공용 코드 기준값 점검 (2026-12-12). 한도 여유판 v1 재현 = 순위 백분위 23.2, 관리 80.7 이어야 함."""
import os, sys, time
os.environ["BUF"] = "1"
from pathlib import Path
HERE = Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP / "E10_코어위성"))
import e10_run as R10  # noqa
import common_bt as X  # noqa
# 12-02 21:42에 common_bt.py 자체에 섹터 −2%p가 들어가서 e10 BUF=1 이 한 번 더 빼던 것 되돌림(이중 차감 방지)
X.sector_caps = R10._sc
if __name__ == "__main__":
    t0 = time.time()
    print("한도:", X.SPECIAL_CAP, X.STOCK_CAP, X.SMALL_CAP_LIMIT)
    g = R10._task(("여유 v1", {}, R10.R7.FIRST, {}))
    s = R10.R7.summary(g)
    print(s.to_string()); g.to_csv(HERE / "0_기준값_v1.csv", index=False, encoding="utf-8-sig")
    print("비용 점검: 1,000만 원 매수 비용", 1e7 * X.BUY_COST, "매도", 1e7 * X.SELL_COST)
    print("초", round(time.time() - t0))
