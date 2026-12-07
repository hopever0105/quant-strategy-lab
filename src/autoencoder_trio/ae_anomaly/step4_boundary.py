# -*- coding: utf-8 -*-
"""보고서 전 확인(2026-12-02): 학습 블록 경계(2008·2011·…·2023년 첫 주) 직후 13주에 '오차 변화 > 0.8' 판정이 몰리는지.
오차 변화 = 이번 주 평균 오차 − 직전 13주 평균, 그 104주 이동 백분위(step2_rounds.py 와 같은 정의). 출력 results/7_경계점검.csv"""
import sys
import numpy as np
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")


def roll_pct(s, n=104, minp=52):
    return s.rolling(n, min_periods=minp).apply(lambda v: (v <= v[-1]).mean(), raw=True)


rows = []
for name in ["KR", "US"]:
    idx = pd.read_pickle(f"work/idx_{name}.pkl")
    chg = roll_pct(idx["err_mean"] - idx["err_mean"].shift(1).rolling(13).mean())
    flag = (chg > 0.8)
    near = pd.Series(False, index=idx.index)
    for y in range(2008, 2024, 3):
        w = idx.index[idx.index >= f"{y}-01-01"][:13]
        near.loc[w] = True
    valid = chg.notna()
    a, b = flag[near & valid], flag[~near & valid]
    rows.append({"시장": name, "경계 직후 13주 수": int(len(a)), "그중 판정 비율": float(a.mean()),
                 "나머지 주 수": int(len(b)), "나머지 판정 비율": float(b.mean()),
                 "판정된 경계 직후 주": ", ".join(str(d.date()) for d in a[a].index)})
    print(rows[-1])
pd.DataFrame(rows).to_csv("results/7_경계점검.csv", index=False, encoding="utf-8-sig")
