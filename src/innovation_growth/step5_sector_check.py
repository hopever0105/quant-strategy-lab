# -*- coding: utf-8 -*-
"""업종 표시 점검(B-19): 넷플릭스는 2018-09-28 업종 개편 전에는 경기소비재였는데 자료에는 처음부터 커뮤니케이션으로 적혀 있다.
개편 전 분기에서 넷플릭스를 빼고 다시 계산한다. 실행: python step5_sector_check.py → results/v2_mcapfix/5_sector.csv"""
import warnings
import pandas as pd
import cw_lib as W
warnings.filterwarnings("ignore")
A = W.A
W.RES, W.WORK = W.HERE / "results" / "v2_mcapfix", W.HERE / "work" / "v2_mcapfix"
S = W.us_panel()
ff, D = A.ff6(), pd.read_csv(W.RES / "4_daily.csv", index_col=0, parse_dates=True)
rf = A.rf_daily(D.index)
S1 = S.copy()
S1.loc[(S1["yf"] == "NFLX") & (S1["t0"] < "2018-09-28"), "innov"] = False
S2 = S.copy()
S2.loc[S2["yf"] == "NFLX", "innov"] = False
rows = []
for nm, s in (("그대로", S), ("개편 전 넷플릭스 빼기", S1), ("넷플릭스 항상 빼기", S2)):
    for k, P in (("기본", {}), ("업종 + R&D", dict(rev=None))):
        r, _ = A.follow(W.us_books(s, {**P, "name": k}), k)
        r = r.reindex(D.index)
        rows.append({"자료": nm, "전략": k, **A.metrics(r, rf, D["SPY"]), **A.ff_alpha(r, ff)})
for lab, a in (("미분류 비율(혁신 업종 안)", S[S["innov"]]["sector"].eq("미분류").mean()),):
    print(lab, round(float(a), 3))
T = pd.DataFrame(rows)
T.to_csv(W.RES / "5_sector.csv", index=False, encoding="utf-8-sig")
print(T[["자료", "전략", "CAGR", "MDD", "샤프", "FF6알파", "FF6t"]].round(4).to_string(index=False))
