# -*- coding: utf-8 -*-
"""step3_rev3.py 의 요인 회귀만 다시(전략 수익에서 금리를 빼던 것 고침). step3.pkl 을 읽음. 결과 results/3_요인회귀.csv 덮어씀, 콘솔은 3_factor_fix_console.txt"""
import os, sys, pickle
import numpy as np
import pandas as pd
import statsmodels.api as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_lib as A
import data as DM
d = pickle.load(open(A.WORK / "step3.pkl", "rb"))
D5 = A.load_data("panel", "2005-01-01")
ksr = DM.load_kospi().pct_change()
rf = DM.load_rf_kr(D5["days"])
R = D5["ret"]
mends = R.resample("ME").last().index
str_f, mom_f = [], []
for i in range(13, len(mends) - 1):
    m0, m1 = mends[i], mends[i + 1]
    univ = [c for c in D5["top"].get(m0.year - 1, []) if c in R.columns]
    past1 = (1 + R.loc[mends[i - 1] + pd.Timedelta(days=1): m0, univ]).prod() - 1
    past12 = (1 + R.loc[mends[i - 12] + pd.Timedelta(days=1): mends[i - 1], univ]).prod() - 1
    nxt = R.loc[m0 + pd.Timedelta(days=1): m1, univ]
    for sig, lst, sign in ((past1, str_f, -1), (past12, mom_f, 1)):
        s = sig.dropna()
        q = s.rank(pct=True)
        lst.append(sign * (nxt[q[q >= 0.7].index].mean(axis=1) - nxt[q[q <= 0.3].index].mean(axis=1)))
FAC = pd.DataFrame({"코스피-금리": ksr - rf, "단기반전": pd.concat(str_f), "모멘텀": pd.concat(mom_f)}).dropna()
rows, out = [], []
for (lab, cost), r in d["res"].items():
    if cost != 0.002:
        continue
    y = r.reindex(FAC.index).dropna()
    m = sm.OLS(y, sm.add_constant(FAC.loc[y.index])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    rows.append(dict(칸=lab, 연알파=m.params["const"] * 252, 알파t=m.tvalues["const"], 코스피=m.params["코스피-금리"], 코스피t=m.tvalues["코스피-금리"],
                     단기반전=m.params["단기반전"], 단기반전t=m.tvalues["단기반전"], 모멘텀=m.params["모멘텀"], 모멘텀t=m.tvalues["모멘텀"], R2=m.rsquared))
g = pd.DataFrame(rows).set_index("칸")
g.to_csv(A.RES / "3_요인회귀.csv", encoding="utf-8-sig")
out.append(A.md(g, pct=("연알파",)))
print("\n".join(out))
open(A.RES / "3_factor_fix_console.txt", "w", encoding="utf-8").write("\n".join(out))
