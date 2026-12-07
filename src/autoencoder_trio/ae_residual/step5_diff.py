# -*- coding: utf-8 -*-
"""보고서 전 확인(2026-12-02): 오차 빼기 반전(rev5_lowerr) − 무작위 3분의 1 빼기(시드 0·1·2 평균)의 월 롱숏 차이와 t.
step4_rev3.py 와 같은 방식(주간 상위 10% − 하위 10%, 비용 전)으로 롱숏을 다시 만들어 차이를 계산. 출력 results/5_위약차이.csv
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
import ar_lib as A

sys.stdout.reconfigure(encoding="utf-8")
C, EC = A.C, A.EC
rows = []
for name in ["KR", "US"]:
    mk = EC.mk_of(name)
    nd = C.next_day_map(mk)
    Rr = mk["R"].astype("float64").fillna(0.0)
    base = pd.read_pickle(A.WORK / f"pred_rev5_{name}.pkl")
    base["rk"] = base.groupby("d")["p"].rank(pct=True)
    preds = {"rev5_lowerr": pd.read_pickle(A.WORK / f"pred_rev5_lowerr_{name}.pkl")}
    for s in (0, 1, 2):
        u = np.random.default_rng(s).random(len(base))
        hi = base.assign(u=u).groupby("d")["u"].transform(lambda v: v.rank(pct=True) > 2 / 3)
        pr = base[["d", "code", "ret", "ret21", "y", "y21"]].copy()
        pr["p"] = np.where(hi.values, 0.5, base["rk"].values)
        preds[f"rand{s}"] = pr
    MO = {}
    for t, pr in preds.items():
        W, WS = C.weights(pr, q=0.1, freq="W", nd=nd)
        rl = C.E.backtest(Rr, mk["rf"], W, cost=0.0, end=mk["U"].index[-1])["ret"]
        rs = C.E.backtest(Rr, mk["rf"], WS, cost=0.0, end=mk["U"].index[-1])["ret"]
        ls = (rl - rs.reindex(rl.index).fillna(0))
        ls = ls[ls.index >= pr["d"].min()]
        MO[t] = (1 + ls).groupby(ls.index.to_period("M")).prod() - 1
    M = pd.DataFrame(MO)
    diff = M["rev5_lowerr"] - M[["rand0", "rand1", "rand2"]].mean(axis=1)
    for lab, s in [("전체", diff), ("앞 2005~2015", diff[diff.index.year <= 2015]), ("뒤 2016~", diff[diff.index.year >= 2016])]:
        s = s.dropna()
        X = np.ones((len(s), 1))
        r = sm.OLS(s.values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        rows.append({"시장": name, "구간": lab, "월 수": len(s), "차이 월 평균": s.mean(), "t(HAC 3개월)": float(r.tvalues[0]),
                     "차이 양수 달 비율": float((s > 0).mean())})
        print(name, lab, f"{s.mean():+.3%}", f"t {float(r.tvalues[0]):.2f}", len(s))
pd.DataFrame(rows).to_csv(A.OUT / "5_위약차이.csv", index=False, encoding="utf-8-sig")
