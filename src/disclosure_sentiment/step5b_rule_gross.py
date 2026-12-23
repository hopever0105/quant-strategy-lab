# -*- coding: utf-8 -*-
"""참고: 단순 공시 규칙의 비용 전 수익·회전율(판정 아님, 시도 수에 안 셈). 출력 results/5b_단순규칙.csv"""
import sys
import numpy as np, pandas as pd
import ds_lib as S
sys.stdout.reconfigure(encoding="utf-8")
mk = S.mkt(); df = S.frame()
Rr = mk["R"].astype("float64").fillna(0.0)
ew = S.ew_ret(pd.Timestamp("2017-01-01"))
rows = []
for nm, every in [("매주", 1), ("4주마다(직전 21거래일 좋은 공시)", 4)]:
    W = {}
    ds = sorted(df.loc[df["d"] >= "2017-01-01", "d"].unique())[::every]
    col = "pos5" if every == 1 else "pos21"
    for d in ds:
        g = df[df["d"] == d]
        c = g.loc[(g[col] > 0) & (g["neg21"] == 0), "code"]
        if len(c) >= 5:
            W[d] = pd.Series(1.0 / len(c), index=c.values)
    res = S.E.backtest(Rr, mk["rf"], W, cost=mk["cost"], end=Rr.index[-1])
    for k in ["ret", "gross"]:
        r = res[k][res[k].index >= "2017-01-01"]
        al, t = S.L.alpha_vs(r, ew.reindex(r.index).fillna(0), mk["rf"])
        rows.append({"규칙": nm, "수익": "비용 뒤" if k == "ret" else "비용 전", "연수익": (1 + r).prod() ** (252 / len(r)) - 1,
                     "샤프": S.sharpe(r), "동일가중 대비 알파": al, "t": t, "연 회전율(편도)": res["turn"].mean() * 52 / every,
                     "평균 종목": np.mean([len(v) for v in W.values()])})
        print(rows[-1])
pd.DataFrame(rows).to_csv(S.OUT / "5b_단순규칙.csv", index=False, encoding="utf-8-sig")
