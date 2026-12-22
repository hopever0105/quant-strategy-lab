# -*- coding: utf-8 -*-
"""섞기·잔차: python combo.py  → work/pred_<태그>_<시장>.pkl (pv = 예측 변동성 순위)
ens_lh = LSTM·HAR 예측 순위 평균 / ens_l60 = LSTM·60일 변동성 순위 평균 /
res60 = 날짜별 LSTM 예측 순위를 60일 변동성 순위에 회귀한 잔차(LSTM 이 과거 변동성보다 더 아는 부분) — 이 잔차가 낮은 쪽(= 과거보다 덜 움직일 것)을 사면 수익이 나는지"""
import sys

import numpy as np
import pandas as pd

import vl_lib as V

sys.stdout.reconfigure(encoding="utf-8")
for name in ["KR", "US"]:
    meta = pd.read_pickle(V.C.WORK / f"meta_{name}_20.pkl")
    mk = V.C.market(name)
    tg = V.targets(mk, meta, name)
    b = pd.read_pickle(V.WORK / f"pred_base_{name}.pkl")
    h = pd.read_pickle(V.WORK / f"pred_har_{name}.pkl")[["d", "code", "pv"]].rename(columns={"pv": "h"})
    m = b.merge(h, on=["d", "code"]).merge(tg[["d", "code", "hv60"]], on=["d", "code"], how="left")
    rk = lambda s: s.groupby(m["d"]).rank(pct=True)  # noqa: E731
    o = m.copy()
    o["pv"] = rk(m["pv"]) + rk(m["h"])
    pd.to_pickle(o.drop(columns=["h", "hv60"]), V.WORK / f"pred_ens_lh_{name}.pkl")
    o = m.copy()
    o["pv"] = rk(m["pv"]) + rk(m["hv60"])
    pd.to_pickle(o.drop(columns=["h", "hv60"]), V.WORK / f"pred_ens_l60_{name}.pkl")
    y, x = rk(m["pv"]), rk(m["hv60"])
    res = pd.Series(np.nan, index=m.index)
    for _, ix in m.groupby("d").groups.items():
        yy, xx = y.loc[ix].values, x.loc[ix].values
        ok = np.isfinite(yy) & np.isfinite(xx)
        if ok.sum() < 30:
            continue
        bb = np.polyfit(xx[ok], yy[ok], 1)
        r = np.full(len(ix), np.nan)
        r[ok] = yy[ok] - np.polyval(bb, xx[ok])
        res.loc[ix] = r
    o = m.copy()
    o["pv"] = res
    pd.to_pickle(o.drop(columns=["h", "hv60"]).dropna(subset=["pv"]), V.WORK / f"pred_res60_{name}.pkl")
    V.p(f"  {name} 저장 ens_lh·ens_l60·res60")
