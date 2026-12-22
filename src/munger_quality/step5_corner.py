# -*- coding: utf-8 -*-
"""보고서용 보완 — '고ROIC이면서 싼' 묶음이 우연인지 확인.

4단계 3×3 묶음에서 미국 고ROIC·싼 칸만 눈에 띄게 높았다. 결과를 보고 찾은 칸이므로 새 전략으로 올리지 않고,
기간·교체 달·경계값·비용을 바꿔도 남는지와 6요인 알파만 본다.
실행(고친 자료): r2_mcapfix 폴더에서 python v2_run_mcapfix.py munger step5_corner.py
결과: results/v2_mcapfix/5_corner.csv, 5_corner_console.txt, work/v2_mcapfix/ret5.pkl
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_lib as M  # noqa: E402

A = M.A
p = M.Out()
spy = A.adj("SPY")
rf, ff = A.rf_daily(spy.index), A.ff6()
spr = spy.pct_change().dropna()
S = M.us_panel()
S = S[(S["p_mcap"] >= 50) & S["roic3"].notna() & S["ey"].notna()]
ROWS, RET = [], {}


def corner(month, cut, hi_q=True, cheap=True):
    out = {}
    for t, g in S[S["t0"].dt.month == month].groupby("t0"):
        if t < pd.Timestamp("2012-09-01"):
            continue
        g = g.set_index("yf")
        x, y = g["roic3"].rank(pct=True), g["ey"].rank(pct=True)
        k = (x > 1 - cut if hi_q else x <= cut) & (y > 1 - cut if cheap else y <= cut)
        out[t] = (spy.index[spy.index > t][0], {"멍거": pd.Series(1.0, index=g.index[k])}, None)
    return out


def rep(nm, r, rec, a, b=None):
    x = r[a:b]
    m = A.metrics(x, rf, spr)
    m.update(A.ff_alpha(x, ff))
    m["평균 종목"], m["회전율"] = rec["n"].mean(), rec["turnover"].iloc[1:].mean() / 2
    ROWS.append(dict(이름=nm, 시작=a, 끝=b or "", **m))
    p(f"  {nm:26s} 종목 {rec['n'].mean():4.1f} " + A.fmt_row(m))


for nm, hq, ch in [("고ROIC·쌈", True, True), ("고ROIC·비쌈", True, False), ("저ROIC·쌈", False, True), ("저ROIC·비쌈", False, False)]:
    r, rec = A.follow(corner(3, 1 / 3, hq, ch), "멍거", "filed")
    RET[nm] = r["2013-04-02":]
    rep(nm + " 전체", r, rec, "2013-04-02")
    rep(nm + " ~2018", r, rec, "2013-04-02", "2018-12-31")
    rep(nm + " 2019~", r, rec, "2019-01-01")
for c in (0.25, 0.4, 0.5):
    rep(f"고ROIC·쌈 경계 상위 {c:.0%}", *A.follow(corner(3, c), "멍거", "filed"), "2013-04-02")
for mth in (3, 6, 9, 12):
    rep(f"고ROIC·쌈 {mth}월 말 교체", *A.follow(corner(mth, 1 / 3), "멍거", "filed"), "2013-07-02")
Y = A.yearly({**RET, "SPY": spr["2013-04-02":]})
p(Y.map(lambda v: f"{v:+.1%}").to_string())
Y.to_csv(M.RES / "5_corner_yearly.csv", encoding="utf-8-sig")
pd.DataFrame(ROWS).to_csv(M.RES / "5_corner.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(RET, M.WORK / "ret5.pkl")
p.save("5_corner_console.txt")
