# -*- coding: utf-8 -*-
"""보완 3 추가: 미국은 3년 평균 ROIC가 2개 연도 이상 있어야 해서 2012-03 신호에 고를 종목이 없음(2012-04~2013-03 현금).
실제로 종목을 산 2013-04 이후만 다시 계산(기본·결합 점수·무작위 대조 비교 포함)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_lib as M  # noqa: E402

A = M.A
p = M.Out()
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()
R = pd.read_pickle(M.WORK / "ret3.pkl")
S = M.us_panel()
bk = M.us_books(S)
p("2012-03 신호 선택 종목 수: " + str(len(bk[min(bk)][1]["멍거"])) + ", 2013-03 신호: " + str(len(bk[sorted(bk)[1]][1]["멍거"])))
a = "2013-04-02"
sp_ = spr[a:]
for nm in ["rB", "rC"]:
    x = R[nm][a:]
    m = A.metrics(x, rf, sp_)
    m.update(A.ff_alpha(x, ff))
    p(f"{'기본' if nm == 'rB' else '결합 점수'} 2013-04~: " + A.fmt_row(m))
m = A.metrics(sp_, rf, sp_)
p("SPY 2013-04~: " + A.fmt_row(m))
rsp = A.adj("RSP").pct_change().dropna()[a:]
p("RSP 2013-04~: " + A.fmt_row(A.metrics(rsp, rf, sp_)))
# 무작위 대조(보완 1·2 저장분은 전체 기간 CAGR이라 같은 시작으로 다시: 무작위도 2012에는 종목이 있었으므로 2013-04~ 재계산)
rng = np.random.default_rng(20261126)
pool = {t: g.loc[g["p_mcap"] >= 50, "yf"].dropna().tolist() for t, g in S.groupby("t0") if t.month == 3}
sims = []
for k in range(300):
    bkr = {t0: (f, {"멍거": pd.Series(1.0, index=list(rng.choice(pool[t0], size=15, replace=False)))}, None) for t0, (f, b, h) in bk.items() if t0.year >= 2013}
    rr, _ = A.follow(bkr, "멍거", "filed")
    sims.append((1 + rr[a:]).prod() ** (252 / len(rr[a:])) - 1)
c = np.array(sims)
for nm in ["rB", "rC"]:
    x = R[nm][a:]
    v = (1 + x).prod() ** (252 / len(x)) - 1
    p(f"무작위 15종목 2013-04~(300번) 중앙 {np.median(c):.1%} — {'기본' if nm == 'rB' else '결합 점수'} {v:.1%} 백분위 {(c < v).mean():.0%}")
pd.DataFrame(dict(CAGR=c)).to_csv(M.RES / "3b_random_us_2013.csv", index=False, encoding="utf-8-sig")
p.save("3b_from2013_console.txt")
M.log("보완 3 추가(미국 2013-04 이후 재계산) → results/3b_from2013_console.txt")
