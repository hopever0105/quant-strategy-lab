# -*- coding: utf-8 -*-
"""가짜 데이터로 하는 점검. python tests.py 로 돌린다. 실제 돈·주문·DB와 무관.

1. 엔진 정답 맞추기: 두 종목, 손으로 계산한 값과 같아야 함(비용·비중 흐름·상장폐지)
2. 시장 지수 = 같은 비중을 엔진에 넣고 비용 0으로 돌린 것과 같아야 함
3. 미래정보 검사: 신호 계산을 t일까지 자른 데이터로 다시 해도 t일 값이 같아야 함
4. 효과를 심은 가짜 시장: v0 가 동일가중을 이겨야 함
5. 효과 0 가짜 시장 여러 개: v0 가 동일가중을 꾸준히 이기면 안 됨(이기면 어딘가 미래정보)
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
import config as C          # noqa: E402
import data                 # noqa: E402
import engine               # noqa: E402
import signals as SG        # noqa: E402
import strategies as ST     # noqa: E402

OK = []


def ok(name, cond, detail=""):
    OK.append((name, bool(cond)))
    print(("통과 " if cond else "실패 ") + name + (f"  ({detail})" if detail else ""))


def t_engine():
    idx = pd.bdate_range("2020-01-01", periods=6)
    c = pd.DataFrame({"A": [100, 110, 121, 121, 133.1, 133.1],
                      "B": [100, 90, 90, np.nan, np.nan, np.nan]}, index=idx)   # B 는 3일째 이후 상장폐지
    dec = {idx[0]: pd.Series({"A": 0.5, "B": 0.5}), idx[2]: pd.Series({"A": 1.0})}
    res = engine.simulate(c, dec, cost=0.01)
    nav = 1 - 0.01 * 1.0                          # 첫날 매수: 회전 1.0
    nav *= 1 + 0.5 * 0.10 + 0.5 * (-0.10)        # 2일째: 0
    wa, wb = 0.5 * 1.1, 0.5 * 0.9                 # 흘러간 비중(합 1)
    nav *= 1 + wa * 0.10 + wb * 0                 # 3일째
    wa, wb = wa * 1.1 / (1 + wa * 0.1), wb / (1 + wa * 0.1)
    nav *= 1 - 0.01 * (abs(1 - wa) + wb)          # 3일째 종가 리밸런싱
    nav *= 1.0 * 1.0 * 1.1 * 1.0                  # 4~6일
    ok("엔진 손계산", abs(res["nav"].iloc[-1] - nav) < 1e-12, f"{res['nav'].iloc[-1]:.6f} vs {nav:.6f}")


def t_market_index(ctx):
    m = ctx.market_index().loc[ctx.dates[0]:]
    dec = {}
    for dt in ctx.dates:
        u = ctx.S["universe"].loc[dt]
        mc = ctx.S["mcap"].loc[dt].where(u)
        dec[dt] = (mc / mc.sum()).dropna()
    nav = engine.simulate(ctx.p.c, dec, cost=0.0)["nav"]
    diff = float((m / m.iloc[0] - nav).abs().max())
    ok("시장 지수 = 엔진 매수후보유", diff < 1e-9, f"최대 차이 {diff:.2e}")


def t_lookahead(p, ctx):
    dt = ctx.dates[len(ctx.dates) // 2]
    cut = data.Panel(p.c.loc[:dt], p.h.loc[:dt], p.l.loc[:dt], p.amt.loc[:dt], p.mcap.loc[:dt], "cut")
    S2 = SG.compute(cut, pd.DatetimeIndex([dt]))
    same = True
    for k in ("universe", 1, 2, 3, 26):
        a, b = ctx.S[k].loc[dt], S2[k].loc[dt]
        if k == "universe":
            same &= bool((a == b).all())
        else:
            same &= bool(np.allclose(a.fillna(-9), b.fillna(-9)))
    ok("미래정보: 자른 데이터로 다시 계산해도 같음", same, str(dt.date()))
    # 리밸런싱 날짜 자체가 미래 휴장일을 쓰지 않는지(그 주 마지막 거래일)
    ds = ctx.dates
    ok("리밸런싱일은 모두 실제 거래일", bool(ds.isin(p.c.index).all()))


def excess(ctx, v="v0"):
    a = ST.run(ctx, v)["nav"]
    b = ST.run(ctx, "ew")["nav"]
    yrs = (a.index[-1] - a.index[0]).days / 365.25
    return (a.iloc[-1] ** (1 / yrs)) - (b.iloc[-1] ** (1 / yrs))


def main():
    t_engine()
    p = data.make_synthetic(n=400, seed=1)
    print(p.check())
    ctx = ST.Context(p)
    t_market_index(ctx)
    t_lookahead(p, ctx)
    ex = excess(ctx)
    ok("효과 심은 시장에서 v0 > 동일가중", ex > 0.01, f"연 {ex:+.2%}")
    nulls = []
    for s in range(5):
        q = data.make_synthetic(n=300, seed=100 + s, vol_effect=0.0, turn_effect=0.0)
        nulls.append(excess(ST.Context(q)))
    m = float(np.mean(nulls))
    ok("효과 0 시장 5개에서 v0 초과수익 평균이 0 근처(±2%p)", abs(m) < 0.02,
       "연 " + ", ".join(f"{x:+.2%}" for x in nulls))
    bad = [n for n, c in OK if not c]
    print("\n전부 통과" if not bad else f"\n실패 {len(bad)}개: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
