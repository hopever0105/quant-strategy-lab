# -*- coding: utf-8 -*-
"""일별 모의 운용 엔진.

규칙(장부 6장 15·19번):
- t일 종가로 정한 비중 w[t] 는 t일 종가에 체결된 것으로 보고, 수익은 t+1일부터: r_p[t+1] = Σ w[t]·r[t+1]
- 비용 = 편도 비용 × Σ|새 비중 − 그날 흘러간 비중|, 체결한 날 장부 가치에서 바로 뺀다(다음 날 수익에 섞지 않음)
- 상장폐지 종목은 마지막 가격 이후 수익 0(그 가격에 현금화한 것과 같음)
- 비중 합이 1보다 작으면 나머지는 현금(cash_rate)
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def daily_returns(c: pd.DataFrame) -> pd.DataFrame:
    cf = c.ffill()
    return cf.pct_change(fill_method=None).fillna(0.0)


def simulate(c: pd.DataFrame, decisions: dict, cost: float, cash_rate: float = 0.0,
             on_close: Callable | None = None, start=None) -> dict:
    """decisions: {거래일: pd.Series(종목→목표비중)}. on_close(t, nav_series_so_far, cur_w: Series, planned: Series|None)
    가 Series 를 돌려주면 그날 종가에 그 비중으로 바꾼다(v2 낙폭 브레이크용)."""
    R = daily_returns(c)
    idx = R.index
    if start is None:
        start = min(decisions)
    t0 = idx.get_indexer([pd.Timestamp(start)])[0]
    assert t0 >= 0, "start 가 거래일이 아님"
    cols = R.columns
    pos = {k: i for i, k in enumerate(cols)}
    Rv = R.values
    w = np.zeros(len(cols))
    nav = 1.0
    navs, turns, gross = [], {}, []
    contrib = np.zeros(len(cols))
    cash_d = (1 + cash_rate) ** (1 / 252) - 1
    held_log = {}
    for t in range(t0, len(idx)):
        dt = idx[t]
        if t > t0:
            r = Rv[t]
            port_r = float(w @ r) + (1 - w.sum()) * cash_d
            contrib += w * r
            nav *= 1 + port_r
            denom = 1 + port_r
            w = w * (1 + r) / denom if denom > 0 else w * 0
        target = None
        if dt in decisions:
            target = np.zeros(len(cols))
            s = decisions[dt]
            for k, v in s.items():
                target[pos[k]] = v
        if on_close is not None:
            alt = on_close(dt, nav, pd.Series(w, index=cols), None if target is None else pd.Series(target, index=cols))
            if alt is not None:
                target = alt.reindex(cols).fillna(0).values
        if target is not None:
            tr = float(np.abs(target - w).sum())
            nav *= 1 - cost * tr
            turns[dt] = tr
            w = target
            held_log[dt] = int((w > 0).sum())
        navs.append(nav)
        gross.append(w.sum())
    nav_s = pd.Series(navs, index=idx[t0:], name="nav")
    return {"nav": nav_s, "turnover": pd.Series(turns), "gross": pd.Series(gross, index=idx[t0:]),
            "contrib": pd.Series(contrib, index=cols), "n_held": pd.Series(held_log)}


def stats(nav: pd.Series, turnover: pd.Series | None = None) -> dict:
    r = nav.pct_change().dropna()
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = nav.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    vol = r.std() * np.sqrt(252)
    out = {"연수익률": cagr, "변동성": vol, "샤프(현금 0)": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
           "최대낙폭": float((nav / nav.cummax() - 1).min()), "기간(년)": yrs}
    if turnover is not None and len(turnover):
        out["연 회전율(편도 합)"] = turnover.sum() / yrs / 2
    return out


def yearly(nav: pd.Series) -> pd.Series:
    y = nav.resample("YE").last()
    first = nav.iloc[0]
    return y.pct_change().fillna(y.iloc[0] / first - 1)
