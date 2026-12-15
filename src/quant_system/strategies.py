# -*- coding: utf-8 -*-
"""v0 · v1 · v2 종목 고르기와 비중.

v0  장부에서 살아남은 신호 4개(#1 회전율, #2 60일 변동성, #3 200일선 위치, #26 구름 상단/40주선)로
    나쁜 쪽 20%를 각각 빼고, 남은 종목 동일가중. 4주마다 리밸런싱. 항상 100% 주식.
v1  v0 + ① 시장 국면: 시총가중 유니버스 지수가 200일선 아래면 주식 50%  ② 보유 버퍼: 이미 든 종목은
    나쁜 쪽 10%에 들 때만 판다(회전율 줄이기, 장부 4장 6번)  ③ 모의 장부·주문표(paper.py)
v2  v1 + ① 변동성 목표 15%(최근 60일 기준, 리밸런싱 때만 조정) ② 낙폭 브레이크(고점 −20%면 다음 날부터
    절반, 장부 가치가 100일 평균 위로 오면 다음 리밸런싱에 해제) ③ 검증·감시(checks.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
import engine
import signals as SG
from data import Panel, rebalance_dates


class Context:
    """한 번 계산한 신호·날짜를 v0~v2 가 같이 쓴다."""

    def __init__(self, p: Panel, first: str | None = None, hold_weeks: int = C.HOLD_WEEKS):
        self.p = p
        dates = rebalance_dates(p.c.index, hold_weeks)
        first = pd.Timestamp(first or (p.c.index[0] + pd.Timedelta(days=int(365.25 * 1.6))))
        self.dates = dates[dates >= first]
        self.S = SG.compute(p, self.dates)
        self.R = engine.daily_returns(p.c)
        self._mkt = None

    def eligible(self, dt) -> pd.Series:
        return self.S["universe"].loc[dt] & SG.required_ok(self.S, dt)

    def bad(self, dt, elig: pd.Series, cut: float) -> pd.Series:
        b = pd.Series(False, index=elig.index)
        for num, _name, side in C.SIGNALS:
            v = self.S[num].loc[dt].where(elig)
            b |= SG.bad_mask(v, side, cut)
        return b & elig

    # 시총가중 유니버스 지수(시장 국면 판단용). 리밸런싱 날 시총 비중으로 다음 기간 고정.
    def market_index(self) -> pd.Series:
        if self._mkt is not None:
            return self._mkt
        idx = self.R.index
        out = pd.Series(np.nan, index=idx)
        ds = list(self.dates)
        level = 1.0
        for i, dt in enumerate(ds):
            u = self.S["universe"].loc[dt]
            m = self.S["mcap"].loc[dt].where(u)
            if m.notna().sum() < 5:     # 시총이 없으면 동일가중으로 대신
                m = u.astype(float).where(u)
            wts = (m / m.sum()).fillna(0)
            end = ds[i + 1] if i + 1 < len(ds) else idx[-1]
            seg = self.R.loc[(idx > dt) & (idx <= end)]
            # 기간 안 매수 후 보유(비중이 흘러감)
            grow = (1 + seg).cumprod()
            path = grow.mul(wts, axis=1).sum(axis=1)
            out.loc[dt] = level
            out.loc[seg.index] = level * path.values
            level = level * (path.iloc[-1] if len(path) else 1.0)
        self._mkt = out.ffill()
        return self._mkt


def ew(sel: pd.Series, exposure: float = 1.0) -> pd.Series:
    names = sel[sel].index
    if len(names) == 0:
        return pd.Series(dtype=float)
    return pd.Series(exposure / len(names), index=names)


# ---------------------------------------------------------------- 비교 기준
def universe_ew(ctx: Context) -> dict:
    return {dt: ew(ctx.eligible(dt)) for dt in ctx.dates}


# ---------------------------------------------------------------- v0
def v0(ctx: Context) -> dict:
    out = {}
    for dt in ctx.dates:
        el = ctx.eligible(dt)
        out[dt] = ew(el & ~ctx.bad(dt, el, C.CUT))
    return out


# ---------------------------------------------------------------- v1
def regime_exposure(ctx: Context, dt) -> float:
    m = ctx.market_index()
    ma = m.rolling(C.V1["regime_ma"], min_periods=C.V1["regime_ma"]).mean()
    if pd.isna(ma.loc[dt]):
        return 1.0
    return 1.0 if m.loc[dt] >= ma.loc[dt] else C.V1["regime_exposure"]


def v1_select(ctx: Context) -> dict:
    """버퍼 적용한 종목 집합(비중 1 기준)."""
    out, held = {}, set()
    for dt in ctx.dates:
        el = ctx.eligible(dt)
        new = el & ~ctx.bad(dt, el, C.CUT)
        keep = el & ~ctx.bad(dt, el, C.V1["keep_cut"]) & el.index.isin(list(held))
        sel = new | keep
        out[dt] = sel
        held = set(sel[sel].index)
    return out


def v1(ctx: Context) -> dict:
    sel = v1_select(ctx)
    return {dt: ew(s, regime_exposure(ctx, dt)) for dt, s in sel.items()}


# ---------------------------------------------------------------- v2
def vol_estimate(ctx: Context, dt, names) -> float:
    lb = C.V2["vol_lookback"]
    seg = ctx.R.loc[:dt].iloc[-lb:][list(names)]
    pr = seg.mean(axis=1)
    return float(pr.std() * np.sqrt(252)) if len(pr) > 20 else np.nan


def v2_plan(ctx: Context) -> dict:
    sel = v1_select(ctx)
    out = {}
    for dt, s in sel.items():
        names = s[s].index
        if len(names) == 0:
            out[dt] = pd.Series(dtype=float)
            continue
        est = vol_estimate(ctx, dt, names)
        k = C.V2["max_exposure"] if not est or np.isnan(est) else min(C.V2["max_exposure"], C.V2["vol_target"] / est)
        out[dt] = ew(s, min(regime_exposure(ctx, dt), k))
    return out


class DrawdownBrake:
    """on_close 훅. 고점 대비 dd_brake 이상 빠지면 그날 종가에 비중을 dd_exposure 배로 줄이고,
    장부 가치가 dd_release_ma 일 평균 위로 올라오면 다음 리밸런싱부터 원래대로. 해제할 때 고점을 다시 잡는다."""

    def __init__(self):
        self.peak = 1.0
        self.on = False
        self.hist = []
        self.events = []

    def __call__(self, dt, nav, cur_w: pd.Series, planned: pd.Series | None):
        self.hist.append(nav)
        self.peak = max(self.peak, nav)
        k = C.V2["dd_exposure"]
        if not self.on and nav / self.peak - 1 <= -C.V2["dd_brake"]:
            self.on = True
            self.events.append((dt, "브레이크 켬", nav / self.peak - 1))
            base = planned if planned is not None else cur_w
            return base * k
        if self.on and planned is not None:
            ma_n = C.V2["dd_release_ma"]
            if len(self.hist) >= ma_n and nav > np.mean(self.hist[-ma_n:]):
                self.on = False
                self.peak = nav
                self.events.append((dt, "브레이크 끔", 0.0))
                return planned
            return planned * k
        return None


def run(ctx: Context, version: str, cost: float = C.COST_ONE_WAY) -> dict:
    if version == "ew":
        res = engine.simulate(ctx.p.c, universe_ew(ctx), cost)
    elif version == "v0":
        res = engine.simulate(ctx.p.c, v0(ctx), cost)
    elif version == "v1":
        res = engine.simulate(ctx.p.c, v1(ctx), cost)
    elif version == "v2":
        brake = DrawdownBrake()
        res = engine.simulate(ctx.p.c, v2_plan(ctx), cost, cash_rate=C.V2["cash_rate"], on_close=brake)
        res["brake_events"] = brake.events
    elif version == "mkt":
        m = ctx.market_index().loc[ctx.dates[0]:]
        return {"nav": m / m.iloc[0], "turnover": pd.Series(dtype=float)}
    else:
        raise ValueError(version)
    return res
