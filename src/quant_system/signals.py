# -*- coding: utf-8 -*-
"""장부 1장 신호를 '그날 종가까지 아는 값'만으로 계산한다. 결과는 리밸런싱 날짜 × 종목.

#1  회전율        = 최근 20거래일 평균 거래대금 ÷ 시가총액            (높을수록 나쁨)
#2  60일 변동성   = 최근 60거래일 일간 수익률 표준편차 × √252         (높을수록 나쁨)
#3  200일선 위치  = 종가 ÷ 최근 200일 평균 − 1                       (낮을수록 나쁨)
#26 구름 상단/40주선 = 주봉 구름 상단(26주 전에 계산한 선행스팬 1·2 중 큰 값) ÷ 40주 이동평균 (높을수록 나쁨)
유니버스 = 그날 종가가 있고, 주간 거래대금 52주 평균(최근 4주 제외) ≥ 50억 원
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from data import Panel


def weekly(p: Panel):
    c = p.c.resample("W-FRI").last()
    h = p.h.resample("W-FRI").max()
    l = p.l.resample("W-FRI").min()
    a = p.amt.resample("W-FRI").sum(min_count=1)
    has = p.c.notna().resample("W-FRI").sum() > 0
    live = has.any(axis=1)                      # 시장 전체 휴장 주는 행을 뺀다(장부 6장 14번)
    return c.where(has)[live], h.where(has)[live], l.where(has)[live], a.where(has)[live]


def _to_week_key(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """리밸런싱 날짜(실제 거래일)를 그 주 금요일 라벨로."""
    return pd.DatetimeIndex(dates.to_period("W-FRI").end_time.normalize())


def compute(p: Panel, dates: pd.DatetimeIndex) -> dict:
    """반환: {'universe': bool 표, 1: 표, 2: 표, 3: 표, 26: 표, 'mcap': 표}"""
    c = p.c
    cf = c.ffill()
    r = cf.pct_change(fill_method=None).where(c.notna())
    alive = c.notna()

    amt20 = p.amt.rolling(20, min_periods=15).mean()
    vol60 = r.rolling(60, min_periods=50).std() * np.sqrt(252)
    ma200 = c.rolling(200, min_periods=180).mean()
    pos200 = c / ma200 - 1

    wc, wh, wl, wa = weekly(p)
    mid = lambda n: (wh.rolling(n, min_periods=n).max() + wl.rolling(n, min_periods=n).min()) / 2
    ten, kij, sb = mid(9), mid(26), mid(52)
    top = np.maximum(((ten + kij) / 2).shift(26), sb.shift(26))
    ma40 = wc.rolling(40, min_periods=40).mean()
    cloud = top / ma40
    liq_w = wa.rolling(52, min_periods=26).mean().shift(4)      # 최근 4주 제외(장부 6장 16번)

    wk = _to_week_key(dates)
    cloud_d = cloud.reindex(wk); cloud_d.index = dates
    liq_d = liq_w.reindex(wk); liq_d.index = dates

    mcap = p.mcap.reindex(dates).reindex(columns=c.columns)
    if mcap.notna().sum().sum() == 0:      # 시가총액이 비면 회전율 신호는 쓰지 않음
        turn = pd.DataFrame(np.nan, index=dates, columns=c.columns)
    else:
        turn = amt20.reindex(dates) / mcap

    uni = alive.reindex(dates) & (liq_d >= C.LIQ_MIN_WEEKLY_AMT)
    return {"universe": uni.fillna(False), 1: turn, 2: vol60.reindex(dates), 3: pos200.reindex(dates),
            26: cloud_d, "mcap": mcap}


def bad_mask(values: pd.Series, side: str, cut: float) -> pd.Series:
    """유니버스 안 순위로 나쁜 쪽 cut 비율이면 True. 값이 없으면 False(그 신호로는 빼지 않음)."""
    q = values.rank(pct=True)
    if side == "high":
        m = q > 1 - cut
    else:
        m = q <= cut
    return m.fillna(False)


def required_ok(S: dict, dt) -> pd.Series:
    """#2·#3(200일 이력)은 꼭 있어야 함. #1·#26은 없으면 그 신호로만 빼지 않음."""
    return S[2].loc[dt].notna() & S[3].loc[dt].notna()
