# -*- coding: utf-8 -*-
"""공용 계산: 3배 합성, 이벤트 이후 수익·추가 하락, 아무 날 매수 분포.

- 가격은 배당 없는 지수(^GSPC, ^NDX). 신호는 그날 종가로 확정 → 다음 거래일 종가에 진입(entry_lag=1).
- 3배 합성 일수익 = 3 × 지수 일수익 − 연 0.95% / 252 − 2 × DFF(전날, 연%) / 100 / 252
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data  # noqa: E402

FEE3 = 0.0095
H = {"3개월": 63, "6개월": 126, "12개월": 252}


def lev3(px, dff):
    r = px.pct_change()
    cost = FEE3 / 252 + 2 * dff.shift(1) / 100 / 252
    r3 = 3 * r - cost
    return (1 + r3.fillna(0)).cumprod() * px.iloc[0]


def first_reach(fg, low=10, rearm=25):
    """rearm 위에 있다가 처음 low 아래로 내려간 날 목록 (같은 하락 구간 안 반복은 무시)."""
    ev, armed = [], False
    for d, v in fg.dropna().items():
        if v > rearm:
            armed = True
        elif v < low and armed:
            ev.append(d)
            armed = False
    return pd.DatetimeIndex(ev)


def event_table(dates, px, px3, entry_lag=1, look=126):
    """신호일 → 다음 거래일 종가 진입. 이후 look일 안 최저(추가 하락), 3·6·12개월 수익."""
    idx = px.index
    rows = []
    for d in dates:
        i = idx.get_loc(d) + entry_lag
        if i >= len(idx):
            continue
        e, e3 = px.iloc[i], px3.iloc[i]
        w = px.iloc[i:i + look + 1]
        w3 = px3.iloc[i:i + look + 1]
        row = {"신호일": d.date(), "진입일": idx[i].date(), "진입가": round(e, 2),
               "6개월 내 최저일": w.idxmin().date(),
               "추가하락_1배": w.min() / e - 1, "추가하락_3배": w3.min() / e3 - 1,
               "완전한 6개월": len(w) == look + 1}
        # 바닥: 진입 후 6개월 안에 진입가보다 낮은 종가가 한 번도 없음
        row["바닥"] = bool(w.iloc[1:].min() >= e) if len(w) > 1 else np.nan
        for k, n in H.items():
            j = i + n
            row[k] = px.iloc[j] / e - 1 if j < len(idx) else np.nan
            row[k + "_3배"] = px3.iloc[j] / e3 - 1 if j < len(idx) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def any_day(px, px3, start="2007-01-01", look=126):
    """아무 날 매수(같은 기간 모든 거래일) 분포"""
    p = px.loc[start:]
    p3 = px3.loc[start:]
    out = {}
    for k, n in H.items():
        out[k] = (p.shift(-n) / p - 1).dropna()
        out[k + "_3배"] = (p3.shift(-n) / p3 - 1).dropna()
    mn = p[::-1].rolling(look + 1, min_periods=look + 1).min()[::-1]
    mn3 = p3[::-1].rolling(look + 1, min_periods=look + 1).min()[::-1]
    out["추가하락_1배"] = (mn / p - 1).dropna()
    out["추가하락_3배"] = (mn3 / p3 - 1).dropna()
    return out


def summarize(ev, base, cols):
    rows = []
    for c in cols:
        x = ev[c].dropna()
        b = base[c]
        rows.append({"항목": c, "이벤트 수": len(x), "이벤트 중간값": x.median(), "이벤트 평균": x.mean(),
                     "이벤트 상승 비율": (x > 0).mean() if not c.startswith("추가") else np.nan,
                     "아무 날 중간값": b.median(), "아무 날 평균": b.mean(),
                     "아무 날 상승 비율": (b > 0).mean() if not c.startswith("추가") else np.nan,
                     "중간값 백분위(아무 날 안)": (b < x.median()).mean() * 100 if len(x) else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 타이밍 전략 백테스트
COST = 0.0005   # 편도 0.05%


def backtest(pos_signal, asset_ret, cash_rate, cost=COST):
    """pos_signal: 그날 종가로 정한 주식 비중(0~1). 다음 날부터 적용(shift 1).
    asset_ret: 일수익, cash_rate: 연 % (DFF). 반환: 일수익, 실제 비중"""
    pos = pos_signal.shift(1).fillna(0)
    cash = cash_rate.shift(1).fillna(0) / 100 / 252
    turn = pos.diff().abs().fillna(pos.abs())
    r = pos * asset_ret.fillna(0) + (1 - pos) * cash - turn * cost
    return r, pos


def metrics(r, bench=None, cash_rate=None, pos=None):
    r = r.dropna()
    n = len(r)
    eq = (1 + r).cumprod()
    yrs = n / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    rf = (cash_rate.shift(1).reindex(r.index).fillna(0) / 100 / 252) if cash_rate is not None else 0
    ex = r - rf
    sharpe = ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    out = {"CAGR": cagr, "변동성": vol, "샤프": sharpe, "MDD": mdd, "최종배수": eq.iloc[-1]}
    if pos is not None:
        p = pos.reindex(r.index)
        out["주식 비중 평균"] = p.mean()
        out["연 회전율"] = p.diff().abs().sum() / yrs
        out["거래 수"] = int((p.diff().abs() > 0).sum())
    if bench is not None:
        b = bench.reindex(r.index).fillna(0) - (rf if cash_rate is not None else 0)
        X = np.column_stack([np.ones(n), b.values])
        beta, *_ = np.linalg.lstsq(X, ex.values, rcond=None)
        res = ex.values - X @ beta
        s2 = res.var(ddof=2)
        cov = s2 * np.linalg.inv(X.T @ X)
        out["연 알파"] = beta[0] * 252
        out["알파 t값"] = beta[0] / np.sqrt(cov[0, 0])
        out["베타"] = beta[1]
    return out


def yearly(rets: dict):
    return pd.DataFrame({k: (1 + v.dropna()).groupby(v.dropna().index.year).prod() - 1 for k, v in rets.items()})
