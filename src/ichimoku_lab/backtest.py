# -*- coding: utf-8 -*-
"""백테스트 엔진·성과 지표

- 포지션 w_t(그 봉 종가에 결정) → 다음 봉 수익: w_t × 지수 수익 + (1 − w_t) × 현금 수익 − 비용 × |w_t − w_{t−1}|
- 현금 수익: 그 나라 3개월 금리(연 %) / 봉 수(주 52, 일 252)
- 지수는 배당 미포함 가격지수 → 보유 전략과 일목 전략 모두 같은 조건이라 비교는 공정, 절대 수익은 배당만큼 낮게 나옴
"""
import numpy as np
import pandas as pd

PER = {"W": 52, "D": 252}


def run(pos, r_idx, r_cash, cost=0.001):
    w = pos.reindex(r_idx.index).fillna(0.0)
    wl = w.shift(1).fillna(0.0)  # 지난 봉 종가에 정한 비중
    turn = (wl - wl.shift(1).fillna(0.0)).abs()  # 비중이 바뀐 봉에 비용
    r = wl * r_idx + (1 - wl) * r_cash - cost * turn
    return r, wl, turn


def nw_t(y, x=None, lag=4):
    """Newey-West t값: x 없으면 평균의 t, 있으면 y = a + b x 의 a(알파) t"""
    y = np.asarray(y, float)
    if x is None:
        X = np.ones((len(y), 1))
    else:
        X = np.column_stack([np.ones(len(y)), np.asarray(x, float)])
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], X[ok]
    n = len(y)
    if n < 30:
        return np.nan
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for L in range(1, lag + 1):
        g = u[L:].T @ u[:-L]
        S += (1 - L / (lag + 1)) * (g + g.T)
    V = XtX_inv @ S @ XtX_inv
    return b[0] / np.sqrt(V[0, 0])


def metrics(r, r_cash, wl=None, turn=None, per=52, bench=None):
    r = r.dropna()
    if len(r) < per:
        return {}
    rc = r_cash.reindex(r.index).fillna(0)
    yrs = len(r) / per
    eq = (1 + r).cumprod()
    ex = r - rc
    m = {"시작": r.index[0].date(), "끝": r.index[-1].date(), "연수익률": eq.iloc[-1] ** (1 / yrs) - 1,
         "변동성": r.std() * np.sqrt(per), "샤프": ex.mean() / ex.std() * np.sqrt(per) if ex.std() > 0 else np.nan,
         "최대낙폭": (eq / eq.cummax() - 1).min()}
    if wl is not None:
        w = wl.reindex(r.index)
        m["투자비중"] = w.mean()
        m["매매(연)"] = ((w.diff().abs() > 1e-9).sum()) / yrs
        m["회전율(연)"] = turn.reindex(r.index).sum() / yrs if turn is not None else np.nan
    if bench is not None:
        bx = (bench - rc).reindex(r.index)
        m["알파t(보유 대비)"] = nw_t(ex.values, bx.values, lag=4 if per == 52 else 10)
    yr = (1 + r).groupby(r.index.year).prod() - 1
    m["_연도별"] = yr
    return m


def random_shift_pct(pos, r_idx, r_cash, cost, per, n=300, seed=0):
    """같은 투자비중·매매 횟수를 유지한 채 포지션을 무작위로 시간 이동(원형)했을 때 대비 샤프 백분위"""
    w = pos.reindex(r_idx.index).fillna(0.0)
    real = metrics(run(w, r_idx, r_cash, cost)[0], r_cash, per=per).get("샤프", np.nan)
    rng = np.random.default_rng(seed)
    vals = w.values
    m = len(vals)
    sh = []
    for _ in range(n):
        k = rng.integers(per, m - per)
        ws = pd.Series(np.roll(vals, k), index=w.index)
        sh.append(metrics(run(ws, r_idx, r_cash, cost)[0], r_cash, per=per).get("샤프", np.nan))
    sh = np.array(sh)
    return float((sh < real).mean() * 100)
