# -*- coding: utf-8 -*-
"""듀얼 모멘텀 - 신호·백테스트·성과지표 (시장 공통)

신호 (리밸런싱일 t 의 종가까지 아는 값만)
- 12-1 모멘텀 = P(t-21거래일) / P(t-252거래일) - 1     (최근 1개월은 단기 반전 때문에 뺌)
- 유니버스   = t 에 거래되고, 252거래일 전 가격이 있고, 60일 평균 거래대금 상위 N
- 상대 모멘텀 = 유니버스 안 12-1 모멘텀 상위 q
- 절대 모멘텀(종목) = 그 종목 12-1 모멘텀 > 같은 기간 무위험 누적 수익  → 못 넘으면 그 자리는 현금
- 절대 모멘텀(시장) = 지수 12개월 수익 > 무위험 12개월 누적  → 못 넘으면 전부 현금

백테스트
- t 종가에 목표 비중으로 맞추고 다음 리밸런싱일 종가까지 보유(기간 중 비중은 가격 따라 흘러감, 매일 다시 맞추지 않음)
- 현금은 무위험 금리를 받음
- 비용 = 리밸런싱 때 사고판 금액(|목표 비중 − 흘러간 비중| 합) × 편도 비용률, 다음 날 수익에서 뺌
- 보유 중 상장폐지: 마지막 가격 이후 수익 0(현금으로 남은 것과 같음). 정리매매 하락은 그대로 반영됨
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm


# ---------------------------------------------------------------- 신호
def momentum(cf, lookback=252, skip=21):
    return cf.shift(skip) / cf.shift(lookback) - 1


def universe(c, amt, dates, top_n, lookback=252, exclude=None, extra=None, size=None, min_adv=0.0):
    """리밸런싱일별 유니버스 (dict: date -> Index).
    size 가 없으면 60일 평균 거래대금 상위 top_n, 있으면(리밸런싱일×종목 시가총액) 시가총액 상위 top_n.
    extra: 날짜×종목 bool(추가 조건, 예: 주가 ≥ $5), min_adv: 60일 평균 거래대금 하한"""
    cf = c.ffill()
    adv = amt.rolling(60, min_periods=40).mean()
    hist = cf.shift(lookback).notna()
    out = {}
    for t in dates:
        ok = c.loc[t].notna() & hist.loc[t] & (adv.loc[t] > min_adv)
        if exclude is not None:
            ok &= ~ok.index.isin(exclude)
        if extra is not None:
            ok &= extra.loc[t].reindex(ok.index).fillna(False).astype(bool)
        if size is None:
            a = adv.loc[t][ok]
        else:
            a = size.loc[t].reindex(ok.index)[ok].dropna()
        out[t] = a.nlargest(top_n).index if top_n else a.index
    return out


def rf_cum(rf_d, lookback=252, skip=0):
    """t 기준 (t-lookback, t-skip] 무위험 누적 수익"""
    lg = np.log1p(rf_d.fillna(0.0)).cumsum()
    return np.expm1(lg.shift(skip) - lg.shift(lookback))


def select(score, uni, q=0.1, abs_thr=None, abs_val=None, mkt_on=None, min_n=10):
    """리밸런싱일별 목표 비중 dict(date -> Series). 동일가중, 빈자리는 현금.
    score: DataFrame(date×code) 순위 점수, abs_thr: Series(date) 종목 절대 기준,
    abs_val: 절대 기준과 비교할 값(기본 = score), mkt_on: Series(date) bool 시장 필터"""
    W = {}
    for t, u in uni.items():
        s = score.loc[t, u].dropna()
        if len(s) < min_n:
            W[t] = pd.Series(dtype=float)
            continue
        k = max(int(round(len(s) * q)), 1)
        top = s.nlargest(k)
        w = pd.Series(1.0 / k, index=top.index)
        if abs_thr is not None:
            v = top if abs_val is None else abs_val.loc[t, top.index]
            w = w[(v > abs_thr.loc[t]).values]
        if mkt_on is not None and not bool(mkt_on.loc[t]):
            w = w.iloc[0:0]
        W[t] = w
    return W


# ---------------------------------------------------------------- 백테스트
def backtest(R, rf_d, W, cost=0.0025, end=None):
    """R: 일간 수익(date×code, 결측 0), rf_d: 일간 무위험, W: dict(date->Series), cost: 편도.
    반환 dict(ret=일간 순수익, gross=비용 전, turn=리밸런싱별 편도 회전율, n=보유 종목 수, trades=매수·매도 건수)"""
    dates = R.index
    rb = sorted(W.keys())
    if end is None:
        end = dates[-1]
    pos = {d: i for i, d in enumerate(dates)}
    rets, gross_l, turn, nh, trades = [], [], {}, {}, {}
    prev_w = pd.Series(dtype=float)
    prev_names = set()
    rfv = rf_d.reindex(dates).fillna(0.0).values
    for k, t in enumerate(rb):
        t_next = rb[k + 1] if k + 1 < len(rb) else end
        i0, i1 = pos[t], pos[t_next]
        if i1 <= i0:
            continue
        w = W[t]
        w = w[w > 0]
        al = pd.concat([w, prev_w], axis=1).fillna(0.0)
        tv = float((al.iloc[:, 0] - al.iloc[:, 1]).abs().sum())   # 사고판 금액 합(매수+매도), 비용은 이것 × 편도 비용률
        turn[t] = tv / 2.0
        names = set(w.index)
        trades[t] = len(names - prev_names) + len(prev_names - names)
        prev_names = names
        nh[t] = len(w)
        idx = dates[i0 + 1:i1 + 1]
        rf_seg = rfv[i0 + 1:i1 + 1]
        cash0 = 1.0 - w.sum()
        cash = cash0 * np.cumprod(1 + rf_seg)
        if len(w):
            sub = R.iloc[i0 + 1:i1 + 1][w.index].values
            hold = w.values[None, :] * np.cumprod(1 + sub, axis=0)
            V = hold.sum(axis=1) + cash
            drift = pd.Series(hold[-1] / V[-1], index=w.index)
        else:
            V = cash
            drift = pd.Series(dtype=float)
        Vp = np.concatenate([[1.0], V[:-1]])
        g = V / Vp - 1
        net = g.copy()
        net[0] = (1 + g[0]) * (1 - tv * cost) - 1
        rets.append(pd.Series(net, index=idx))
        gross_l.append(pd.Series(g, index=idx))
        prev_w = drift
    ret = pd.concat(rets)
    return dict(ret=ret, gross=pd.concat(gross_l), turn=pd.Series(turn), n=pd.Series(nh), trades=pd.Series(trades))


# ---------------------------------------------------------------- 성과
def nw_t(y, lags=3):
    y = pd.Series(y).dropna()
    if len(y) < 10:
        return np.nan, np.nan
    m = sm.OLS(y.values, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.params[0]), float(m.tvalues[0])


def alpha_t(port_m, bench_m, rf_m, lags=3):
    """월간 초과수익 회귀 alpha(연율) · t(Newey-West) · beta"""
    df = pd.concat([port_m - rf_m, bench_m - rf_m], axis=1).dropna()
    if len(df) < 24:
        return np.nan, np.nan, np.nan
    X = sm.add_constant(df.iloc[:, 1].values)
    m = sm.OLS(df.iloc[:, 0].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.params[0] * 12), float(m.tvalues[0]), float(m.params[1])


def to_month(r):
    return (1 + r).groupby(r.index.to_period("M")).prod() - 1


def metrics(ret, rf_d, bench=None, turn=None, trades=None, name=""):
    """ret·bench: 일간 수익. 반환 dict"""
    r = ret.dropna()
    rf = rf_d.reindex(r.index).fillna(0.0)
    yrs = len(r) / 252.0
    nav = (1 + r).cumprod()
    cagr = nav.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    ex = r - rf
    sharpe = ex.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    mdd = (nav / nav.cummax() - 1).min()
    out = {"전략": name, "시작": r.index[0].date(), "끝": r.index[-1].date(), "연수익(CAGR)": cagr,
           "변동성": vol, "샤프": sharpe, "최대낙폭": mdd}
    if bench is not None:
        b = bench.reindex(r.index).fillna(0.0)
        pm, bm, rm = to_month(r), to_month(b), to_month(rf)
        a, t, beta = alpha_t(pm, bm, rm)
        act = pm - bm
        ya = (1 + r).groupby(r.index.year).prod() - (1 + b).groupby(b.index.year).prod()
        out.update({"알파(연)": a, "알파 t": t, "베타": beta,
                    "월 초과 평균(연)": act.mean() * 12, "월 초과 t": nw_t(act)[1],
                    "이긴 해": f"{int((ya > 0).sum())}/{len(ya)}"})
    if turn is not None and len(turn):
        out["연 회전율(편도)"] = turn.sum() / yrs
    if trades is not None and len(trades):
        out["거래 수"] = int(trades.sum())
    return out


def yearly(rets: dict):
    return pd.DataFrame({k: (1 + v).groupby(v.index.year).prod() - 1 for k, v in rets.items()})


def spread_ic(score, fwd, uni, nq=10):
    """월별 상위 분위 − 하위 분위 동일가중 수익(비용 전), 순위 IC"""
    sp, ic = {}, {}
    for t, u in uni.items():
        if t not in fwd.index:
            continue
        s = score.loc[t, u]
        f = fwd.loc[t, u]
        m = s.notna() & f.notna()
        s, f = s[m], f[m]
        if len(s) < nq * 5:
            continue
        qq = pd.qcut(s.rank(method="first"), nq, labels=False)
        sp[t] = f[qq == nq - 1].mean() - f[qq == 0].mean()
        ic[t] = s.rank().corr(f.rank())
    return pd.Series(sp), pd.Series(ic)
