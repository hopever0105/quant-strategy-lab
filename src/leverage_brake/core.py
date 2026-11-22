# -*- coding: utf-8 -*-
"""신호(브레이크·3단 감속)와 시뮬레이션(거치식·적립식·세후)

- lag=1: 그날 종가로 신호를 정하고 그 종가에 체결 → 다음 날 수익부터 반영(기본). lag=2: 다음 날 종가 체결.
  lag=0 은 그날 수익을 보고 그날 비중을 정하는 미래정보(오류 예시로만 씀)
- 비중이 바뀌면 바뀐 비중 × 편도 0.1% 비용
- 적립식: 매달 첫 거래일 종가에 50만 원, 10년(120회, 원금 6,000만 원). 1990-01부터 한 달씩 밀어 모든 구간
- 재진입 방식 A(영상): 계좌 전체가 신호를 따름 → 현금으로 나와 있던 돈도 재진입 날 한꺼번에 다시 들어감
  재진입 방식 B: 현금으로 나온 돈은 계속 현금, 재진입 뒤 새로 넣는 돈만 투자
- 세후: 해외주식 양도소득세 22%, 연 250만 원 공제, 종목별 이동평균 단가, 매년 말 납부, 마지막 날 전부 매도해 정산
"""
import numpy as np
import pandas as pd

COST = 0.001
MONTHLY = 500_000
MONTHS = 120


# ------------------------------------------------------------ 지표
def sma(x, n):
    return x.rolling(n, min_periods=n).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def dd52(c):
    return c / c.rolling(252, min_periods=200).max() - 1


def month_end_ma(c, n=10):
    """10개월선: 월말 종가의 10개월 평균, 월말에만 판단하고 다음 달 동안 유지"""
    me = c.resample("ME").last()
    ok = me > me.rolling(n).mean()
    ok.index = ok.index + pd.Timedelta(days=1)
    return ok.astype(float).reindex(ok.index.union(c.index)).ffill().reindex(c.index).fillna(0)


def hyst(on, off, index, start=0.0):
    s = pd.Series(np.nan, index=index)
    s[on.fillna(False).values] = 1.0
    s[(off.fillna(False) & ~on.fillna(False)).values] = 0.0
    s.iloc[0] = start if np.isnan(s.iloc[0]) else s.iloc[0]
    return s.ffill()


# ------------------------------------------------------------ 브레이크(1 = 레버리지 보유, 0 = 현금)
def brakes(f, own=None):
    """f: index_frame. own: 레버리지 상품 자체 가격(영상의 'TQQQ 차트에 250일선' 비교용)"""
    c, vix = f["c"], f["VIX"]
    vix_ok = vix.notna()
    B = {}
    for n in (50, 100, 150, 200, 250, 300):
        B[f"{n}일선"] = (c > sma(c, n)).astype(float)
    B["10개월선(월말 판단)"] = month_end_ma(c)
    m250 = sma(c, 250)
    B["250일선 + 기울기(20일) 상승"] = ((c > m250) & (m250 > m250.shift(20))).astype(float)
    B["50일선 > 200일선"] = (sma(c, 50) > sma(c, 200)).astype(float)
    B["12개월 수익 > 0"] = (c > c.shift(252)).astype(float)
    B["52주 고점 −15% 이내"] = (dd52(c) > -0.15).astype(float)
    B["52주 고점 −10% 이내"] = (dd52(c) > -0.10).astype(float)
    B["VIX 25 미만"] = (~(vix >= 25)).astype(float)
    B["VIX 30 미만"] = (~(vix >= 30)).astype(float)
    vol20 = f["r"].rolling(20).std() * np.sqrt(252)
    B["변동성 맞추기(연 20% 목표)"] = (0.20 / vol20).clip(upper=1.0).fillna(0)
    B["RSI(14) 50 이상"] = (rsi(c) >= 50).astype(float)
    B["과열도(200일선 +20% 넘으면 현금)"] = (~(c / sma(c, 200) - 1 > 0.20)).astype(float)
    B["장단기 금리 역전이면 현금"] = (~(f["T10Y3M"] < 0)).astype(float)
    B["250일선 + VIX 30 미만"] = ((c > m250) & ~(vix >= 30)).astype(float)
    B["200일선 + VIX 40 미만"] = ((c > sma(c, 200)) & ~(vix >= 40)).astype(float)
    if own is not None:
        B["250일선(레버리지 상품 자체 가격)"] = (own > sma(own, 250)).astype(float)
    ready = sma(c, 300).notna()
    return {k: v.where(ready, np.nan) for k, v in B.items()}, vix_ok


def tripod(f, buf="hold", vix_hi=28, vix_lo=18, dd_lim=-0.09, up=0.01, dn=-0.05, ma=250):
    """3단 감속: 반환 DataFrame(열: 1배, 2배, 3배 비중)
    상승: 250일선 +1% 이상 위 & VIX10 < 28 & 52주 낙폭 9% 이내 → 3배 100%
    상승 + 위험: 250일선 +1% 이상 위인데 VIX10 ≥ 28 또는 낙폭 > 9% → 1배 50% + 2배 50%
    하락: 250일선 −5% 이상 아래 & VIX10 < 18 → 1배 50% + 2배 50%
    하락 + 공포: 250일선 −5% 이상 아래 & VIX10 ≥ 18 → 현금
    −5% ~ +1% 사이: buf='hold' 직전 상태 유지 / 'half' 1.5배"""
    c = f["c"]
    gap = c / sma(c, ma) - 1
    v10 = f["VIX"].rolling(10, min_periods=5).mean()
    dd = dd52(c)
    st = pd.Series(np.nan, index=c.index)
    upz, dnz = gap >= up, gap <= dn
    calm = ~(v10 >= vix_hi) & (dd > dd_lim)
    st[upz & calm] = 3
    st[upz & ~calm] = 2
    st[dnz & ~(v10 >= vix_lo)] = 1
    st[dnz & (v10 >= vix_lo)] = 0
    if buf == "hold":
        st = st.ffill()
    else:
        st = st.fillna(1)
    st = st.where(sma(c, 300).notna())
    W = pd.DataFrame(0.0, index=c.index, columns=[1, 2, 3])
    W.loc[st == 3, 3] = 1.0
    W.loc[st.isin([1, 2]), 1] = 0.5
    W.loc[st.isin([1, 2]), 2] = 0.5
    W[st.isna()] = np.nan
    return W, st


# ------------------------------------------------------------ 시뮬레이션
def nav(W, R, rc, lag=1, cost=COST):
    """W: 비중 DataFrame(열 = 자산), R: 자산 일간 수익 DataFrame, rc: 현금 수익 → 일간 수익, 실제 적용 비중"""
    W = W.reindex(R.index).ffill().fillna(0.0)
    Wl = W.shift(lag).fillna(0.0)
    turn = (Wl - Wl.shift(1).fillna(0.0)).abs().sum(axis=1)
    r = (Wl * R).sum(axis=1) + (1 - Wl.sum(axis=1)) * rc - cost * turn
    return r, Wl


def lump_metrics(r, rc, Wl=None, lo=None):
    if lo is not None:
        r, rc = r[r.index >= lo], rc[rc.index >= lo]
        if Wl is not None:
            Wl = Wl[Wl.index >= lo]
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    ex = r - rc
    m = {"연수익률": eq.iloc[-1] ** (1 / yrs) - 1, "변동성": r.std() * np.sqrt(252),
         "샤프": ex.mean() / ex.std() * np.sqrt(252), "최대낙폭": (eq / eq.cummax() - 1).min()}
    if Wl is not None:
        expo = Wl.sum(axis=1)
        m["평균 노출"] = (Wl * pd.Series(Wl.columns, index=Wl.columns)).sum(axis=1).mean() if isinstance(Wl.columns[0], (int, np.integer)) else expo.mean()
        ch = (Wl.diff().abs().sum(axis=1) > 1e-9)
        m["전환(연)"] = ch.sum() / yrs
    return m


def month_starts(idx, lo="1990-01-01"):
    s = pd.Series(idx, index=idx)
    s = s[s >= pd.Timestamp(lo)]
    return s.groupby([s.index.year, s.index.month]).first().values


def dca_windows(r, idx_dates, months=MONTHS, monthly=MONTHLY, first="1990-01-01"):
    """재진입 방식 A(계좌 전체가 신호를 따름) 세전: 각 구간 최종 잔고. r = 전략 일간 수익"""
    eq = (1 + r.fillna(0)).cumprod()
    ms = pd.DatetimeIndex(month_starts(r.index, first))
    res = []
    for i in range(len(ms) - months):
        buys = ms[i:i + months]
        end = ms[i + months]  # 마지막 납입 후 한 달 뒤 첫 거래일에 평가
        v = monthly * (eq.loc[end] / eq.loc[buys]).sum()
        res.append((ms[i], end, v))
    return pd.DataFrame(res, columns=["시작", "끝", "잔고"])


def dca_mode_b(rA, rC, on, months=MONTHS, monthly=MONTHLY, first="1990-01-01", lag=1, cost=COST):
    """재진입 방식 B: 납입한 돈은 그때 신호가 켜져 있으면 레버리지로 들어가고, 신호가 꺼지는 날 현금으로 나와 끝까지 현금.
    꺼져 있을 때 넣은 돈도 끝까지 현금. on: 0/1 신호(그날 종가 기준)"""
    eff = on.shift(lag).reindex(rA.index).fillna(0).values  # t일 수익에 적용되는 비중
    A = np.cumprod(1 + rA.fillna(0).values)
    C = np.cumprod(1 + rC.fillna(0).values)
    n = len(eff)
    nz = np.full(n + 1, n)
    for t in range(n - 1, -1, -1):
        nz[t] = t if eff[t] == 0 else nz[t + 1]
    pos = {d: i for i, d in enumerate(rA.index)}
    ms = pd.DatetimeIndex(month_starts(rA.index, first))
    res = []
    for i in range(len(ms) - months):
        e = pos[ms[i + months]]
        v = 0.0
        for d in ms[i:i + months]:
            k = pos[d]
            if k + 1 < n and eff[k + 1] > 0:
                m = nz[k + 1]
                if m > e:
                    v += monthly * (1 - cost) * A[e] / A[k]
                else:
                    v += monthly * (1 - cost) ** 2 * A[m - 1] / A[k] * C[e] / C[m - 1]
            else:
                v += monthly * C[e] / C[k]
        res.append((ms[i], ms[i + months], v))
    return pd.DataFrame(res, columns=["시작", "끝", "잔고"])


def dca_after_tax(W, R, rc, months=MONTHS, monthly=MONTHLY, first="1990-01-01", lag=1, cost=COST,
                  tax=0.22, ded=2_500_000):
    """세후(방식 A): 비중이 바뀌는 날과 납입일에만 사고팔며 자산별 이동평균 단가로 양도차익 계산.
    W 열 = R 열(자산), 현금은 나머지."""
    # k일 종가에 W[k − (lag − 1)] 로 맞춤 → k+1일 수익부터 반영 (nav 의 lag 와 같은 뜻)
    W = W.reindex(R.index).ffill().fillna(0.0).shift(lag - 1).fillna(0.0)
    P = (1 + R.fillna(0)).cumprod()
    Cx = (1 + rc.fillna(0)).cumprod().values
    Pv, Wv = P.values, W.values
    chg = np.r_[True, (np.abs(np.diff(Wv, axis=0)).sum(axis=1) > 1e-9)]
    idx = R.index
    pos = {d: i for i, d in enumerate(idx)}
    years = idx.year.values
    ms = pd.DatetimeIndex(month_starts(idx, first))
    na = Wv.shape[1]
    ev = np.unique(np.r_[np.where(chg)[0], [pos[d] for d in ms]])
    out = []
    for i in range(len(ms) - months):
        s, e = pos[ms[i]], pos[ms[i + months]]
        buy_days = set(pos[d] for d in ms[i:i + months])
        units, basis = np.zeros(na), np.zeros(na)
        cash, cash_k = 0.0, s
        realized, yr = 0.0, years[s]
        taxes = 0.0
        evs = ev[np.searchsorted(ev, s):np.searchsorted(ev, e, side="right")]
        if len(evs) == 0 or evs[-1] != e:
            evs = np.r_[evs, e]
        for k in evs:
            if years[k] != yr:  # 해가 바뀐 뒤 첫 거래 때 전년도 세금 납부
                t = max(realized - ded, 0) * tax
                cash = cash * Cx[k] / Cx[cash_k]
                cash_k = k
                cash -= t
                taxes += t
                realized, yr = 0.0, years[k]
            cash = cash * Cx[k] / Cx[cash_k]
            cash_k = k
            if k in buy_days and k != e:
                cash += monthly
            val = units * Pv[k]
            tot = val.sum() + cash
            tgt = Wv[k] * tot if k != e else np.zeros(na)
            for a in range(na):
                dv = tgt[a] - val[a]
                if dv < -1e-6:  # 매도
                    q = -dv / Pv[k, a]
                    avg = basis[a] / units[a] if units[a] > 0 else 0
                    realized += -dv - q * avg
                    basis[a] -= q * avg
                    units[a] -= q
                    cash += -dv * (1 - cost)
            for a in range(na):
                dv = tgt[a] - units[a] * Pv[k, a]
                if dv > 1e-6:
                    spend = min(dv, cash)
                    q = spend * (1 - cost) / Pv[k, a]
                    units[a] += q
                    basis[a] += spend
                    cash -= spend
        t = max(realized - ded, 0) * tax
        taxes += t
        out.append((ms[i], ms[i + months], cash - t, taxes))
    return pd.DataFrame(out, columns=["시작", "끝", "잔고", "세금"])


def dist(df, principal=MONTHLY * MONTHS):
    v = df["잔고"]
    return {"구간 수": len(v), "중간값": v.median(), "하위 10%": v.quantile(0.10), "최악": v.min(), "최고": v.max(),
            "원금 미달 확률": (v < principal).mean(), "최악 구간 시작": df.loc[v.idxmin(), "시작"].date()}
