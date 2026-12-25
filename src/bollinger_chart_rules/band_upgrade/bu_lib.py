# -*- coding: utf-8 -*-
"""존 볼린저 밴드 업그레이드 (유튜브 전략.txt 168줄) - 공용 모듈

데이터·포트폴리오·평가는 double_bollinger_rsi(2-4)의 kl_lib·step2_rev2(후보 전체 동일가중·종가 기준 무작위 대조)를 그대로 쓴다.
더하는 것: 거래량(한국은 거래대금 ÷ 종가로 근사, 미국 us_price 거래량), 목표가를 '수준'(예: 밴드 상단)으로 주는 거래 생성기.

매매법 3개 (신호는 t일 종가까지 아는 값만, 체결은 t+1일 시가)
- N1 중심선 리테스트: 중심선 = 20일 거래량 가중 이동평균(VWMA), 밴드 = VWMA ± 2 × 20일 종가 표준편차.
  추세·팽창: VWMA > 5일 전 VWMA, 밴드폭(4σ ÷ VWMA)이 5일 전보다 크고 최근 120일 밴드폭 중앙값보다 큼.
  리테스트: t일 저가 ≤ VWMA × 1.01, t일 종가 > VWMA.
  장악형 양봉: t−1일 음봉(종가 < 시가), t일 양봉, t일 시가 ≤ t−1일 종가, t일 종가 ≥ t−1일 시가.
  손절 = min(t−1일 저가, t일 저가). 1차 익절 = t일 밴드 상단 닿으면 절반. 나머지: 종가 < VWMA 다음 날 시가.
- N2 쌍바닥 W: t일 종가가 중심선(20일 단순평균) 위로 교차(t−1일 종가 ≤ 중심선). 최근 40일(t−40~t−1) 최저가 날 a의 저가 < 하단(첫 바닥, 밴드 밖),
  a일 중심선이 5일 전보다 낮음(하락 추세). a+3일 이후 t−1일까지 최저가 날 b의 저가 ≥ 그날 하단(두 번째 바닥, 밴드 안),
  a~b 사이 최고 종가 ≥ L[b] + 0.5 × (중심선[b] − 하단[b])(중간 반등). → t+1일 시가 매수. 손절 = t일 하단, 목표 = 손절폭 2배 전량, 최대 60일.
- N3 컬러 밴드(근사): 색 상태 = 종가 > 상단이면 빨강, 종가 < 하단이면 파랑, 그 사이는 전날 색 유지(20일·2σ 단순 밴드).
  t일 빨강, 최근 20일 안에 파랑→빨강 전환, 전환 뒤 고가가 상단에 닿은 날 있음, t−1일 종가 < 상단(눌림), t일 장악형 양봉 → t+1일 시가 매수.
  손절 = min(t−1, t일 저가). 청산: 색이 파랑(종가 < 하단)으로 바뀐 다음 날 시가.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "bollinger_chart_rules/double_bollinger_rsi"))
import kl_lib as K  # noqa: E402
import step2_rev2 as R2  # noqa: E402

QUANT = K.QUANT
CACHE = QUANT / "cache" / "band_upgrade"
CACHE.mkdir(parents=True, exist_ok=True)
RES = HERE / "results"
CH = HERE / "charts"


def _us_vol(cols, idx):
    fn = CACHE / "us_vol.pkl"
    if fn.exists():
        v = pd.read_pickle(fn)
        if set(cols) <= set(v.columns):
            return v.reindex(index=idx, columns=cols)
    sys.path.insert(0, str(QUANT / "backfill"))
    from bf_common import connect
    con = connect()
    parts = []
    q = "SELECT 날짜, 티커, 거래량, 종가, 수정종가 FROM us_price WHERE 날짜 >= '1999-01-01' AND 티커 IN ({})"
    cols = list(cols)
    for i in range(0, len(cols), 300):
        ch = cols[i:i + 300]
        parts.append(pd.read_sql(q.format(",".join(["%s"] * ch.__len__())), con, params=ch))
    con.close()
    L = pd.concat(parts, ignore_index=True)
    L["날짜"] = pd.to_datetime(L["날짜"])
    for c in ("거래량", "종가", "수정종가"):
        L[c] = pd.to_numeric(L[c], errors="coerce")
    # 분할 보정: 수정 거래량 = 거래량 × (종가 ÷ 수정종가) — 수정주가 기준 주식 수
    L["v"] = L["거래량"] * (L["종가"] / L["수정종가"]).where(L["수정종가"] > 0)
    v = L.pivot_table(index="날짜", columns="티커", values="v")
    pd.to_pickle(v, fn)
    return v.reindex(index=idx, columns=cols)


def market(name):
    mk = K.market(name)
    idx, cols = mk["C"].index, mk["C"].columns
    if name == "KR":
        import ohlc_panel as OP
        d = OP.load(log=lambda *a: None)
        amt = d["amt"].reindex(index=idx, columns=cols).astype("float64")
        V = amt / mk["C"]
    else:
        V = _us_vol(cols, idx).astype("float64")
    mk["V"] = V.where(V > 0)
    return mk


def ind(mk, n=20, k=2.0):
    C = mk["C"].ffill()
    V = mk["V"].where(mk["C"].notna()).fillna(0.0)
    sd = C.rolling(n, min_periods=n).std()
    ma = C.rolling(n, min_periods=n).mean()
    cv = (C * V).rolling(n, min_periods=n).sum()
    vs = V.rolling(n, min_periods=n).sum()
    vw = (cv / vs.replace(0, np.nan)).fillna(ma)
    O = mk["O"].ffill()
    H = mk["H"].ffill()
    L = mk["L"].ffill()
    eng = (C.shift(1) < O.shift(1)) & (C > O) & (O <= C.shift(1)) & (C >= O.shift(1))
    return dict(C=C, O=O, H=H, L=L, ma=ma, sd=sd, vw=vw, ub=ma + k * sd, lb=ma - k * sd, vub=vw + k * sd, vlb=vw - k * sd,
                eng=eng, mom63=C / C.shift(63) - 1)


def uni(mk, x):
    return x & mk["U"].reindex(x.index).fillna(False) & mk["C"].notna()


def setup_n1(mk, I, center="vw", near=0.01, expand=True, engulf=True):
    c = I["vw"] if center == "vw" else I["ma"]
    up = c + 2 * I["sd"]
    bw = 4 * I["sd"] / c
    trend = c > c.shift(5)
    if expand:
        trend &= (bw > bw.shift(5)) & (bw > bw.rolling(120, min_periods=60).median())
    retest = (I["L"] <= c * (1 + near)) & (I["C"] > c)
    sig = trend & retest
    if engulf:
        sig &= I["eng"]
    stop = np.minimum(I["L"], I["L"].shift(1))
    return dict(setup=uni(mk, sig), stop=stop, tplev=up, tpR=np.nan, frac=0.5, exit=I["C"] < c, maxhold=0, prio=I["mom63"])


def setup_n2(mk, I, look=40, gap=3, rebound=0.5, need_down=True, inside=True):
    C, L, ma, lb = I["C"].values, I["L"].values, I["ma"].values, I["lb"].values
    T, N = C.shape
    sig = np.zeros((T, N), bool)
    for t in range(look + 6, T):
        cross = (C[t] > ma[t]) & (C[t - 1] <= ma[t - 1])
        if not cross.any():
            continue
        cols = np.where(cross)[0]
        w = L[t - look:t, cols]
        ok = ~np.isnan(w).all(axis=0)
        cols, w = cols[ok], w[:, ok]
        if len(cols) == 0:
            continue
        ia = np.nanargmin(w, axis=0) + t - look
        for j, n in enumerate(cols):
            a = ia[j]
            if not (L[a, n] < lb[a, n]):
                continue
            if need_down and not (ma[a, n] < ma[a - 5, n]):
                continue
            if a + gap >= t:
                continue
            seg = L[a + gap:t, n]
            if np.isnan(seg).all():
                continue
            b = a + gap + int(np.nanargmin(seg))
            if inside and not (L[b, n] >= lb[b, n]):
                continue
            mid = np.nanmax(C[a:b + 1, n]) if b > a else np.nan
            if not (mid >= L[b, n] + rebound * (ma[b, n] - lb[b, n])):
                continue
            sig[t, n] = True
    sig = pd.DataFrame(sig, index=I["C"].index, columns=I["C"].columns)
    return dict(setup=uni(mk, sig), stop=I["lb"], tplev=None, tpR=2.0, frac=1.0, exit=None, maxhold=60, prio=-I["mom63"])


def color_state(I):
    C, ub, lb = I["C"].values, I["ub"].values, I["lb"].values
    T, N = C.shape
    st = np.zeros((T, N), np.int8)   # 1 빨강, -1 파랑, 0 모름
    for t in range(1, T):
        s = st[t - 1].copy()
        s[C[t] > ub[t]] = 1
        s[C[t] < lb[t]] = -1
        st[t] = s
    return pd.DataFrame(st, index=I["C"].index, columns=I["C"].columns)


def setup_n3(mk, I, win=20, engulf=True):
    S = color_state(I)
    red = S == 1
    flip = (S == 1) & (S.shift(1) == -1)
    recent_flip = flip.rolling(win, min_periods=1).max().fillna(0).astype(bool)
    touched = (I["H"] >= I["ub"]).rolling(win, min_periods=1).max().fillna(0).astype(bool)
    pull = I["C"].shift(1) < I["ub"].shift(1)
    sig = red & recent_flip & touched & pull
    if engulf:
        sig &= I["eng"]
    stop = np.minimum(I["L"], I["L"].shift(1))
    return dict(setup=uni(mk, sig), stop=stop, tplev=None, tpR=np.nan, frac=1.0, exit=S == -1, maxhold=0, prio=I["mom63"], state=S)


@njit(cache=True)
def _gen(O, H, L, C, setup, stop0, tplev, exitm, lim, tpR, frac, maxhold):
    T, N = C.shape
    cap = 3000000
    out = np.full((cap, 10), np.nan)
    m = 0
    for n in range(N):
        t = 1
        while t < T:
            if not setup[t - 1, n] or np.isnan(O[t, n]) or np.isnan(C[t, n]):
                t += 1
                continue
            fill = O[t, n]
            pc = C[t - 1, n]
            if not np.isnan(pc) and fill >= pc * (1 + lim[t]) * 0.995:
                t += 1
                continue
            st = stop0[t - 1, n]
            if not np.isnan(st) and st >= fill:
                t += 1
                continue
            tp = tplev[t - 1, n]
            if np.isnan(tp) and not np.isnan(st) and not np.isnan(tpR):
                tp = fill + tpR * (fill - st)
            if not np.isnan(tp) and tp <= fill:
                tp = np.nan
            t_part, p_part, t_exit, p_exit, op = -1, np.nan, -1, np.nan, 0
            if not np.isnan(st) and L[t, n] <= st:
                t_exit, p_exit = t, st
            else:
                pend = exitm[t, n]
                last = t
                s = t + 1
                days = 1
                done = False
                while s < T:
                    if np.isnan(O[s, n]) or np.isnan(C[s, n]):
                        s += 1
                        continue
                    days += 1
                    if pend:
                        t_exit, p_exit = s, O[s, n]
                        done = True
                        break
                    if not np.isnan(st) and O[s, n] <= st:
                        t_exit, p_exit = s, O[s, n]
                        done = True
                        break
                    if not np.isnan(st) and L[s, n] <= st:
                        t_exit, p_exit = s, st
                        done = True
                        break
                    if not np.isnan(tp) and t_part < 0 and H[s, n] >= tp:
                        px = max(O[s, n], tp)
                        if frac >= 1.0:
                            t_exit, p_exit = s, px
                            done = True
                            break
                        t_part, p_part = s, px
                    if maxhold > 0 and days >= maxhold:
                        t_exit, p_exit = s, C[s, n]
                        done = True
                        break
                    pend = exitm[s, n]
                    last = s
                    s += 1
                if not done:
                    t_exit, p_exit, op = last, C[last, n], 1
            if m >= cap:
                return out[:m]
            out[m, 0] = n
            out[m, 1] = t
            out[m, 2] = fill
            out[m, 3] = st
            out[m, 4] = t_part
            out[m, 5] = p_part
            out[m, 6] = t_exit
            out[m, 7] = p_exit
            out[m, 8] = op
            out[m, 9] = frac
            m += 1
            t = t_exit + 1
    return out[:m]


def gen_trades(mk, S, start="2000-02-01", end=None):
    idx = mk["C"].index
    C = mk["C"].values.astype(np.float64)
    sh = C.shape
    setup = S["setup"].reindex(index=idx, columns=mk["C"].columns).fillna(False).values
    msk = np.ones(len(idx), bool)
    if start is not None:
        msk &= idx >= pd.Timestamp(start)
    if end is not None:
        msk &= idx <= pd.Timestamp(end)
    setup = setup & msk[:, None]
    f = lambda x: np.full(sh, np.nan) if x is None else x.reindex(index=idx, columns=mk["C"].columns).values.astype(np.float64)
    exitm = np.zeros(sh, bool) if S["exit"] is None else S["exit"].reindex(index=idx, columns=mk["C"].columns).fillna(False).values
    arr = _gen(mk["O"].values.astype(np.float64), mk["H"].values.astype(np.float64), mk["L"].values.astype(np.float64), C,
               setup, f(S["stop"]), f(S["tplev"]), exitm.astype(np.bool_), mk["lim"].values.astype(np.float64),
               float(S["tpR"]), float(S["frac"]), int(S["maxhold"]))
    df = pd.DataFrame(arr, columns=["n", "t", "fill", "stop", "t_part", "p_part", "t_exit", "p_exit", "open", "frac"])
    for c in ("n", "t", "t_part", "t_exit", "open"):
        df[c] = df[c].astype(int)
    df["date"] = idx[df.t.values]
    df["exit_date"] = idx[df.t_exit.values]
    df["code"] = mk["C"].columns[df.n.values]
    df["prio"] = S["prio"].reindex(index=idx, columns=mk["C"].columns).values[df.t.values - 1, df.n.values]
    return df


def date_stats(tr):
    """진입일 단위 평균(비용 뒤)·t·Newey-West t(10일), 거래 단위 평균·t"""
    import statsmodels.api as sm
    a, b = K.mean_t(tr.ret)
    dm = tr.groupby("t").ret.mean()
    c, d = K.mean_t(dm)
    nw = sm.OLS(dm.values, np.ones(len(dm))).fit(cov_type="HAC", cov_kwds={"maxlags": 10}).tvalues[0] if len(dm) > 20 else np.nan
    return dict(거래평균=a, 거래t=b, 거래수=len(tr), 날짜평균=c, 날짜t=d, 날짜NWt=nw, 날짜수=len(dm))
