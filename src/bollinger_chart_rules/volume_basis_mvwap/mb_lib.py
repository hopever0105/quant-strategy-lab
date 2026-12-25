# -*- coding: utf-8 -*-
"""기준가 범위 + MVWAP (유튜브 전략.txt 169줄) - 공용 모듈

데이터(KRX 요청 없음): band_upgrade/bu_lib.market() 그대로 — 한국 quant/ohlc_panel.load() 수정주가(상장폐지 포함)
시가·고가·저가·종가·거래량(거래대금 ÷ 수정 종가), 유니버스 시총 상위 500 / 미국 us_price(수정), 거래대금 상위 1,000·$5 이상(생존편향).
포트폴리오·동일가중·무작위 대조는 double_bollinger_rsi(kl_lib·step2_rev2) 엔진 그대로.

지표 (t일 종가까지 아는 값만)
- MVWAP(n=100) = Σ(종가 × 거래량, n일) ÷ Σ거래량(n일). 추세 = 종가 > MVWAP 이고 MVWAP > 20일 전 MVWAP.
- 기준가 범위: t−win ~ t−gap 사이에서 '거래량 ≥ 직전 50일 평균 거래량 × spike' 인 날 중 거래량이 가장 큰 날의 저가~고가.
- 매수·매도 거래량 근사 A(일봉): 매수 = 거래량 × (종가 − 저가) ÷ (고가 − 저가), 매도 = 거래량 × (고가 − 종가) ÷ (고가 − 저가).
  고가 = 저가인 날은 반반. 매수 > 매도 ⇔ 종가 > (고가 + 저가) ÷ 2.
- 장악형 양봉: t−1일 음봉, t일 양봉, t일 시가 ≤ t−1일 종가, t일 종가 ≥ t−1일 시가(2-5와 같음).

매매법 (체결은 t+1일 시가)
- P1 기준가 범위 + MVWAP 추세: 추세 + 기준가 범위 있음 + 가격이 범위 위에 있다가(t−20~t−5 최고 종가 > 범위 상단 × 1.03)
  t일 저가 ≤ 범위 상단 × 1.01, t일 종가 ≥ 범위 하단(지지) + t일 장악형 양봉.
  손절 = 범위 하단 × 0.99(범위 하단 바로 아래). 목표 = t일 종가 + (최근 20일 최고가 − t−4~t일 최저가)(직전 하락 폭만큼 대칭), 전량.
  종가 < MVWAP 이면 다음 날 시가 청산(MVWAP 아래 = 손절 조건의 다른 쪽). 최대 보유 120일(영상에 없음, 무한 보유 방지).
- P2 거래량 왜곡: 추세 + 종가가 MVWAP 위 5% 안(가까움) + t일 음봉(종가 < 시가) + 매수 거래량 > 매도 거래량.
  청산: 수익 구간(종가 > 매수가)에서 '양봉인데 매도 ≥ 매수'가 2일 연속이면 다음 날 시가 전량.
  종가 < MVWAP 이면 다음 날 시가 청산(매수 관점이 깨짐, 영상에 손절이 없어 넣음). 최대 보유 60일.
체결 가정: double_bollinger_rsi와 같음 — 진입일 저가 ≤ 손절가면 손절가로 그날 청산, 다음 날부터 시가 ≤ 손절가면 시가, 저가 ≤ 손절가면 손절가,
그다음 고가 ≥ 목표가면 목표가(시가가 위면 시가). 같은 날 둘 다면 손절. 한국 상한가 99.5% 이상이면 매수 못 함. 자료 끝이면 마지막 종가.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "bollinger_chart_rules/band_upgrade"))
import bu_lib as BU  # noqa: E402

K, R2 = BU.K, BU.R2
QUANT = K.QUANT
RES = HERE / "results"
CH = HERE / "charts"
RES.mkdir(exist_ok=True)
CH.mkdir(exist_ok=True)


def market(name):
    return BU.market(name)


@njit(cache=True)
def _zone(V, Vavg, L, H, win, gap, spike):
    T, N = V.shape
    zl = np.full((T, N), np.nan)
    zh = np.full((T, N), np.nan)
    zd = np.full((T, N), -1.0)
    for n in range(N):
        for t in range(win, T):
            best = -1.0
            bi = -1
            for s in range(t - win, t - gap + 1):
                v = V[s, n]
                a = Vavg[s, n]
                if np.isnan(v) or np.isnan(a) or a <= 0:
                    continue
                if v >= spike * a and v > best:
                    best = v
                    bi = s
            if bi >= 0:
                zl[t, n] = L[bi, n]
                zh[t, n] = H[bi, n]
                zd[t, n] = t - bi
    return zl, zh, zd


def ind(mk, n=100, win=120, gap=5, spike=2.0):
    I = BU.ind(mk)          # C,O,H,L(ffill), ma(20), sd, vw(20), eng, mom63
    C = I["C"]
    V = mk["V"].where(mk["C"].notna()).fillna(0.0)
    mw = (C * V).rolling(n, min_periods=n).sum() / V.rolling(n, min_periods=n).sum().replace(0, np.nan)
    sma = C.rolling(n, min_periods=n).mean()
    Vn = mk["V"].where(mk["C"].notna())
    Vavg = Vn.rolling(50, min_periods=30).mean().shift(1)
    zl, zh, zd = _zone(Vn.values.astype(np.float64), Vavg.values.astype(np.float64), I["L"].values.astype(np.float64),
                       I["H"].values.astype(np.float64), win, gap, spike)
    rng = (I["H"] - I["L"])
    buy_frac = ((I["C"] - I["L"]) / rng.replace(0, np.nan)).fillna(0.5)
    I.update(mw=mw.fillna(sma), sma100=sma, Vn=Vn, Vavg=Vavg, buyA=buy_frac,
             zl=pd.DataFrame(zl, index=C.index, columns=C.columns), zh=pd.DataFrame(zh, index=C.index, columns=C.columns),
             zage=pd.DataFrame(zd, index=C.index, columns=C.columns))
    I["mw"] = I["mw"].where(mw.notna())
    return I


def uni(mk, x):
    return BU.uni(mk, x)


def trend(I, center="mw", slope=20):
    c = I[center]
    return (I["C"] > c) & (c > c.shift(slope))


@njit(cache=True)
def _zone_min(V, L, H, win, gap):
    """대조용: t−win ~ t−gap 사이 거래량이 가장 작은 날(거래량 > 0)의 저가~고가"""
    T, N = V.shape
    zl = np.full((T, N), np.nan)
    zh = np.full((T, N), np.nan)
    for n in range(N):
        for t in range(win, T):
            best = 1e300
            bi = -1
            for s in range(t - win, t - gap + 1):
                v = V[s, n]
                if np.isnan(v) or v <= 0:
                    continue
                if v < best:
                    best = v
                    bi = s
            if bi >= 0:
                zl[t, n] = L[bi, n]
                zh[t, n] = H[bi, n]
    return zl, zh


def zone_minvol(I, win=120, gap=5):
    zl, zh = _zone_min(I["Vn"].values.astype(np.float64), I["L"].values.astype(np.float64), I["H"].values.astype(np.float64), win, gap)
    ix, cl = I["C"].index, I["C"].columns
    return pd.DataFrame(zl, index=ix, columns=cl), pd.DataFrame(zh, index=ix, columns=cl)


def setup_p1(mk, I, center="mw", engulf=True, above=0.03, touch=0.01, tgt="sym", regime=None, zone="spike", zlh=None):
    c = I[center]
    tr_ = trend(I, center)
    if zlh is not None:
        zl, zh = zlh
    elif zone == "spike":
        zl, zh = I["zl"], I["zh"]
    else:                                        # 대조: 거래량과 무관한 '최근 120~5일 최저가 근처' 범위
        lo = I["L"].shift(5).rolling(115, min_periods=60).min()
        zl, zh = lo, lo * 1.03
    was_above = I["C"].shift(5).rolling(16, min_periods=10).max() > zh * (1 + above)
    hold = (I["L"] <= zh * (1 + touch)) & (I["C"] >= zl)
    sig = tr_ & zl.notna() & was_above & hold
    if engulf:
        sig &= I["eng"]
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    stop = zl * 0.99
    swing_hi = I["H"].rolling(20, min_periods=10).max()
    pb_lo = I["L"].rolling(5, min_periods=3).min()
    if tgt == "sym":
        tp = I["C"] + (swing_hi - pb_lo)
    else:
        tp = None
    return dict(setup=uni(mk, sig), stop=stop, tplev=tp, tpR=np.nan, exit=I["C"] < c, pexit=None, maxhold=120,
                prio=I["mom63"])


def dist_flags(I, buy=None):
    """buy: 매수 비율(0~1) 표. 없으면 근사 A(일봉 종가 위치)."""
    b = I["buyA"] if buy is None else buy
    bear = I["C"] < I["O"]
    bull = I["C"] > I["O"]
    entry = bear & (b > 0.5)          # 음봉인데 매수 > 매도
    warn = bull & (b <= 0.5)          # 양봉인데 매도 ≥ 매수
    return entry, warn


def setup_p2(mk, I, center="mw", near=0.05, buy=None, exit_rule="dist2", regime=None, need_dist=True, maxhold=60):
    c = I[center]
    tr_ = trend(I, center)
    close_to = (I["C"] / c - 1) <= near
    entry, warn = dist_flags(I, buy)
    if need_dist:
        sig = tr_ & close_to & entry
    else:
        sig = tr_ & close_to & (I["C"] < I["O"])      # 대조: 음봉이면 모두(매수·매도 거래량 무시)
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    if exit_rule == "dist2":
        pexit = warn & warn.shift(1).fillna(False)
    elif exit_rule == "dist1":
        pexit = warn
    else:
        pexit = None
    return dict(setup=uni(mk, sig), stop=None, tplev=None, tpR=np.nan, exit=I["C"] < c, pexit=pexit, maxhold=maxhold,
                prio=-(I["C"] / c - 1))


@njit(cache=True)
def _gen(O, H, L, C, setup, stop0, tplev, exitm, pexitm, lim, maxhold):
    """exitm: 종가 확인 → 다음 날 시가 청산. pexitm: 같은 날 종가 > 매수가일 때만 다음 날 시가 청산."""
    T, N = C.shape
    cap = 4000000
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
            if not np.isnan(tp) and tp <= fill:
                tp = np.nan
            t_exit, p_exit, op = -1, np.nan, 0
            if not np.isnan(st) and L[t, n] <= st:
                t_exit, p_exit = t, st
            else:
                pend = exitm[t, n] or (pexitm[t, n] and C[t, n] > fill)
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
                    if not np.isnan(tp) and H[s, n] >= tp:
                        t_exit, p_exit = s, max(O[s, n], tp)
                        done = True
                        break
                    if maxhold > 0 and days >= maxhold:
                        t_exit, p_exit = s, C[s, n]
                        done = True
                        break
                    pend = exitm[s, n] or (pexitm[s, n] and C[s, n] > fill)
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
            out[m, 4] = -1
            out[m, 5] = np.nan
            out[m, 6] = t_exit
            out[m, 7] = p_exit
            out[m, 8] = op
            out[m, 9] = 1.0
            m += 1
            t = t_exit + 1
    return out[:m]


def gen_trades(mk, S, start="2000-02-01", end=None):
    idx = mk["C"].index
    cols = mk["C"].columns
    C = mk["C"].values.astype(np.float64)
    sh = C.shape
    setup = S["setup"].reindex(index=idx, columns=cols).fillna(False).values
    msk = np.ones(len(idx), bool)
    if start is not None:
        msk &= idx >= pd.Timestamp(start)
    if end is not None:
        msk &= idx <= pd.Timestamp(end)
    setup = setup & msk[:, None]
    f = lambda x: np.full(sh, np.nan) if x is None else x.reindex(index=idx, columns=cols).values.astype(np.float64)
    b = lambda x: np.zeros(sh, np.bool_) if x is None else x.reindex(index=idx, columns=cols).fillna(False).values.astype(np.bool_)
    arr = _gen(mk["O"].values.astype(np.float64), mk["H"].values.astype(np.float64), mk["L"].values.astype(np.float64), C,
               setup, f(S["stop"]), f(S["tplev"]), b(S["exit"]), b(S["pexit"]), mk["lim"].values.astype(np.float64),
               int(S["maxhold"]))
    df = pd.DataFrame(arr, columns=["n", "t", "fill", "stop", "t_part", "p_part", "t_exit", "p_exit", "open", "frac"])
    for c in ("n", "t", "t_part", "t_exit", "open"):
        df[c] = df[c].astype(int)
    df["date"] = idx[df.t.values]
    df["exit_date"] = idx[df.t_exit.values]
    df["code"] = cols[df.n.values]
    df["prio"] = S["prio"].reindex(index=idx, columns=cols).values[df.t.values - 1, df.n.values]
    return df


def date_stats(tr):
    return BU.date_stats(tr)


def key(tag):
    return tag.replace(' ', '_').replace('+', '').replace('·', '').replace('/', '_')
