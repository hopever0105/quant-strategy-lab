# -*- coding: utf-8 -*-
"""앤드류 카드웰 RSI (유튜브 전략.txt 170줄) - 공용 모듈

데이터(KRX 요청 없음): band_upgrade/bu_lib.market() 그대로 — 한국 quant/ohlc_panel.load() 수정주가(상장폐지 포함)
시가·고가·저가·종가·거래량, 유니버스 시총 상위 500 / 미국 us_price(수정), 거래대금 상위 1,000·$5 이상(생존편향).
포트폴리오(자리 K)·후보 전체 동일가중·무작위 대조·진입일 단위 통계는 double_bollinger_rsi(kl_lib·step2_rev2)·band_upgrade 엔진 그대로.

지표 (t일 종가까지 아는 값만)
- RSI(14): 와일더 방식(지수 평활 1/14).
- 상승 추세: 종가 > 200일 단순이평, 200일선 > 20일 전 200일선. 하락 추세는 반대.
- 벡터 RSI: RSI에 칼만 필터(수준·기울기 2상태, 등속 모형)를 씌운 값. 관측 잡음 r=1, 과정 잡음 q(기본 0.05, 수준·기울기 같게).

매매법 (체결은 t+1일 시가)
- C1 RSI 50 되돌림: 상승 추세 + 직전 10일(t−10~t−1) 안에 RSI < 50인 날 있음 + RSI(t−1) < 50 ≤ RSI(t).
  청산(영상에 없음, 카드웰 상승장 범위 하단): RSI < 40 또는 종가 < 200일선 → 다음 날 시가. 최대 60일.
  공매도 쌍: 하락 추세 + 직전 10일 안 RSI > 50 + RSI(t−1) > 50 ≥ RSI(t) → 매도, RSI > 60 또는 종가 > 200일선 다음 날 시가 환매, 최대 60일(거래 단위만 집계).
- C2a 일반 상승 다이버전스(반전): 종가 < 50일선(하락 중), 최근 저점(t−4~t 최저가 날 a, a < t) < 이전 저점(t−30~t−10 최저가 날 b),
  RSI(a) > RSI(b), t일 종가 > t−1일 종가(반등 확인). 손절 = 최근 저점 L(a), 목표 = 손절폭 2배 전량, 최대 60일.
- C2b 히든 상승 다이버전스(지속): 상승 추세, 최근 저점 L(a) > 이전 저점 L(b), RSI(a) < RSI(b), t일 종가 > t−1일 종가.
  손절 = L(a), 목표 = 손절폭 2배 전량, 종가 < 200일선이면 다음 날 시가 청산, 최대 60일.
- C3 RSI 신호선(50) + 20일선: 신호선 = RSI의 50일 단순평균. RSI가 신호선을 상향 교차(t−1일 ≤, t일 >) + 20일선 > 5일 전 20일선 + 종가 > 20일선.
  청산: RSI < 신호선 또는 종가 < 20일선 → 다음 날 시가.
- C4 벡터 RSI: 벡터 RSI가 50 상향 교차(파랑→빨강). 첫 음영(70 이상)에 들어갔다가 70 아래로 나오면 다음 날 시가 절반 익절,
  두 번째 음영(80 이상)에 들어갔다가 80 아래로 나오거나 50 아래(파랑)로 내려가면 다음 날 시가 전량.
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


def uni(mk, x):
    return BU.uni(mk, x)


# ---------------------------------------------------------------- 지표
@njit(cache=True)
def _kalman(Z, q, r):
    """등속 칼만 필터(열마다 독립). Z: T×N, nan은 예측만."""
    T, N = Z.shape
    out = np.full((T, N), np.nan)
    for n in range(N):
        x0 = np.nan
        x1 = 0.0
        p00, p01, p11 = 1e3, 0.0, 1e3
        for t in range(T):
            z = Z[t, n]
            if np.isnan(x0):
                if not np.isnan(z):
                    x0 = z
                    x1 = 0.0
                    p00, p01, p11 = r, 0.0, 1.0
                    out[t, n] = x0
                continue
            # 예측
            x0 = x0 + x1
            a00 = p00 + 2 * p01 + p11 + q
            a01 = p01 + p11
            a11 = p11 + q
            if np.isnan(z):
                p00, p01, p11 = a00, a01, a11
                out[t, n] = np.nan
                continue
            s = a00 + r
            k0 = a00 / s
            k1 = a01 / s
            y = z - x0
            x0 = x0 + k0 * y
            x1 = x1 + k1 * y
            p00 = (1 - k0) * a00
            p01 = (1 - k0) * a01
            p11 = a11 - k1 * a01
            out[t, n] = x0
    return out


def kalman(df, q=0.05, r=1.0):
    return pd.DataFrame(_kalman(df.values.astype(np.float64), float(q), float(r)), index=df.index, columns=df.columns)


def ind(mk, rsi_n=14, q=0.05):
    I = BU.ind(mk)          # C,O,H,L(ffill), ma(20), sd, vw(20), eng, mom63
    C = I["C"]
    R = K.rsi(C, rsi_n).where(mk["C"].ffill().notna())
    ma50 = C.rolling(50, min_periods=50).mean()
    ma200 = C.rolling(200, min_periods=200).mean()
    I.update(rsi=R, ma50=ma50, ma200=ma200, up=(C > ma200) & (ma200 > ma200.shift(20)),
             dn=(C < ma200) & (ma200 < ma200.shift(20)), rsig=R.rolling(50, min_periods=50).mean())
    I["vrsi"] = kalman(R, q)
    return I


def lows(I, recent=5, prev=(10, 30)):
    """최근 저점(t−recent+1~t)과 이전 저점(t−b~t−a): 가격·그날 RSI·최근 저점이 며칠 전인지"""
    Lv = I["L"].values
    Rv = I["rsi"].values
    T, N = Lv.shape
    rl = np.full((T, N), np.nan)
    rr = np.full((T, N), np.nan)
    pl = np.full((T, N), np.nan)
    pr = np.full((T, N), np.nan)
    ag = np.full((T, N), -1.0)
    a, b = prev
    for t in range(b, T):
        w1 = Lv[t - recent + 1:t + 1]
        w2 = Lv[t - b:t - a + 1]
        r1 = Rv[t - recent + 1:t + 1]
        r2 = Rv[t - b:t - a + 1]
        ok = ~np.isnan(w1).all(axis=0) & ~np.isnan(w2).all(axis=0)
        if not ok.any():
            continue
        cols = np.where(ok)[0]
        i1 = np.nanargmin(w1[:, cols], axis=0)
        i2 = np.nanargmin(w2[:, cols], axis=0)
        rl[t, cols] = w1[i1, cols]
        rr[t, cols] = r1[i1, cols]
        pl[t, cols] = w2[i2, cols]
        pr[t, cols] = r2[i2, cols]
        ag[t, cols] = recent - 1 - i1
    f = lambda x: pd.DataFrame(x, index=I["C"].index, columns=I["C"].columns)
    return dict(rl=f(rl), rr=f(rr), pl=f(pl), pr=f(pr), age=f(ag))


# ---------------------------------------------------------------- 신호
def _S(setup, stop=None, tplev=None, tpR=np.nan, exit=None, part=None, frac=1.0, maxhold=0, prio=None):
    return dict(setup=setup, stop=stop, tplev=tplev, tpR=tpR, exit=exit, part=part, frac=frac, maxhold=maxhold, prio=prio)


def setup_c1(mk, I, look=10, lo=50.0, ex_rsi=40.0, trend="up", regime=None, maxhold=60, ex_trend=True):
    R = I["rsi"]
    tr_ = I["up"] if trend == "up" else (I["C"] > I["ma200"]) if trend == "above" else pd.DataFrame(True, index=R.index, columns=R.columns)
    was = (R < lo).shift(1).rolling(look, min_periods=1).max().fillna(0).astype(bool)
    sig = tr_ & was & (R.shift(1) < lo) & (R >= lo)
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    ex = R < ex_rsi
    if ex_trend:
        ex = ex | (I["C"] < I["ma200"])
    return _S(uni(mk, sig), exit=ex, maxhold=maxhold, prio=I["mom63"])


def setup_c1_short(mk, I, look=10, hi=50.0, ex_rsi=60.0, maxhold=60):
    R = I["rsi"]
    was = (R > hi).shift(1).rolling(look, min_periods=1).max().fillna(0).astype(bool)
    sig = I["dn"] & was & (R.shift(1) > hi) & (R <= hi)
    ex = (R > ex_rsi) | (I["C"] > I["ma200"])
    return _S(uni(mk, sig), exit=ex, maxhold=maxhold, prio=-I["mom63"])


def setup_c2(mk, I, LW, kind="regular", need_rsi=True, tpR=2.0, maxhold=60, regime=None, bounce=True):
    C = I["C"]
    fresh = (LW["age"] >= 1)                       # 최근 저점이 오늘이 아님(오늘 반등 확인)
    up_day = C > C.shift(1) if bounce else pd.DataFrame(True, index=C.index, columns=C.columns)
    if kind == "regular":
        cond = (LW["rl"] < LW["pl"]) & (C < I["ma50"])
        if need_rsi:
            cond &= LW["rr"] > LW["pr"]
        ex = None
        prio = -I["rsi"]
    else:
        cond = (LW["rl"] > LW["pl"]) & I["up"]
        if need_rsi:
            cond &= LW["rr"] < LW["pr"]
        ex = C < I["ma200"]
        prio = I["mom63"]
    sig = cond & fresh & up_day
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    return _S(uni(mk, sig), stop=LW["rl"], tpR=tpR, exit=ex, maxhold=maxhold, prio=prio)


def setup_c3(mk, I, sig_n=None, slope=5, use_ma=True, regime=None):
    R = I["rsi"]
    sg = I["rsig"] if sig_n is None else R.rolling(sig_n, min_periods=sig_n).mean()
    cross = (R.shift(1) <= sg.shift(1)) & (R > sg)
    sig = cross
    ex = R < sg
    if use_ma:
        sig = sig & (I["ma"] > I["ma"].shift(slope)) & (I["C"] > I["ma"])
        ex = ex | (I["C"] < I["ma"])
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    return _S(uni(mk, sig), exit=ex, maxhold=0, prio=I["mom63"])


def setup_c4(mk, I, V=None, z1=70.0, z2=80.0, mid=50.0, regime=None, partial=True):
    V = I["vrsi"] if V is None else V
    sig = (V.shift(1) <= mid) & (V > mid)
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    part = (V.shift(1) >= z1) & (V < z1) if partial else None
    ex = (V < mid) | ((V.shift(1) >= z2) & (V < z2))
    return _S(uni(mk, sig), exit=ex, part=part, frac=0.5 if partial else 1.0, maxhold=0, prio=I["mom63"])


# ---------------------------------------------------------------- 거래 생성
@njit(cache=True)
def _gen(O, H, L, C, setup, stop0, tplev, exitm, partm, lim, tpR, frac, maxhold, ent_close):
    """exitm: 종가 확인 → 다음 날 시가 전량. partm: 종가 확인 → 다음 날 시가 frac 만큼(한 번만).
    tp(수준 또는 tpR×손절폭): 닿으면 frac<1 이면 frac 만큼, 아니면 전량."""
    T, N = C.shape
    cap = 6000000
    out = np.full((cap, 10), np.nan)
    m = 0
    for n in range(N):
        t = 1
        while t < T:
            if not setup[t - 1, n] or np.isnan(O[t, n]) or np.isnan(C[t, n]):
                t += 1
                continue
            fill = C[t, n] if ent_close else O[t, n]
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
            if not ent_close and not np.isnan(st) and L[t, n] <= st:
                t_exit, p_exit = t, st
            else:
                pend = exitm[t, n]
                ppart = partm[t, n]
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
                    if ppart and t_part < 0:
                        t_part, p_part = s, O[s, n]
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
                    ppart = partm[s, n] and t_part < 0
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
    frac = float(S["frac"])
    arr = _gen(mk["O"].values.astype(np.float64), mk["H"].values.astype(np.float64), mk["L"].values.astype(np.float64), C,
               setup, f(S["stop"]), f(S["tplev"]), b(S["exit"]), b(S["part"]), mk["lim"].values.astype(np.float64),
               float(S["tpR"]), frac, int(S["maxhold"]), bool(S.get("ent_close", False)))
    df = pd.DataFrame(arr, columns=["n", "t", "fill", "stop", "t_part", "p_part", "t_exit", "p_exit", "open", "frac"])
    for c in ("n", "t", "t_part", "t_exit", "open"):
        df[c] = df[c].astype(int)
    # 절반 익절이 일어나지 않은 거래는 전량을 청산가로(frac 무시)
    df["date"] = idx[df.t.values]
    df["exit_date"] = idx[df.t_exit.values]
    df["code"] = cols[df.n.values]
    df["prio"] = S["prio"].reindex(index=idx, columns=cols).values[df.t.values - 1, df.n.values]
    return df


def short_returns(tr, cost):
    """공매도 거래: 매도가 = fill, 환매가 = p_exit. 수익 = (매도 금액 × (1 − 비용) − 환매 금액 × (1 + 비용)) ÷ 매도 금액
    (2026-11-24 03:25 고침: 처음 식 'fill ÷ p_exit − 1'은 가격이 크게 내릴수록 수익이 부풀려지는 잘못된 식이었음)"""
    tr = tr.copy()
    tr["ret"] = (tr.fill * (1 - cost) - tr.p_exit * (1 + cost)) / tr.fill
    tr["hold"] = tr.t_exit - tr.t + 1
    return tr


def date_stats(tr):
    return BU.date_stats(tr)


def key(tag):
    return (tag.replace(' ', '_').replace('+', '').replace('·', '').replace('/', '_').replace('(', '').replace(')', '')
            .replace('%', '').replace(',', '').replace('<', 'lt').replace('>', 'gt').replace('=', ''))


def touch_queue(stage):
    """대기열 2-7 상태 칸의 '마지막 기록' 시각 갱신(규칙 8)"""
    import re
    from datetime import datetime
    q = STRAT.parent / "이틀_일괄실행_대기열.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-7 | 카드웰 RSI |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")


def index_regime(mk):
    """지수 200일선 위(t일 종가 기준) — 다음 날 진입 신호에 곱함"""
    b = (1 + mk["bench"].fillna(0)).cumprod()
    return b > b.rolling(200, min_periods=200).mean()
