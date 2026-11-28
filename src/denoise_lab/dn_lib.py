# -*- coding: utf-8 -*-
"""BRAIN ⑥ 잡음 제거 가격 - 공용 함수 (데이터 준비·잡음 제거·신호·듀얼 모멘텀 백테스트·검사)

데이터
- bollinger_meanrev/bb_lib.market() 캐시를 그대로 씀 (그 안은 dual_momentum 의 data.py·setup.py, 한국은 ohlc_panel.load()).
  KRX 요청 없음.
- 한국: 월말 시가총액 상위 500(60일 평균 거래대금 1억 원 이상), 우선주·스팩 제외, 상장폐지 포함
- 미국: us_price(ETF 제외) 60일 평균 거래대금 상위 1,000·주가 $5 이상. 상장폐지 종목이 빠져 있어 생존편향 있음

잡음 제거 (모두 '그날까지의 값만' 쓰는 한쪽 방향 필터. 로그 가격에 적용한 뒤 다시 가격으로)
- med5 : 최근 5일 이동중앙값
- kalman: 수준+기울기 2상태 칼만 필터(앞으로만 돌림). 관측 잡음 분산 1, 수준 잡음 lam, 기울기 잡음 lam × 0.01
- wave : 최근 64일 창에 db4 웨이블릿 3단계 분해 → 세부 성분 연한 문턱(보편 문턱, 잡음 크기는 가장 잘게 쪼갠 성분의 MAD)
         → 다시 합친 뒤 창의 마지막 값만 씀(매일 창을 하나씩 밀면서)
- wave2s: 비교용. 전체 기간을 한 번에 웨이블릿 정리(양쪽 방향, 미래 가격이 섞임) → 미래정보가 얼마나 결과를 부풀리는지 보여주기 위한 것.
          실제 전략 판정에는 쓰지 않음
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pywt

HERE = Path(__file__).resolve().parent
BB = HERE.parent / "bollinger_meanrev"
sys.path.insert(0, str(BB))
import bb_lib as B   # noqa: E402

E = B.E
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)


def market(name):
    return B.market(name)          # bollinger_meanrev/work/mk_*.pkl 캐시


# ---------------------------------------------------------------- 잡음 제거
def _logp(mk):
    return np.log(mk["C"].ffill().astype("float64"))


def med(mk, n=5):
    L = _logp(mk)
    return np.exp(L.rolling(n, min_periods=n).median())


def kalman(mk, lam=0.1, slope_ratio=0.01):
    """수준+기울기 칼만(로컬 선형 추세). 종목마다 첫 가격부터 시작. 관측이 없는 날(상장 전)은 NaN"""
    L = _logp(mk)
    Y = L.values
    T, N = Y.shape
    q1, q2, r = lam, lam * slope_ratio, 1.0
    lvl = np.full(N, np.nan)
    slp = np.zeros(N)
    P11 = np.full(N, 1e6); P12 = np.zeros(N); P22 = np.full(N, 1e6)
    out = np.full((T, N), np.nan)
    started = np.zeros(N, bool)
    for t in range(T):
        y = Y[t]
        ok = ~np.isnan(y)
        new = ok & ~started
        lvl[new] = y[new]; slp[new] = 0.0
        P11[new] = 1.0; P12[new] = 0.0; P22[new] = 1.0
        started |= new
        run = ok & started & ~new
        if run.any():
            # 예측
            l_p = lvl[run] + slp[run]
            s_p = slp[run]
            a11 = P11[run] + 2 * P12[run] + P22[run] + q1
            a12 = P12[run] + P22[run]
            a22 = P22[run] + q2
            # 갱신
            S = a11 + r
            k1 = a11 / S
            k2 = a12 / S
            v = y[run] - l_p
            lvl[run] = l_p + k1 * v
            slp[run] = s_p + k2 * v
            P11[run] = (1 - k1) * a11
            P12[run] = (1 - k1) * a12
            P22[run] = a22 - k2 * a12
        out[t, started] = lvl[started]
    return pd.DataFrame(np.exp(out), index=L.index, columns=L.columns)


def _wave_last(X, wavelet="db4", level=3):
    """X: (창 수, 창 길이). 각 창을 웨이블릿 정리하고 마지막 값 반환"""
    co = pywt.wavedec(X, wavelet, level=level, axis=1, mode="symmetric")
    sig = np.median(np.abs(co[-1]), axis=1) / 0.6745
    thr = sig * np.sqrt(2 * np.log(X.shape[1]))
    co2 = [co[0]] + [pywt.threshold(c, thr[:, None], mode="soft") for c in co[1:]]
    rec = pywt.waverec(co2, wavelet, axis=1, mode="symmetric")
    return rec[:, X.shape[1] - 1]


def wave(mk, win=64, wavelet="db4", level=3):
    """한쪽 방향(매일 최근 win 일 창만)"""
    L = _logp(mk)
    Y = L.values
    T, N = Y.shape
    out = np.full((T, N), np.nan)
    from numpy.lib.stride_tricks import sliding_window_view
    for j in range(N):
        y = Y[:, j]
        ok = np.where(~np.isnan(y))[0]
        if len(ok) < win:
            continue
        s = ok[0]
        yy = y[s:]
        if np.isnan(yy).any():          # ffill 했으므로 상장 뒤 NaN 은 없어야 함
            yy = pd.Series(yy).ffill().values
        W = sliding_window_view(yy, win)
        out[s + win - 1:, j] = _wave_last(W, wavelet, level)
    return pd.DataFrame(np.exp(out), index=L.index, columns=L.columns)


def wave_two_sided(mk, wavelet="db4", level=5):
    """비교용(미래정보 포함): 종목 전체 기간을 한 번에 정리"""
    L = _logp(mk)
    out = pd.DataFrame(np.nan, index=L.index, columns=L.columns)
    for c in L.columns:
        y = L[c].dropna()
        if len(y) < 64:
            continue
        co = pywt.wavedec(y.values, wavelet, level=level, mode="symmetric")
        sig = np.median(np.abs(co[-1])) / 0.6745
        thr = sig * np.sqrt(2 * np.log(len(y)))
        co2 = [co[0]] + [pywt.threshold(x, thr, mode="soft") for x in co[1:]]
        rec = pywt.waverec(co2, wavelet, mode="symmetric")[:len(y)]
        out.loc[y.index, c] = rec
    return np.exp(out)


def denoised(mk, method, **kw):
    """캐시. method: raw / med5 / med10 / kalman(lam) / wave / wave2s"""
    tag = method + "".join(f"_{k}{v}" for k, v in sorted(kw.items()))
    fn = WORK / f"dn_{mk['name']}_{tag}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    if method == "raw":
        P = mk["C"].ffill().astype("float64")
    elif method.startswith("med"):
        P = med(mk, int(method[3:]))
    elif method == "kalman":
        P = kalman(mk, **kw)
    elif method == "wave":
        P = wave(mk, **kw)
    elif method == "wave2s":
        P = wave_two_sided(mk, **kw)
    else:
        raise ValueError(method)
    P = P.astype("float32")
    pd.to_pickle(P, fn)
    return P


def noise_stats(mk, P):
    """원래 가격과의 차이: 평균 |로그 차이|, 정제 가격 일간 수익의 변동성 / 원래 변동성, 시차(교차상관 최대 지연)"""
    L = _logp(mk)
    D = np.log(P.astype("float64"))
    U = mk["U"].reindex(L.index).fillna(False)
    diff = (L - D).where(U)
    r0 = L.diff().where(U)
    r1 = D.diff().where(U)
    vr = (r1.std() / r0.std()).median()
    # 시차: 정제 가격 5일 변화가 원래 가격 5일 변화를 몇 일 늦게 따라오는가(종목 표본 200개, 상관 최대 지연)
    rng = np.random.default_rng(0)
    cols = rng.choice(L.columns, size=min(200, L.shape[1]), replace=False)
    a5 = L[cols].diff(5); b5 = D[cols].diff(5)
    cors = {}
    for lag in range(0, 11):
        cors[lag] = pd.concat([a5.stack(), b5.shift(-lag).stack()], axis=1).dropna().corr().iloc[0, 1]
    best = max(cors, key=cors.get)
    return {"평균 |로그 차이|(%)": float(np.nanmean(np.abs(diff.values))) * 100,
            "일간 변동성 비율(정제/원래, 중앙값)": float(vr), "따라오는 시차(일)": best}


# ---------------------------------------------------------------- 듀얼 모멘텀 (mk 에서 직접)
def month_ends(mk):
    """월말 리밸런싱일. 첫 달은 U 가 시작하기 전날의 월말(예: 2000-01-31)부터 — 원래 듀얼 모멘텀과 같은 시작"""
    cidx = mk["C"].index
    u0 = mk["U"].index[0]
    idx = cidx[cidx >= u0 - pd.Timedelta(days=40)]
    s = pd.Series(idx, index=idx)
    me = [pd.Timestamp(x) for x in s.groupby(idx.to_period("M")).max().values]
    pos = {d: i for i, d in enumerate(cidx)}
    me = [t for t in me if pos[t] + 1 < len(cidx) and cidx[pos[t] + 1] >= u0]
    return me[:-1]     # 마지막 달은 끝점으로만


def uni_at(mk, rebal):
    """월말 t 의 유니버스 = 다음 거래일 U (bb_lib.market 이 월말 a 유니버스를 (a, 다음 월말] 에 깔아 둠)"""
    U = mk["U"]
    cidx = mk["C"].index
    pos = {d: i for i, d in enumerate(cidx)}
    upos = {d: i for i, d in enumerate(U.index)}
    out = {}
    cols = U.columns.values
    for t in rebal:
        nxt = cidx[pos[t] + 1]
        if nxt in upos:
            out[t] = pd.Index(cols[U.values[upos[nxt]]])
    return out


def dm_prep(mk, P, skip=21, lookback=252):
    rebal = month_ends(mk)
    uni = uni_at(mk, rebal)
    mom = (P.shift(skip) / P.shift(lookback) - 1).astype("float64")
    rf = mk["rf"]
    rf_stk = E.rf_cum(rf, lookback, skip)
    rf_mkt = E.rf_cum(rf, 252, 0)
    ix = mk["idx"]
    mkt12 = ix / ix.shift(252) - 1
    mkt_on = (mkt12 > rf_mkt).reindex(rebal).fillna(True)
    end = mk["U"].index[-1]
    pts = list(rebal) + [end]
    CF = mk["C"].ffill()
    Pm = CF.loc[pts]
    fwd = (Pm.shift(-1) / Pm - 1).iloc[:-1]
    return dict(rebal=rebal, uni=uni, mom=mom, rf_stk=rf_stk, mkt_on=mkt_on, end=end, fwd=fwd)


def lowvol(mk, uni, win=60, pct=0.2):
    vol = mk["R"].astype("float64").rolling(win, min_periods=int(win * 0.67)).std()
    out = {}
    for t, u in uni.items():
        v = vol.loc[t, u]
        out[t] = v[v < v.quantile(1 - pct)].index
    return out


def dm_run(mk, pp, score=None, q=0.1, s4=False, cost=None, absf=True, mktf=True):
    """D 듀얼(종목 절대+시장 절대). s4=True 면 60일 변동성 상위 20% 제외 유니버스, q 는 상위 비율"""
    uni = lowvol(mk, pp["uni"]) if s4 else pp["uni"]
    s = pp["mom"] if score is None else score
    W = E.select(s, uni, q, abs_thr=pp["rf_stk"] if absf else None, abs_val=pp["mom"] if absf else None,
                 mkt_on=pp["mkt_on"] if mktf else None)
    R = mk["R"].astype("float64").fillna(0.0)
    res = E.backtest(R, mk["rf"], W, cost=mk["cost"] if cost is None else cost, end=pp["end"])
    return res, uni


def dm_metrics(mk, res, name):
    return E.metrics(res["ret"], mk["rf"], bench=mk["bench"], turn=res["turn"], trades=res["trades"], name=name)


def ew_uni(mk, pp, uni=None):
    uni = pp["uni"] if uni is None else uni
    W = {t: pd.Series(1.0 / len(u), index=u) for t, u in uni.items() if len(u)}
    R = mk["R"].astype("float64").fillna(0.0)
    return E.backtest(R, mk["rf"], W, cost=mk["cost"], end=pp["end"])


def alpha_vs(ret, base, rf):
    """전략 월수익을 기준(예: 유니버스 동일가중)에 회귀한 알파(연)·t"""
    a, t, b = E.alpha_t(E.to_month(ret), E.to_month(base.reindex(ret.index).fillna(0.0)), E.to_month(rf.reindex(ret.index).fillna(0.0)))
    return a, t


def diff_test(r1, r2):
    """두 전략 월수익 차이 평균(연)·NW t"""
    d = (E.to_month(r1) - E.to_month(r2.reindex(r1.index).fillna(0.0))).dropna()
    m, t = E.nw_t(d)
    return m * 12, t


def resid(a, b, mask):
    """날짜마다 a 를 b 에 횡단면 회귀한 잔차 (step2_round1.resid 와 같은 식)"""
    a = a.where(mask); b = b.where(mask & a.notna()); a = a.where(b.notna())
    am = a.sub(a.mean(axis=1), axis=0); bm = b.sub(b.mean(axis=1), axis=0)
    beta = (am * bm).sum(axis=1) / (bm * bm).sum(axis=1)
    return am - bm.mul(beta, axis=0)
