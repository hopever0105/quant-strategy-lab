# -*- coding: utf-8 -*-
"""공용: 월간 자료 읽기, 학습/이후 구간, 성과·디플레이티드 샤프, 몬테카를로 엔진(벡터화)."""
import numpy as np, pandas as pd
from scipy import stats
from _paths import RES, CH, WORK

TRAIN = ("2006-01-01", "2015-12-31")
TEST = ("2016-01-01", "2025-12-31")
COST = 0.001  # 보유↔현금 바꿀 때 한쪽 0.10%


def monthly():
    return pd.read_pickle(WORK / "monthly.pkl")


def target():
    k = monthly()["ksm"]
    return k[TRAIN[0]:TEST[1]].dropna()


def sharpe(x, ppy=12):
    x = np.asarray(x, float)
    return x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(ppy)


def perf(r, ppy=12):
    r = pd.Series(r).dropna()
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (ppy / len(r)) - 1
    mdd = (eq / eq.cummax() - 1).min()
    t = r.mean() / r.std(ddof=1) * np.sqrt(len(r))
    return dict(연수익=cagr, 샤프=r.mean() / r.std(ddof=1) * np.sqrt(ppy), 낙폭=mdd, 변동성=r.std(ddof=1) * np.sqrt(ppy), t=t)


def deflated_sharpe(r, sr_trials_per, n_trials, ppy=12):
    """Bailey·López de Prado(2014). lstm_stable/lib.py 와 같은 식(연율화만 ppy). 반환 (확률, SR0 연율, 깎은 샤프 연율)."""
    r = pd.Series(r).dropna(); T = len(r)
    sr = r.mean() / r.std()
    g3 = stats.skew(r); g4 = stats.kurtosis(r, fisher=False)
    v = np.var(sr_trials_per, ddof=1) if len(sr_trials_per) > 1 else 0.0
    em = 0.5772156649; N = max(n_trials, 2)
    sr0 = np.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z)), float(sr0 * np.sqrt(ppy)), float((sr - sr0) * np.sqrt(ppy))


def corr_cols(S, y):
    """S: (..., T, K) 신호, y: (T,) → (..., K) 피어슨 상관"""
    Sc = S - S.mean(axis=-2, keepdims=True)
    yc = y - y.mean()
    num = np.einsum("...tk,t->...k", Sc, yc)
    den = np.sqrt((Sc ** 2).sum(axis=-2)) * np.sqrt((yc ** 2).sum())
    return num / den


def timing_returns(sig, y, cost=COST):
    """sig: (..., T) 실수 신호(그달 초에 알고 있음), y: (T,) 그달 수익 → 보유(>0)/현금 월수익"""
    pos = (sig > 0).astype(float)
    prev = np.concatenate([np.zeros(pos.shape[:-1] + (1,)), pos[..., :-1]], axis=-1)
    return pos * y - cost * np.abs(pos - prev)


def run_mc(y_tr, y_te, n_sig=20, reps=2000, seed=0, true_ic=None):
    """가짜 신호 n_sig개 × reps번. 학습 상관 |최대| 고르기 → 이후 상관·샤프. true_ic 주면 진짜 신호 1개 추가(맨 끝 열)."""
    rng = np.random.default_rng(seed)
    T1, T2 = len(y_tr), len(y_te)
    S = rng.standard_normal((reps, T1 + T2, n_sig))
    if true_ic is not None:
        y = np.concatenate([y_tr, y_te]); z = (y - y.mean()) / y.std()
        e = rng.standard_normal((reps, T1 + T2))
        tr = true_ic * z + np.sqrt(1 - true_ic ** 2) * e
        S = np.concatenate([S, tr[..., None]], axis=-1)
    c_tr = corr_cols(S[:, :T1], y_tr)
    c_te = corr_cols(S[:, T1:], y_te)
    pick = np.abs(c_tr).argmax(axis=1)
    idx = np.arange(reps)
    sgn = np.sign(c_tr[idx, pick])
    best_tr = c_tr[idx, pick] * sgn
    best_te = c_te[idx, pick] * sgn
    chosen = S[idx, :, pick] * sgn[:, None]
    r_tr = timing_returns(chosen[:, :T1], y_tr)
    r_te = timing_returns(chosen[:, T1:], y_te)
    # 시도별 학습 샤프(부호 맞춘 것) — 디플레이티드 샤프 분산 추정용
    sg_all = np.sign(c_tr)[:, None, :] * S[:, :T1]
    r_all = timing_returns(np.moveaxis(sg_all, -1, -2), y_tr)  # (reps, K, T1)
    sr_all_tr = sharpe(r_all)
    return dict(c_tr=c_tr, c_te=c_te, pick=pick, best_tr=best_tr, best_te=best_te,
                sr_tr=sharpe(r_tr), sr_te=sharpe(r_te), r_tr=r_tr, r_te=r_te, sr_all_tr=sr_all_tr)


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def features():
    """보완 2 의 실제 지표 20개(step3_r2.py 와 같은 식). 반환: 그달 초에 아는 값(전월 말) DataFrame."""
    m = monthly()
    k = m["ksm"]; kp = (1 + k.fillna(0)).cumprod()
    ew = m["ewm"]; rm = m["rm"]; cm = m["cm"]
    F = {}
    for n in (1, 3, 6, 9, 12): F[f"코스피 {n}개월 수익"] = kp.pct_change(n)
    for n in (3, 6, 10, 12): F[f"코스피/{n}개월 평균"] = kp / kp.rolling(n).mean() - 1
    for n in (3, 6, 12): F[f"코스피 {n}개월 변동성"] = k.rolling(n).std()
    F["변동성 3/12개월 비"] = k.rolling(3).std() / k.rolling(12).std()
    spr = (ew - k)
    for n in (1, 3, 12): F[f"동일가중-코스피 {n}개월"] = spr.rolling(n).sum()
    ma10 = cm.rolling(10).mean()
    F["10개월선 위 종목 비율"] = (cm > ma10).where(cm.notna() & ma10.notna()).mean(axis=1)
    F["종목 수익 흩어짐"] = rm.std(axis=1)
    F["상승 종목 비율"] = (rm > 0).where(rm.notna()).mean(axis=1)
    F["코스피 12-1 모멘텀"] = kp.shift(1).pct_change(11)
    return pd.DataFrame(F).shift(1)
