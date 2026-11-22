# -*- coding: utf-8 -*-
"""보유 기간 성과지표 (매수일 종가에 사서 H년 뒤 4월 마지막 거래일까지 그대로 보유)

- 상장폐지되면 마지막 가격에서 멈추고 남은 기간은 현금(수익 0)으로 둔다 → 모든 지표는 'H년 전체 보유 경험' 기준.
- 일간 지표: 일별 수익률 / 월간 지표(베타·알파·트레이너·정보비율·포착률·승률·오메가·왜도): 월말 수익률
  (소형주는 거래가 드문 날이 있어 일간 베타가 낮게 나오므로 시장 대비 지표는 월간으로 계산)
- 벤치마크: 코스피. 무위험: 한국 3개월 금리.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm


def _block_mdd(pxv, block=252):
    """252거래일 블록마다 최대낙폭 → (블록 수 × 종목) 배열 (양수 크기)"""
    n = pxv.shape[0]
    out = []
    for s in range(0, n - 20, block):
        w = pxv[s:min(s + block + 1, n)]
        pk = np.fmax.accumulate(w, axis=0)
        out.append(-(w / pk - 1).min(axis=0))
    return np.array(out)


def cohort_metrics(px, kospi, rf_d, H):
    """px: 날짜×종목 가격(매수일~종료일, 매수일 값 있음). kospi: 같은 날짜 지수. rf_d: 일별 무위험.
    반환: 종목별 지표 DataFrame, 코스피 같은 지표(Series)"""
    alive = px.notna() & (px.index.values[:, None] <= px.apply(lambda s: s.last_valid_index()).values[None, :])
    pf = px.ffill()
    allpx = pf.copy()
    allpx["__KOSPI__"] = kospi.values
    alive["__KOSPI__"] = True
    P = allpx.values
    A = alive.values
    N = P.shape[0] - 1
    r = P[1:] / P[:-1] - 1
    rf = rf_d.values[1:]
    e = r - rf[:, None]
    ann_rf = rf.mean() * 252

    total = P[-1] / P[0]
    cagr = total ** (1.0 / H) - 1
    maxmult = np.nanmax(P, axis=0) / P[0]

    mu, sd = e.mean(axis=0), r.std(axis=0, ddof=1)
    sr_d = mu / sd
    sharpe = sr_d * np.sqrt(252)
    g3 = pd.DataFrame(e).skew().values
    g4 = pd.DataFrame(e).kurt().values + 3.0
    den = np.sqrt(np.clip(1 - g3 * sr_d + (g4 - 1) / 4.0 * sr_d ** 2, 1e-6, None))
    psr = norm.cdf(sr_d * np.sqrt(N - 1) / den)
    down = np.sqrt((np.clip(e, None, 0) ** 2).mean(axis=0)) * np.sqrt(252)
    sortino = mu * 252 / down

    pk = np.fmax.accumulate(P, axis=0)
    dd = P / pk - 1
    mdd = -dd.min(axis=0)
    calmar = np.where(mdd > 0, cagr / mdd, np.nan)
    ulcer = np.sqrt((dd ** 2).mean(axis=0))
    martin = np.where(ulcer > 0, cagr / ulcer, np.nan)
    # 최장 물림 기간(년): 마지막 고점 이후 지난 거래일 수의 최대 (회복 못 했으면 끝까지)
    idx = np.arange(P.shape[0])[:, None] * np.ones((1, P.shape[1]))
    newhigh = dd >= -1e-12
    last_hi = np.fmax.accumulate(np.where(newhigh, idx, -1), axis=0)
    underwater = ((idx - last_hi).max(axis=0)) / 252.0
    bm = _block_mdd(P)
    sterling = np.where(bm.mean(axis=0) > 0, cagr / bm.mean(axis=0), np.nan)
    burke = np.where((bm ** 2).sum(axis=0) > 0, cagr / np.sqrt((bm ** 2).sum(axis=0)), np.nan)

    # 꼬리: 살아 있는 날만
    ra = np.where(A[1:], r, np.nan)
    q95, q05 = np.nanpercentile(ra, 95, axis=0), np.nanpercentile(ra, 5, axis=0)
    tail = np.where(q05 < 0, q95 / np.abs(q05), np.nan)
    worst = np.where(ra <= q05[None, :], ra, np.nan)
    cvar = np.nanmean(worst, axis=0)
    cvar_ratio = np.where(cvar < 0, cagr / np.abs(cvar), np.nan)

    # 로그가격 추세 R² (상장폐지 전까지)
    lp = np.where(A, np.log(P), np.nan)
    t = np.where(A, idx, np.nan)
    n_ = np.sum(A, axis=0)
    tm, lm = np.nanmean(t, axis=0), np.nanmean(lp, axis=0)
    stt = np.nansum((t - tm) ** 2, axis=0)
    sll = np.nansum((lp - lm) ** 2, axis=0)
    stl = np.nansum((t - tm) * (lp - lm), axis=0)
    slope = stl / stt
    r2 = np.where((stt > 0) & (sll > 0), stl ** 2 / (stt * sll), np.nan)
    r2 = np.where(n_ >= 120, r2, np.nan)
    slope_ann = np.exp(slope * 252) - 1
    clenow = slope_ann * r2
    r2_signed = np.where(slope > 0, r2, 0.0)   # 내려간 매끈한 추세는 0점

    # 1년 구간 승률 (코스피 대비)
    if N > 252 + 20:
        g = P[252:] / P[:-252]
        win1y = (g[:, :-1] > g[:, [-1]]).mean(axis=0)
        win1y = np.append(win1y, np.nan)
    else:
        win1y = np.full(P.shape[1], np.nan)

    # 월간
    dfp = pd.DataFrame(P, index=px.index)
    me = dfp.groupby(dfp.index.to_period("M")).tail(1)
    me = pd.concat([dfp.iloc[[0]], me[me.index > dfp.index[0]]])
    M = me.values
    rm = M[1:] / M[:-1] - 1
    rff = rf_d.groupby(rf_d.index.to_period("M")).sum().reindex(pd.PeriodIndex(me.index[1:], freq="M")).fillna(0).values
    em = rm - rff[:, None]
    xm = em[:, -1]
    xbar = xm.mean()
    sxx = ((xm - xbar) ** 2).sum()
    beta = ((em - em.mean(axis=0)) * (xm - xbar)[:, None]).sum(axis=0) / sxx
    alpha_m = em.mean(axis=0) - beta * xbar
    resid = em - alpha_m - beta * xm[:, None]
    nm = em.shape[0]
    s2 = (resid ** 2).sum(axis=0) / max(nm - 2, 1)
    se_a = np.sqrt(s2 * (1.0 / nm + xbar ** 2 / sxx))
    alpha_ann = alpha_m * 12
    alpha_t = np.where(se_a > 0, alpha_m / se_a, np.nan)
    treynor = np.where(beta > 0.2, em.mean(axis=0) * 12 / beta, np.nan)
    act = rm - rm[:, [-1]]
    ir = act.mean(axis=0) / act.std(axis=0, ddof=1) * np.sqrt(12)
    up, dn = xm + rff > 0, xm + rff < 0
    mkt = rm[:, -1]
    upcap = rm[up].mean(axis=0) / mkt[up].mean() if up.any() else np.full(P.shape[1], np.nan)
    dncap = rm[dn].mean(axis=0) / mkt[dn].mean() if dn.any() else np.full(P.shape[1], np.nan)
    winm = (rm > mkt[:, None]).mean(axis=0)
    pos = np.clip(rm, 0, None).sum(axis=0)
    neg = -np.clip(rm, None, 0).sum(axis=0)
    omega = np.where(neg > 0, pos / neg, np.nan)
    gpr = np.where(neg > 0, rm.sum(axis=0) / neg, np.nan)
    mskew = pd.DataFrame(rm).skew().values

    vol_ann = sd * np.sqrt(252)
    sd_m = vol_ann[-1]
    m2 = sharpe * sd_m - (mu[-1] * 252)     # 같은 위험(코스피 변동성)으로 맞췄을 때 코스피 대비 초과(연, 산술)

    cols = list(allpx.columns)
    D = pd.DataFrame({
        "누적배수": total, "CAGR": cagr, "최고배수": maxmult, "샤프": sharpe, "PSR": psr, "소르티노": sortino,
        "칼마": calmar, "마틴": martin, "스털링": sterling, "버크": burke, "최장물림년": underwater, "MDD": mdd,
        "얼서": ulcer, "변동성": vol_ann, "베타": beta, "트레이너": treynor, "젠센알파": alpha_ann, "알파t": alpha_t,
        "정보비율": ir, "M2": m2, "상승포착": upcap, "하락포착": dncap, "월승률": winm, "1년구간승률": win1y,
        "R2": r2_signed, "추세기울기": slope_ann, "클레노우": clenow, "오메가": omega, "이익고통": gpr,
        "꼬리비율": tail, "월왜도": mskew, "CVaR비율": cvar_ratio,
        "상장폐지": ~A[-5:].all(axis=0),
    }, index=cols)
    ko = D.loc["__KOSPI__"]
    return D.drop(index="__KOSPI__"), ko, ann_rf
