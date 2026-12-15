# -*- coding: utf-8 -*-
"""v2 검증·감시. 장부 6장 규칙을 시스템에 붙인 것.

- 무작위 대조: 리밸런싱마다 같은 유니버스에서 같은 개수를 무작위로 뽑은 포트폴리오 200개와 비교(비용 없이, 기간 수익 기준)
- 3년 블록: 3년씩 잘라 동일가중을 이긴 블록 수
- 초과수익 t값(뉴이-웨스트, 겹침 3기간)
- 신호 감시: 신호별 '나쁜 20% 뺀 나머지 − 나쁜 20%' 기간 수익 차이, 최근 3년 평균이 0 아래면 경고. 4개 신호 p값은 BH 보정
- 비용 2배, 쏠림 해(2025) 뺀 결과, 상위 5종목 기여 비중
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sst

import config as C
import engine
import signals as SG
import strategies as ST


def period_returns(ctx: ST.Context) -> pd.DataFrame:
    """리밸런싱일 dt 에서 다음 리밸런싱일까지 종목별 수익(상장폐지는 마지막 가격에서 멈춤)."""
    cf = ctx.p.c.ffill()
    ds = list(ctx.dates) + [ctx.p.c.index[-1]]
    a = cf.reindex(ds[:-1]).values
    b = cf.reindex(ds[1:]).values
    return pd.DataFrame(b / a - 1, index=ctx.dates, columns=ctx.p.c.columns)


def nw_t(x: pd.Series, lag: int = 3) -> float:
    x = x.dropna().values
    n = len(x)
    if n < 10:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan


def bh(p: dict, q: float = 0.10) -> dict:
    """벤저미니-호크버그. 반환: {키: 통과 여부}"""
    items = sorted(p.items(), key=lambda kv: kv[1])
    m = len(items)
    k_max = 0
    for i, (_, pv) in enumerate(items, 1):
        if pv <= q * i / m:
            k_max = i
    return {k: i <= k_max for i, (k, _) in enumerate(items, 1)}


def random_control(ctx, sel: dict, n: int = C.V2["n_random"], seed: int = 0) -> dict:
    PR = period_returns(ctx)
    rng = np.random.default_rng(seed)
    strat, rand = [], np.zeros((n, len(ctx.dates)))
    for j, dt in enumerate(ctx.dates):
        el = np.flatnonzero(ctx.eligible(dt).values)
        s = sel[dt]
        names = s[s > 0].index if s.dtype != bool else s[s].index
        k = len(names)
        pr = PR.loc[dt]
        strat.append(pr[names].mean() if k else 0.0)
        if k == 0 or len(el) == 0:
            continue
        prv = pr.values[el]
        for i in range(n):
            rand[i, j] = prv[rng.choice(len(el), size=min(k, len(el)), replace=False)].mean()
    sv = np.prod(1 + np.array(strat))
    rv = np.prod(1 + rand, axis=1)
    return {"전략 누적(비용 전)": sv, "무작위 중앙값": float(np.median(rv)),
            "무작위보다 나은 비율": float((sv > rv).mean())}


def blocks(nav: pd.Series, base: pd.Series, years: int = C.V2["block_years"]) -> pd.DataFrame:
    rows = []
    y0 = nav.index[0].year
    for s in range(y0, nav.index[-1].year + 1, years):
        a = nav[(nav.index.year >= s) & (nav.index.year < s + years)]
        b = base.reindex(a.index)
        if len(a) < 200:
            continue
        rows.append({"구간": f"{s}~{min(s + years - 1, nav.index[-1].year)}",
                     "전략": a.iloc[-1] / a.iloc[0] - 1, "동일가중": b.iloc[-1] / b.iloc[0] - 1})
    df = pd.DataFrame(rows)
    if len(df):
        df["이김"] = df["전략"] > df["동일가중"]
    return df


def signal_monitor(ctx, cut: float = C.CUT, years: int = C.V2["monitor_years"]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """신호별 기간 수익 차이(좋은 쪽 − 나쁜 쪽). 반환: (기간별 차이 표, 요약 표)"""
    PR = period_returns(ctx)
    rows = {}
    for num, name, side in C.SIGNALS:
        out = []
        for dt in ctx.dates:
            el = ctx.eligible(dt)
            v = ctx.S[num].loc[dt].where(el)
            badm = SG.bad_mask(v, side, cut) & el & v.notna()
            good = el & v.notna() & ~badm
            pr = PR.loc[dt]
            out.append(pr[good].mean() - pr[badm].mean() if badm.sum() >= 5 and good.sum() >= 5 else np.nan)
        rows[f"#{num} {name}"] = out
    spread = pd.DataFrame(rows, index=ctx.dates)
    per_year = 52 / C.HOLD_WEEKS
    win = int(round(years * per_year))
    summ = []
    pv = {}
    for k in spread:
        x = spread[k].dropna()
        t = nw_t(x)
        p = 2 * (1 - sst.norm.cdf(abs(t))) if not np.isnan(t) else 1.0
        pv[k] = p
        recent = x.iloc[-win:].mean() if len(x) else np.nan
        summ.append({"신호": k, "기간 평균 차이(연환산)": x.mean() * per_year, "t값": t, "p값": p,
                     f"최근 {years}년 평균(연환산)": recent * per_year,
                     "경고": "최근 3년 거꾸로" if recent < 0 else ""})
    summ = pd.DataFrame(summ)
    passed = bh(pv)
    summ["BH 10% 통과"] = summ["신호"].map(passed)
    return spread, summ


def top_contrib_share(contrib: pd.Series, k: int = 5) -> float:
    pos = contrib[contrib > 0]
    return float(pos.nlargest(k).sum() / pos.sum()) if pos.sum() > 0 else np.nan


def ex_year(nav: pd.Series, base: pd.Series, year: int = 2025) -> dict:
    r = nav.pct_change().fillna(0)
    b = base.reindex(nav.index).pct_change().fillna(0)
    keep = r.index.year != year
    a1, b1 = (1 + r[keep]).prod(), (1 + b[keep]).prod()
    yrs = keep.sum() / 252
    return {"전략 연수익률": a1 ** (1 / yrs) - 1, "동일가중 연수익률": b1 ** (1 / yrs) - 1}


def run_all(ctx: ST.Context, results: dict) -> dict:
    """results: {'ew':…, 'v0':…, 'v1':…, 'v2':…} (strategies.run 결과)"""
    base = results["ew"]["nav"]
    out = {}
    sel = {"v0": ST.v0(ctx), "v1": {d: s.astype(float) for d, s in ST.v1_select(ctx).items()}}
    for v in ("v0", "v1", "v2"):
        if v not in results:
            continue
        nav = results[v]["nav"]
        xr = (nav.reindex(ctx.dates).pct_change().shift(-1) - base.reindex(ctx.dates).pct_change().shift(-1)).dropna()
        o = {"초과수익 t값(NW)": nw_t(xr), "3년 블록": blocks(nav, base),
             "상위 5종목 기여 비중": top_contrib_share(results[v]["contrib"]),
             "2025 뺀 결과": ex_year(nav, base)}
        if v in sel:
            o["무작위 대조"] = random_control(ctx, sel[v])
        out[v] = o
    # 비용 2배
    for v in ("v0", "v1", "v2"):
        if v in results:
            r2 = ST.run(ctx, v, cost=C.COST_ONE_WAY * 2)
            out[v]["비용 2배"] = engine.stats(r2["nav"], r2["turnover"])
    spread, summ = signal_monitor(ctx)
    out["신호 감시"] = summ
    out["신호 기간 차이"] = spread
    return out
