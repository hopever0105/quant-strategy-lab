# -*- coding: utf-8 -*-
"""CAN SLIM 보완 2~3용 추가 모듈: 손절 엔진·점수형 선택·요인 (cs_lib 를 고치지 않고 덧붙임)"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

import cs_lib as L

E, F = L.E, L.F
QUANT_FF = (Path(os.environ.get("QUANT_HOME", "quant")) / "cache" / "druck13f" / "ff6_daily.pkl")


def backtest_stop(R, rf_d, W, cost=0.0025, end=None, stop=0.08):
    """E.backtest 와 같되, 보유 중 종가가 그달 기준가(리밸런싱일 종가) 대비 −stop 이하로 떨어지면 그날 종가에 팔고
    (비용 = 그 금액 × 편도 비용률) 남은 기간은 현금(무위험). 다음 리밸런싱에서 다시 고르면 새로 삼(비용 포함).
    오닐: '매수가에서 7~8% 떨어지면 판다'. 월 단위 엔진이라 기준가 = 그달 리밸런싱일 종가(이월 종목도 그 달 시작 가격)."""
    dates = R.index
    rb = sorted(W.keys())
    if end is None:
        end = dates[-1]
    pos = {d: i for i, d in enumerate(dates)}
    rets, turn, nh, trades, nstop = [], {}, {}, {}, {}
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
        tv = float((al.iloc[:, 0] - al.iloc[:, 1]).abs().sum())
        turn[t] = tv / 2.0
        names = set(w.index)
        trades[t] = len(names - prev_names) + len(prev_names - names)
        nh[t] = len(w)
        rf_seg = rfv[i0 + 1:i1 + 1]
        n = len(rf_seg)
        cash0 = 1.0 - w.sum()
        cash = cash0 * np.cumprod(1 + rf_seg)
        if len(w):
            sub = R.iloc[i0 + 1:i1 + 1][w.index].values.copy()
            path = np.cumprod(1 + sub, axis=0)
            hit = path <= 1 - stop
            first = np.where(hit.any(axis=0), hit.argmax(axis=0), n)
            after = np.arange(n)[:, None] > first[None, :]
            sub2 = np.where(after, rf_seg[:, None], sub)
            hold = w.values[None, :] * np.cumprod(1 + sub2, axis=0)
            cst = np.zeros(n)
            for j, d in enumerate(first):
                if d < n:
                    cst[d] += hold[d, j] * cost
            V = hold.sum(axis=1) + cash - np.cumsum(cst)
            stopped = first < n
            nstop[t] = int(stopped.sum())
            live = ~stopped
            drift = pd.Series(hold[-1][live] / V[-1], index=w.index[live])
            prev_names = set(w.index[live])
        else:
            V = cash
            drift = pd.Series(dtype=float)
            nstop[t] = 0
            prev_names = set()
        Vp = np.concatenate([[1.0], V[:-1]])
        g = V / Vp - 1
        g[0] = (1 + g[0]) * (1 - tv * cost) - 1
        rets.append(pd.Series(g, index=dates[i0 + 1:i1 + 1]))
        prev_w = drift
    return dict(ret=pd.concat(rets), turn=pd.Series(turn), n=pd.Series(nh), trades=pd.Series(trades),
                nstop=pd.Series(nstop))


def run_stop(c, W, stop=0.08, cost=None, name=""):
    cost = c["cost"] if cost is None else cost
    bt = backtest_stop(c["r"], c["rf_d"], W, cost=cost, end=c["end"], stop=stop)
    m = E.metrics(bt["ret"], c["rf_d"], c["bench"], bt["turn"], bt["trades"], name=name)
    m["평균 보유 수"] = float(bt["n"].mean())
    m["현금 달 비율"] = float((bt["n"] == 0).mean())
    m["손절 비율"] = float(bt["nstop"].sum() / max(bt["n"].sum(), 1))
    return bt, m


def raw_parts(c, rebal, P=None):
    P = {**L.DEF, **(P or {})}
    rebal = pd.DatetimeIndex(rebal)
    T = L.tech(c)
    raw = {"N": L.at_s(T["near"], c, rebal), "S": L.at_s(T["ud"], c, rebal), "L": L.at_s(T["rs"], c, rebal)}
    Fq = L.fund(c, "q")
    raw["C"] = Fq["qg"].where(Fq["qpos"] == 1).where(Fq["qage"] <= P["qage"])
    Fa = L.fund(c, "a", P["ny"])
    raw["A"] = Fa["a_cagr"]
    raw["Aup"] = Fa["a_up"]
    raw["ROE"] = Fa["roe"]
    mk = L.index_regime(c, P["ma"]).reindex(L.signal_days(c, rebal)).fillna(False)
    mk.index = rebal
    raw["M"] = mk
    return raw


def score_select(c, rebal, parts, raw, need=None, n=20, regime=True, hard=None):
    """점수형: 유니버스 안에서 parts 재료의 백분위 평균이 높은 순 n 종목(1/n).
    need: 값이 있어야 하는 재료(없으면 제외). hard: 반드시 통과할 bool DataFrame 목록"""
    rebal = pd.DatetimeIndex(rebal)
    need = list(set(parts) | set(need or []))
    W = {}
    for t in rebal:
        u = c["uni"][t]
        if regime and not bool(raw["M"].loc[t]):
            W[t] = pd.Series(dtype=float)
            continue
        df = pd.DataFrame({k: raw[k].loc[t].reindex(u) for k in need}).dropna()
        if hard:
            for hv in hard:
                ok = hv.loc[t].reindex(df.index).fillna(False).astype(bool)
                df = df[ok.values]
        if len(df) == 0:
            W[t] = pd.Series(dtype=float)
            continue
        sc = df[list(parts)].rank(pct=True).mean(axis=1)
        top = sc.nlargest(n).index
        W[t] = pd.Series(1.0 / len(top), index=top)
    return W


def kr_factors(c):
    """한국 요인(유니버스 안 동일가중 3분위, 월말 형성·다음 달 일간): 규모(작은−큰, 시가총액), 가치(이익수익률 높은−낮은:
    직전 사업연도 순이익 ÷ 월말 시가총액, 4월부터 새 연도), 모멘텀(12-1 높은−낮은), 시장(코스피 − 무위험)"""
    fn = L.WORK / f"fac_{c['name']}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    A = F.kr_annual().set_index(["code", "fy"])["ni"]
    Ad = A.to_dict()
    mc = c["size"]
    cf = c["cf"]
    R = c["r"]
    rb = list(c["rebal"])
    out = {k: pd.Series(np.nan, index=R.index) for k in ("SMB", "HML", "MOM")}
    ends = rb[1:] + [c["end"]]
    for a, b in zip(rb, ends):
        if a < pd.Timestamp("2014-01-01"):
            continue
        u = list(c["uni"][a])
        days = R.index[(R.index > a) & (R.index <= b)]
        rr = R.loc[days, u]
        m = mc.loc[a].reindex(u) if a in mc.index else pd.Series(np.nan, index=u)
        fy = a.year - 1 if a.month >= 4 else a.year - 2
        ni = pd.Series([Ad.get((x, fy), np.nan) for x in u], index=u)
        ia = cf.index.get_loc(a)
        sig = {"SMB": -m, "HML": ni / m.where(m > 0), "MOM": cf.iloc[ia - 21][u] / cf.iloc[ia - 252][u] - 1}
        for k, s in sig.items():
            s = s.dropna()
            if len(s) < 30:
                continue
            hi = s[s >= s.quantile(2 / 3)].index
            lo = s[s <= s.quantile(1 / 3)].index
            out[k].loc[days] = rr[hi].mean(axis=1) - rr[lo].mean(axis=1)
    f = pd.DataFrame(out)
    f["RF"] = c["rf_d"].reindex(f.index)
    f["Mkt-RF"] = c["bench"].reindex(f.index) - f["RF"]
    pd.to_pickle(f, fn)
    return f


def us_factors():
    return pd.read_pickle(QUANT_FF)


KR_COLS = ["Mkt-RF", "SMB", "HML", "MOM"]
US_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]


def freg(r, f, cols, lags=5):
    import statsmodels.api as sm
    d = pd.concat([r.rename("r"), f], axis=1, join="inner").dropna()
    y = d["r"] - d["RF"]
    m = sm.OLS(y, sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    row = {"알파(연)": m.params["const"] * 252, "알파t": m.tvalues["const"], "R2": m.rsquared, "표본(일)": len(d)}
    for k in cols:
        row[k] = m.params[k]
        row[k + "_t"] = m.tvalues[k]
    return row


def fstr(row, cols):
    return f"알파 {row['알파(연)']:+.1%}(t {row['알파t']:.2f}), R² {row['R2']:.2f} / " + ", ".join(
        f"{k} {row[k]:+.2f}(t {row[k + '_t']:.1f})" for k in cols)
