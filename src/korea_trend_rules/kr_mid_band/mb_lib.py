# -*- coding: utf-8 -*-
"""시가총액·거래대금 순위 구간별 추세 규칙 검증 공용 모듈 (S-009~). KRX 요청 없음.
데이터: dual_momentum/setup.py kr_ctx()/us_ctx() (한국 = quant/ohlc_panel.load() 수정주가·상장폐지 포함), 시가·고가·저가는 kl_lib 방식."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from numba import njit, prange
HERE = Path(__file__).resolve().parent; STRAT = HERE.parents[1]
for q in ("oscillator_rules/rsi_trend_range", "dual_momentum"): sys.path.insert(0, str(STRAT / q))
import cr_lib as CR  # noqa: E402
K = CR.K
RES, CH, W = HERE / "results", HERE / "charts", HERE / "work"
QUEUE = STRAT.parent / "작업목록.md"
SPLIT = ("2014-12-31", "2015-01-01")


def touch(xid, stage, who="실행"):
    """목록에서 자기 줄 상태만 갱신(쓰기 직전에 다시 읽음)"""
    b = QUEUE.read_bytes().decode("utf-8"); nl = "\r\n" if "\r\n" in b else "\n"; L = b.split(nl)
    for i, x in enumerate(L):
        if x.startswith(f"| {xid} |") and "실행중" in x:
            L[i] = x[:x.rindex("| 실행중")] + f"| 실행중 {time.strftime('%Y-%m-%d %H:%M')} {who} ({stage}) |"
    QUEUE.write_bytes(nl.join(L).encode("utf-8"))


def market(name, top=None):
    """C·O·H·L·amt(거래대금)·RK(시총 순위, 미국은 거래대금 순위)·RA(거래대금 순위)·U. 순위는 월말에 정해 다음 달에 씀"""
    top = top or {"KR": 1000, "US": 2000}[name]
    fn = W / f"mk_{name}_{top}.pkl"
    if fn.exists(): return pd.read_pickle(fn)
    import setup as S, engine as E
    x = S.kr_ctx() if name == "KR" else S.us_ctx()
    uni = E.universe(x["c"], x["amt"], x["rebal"], top, 252, x["exclude"], x["extra"], x.get("size"), x.get("min_adv", 0.0))
    cols = sorted(set().union(*map(set, uni.values()))); idx = x["c"].index; idx = idx[idx >= x["rebal"][0] - pd.Timedelta(days=400)]
    C = x["c"].loc[idx, cols].astype("float64"); amt = x["amt"].reindex(index=idx, columns=cols).astype("float64")
    adv = amt.rolling(60, min_periods=40).mean()
    RK = pd.DataFrame(np.nan, index=idx, columns=cols, dtype="float32"); RA = RK.copy()
    rb = list(x["rebal"]) + [idx[-1] + pd.Timedelta(days=1)]
    for a, b in zip(rb[:-1], rb[1:]):
        u = list(uni[a]); m = np.where((idx >= a) & (idx < b))[0]     # t일(월말 포함) 신호에 쓰는 순위
        s = (x["size"].loc[a] if name == "KR" else adv.loc[a]).reindex(u).rank(ascending=False)
        v = adv.loc[a].reindex(u).rank(ascending=False); j = RK.columns.get_indexer(u)
        RK.values[np.ix_(m, j)] = s.values.astype("float32"); RA.values[np.ix_(m, j)] = v.values.astype("float32")
    if name == "KR":
        import ohlc_panel as OP
        d = OP.load(log=lambda *a: None); O, H, L = (d[k].reindex(index=idx, columns=cols).astype("float64") for k in "ohl")
        lim = pd.Series(np.where(idx < "2015-06-15", .15, .30), index=idx)
    else:
        q = K._us_ohlc(cols, idx) if False else _us_ohlc(cols, idx); O, H, L = q["o"], q["h"], q["l"]; lim = pd.Series(10., index=idx)
    O, H, L = (z.where(z > 0).fillna(C) for z in (O, H, L))
    H = np.maximum(H, np.maximum(O, C)); L = np.minimum(L, np.minimum(O, C)); ok = C.notna()
    mk = dict(name=name, C=C, O=O.where(ok), H=H.where(ok), L=L.where(ok), amt=amt, RK=RK, RA=RA, U=RK.notna(), lim=lim,
              rf=x["rf_d"].reindex(idx).fillna(0.), bench=x["bench"].reindex(idx).fillna(0.), cost=x["cost"], start=x["rebal"][0],
              n_breaks=len(x["breaks"]) if "breaks" in x else None)
    pd.to_pickle(mk, fn); return mk


def _us_ohlc(cols, idx):
    """kl_lib._us_ohlc 와 같은 계산. 공용 캐시를 덮어쓰지 않도록 이 폴더 work 에 저장"""
    old = K.CACHE; K.CACHE = W
    try: return K._us_ohlc(cols, idx)
    finally: K.CACHE = old


# ------------------------------------------------ 추세 규칙 8개: (진입 신호, 청산 신호, 최대 보유일)
def rules(mk):
    C = mk["C"].ffill(); H, L = mk["H"].ffill(), mk["L"].ffill(); ok = mk["C"].notna()
    sma = lambda n: C.rolling(n, min_periods=n).mean()
    ema = lambda x, n: x.ewm(span=n, adjust=False, min_periods=n).mean()
    m20, m50, m60, m150, m200 = (sma(n) for n in (20, 50, 60, 150, 200)); sd = C.rolling(20, min_periods=20).std()
    R = K.rsi(C, 14); up = (C > m200) & (m200 > m200.shift(20))
    cr = lambda a: a & ~a.shift(1, fill_value=False)
    out = {}
    was = (R < 50).shift(1).rolling(10, min_periods=1).max().fillna(0).astype(bool)
    out["RSI 50 회복"] = (up & was & (R.shift(1) < 50) & (R >= 50), (R < 40) | (C < m200), 60)
    for nm, (a, b, s) in {"MACD 12-26-9": (12, 26, 9), "MACD 48-104-36": (48, 104, 36)}.items():
        x = ema(C, a) - ema(C, b); h = x - ema(x, s); out[nm] = ((h.shift(1) <= 0) & (h > 0), h < 0, 0)
    z = C > m20 + .5 * sd; out["볼린저 안쪽 띠 위"] = (cr(z) & (m20 > m20.shift(5)), ~z, 0)
    h55 = C.rolling(55, min_periods=55).max().shift(1); l20 = C.rolling(20, min_periods=20).min().shift(1)
    out["55일 신고가"] = (cr(C > h55), C < l20, 0)
    g = m20 > m60; out["20/60일선 교차"] = (cr(g) & m60.shift(1).notna(), ~g, 0)
    h252 = C.rolling(252, min_periods=200).max().shift(1); out["52주 신고가"] = (cr(C > h252), C < m50, 0)
    hi, lo = H.rolling(252, min_periods=200).max(), L.rolling(252, min_periods=200).min()
    tt = (C > m150) & (C > m200) & (m150 > m200) & (m200 > m200.shift(22)) & (m50 > m150) & (C > m50) & (C >= 1.3 * lo) & (C >= .75 * hi)
    out["추세 템플릿"] = (cr(tt), ~tt & (C < m50), 0)
    return {k: (a & ok, b, n) for k, (a, b, n) in out.items()}


def trades(mk, sig, ex, maxhold=0, start="2001-01-02"):
    S = CR._S(sig & mk["U"], exit=ex, maxhold=maxhold, prio=mk["RK"])
    return K.trade_returns(CR.gen_trades(mk, S, start=start), mk["cost"])


def state(mk, tr):
    """t일 종가에 보유 중(진입 체결일 ≤ t < 청산 체결일)이거나 t일 신호로 다음 날 살 종목"""
    A = np.zeros(mk["C"].shape, bool)
    for n, t, e in tr[["n", "t", "t_exit"]].to_numpy(): A[t - 1:e - 1 if e - 1 >= t else t, n] = True
    return A


@njit(parallel=True, cache=True)
def _band(C, RK, VB, t, te, n, lo, hi, same):
    m = len(t); o = np.full(m, np.nan)
    for i in prange(m):
        s = 0.; k = 0
        for j in range(C.shape[1]):
            r = RK[t[i] - 1, j]
            if not (r >= lo[i] and r <= hi[i]) or j == n[i]: continue
            if same and VB[t[i] - 1, j] != VB[t[i] - 1, n[i]]: continue
            a = C[t[i], j]; b = C[te[i], j]
            if a > 0 and b > 0: s += b / a - 1; k += 1
        if k >= 5: o[i] = s / k
    return o


def nw(y, X=None, lag=None):
    y = np.asarray(y, float); X = np.ones(len(y)) if X is None else sm.add_constant(np.asarray(X, float))
    lag = lag if lag is not None else max(3, int(4 * (len(y) / 100) ** (2 / 9)))
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(lag)})


def event(mk, tr, rk, bands, Cf, VB, allhi):
    """구간별: 같은 기간 같은 구간 평균 종목 / 상위 allhi 전체 평균 종목 / 같은 구간·같은 변동성 5분위 대비 차이"""
    t, te, n = (tr[c].values.astype(np.int64) for c in ("t", "t_exit", "n")); r = rk[t - 1, n]; own = Cf[te, n] / Cf[t, n] - 1; out = []
    for lo, hi in bands:
        m = (r >= lo) & (r <= hi)
        if m.sum() < 100: continue
        T, E, N = t[m], te[m], n[m]; one = np.ones(len(T)); d = {}
        ref = {"전체": _band(Cf, rk, VB, T, E, N, one, one * allhi, False), "구간": _band(Cf, rk, VB, T, E, N, one * lo, one * hi, False),
               "구간·변동성": _band(Cf, rk, VB, T, E, N, one * lo, one * hi, True)}
        q = dict(구간=f"{lo}~{hi}", 거래=int(m.sum()), 보유=float(tr.hold[m].mean()), 비용뒤거래당=float(tr.ret[m].mean()))
        for k, v in ref.items():
            x = pd.Series(own[m] - v).replace([np.inf, -np.inf], np.nan); g = x.groupby(T).mean().dropna()
            q[k + "대비"] = x.mean(); q[k + "_거래t"] = K.mean_t(x)[1]
            f = nw(g.values, lag=max(10, min(120, int(tr.hold[m].mean() * 1.5)))); q[k + "_날짜평균"] = f.params[0]; q[k + "_날짜t"] = f.tvalues[0]
            yy = pd.DatetimeIndex(mk["C"].index)[g.index]; q[k + "_앞"] = g[yy <= SPLIT[0]].mean()
        out.append(q)
    return out


def month_ends(idx, start="2000-12-01"):
    s = pd.Series(idx, index=idx); e = s.groupby(idx.to_period("M")).last(); e = e[e >= start]
    return [d for d in e if d != idx[-1]]


def port(mk, sel, step=1, cost=None, regime=None, off=0, wmat=None):
    """sel: T×N bool(월말 t 종가까지 정보). t+1 종가에 교체, 동일가중(또는 wmat 비중). regime(t)=False 면 현금. 반환 일수익·회전율·종목수"""
    idx = mk["C"].index; cost = mk["cost"] if cost is None else cost
    Cf = mk["C"].ffill(); R = Cf.pct_change(fill_method=None).fillna(0.).values; rf = mk["rf"].values; ok = mk["C"].notna().values
    pos = {int(idx.get_loc(d)) + 1: int(idx.get_loc(d)) for i, d in enumerate(month_ends(idx)) if (i + off) % step == 0}
    w = np.zeros(R.shape[1]); cash = 1.; ret = np.zeros(len(idx)); turn = np.zeros(len(idx)); cnt = {}
    for t in range(min(pos), len(idx)):
        g = w @ R[t] + cash * rf[t]; w = w * (1 + R[t]) / (1 + g); cash = cash * (1 + rf[t]) / (1 + g)
        if t in pos:
            s = pos[t]; tgt = np.zeros_like(w)
            if regime is None or bool(regime[s]):
                j = np.where(sel[s] & ok[t])[0]
                if len(j) >= 5: tgt[j] = 1 / len(j) if wmat is None else wmat[s, j] / wmat[s, j].sum()
                cnt[idx[t]] = len(j)
            x = np.abs(tgt - w).sum(); g = (1 + g) * (1 - cost * x) - 1; turn[t] = x / 2; w = tgt; cash = 1 - tgt.sum()
        ret[t] = g
    r = pd.Series(ret, index=idx).loc[idx[min(pos) + 1]:]
    return dict(r=r, turn=pd.Series(turn, index=idx).reindex(r.index), n=pd.Series(cnt))


def blend(ps):
    """여러 포트폴리오를 같은 비중으로(매일 맞춤으로 근사)"""
    return dict(r=pd.concat([p["r"] for p in ps], axis=1).mean(axis=1), turn=pd.concat([p["turn"] for p in ps], axis=1).mean(axis=1), n=pd.concat([p["n"] for p in ps], axis=1).mean(axis=1))


def monthly(r): return (1 + r).groupby(r.index.to_period("M")).prod() - 1


def stat(mk, p, base=None, seg=None):
    r = p["r"]; r = r if seg is None else r.loc[seg[0]:seg[1]]; q = K.perf(r, mk["rf"]); b = mk["bench"].reindex(r.index)
    o = dict(연수익=q["CAGR"], 샤프=q["샤프"], 낙폭=q["MDD"], 변동성=q["변동성"], 회전율=p["turn"].reindex(r.index).sum() / (len(r) / 252), 종목수=p["n"].loc[r.index[0]:r.index[-1]].mean())
    m, mb, f = monthly(r), monthly(b), monthly(mk["rf"].reindex(r.index)); a = nw((m - f).values, (mb - f).values)
    o.update(지수초과=(m - mb).mean() * 12, 지수초과t=nw((m - mb).values).tvalues[0], 알파=a.params[0] * 12, 알파t=a.tvalues[0], 베타=a.params[1])
    if base is not None:
        x = (m - monthly(base["r"].reindex(r.index))); z = nw(x.values); o.update(구간초과=x.mean() * 12, 구간초과t=z.tvalues[0], IR=x.mean() / x.std() * 12 ** .5)
    y = (1 + r).groupby(r.index.year).prod() - 1; yb = (1 + b).groupby(b.index.year).prod() - 1; o["이긴해"] = f"{int((y > yb).sum())}/{len(y)}"
    return o


def log(s):
    print(s, flush=True)
    with open(HERE / "진행기록.md", "a", encoding="utf-8") as f: f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {s}\n")


from scipy import stats  # noqa: E402
def deflated_sharpe(r, sr_trials_ann, n_trials, ppy=252):
    """Bailey·López de Prado(2014). 시도 샤프(연율)의 분산으로 SR0. 반환 (확률, SR0 연율, 깎은 샤프 연율)."""
    r = pd.Series(r).dropna(); T = len(r)
    sr = r.mean() / r.std()
    g3 = stats.skew(r); g4 = stats.kurtosis(r, fisher=False)
    v = np.var(np.asarray(sr_trials_ann) / np.sqrt(ppy), ddof=1) if len(sr_trials_ann) > 1 else 0.0
    em = 0.5772156649; N = max(n_trials, 2)
    sr0 = np.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z)), float(sr0 * np.sqrt(ppy)), float((sr - sr0) * np.sqrt(ppy))
