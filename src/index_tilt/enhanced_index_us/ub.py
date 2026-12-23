"""미국 엔진. 한국 점검(base.py)과 같은 방식: 보유액을 하루씩 굴림"""
from guard import *; from scipy.optimize import brentq; DM = ST / "dual_momentum/work"; S0, S1 = "2005-02-01", "2026-08-31"; COST = .001
def raw():
    fn = W / "raw.pkl"
    if fn.exists(): return pd.read_pickle(fn)
    u = pd.read_pickle(DM / "us.pkl"); A, R0, V = u["adj"], u["raw"], u["vol"]; days = A.index; af = A.ffill(); rf = R0.ffill(); r = af / af.shift(1) - 1; q = rf / rf.shift(1) - 1
    ev = pd.read_csv(ST / "data_error_impact/results/1_미국_고친사건.csv"); n = 0
    for t, d in zip(ev["ticker"], pd.to_datetime(ev["date"])):
        if t in r and d in r.index: r.at[d, t] = q.at[d, t]; n += 1
    big = r.abs() >= .8; keep = big & ((r - q).abs() <= .05); r = r.where(~big | keep, 0.).fillna(0.); print("고친 사건", n, "| ±80% 이상", int(big.sum().sum()), "살림", int(keep.sum().sum()))
    dv = (R0 * V).fillna(0.); adv = dv.rolling(60, min_periods=40).mean(); h = af.shift(252).notna(); me = pd.DatetimeIndex(pd.Series(days, days).groupby(days.to_period("M")).last().values); me = me[(me >= "2004-12-01") & (me <= "2026-09-30")]; top = {}
    for d in me: g = A.loc[d].notna() & h.loc[d] & (rf.loc[d] >= 5) & (A.columns != "DHY"); top[d] = adv.loc[d][g].sort_values(ascending=False, kind="stable").head(200)
    # 시총판
    P = pd.read_pickle(ST / "druckenmiller_13f/results/panel_ranked_mcapfix.pkl"); P = P[P["src"] == "S&P500"].copy(); P["yf"] = P["yf"].astype(str); P["t0"] = pd.to_datetime(P["t0"]); CP = P.dropna(subset=["mcap"]).drop_duplicates(["t0", "yf"]).pivot(index="t0", columns="yf", values="mcap"); mem = {t: (g["yf"].nunique(), g["yf"].isin(A.columns).sum()) for t, g in P.drop_duplicates(["t0", "yf"]).groupby("t0")}; topc = {}; full = {}
    for d in me:
        k = CP.index[CP.index <= d]
        if not len(k): continue
        c = CP.loc[k[-1]].dropna(); c = c[c.index.isin(A.columns)]; b = days[days.searchsorted(k[-1], side="right") - 1]; c = c * (rf.loc[d, c.index] / rf.loc[b, c.index]) if False else c * (1 + r.loc[(r.index > b) & (r.index <= d), c.index]).prod(); c = c[A.loc[d, c.index].notna().values & h.loc[d, c.index].values].dropna().sort_values(ascending=False); full[d] = c; topc[d] = c.head(200)
    use = sorted(set().union(*[set(x.index) for z in (top, topc, full) for x in z.values()])); o = dict(R=r[use], live=A[use].notna(), F=(1 + r[use]).cumprod(), top=top, topc=topc, full=full, mem=mem, me=me, days=days, spy=pd.read_pickle(DM / "spy.pkl")); pd.to_pickle(o, fn); return o
D = raw(); days, me = D["days"], D["me"]; cols = D["R"].columns; pos = {c: i for i, c in enumerate(cols)}; RET = D["R"].values
def last_pred(files):
    x = None
    for f in files: p = pd.read_pickle(ST / f)[["d", "code", "p"]].dropna(); x = p if x is None else x.merge(p, on=["d", "code"], suffixes=("", "_")).assign(p=lambda q: q["p"] + q["p_"]).drop(columns="p_")
    x = x.assign(m=x["d"].dt.to_period("M")); x = x[x["d"] == x.groupby("m")["d"].transform("max")]; return {m: g.set_index("code")["p"] for m, g in x.groupby("m")}
PT = {"35": ["ml_cv_label/work/pred2_US_tb_w.pkl", "ml_cv_label/work/pred3_US_tbw_s1.pkl", "ml_cv_label/work/pred3_US_tbw_s2.pkl"], "37": ["ml_tree_rank/work/pred2_US_reg_mkt.pkl", "ml_tree_rank/work/pred3_US_reg_mkt_s1.pkl", "ml_tree_rank/work/pred3_US_reg_mkt_s2.pkl"], "40": ["ml_knn_svm/work/p2_US_knn_mkt3.pkl"], "51": ["cond_autoencoder/work/pred_US_mkt600.pkl"], "57": ["mlp_xs/work/pred_US_mkt_yd.pkl", "mlp_xs/work/pred_US_mkt_yd_s345.pkl"], "61": ["linreg_vs_lgbm/work/pred_US_lin_r2.pkl"], "41": ["ml_knn_svm/work/p3pred_US_regime40_nd.pkl"]}; A6 = [k for k in PT if k != "41"]; _P = {}
def P(k):
    if k not in _P: _P[k] = last_pred(PT[k])
    return _P[k]
def z_(s): n = s.notna().sum(); return ((2 * s.rank() - 1) / max(n, 1) - 1).fillna(0.)
def comp(ks, top): 
    o = {}
    for d in top: q = pd.DataFrame({k: P(k).get(d.to_period("M"), pd.Series(dtype=float)).reindex(top[d].index).rank(pct=True) for k in ks}); q = q.loc[:, q.notna().any()]; o[d] = z_(q.mean(axis=1, skipna=False))
    return o
def weights(z, top, lim=.005):
    o = {}
    for d in top: b = (top[d] / top[d].sum()).values; s = z[d].reindex(top[d].index).values; g = lambda q: np.maximum(0, np.clip(b + lim * (s - q), b - lim, b + lim)); f = lambda q: g(q).sum() - 1; q = brentq(f, -2.5, 2.5, xtol=1e-13); o[d] = pd.Series(g(q), top[d].index)
    return o
bw = lambda top: {d: x / x.sum() for d, x in top.items()}
def sim(w, cost=1., lag=1, end=S1):
    e = days.searchsorted(pd.Timestamp(end), side="right"); act = {days.get_loc(d) + lag: d for d in w if days.get_loc(d) + lag < e}; t0 = min(act); h = np.zeros(len(cols)); cash = 1.; nav = []; trd = []
    for t in range(t0, e):
        h = h * (1 + RET[t]); V = h.sum() + cash; tr = 0.
        if t in act:
            x = np.zeros(len(cols)); s = w[act[t]]; x[[pos[c] for c in s.index]] = s.values; g = x * V - h; tr = np.abs(g).sum(); fee = tr * COST * cost; h = x * V; cash = V - h.sum() - fee
            if cash < 0: h *= 1 + cash / h.sum(); cash = 0.
        nav.append(h.sum() + cash); trd.append(tr / V)
    i = days[t0:e]; return pd.Series(nav, i), pd.Series(trd, i)
def mret(n, a="2005-02"): q = n.groupby(n.index.to_period("M")).last(); return (q / q.shift(1) - 1).dropna()[a:]
def nw(x, L=6): x = np.asarray(x, float); n = len(x); e = x - x.mean(); v = e @ e + 2 * sum((1 - k / (L + 1)) * (e[k:] @ e[:-k]) for k in range(1, L + 1)); return x.mean() * 1200, x.mean() / (v ** .5 / n)
def ev(w, ix, name="", a="2005-02", **k):
    n, t = sim(w, **k); m = mret(n, a); x = (m - ix).dropna(); o = dict(판=name, 연수익=((1 + m).prod() ** (12 / len(m)) - 1) * 100)
    for s, (p, q) in {"전체": (a, "2026"), "~2014": (a, "2014"), "2015~": ("2015", "2026"), "최근5년": ("2021-10", "2026")}.items(): y = x[p:q]; o[s], o[s + "t"] = nw(y); o[s + "IR"] = y.mean() / y.std() * 12 ** .5
    o["TE"] = x.std() * 12 ** .5 * 100; c = x.cumsum(); o["상대낙폭"] = (c - c.cummax().clip(lower=0)).min() * 100; o["회전율"] = t[a:].sum() / 2 / (len(m) / 12); y = x.groupby(x.index.year).sum(); o["이긴해"] = f"{(y > 0).sum()}/{len(y)}"; o["2015~이긴해"] = f"{(y.loc[2015:] > 0).sum()}/{len(y.loc[2015:])}"; return o, x
C1 = ["판", "연수익", "전체", "전체t", "전체IR", "TE", "~2014", "~2014t", "2015~", "2015~t", "최근5년", "최근5년t", "상대낙폭", "회전율", "이긴해", "2015~이긴해"]
def show(R, f): R = pd.DataFrame(R); print(R[C1].round(2).to_string(index=False), flush=True); R.to_csv(HERE / "results" / f, index=False, encoding="utf-8-sig"); return R
