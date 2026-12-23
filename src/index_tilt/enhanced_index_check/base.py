"""앞 과제 함수를 부르지 않는 독립 계산. 원자료: ohlc_clean.pkl, DB 시가총액, 저장된 예측 파일. 원화 보유액을 하루씩 굴린다"""
from guard import *; from scipy.optimize import brentq; Q = ST.parents[1] / "quant"; FIX = (HERE / "ohlc_clean_fixed.pkl")
S0, S1 = "2005-02-01", "2026-08-31"; COST = .0025
def raw():
    fn = W / "raw.pkl"
    if fn.exists(): return pd.read_pickle(fn)
    o = pd.read_pickle(Q / "cache/ohlc_clean.pkl"); C = o["c"].astype(float); C = C.where(C > 0); A = o["amt"].astype(float).reindex_like(C); days = C.index; me = pd.DatetimeIndex(pd.Series(days, days).groupby(days.to_period("M")).last().values); me = me[(me >= "2004-12-01") & (me < days[-1])]
    sys.path.insert(0, str(Q / "backfill")); from bf_common import connect; con = connect(); X = []
    for d in me:
        s = d.strftime("%Y-%m-%d")
        for p, q in ((1, f"SELECT ISU_CD code, MKTCAP v FROM krx_stock_daily WHERE BAS_DD='{s}'"), (2, f"SELECT 종목코드 code, 시가총액 v FROM kor_ohlcv_raw WHERE 날짜='{s}'"), (3, f"SELECT 종목코드 code, 시가총액 v FROM kor_price_delisted WHERE 날짜='{s}'")): x = pd.read_sql(q, con); x["p"], x["d"] = p, d; X.append(x)
    X = pd.concat(X); X["v"] = pd.to_numeric(X["v"], errors="coerce"); X = X[X["v"] > 0].sort_values(["d", "code", "p"]).drop_duplicates(["d", "code"]); cap = X.pivot(index="d", columns="code", values="v").reindex(index=me, columns=C.columns)
    nm = pd.read_csv(Q / "cache/larry/listing_info_v4.csv", dtype=str).drop_duplicates("code").set_index("code")["name"].fillna(""); bad = {c for c in C.columns if not c.endswith("0")} | set(nm[nm.str.contains("스팩")].index)
    F = C.ffill(); adv = A.fillna(0).rolling(60, min_periods=40).mean(); top = {}
    for d in me:
        i = days.get_loc(d); g = C.iloc[i].notna() & F.iloc[i - 252].notna() & (adv.iloc[i] > 1e8) & ~C.columns.isin(list(bad)); top[d] = cap.loc[d][g].dropna().sort_values(ascending=False, kind="stable").head(200)
    use = sorted(set().union(*[set(t.index) for t in top.values()])); fx = pd.read_pickle(FIX) if FIX.exists() else None; r = dict(C=C[use], A=A[use].fillna(0), top=top, me=me, days=days, fixC=None if fx is None else fx["c"].astype(float).where(lambda z: z > 0).reindex(index=days, columns=use)); pd.to_pickle(r, fn); return r
D = raw(); days, me, top = D["days"], D["me"], D["top"]; cols = D["C"].columns; pos = {c: i for i, c in enumerate(cols)}; Fp = D["C"].ffill(); RET = (Fp / Fp.shift(1) - 1).fillna(0).values; LIVE = D["C"].notna().values; LASTD = len(days) - 1 - LIVE[::-1].argmax(0); AMT = D["A"].values
def last_pred(files, inv=False):
    x = None
    for f in files:
        p = pd.read_pickle(f)[["d", "code", "p"]].dropna(); x = p if x is None else x.merge(p, on=["d", "code"], suffixes=("", "_")).assign(p=lambda q: q["p"] + q["p_"]).drop(columns="p_")
    x = x.assign(m=x["d"].dt.to_period("M")); x = x[x["d"] == x.groupby("m")["d"].transform("max")]; return {m: g.set_index("code")["p"] * (-1 if inv else 1) for m, g in x.groupby("m")}
PT = {"57": ["mlp_xs/work/pred_KR_mkt_yd.pkl", "mlp_xs/work/pred_KR_mkt_yd_s345.pkl"], "51": ["cond_autoencoder/work/pred_KR_mkt600.pkl"], "37": ["ml_tree_rank/work/pred2_KR_reg_mkt.pkl", "ml_tree_rank/work/pred3_KR_reg_mkt_s1.pkl", "ml_tree_rank/work/pred3_KR_reg_mkt_s2.pkl"], "35": ["ml_cv_label/work/pred2_KR_tb_w.pkl", "ml_cv_label/work/pred3_KR_tbw_s1.pkl", "ml_cv_label/work/pred3_KR_tbw_s2.pkl"], "40": ["ml_knn_svm/work/p2_KR_knn_mkt3.pkl"], "61": ["linreg_vs_lgbm/work/pred_KR_lin_r2.pkl"]}
_P = {}
def P(k):
    if k not in _P: _P[k] = last_pred([ST / f for f in PT[k]])
    return _P[k]
def comp(ks, get=P):
    """달마다: 모형별 200종목 안 백분위의 평균 → 다시 순위 → (−1, 1)"""
    out = {}
    for d in me:
        T_ = top[d].index; q = pd.DataFrame({k: (get(k).get(d.to_period("M"), pd.Series(dtype=float))).reindex(T_).rank(pct=True) for k in ks}); q = q.loc[:, q.notna().any()]; s = q.mean(axis=1, skipna=False) if q.shape[1] else pd.Series(np.nan, T_); r = s.rank(); n = s.notna().sum(); out[d] = ((2 * r - 1) / max(n, 1) - 1).fillna(0.)
    return out
def weights(z, lim=.005, prop=False):
    out = {}
    for d in me:
        b = (top[d] / top[d].sum()).values; s = z[d].reindex(top[d].index).values; c = np.minimum(lim, b) if prop else np.full(len(b), lim); f = lambda q: (np.maximum(0, np.minimum(b + c, np.maximum(b - c, b + c * (s - q)))) - b).sum(); q = brentq(f, -2.5, 2.5, xtol=1e-13) if f(-2.5) * f(2.5) < 0 else 0.; out[d] = pd.Series(np.maximum(0, np.minimum(b + c, np.maximum(b - c, b + c * (s - q)))), top[d].index)
    return out
BW = {d: top[d] / top[d].sum() for d in me}
def sim(w, cost=1., lag=1, aum=None, part=None, ret=None, live=None, end=S1):
    """보유액(원)을 하루씩 굴림. aum·part 가 있으면 그날 거래대금×part 까지만 사고팔고 남은 것은 다음 날로"""
    R = RET if ret is None else ret; Lv = LIVE if live is None else live; e = days.searchsorted(pd.Timestamp(end), side="right"); act = {days.get_loc(d) + lag: d for d in me if days.get_loc(d) + lag < e}; t0 = min(act); h = np.zeros(len(cols)); cash = 1.; nav = []; trd = []; tgt = None; first = True
    for t in range(t0, e):
        h = h * (1 + R[t]); V0 = h.sum() + cash; tr = 0.
        if tgt is not None: tgt = tgt * (1 + R[t])
        if t in act: x = np.zeros(len(cols)); s = w[act[t]]; x[[pos[c] for c in s.index]] = s.values; tgt = np.where(Lv[t], x, 0) * V0
        if tgt is not None:
            g = tgt * (V0 / max(tgt.sum(), 1e-12) if part else 1) - h; g = np.where(Lv[t], g, np.where(t > LASTD, -h, 0.)) if part else g
            if part and not first: m = part * AMT[t] / aum * V0; g = np.where(t > LASTD, g, np.clip(g, -m, m))
            if part: b, s = g[g > 0].sum(), -g[g < 0].sum(); k = min(1., max(0., cash + s) / b) if b > 0 else 1.; g = np.where(g > 0, g * k, g)
            tr = np.abs(g).sum(); fee = tr * COST * cost; h = h + g; cash = V0 - h.sum() - fee
            if cash < 0 and not part: h *= 1 + cash / h.sum(); cash = 0.
            if part is None: tgt = None
            first = False
        nav.append(h.sum() + cash); trd.append(tr / V0)
    nav = pd.Series(nav, days[t0:e]); return nav, pd.Series(trd, nav.index)
def mret(nav): q = nav.groupby(nav.index.to_period("M")).last(); return (q / q.shift(1) - 1)["2005-02":]
def nw(x, L=6):
    x = np.asarray(x, float); n = len(x); e = x - x.mean(); v = e @ e + 2 * sum((1 - k / (L + 1)) * (e[k:] @ e[:-k]) for k in range(1, L + 1)); return x.mean() * 1200, x.mean() / (v ** .5 / n)
_I = {}
def index(**k):
    q = tuple(sorted((a, b if not isinstance(b, np.ndarray) else id(b)) for a, b in k.items())); 
    if q not in _I: _I[q] = mret(sim(BW, **k)[0])
    return _I[q]
def ev(w, name="", ix=None, **k):
    n, t = sim(w, **k); m = mret(n); I = index(**{a: b for a, b in k.items() if a not in ("aum", "part")}) if ix is None else ix; x = (m - I).dropna(); o = dict(판=name, 연수익=((1 + m).prod() ** (12 / len(m)) - 1) * 100)
    for s, (a, b) in {"전체": ("2005", "2026"), "학습": ("2005", "2014"), "2015~": ("2015", "2026"), "최근5년": ("2021-10", "2026")}.items(): y = x[a:b]; o[s], o[s + "t"] = nw(y); o[s + "IR"] = y.mean() / y.std() * 12 ** .5
    o["TE"] = x.std() * 12 ** .5 * 100; o["회전율"] = t[t.index >= S0].sum() / 2 / (len(m) / 12); return o, x
C1 = ["판", "연수익", "전체", "전체t", "전체IR", "TE", "학습", "학습IR", "2015~", "2015~t", "최근5년", "최근5년t", "회전율"]
def show(R, f=None): R = pd.DataFrame(R); print(R[[c for c in C1 if c in R]].round(3).to_string(index=False), flush=True); f and R.to_csv(HERE / "results" / f, index=False, encoding="utf-8-sig"); return R
