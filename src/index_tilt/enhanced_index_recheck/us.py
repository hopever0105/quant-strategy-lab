from core import *; MY = Path(W).parent
u = pd.read_pickle(ST / "dual_momentum/work/us.pkl"); A, R0, V = (u[k].astype(float) for k in ("adj", "raw", "vol")); days = A.index; me = pd.DatetimeIndex(pd.Series(days, days).groupby(days.to_period("M")).last().values); me = me[(me >= "2004-12-01") & (me <= "2026-08-31")]
Af, Rf = A.ffill(), R0.ffill(); r = Af / Af.shift(1) - 1; q = Rf / Rf.shift(1) - 1; ev = pd.read_csv(ST / "data_error_impact/results/1_미국_고친사건.csv"); print("고친 사건", len(ev)); r_nofix = r.copy()
for t, d in zip(ev["ticker"], pd.to_datetime(ev["date"])): r.loc[d, t] = q.loc[d, t]
def clean(x): b = x.abs() >= .8; k = b & ((x - q).abs() <= .05); return x.mask(b & ~k, 0).fillna(0)
r, r_nofix = clean(r), clean(r_nofix); money = (R0 * V).fillna(0); adv = money.rolling(60, min_periods=40).mean(); has = A.notna(); first = has.values.argmax(0); top, topc = {}, {}
P = pd.read_pickle(ST / "druckenmiller_13f/results/panel_ranked_mcapfix.pkl"); P = P[P["src"] == "S&P500"].dropna(subset=["mcap"]).copy(); P["yf"] = P["yf"].astype(str); P["t0"] = pd.to_datetime(P["t0"]); P = P.drop_duplicates(["t0", "yf"]); G = {t: g.set_index("yf")["mcap"].astype(float) for t, g in P.groupby("t0")}; TT = sorted(G); lv = (1 + r).cumprod()
for d in me:
    i = days.get_loc(d); old = first <= i - 252; g = A.columns[has.values[i] & old & (Rf.values[i] >= 5) & (A.columns != "DHY")]; top[d] = adv.loc[d, g].sort_values(ascending=False, kind="stable").head(200)
    past = [t for t in TT if t <= d]
    if past: c = G[past[-1]]; c = c[c.index.isin(A.columns)]; j = days.searchsorted(past[-1], side="right") - 1; ok = has.loc[d, c.index].values & (first[A.columns.get_indexer(c.index)] <= i - 252); c = c[ok]; topc[d] = (c * lv.loc[d, c.index] / lv.iloc[j][c.index]).sort_values(ascending=False).head(200)
O_ = pd.read_pickle(ST / "enhanced_index_us/work/raw.pkl"); print("앞 과제와 구성이 다른 달: 거래대금", sum(set(top[d].index) != set(O_["top"][d].index) for d in top if d in O_["top"]), "시총", sum(set(topc[d].index) != set(O_["topc"][d].index) for d in topc if d in O_["topc"]), "/", len(top), len(topc))
use = sorted(set().union(*[set(x.index) for z in (top, topc) for x in z.values()])); 
# DB 원자료와 대조
c = "','".join(use); D = DB.sql(f"select 날짜 d, 티커 t, 종가 c, 수정종가 a from us_price where 티커 in ('{c}') and 날짜>='2004-01-01' and 날짜<='2026-08-31'"); D["d"] = pd.to_datetime(D["d"]); D = D.drop_duplicates(["d", "t"])
for k, X in (("c", R0), ("a", A)): Z = D.pivot(index="d", columns="t", values=k).astype(float); W2 = X.reindex(index=Z.index, columns=Z.columns); e = ((W2 / Z - 1).abs() > 1e-4) & Z.notna() & W2.notna() & (Z > 0); print("DB 와 0.01% 넘게 다른 칸", k, int(e.values.sum()), "/", int((Z.notna() & W2.notna()).values.sum()), "한쪽만 있는 칸", int((Z.where(Z > 0).notna() != W2.notna()).values.sum()))
F = {"35": ["ml_cv_label/work/pred2_US_tb_w.pkl", "ml_cv_label/work/pred3_US_tbw_s1.pkl", "ml_cv_label/work/pred3_US_tbw_s2.pkl"], "37": ["ml_tree_rank/work/pred2_US_reg_mkt.pkl", "ml_tree_rank/work/pred3_US_reg_mkt_s1.pkl", "ml_tree_rank/work/pred3_US_reg_mkt_s2.pkl"], "40": ["ml_knn_svm/work/p2_US_knn_mkt3.pkl"], "51": ["cond_autoencoder/work/pred_US_mkt600.pkl"], "57": ["mlp_xs/work/pred_US_mkt_yd.pkl", "mlp_xs/work/pred_US_mkt_yd_s345.pkl"], "61": ["linreg_vs_lgbm/work/pred_US_lin_r2.pkl"]}
M = {k: month_scores(v) for k, v in F.items()}; O = []; live = has[use]; idx = (1 + r[use]).cumprod(); idx0 = (1 + r_nofix[use]).cumprod(); keep = {}
for n, T_, a in (("미국 주 판정(거래대금 가중)", top, "2005-02"), ("미국 보조(시총 가중)", topc, "2011-11")):
    B = {d: x / x.sum() for d, x in T_.items()}; w = {d: pd.Series(tilt(B[d].values, score(list(M.values()), d.to_period("M"), B[d].index)), B[d].index) for d in B}; check(n, w, B)
    for pn, p in (("고친 가격", idx), ("고치기 전", idx0)): R = [run(x, p, live, k) for x, k in ((w, .001), (B, .001), (w, .002), (B, .002))]; O.append(dict(판=n, 가격=pn, **summ(R[0][0][a:], R[1][0][a:], R[2][0][a:], R[3][0][a:], R[0][1][a:])))
O = pd.DataFrame(O); print(O.round(3).T.to_string()); pd.to_pickle((O, RULE), W / "us.pkl")
