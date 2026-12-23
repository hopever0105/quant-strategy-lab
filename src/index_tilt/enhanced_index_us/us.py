from ub import *; T, TC = D["top"], D["topc"]; B, BC = bw(T), bw(TC); aC = "2011-11"; R = []; X = {}; Z6 = comp(A6, T); print("점수 있는 비율", {k: round(np.mean([P(k).get(d.to_period("M"), pd.Series(dtype=float)).reindex(T[d].index).notna().mean() for d in T]), 3) for k in PT})
I = {c: mret(sim(B, cost=c)[0]) for c in (0., 1., 2., 2.5)}; w6 = weights(Z6, T); assert max(abs(x.sum() - 1) for x in w6.values()) < 1e-9 and min(x.min() for x in w6.values()) >= 0
def run(w, nm, c=1., ix=None, a="2005-02", lag=1): o, x = ev(w, I[c] if ix is None else ix, nm, a, cost=c, lag=lag); R.append(o); X[nm] = x
run(w6, "주 판정: 6개 평균 ±0.50%p"); [run(w6, f"비용 {n}", c) for c, n in ((0., "0"), (2., "0.20%"), (2.5, "0.25%(한국과 같음)"))]
spy = D["spy"].reindex(days).ffill(); ms = mret(spy); q = (I[1.] - ms).dropna(); print("거래대금 가중 지수 − SPY", np.round(nw(q), 2), "2015~", np.round(nw(q["2015":]), 2), "추적오차", round(q.std() * 12 ** .5 * 100, 1)); an = lambda m: round(((1 + m).prod() ** (12 / len(m)) - 1) * 100, 2); print("연수익 지수", an(I[1.]), "SPY", an(ms["2005-02":"2026-08"])); run(w6, "6개 평균 − SPY", ix=ms["2005-02":"2026-08"])
for l in (.0025, .01): run(weights(Z6, T, l), f"참고 ±{l * 100:.2f}%p")
for k in PT: run(weights(comp([k], T), T), f"참고 {k}번만")
run(weights(comp(list(PT), T), T), "참고 41번 더한 7개 평균")
IC = {c: mret(sim(BC, cost=c)[0], aC) for c in (1., 2.)}; ZC = comp(A6, TC); wc = weights(ZC, TC); run(wc, "보조: 시총 가중 6개 평균(2011-11~)", ix=IC[1.], a=aC); run(wc, "보조 비용 0.20%", 2., IC[2.], aC); q = (IC[1.] - ms).dropna(); print("시총 가중 지수 − SPY", np.round(nw(q), 2), "추적오차", round(q.std() * 12 ** .5 * 100, 1)); run(wc, "보조 − SPY", ix=ms[aC:"2026-08"], a=aC); run(w6, "주 판정판을 2011-11~만", a=aC)
show(R, "1_main.csv"); y = X["주 판정: 6개 평균 ±0.50%p"]; Y = pd.DataFrame({"주": y, "시총": X["보조: 시총 가중 6개 평균(2011-11~)"]}).groupby(lambda p: p.year).sum() * 100; print(Y.round(1).T.to_string()); Y.to_csv(HERE / "results/2_years.csv", encoding="utf-8-sig"); print("좋은 해 3개 뺌", np.round(nw(y[~y.index.year.isin(Y["주"].nlargest(3).index)]), 2))
def ac(Z, T): ds = list(T); return np.nanmean([Z[a].reindex(Z[b].index).corr(Z[b]) for a, b in zip(ds[:-1], ds[1:])])
O = []
for nm, Z, TT, ix, a in (("주", Z6, T, I[1.], "2005-02"), ("시총", ZC, TC, IC[1.], aC)):
    p = ac(Z, TT)
    for s in range(200):
        g = np.random.default_rng(9000 + s); x = g.standard_normal(len(cols)); z = {}
        for d in TT: x = p * x + (1 - p * p) ** .5 * g.standard_normal(len(cols)); z[d] = z_(pd.Series(x[[pos[c] for c in TT[d].index]], TT[d].index))
        o, _ = ev(weights(z, TT), ix, str(s), a); o["구분"] = nm; O.append(o)
    q = pd.DataFrame([o for o in O if o["구분"] == nm]); r = [o for o in R if o["판"].startswith("주 판정:" if nm == "주" else "보조: ")][0]; print(nm, "지속성", round(p, 2)); print(q[["전체", "전체t", "2015~", "TE", "회전율"]].describe(percentiles=[.05, .5, .95]).loc[["mean", "5%", "95%", "max"]].round(2).to_string()); print("진짜가 이긴 비율", round((q["전체"] < r["전체"]).mean() * 100, 1), "2015~", round((q["2015~"] < r["2015~"]).mean() * 100, 1), flush=True)
pd.DataFrame(O).to_csv(HERE / "results/3_random.csv", index=False, encoding="utf-8-sig"); pd.to_pickle(X, W / "X.pkl")
# 생존편향 1·3
FC = bw(D["full"]); f = mret(sim(FC, cost=0.)[0], aC); q = (f - ms).dropna(); print("S&P500 살아남은 구성종목 시총 가중 − SPY", np.round(nw(q), 2), "2015~", np.round(nw(q["2015":]), 2), "TE", round(q.std() * 12 ** .5 * 100, 2)); eqw = mret(sim({d: x * 0 + 1 / len(x) for d, x in D["full"].items()}, cost=0.)[0], aC); print("같은 종목 동일가중 연", an(eqw), "시총", an(f), "SPY", an(ms[aC:"2026-08"]))
print("가격 없는 구성종목 %", {str(k.date()): round((1 - b / a) * 100, 1) for k, (a, b) in list(D["mem"].items())[::8]}); print("시총판 종목 수", {str(d.date()): len(x) for d, x in list(D["full"].items())[::24]})
