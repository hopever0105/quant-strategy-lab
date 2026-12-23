from base import *; import statsmodels.api as sm; c1 = pd.read_pickle(W / "c1.pkl"); w, x0 = c1["w"], c1["x"]; Z = comp(["37", "51", "57"]); R = []; R.append(ev(w, "기본판")[0]); I = index()
# 요인 점수
F = Fp.values; r = RET; ix = {d: days.get_loc(d) for d in me}; FS = {}
for d in me:
    i = ix[d]; j = [pos[c] for c in top[d].index]; FS[d] = pd.DataFrame(dict(규모=np.log(top[d].values), 저변동=-r[i - 119:i + 1][:, j].std(0), 모멘텀=F[i - 21, j] / F[i - 252, j] - 1, 한달반전=-(F[i, j] / F[i - 21, j] - 1)), top[d].index)
hold = {}
for a, b in zip(me[:-1], me[1:]): hold[a] = pd.Series(F[ix[b] + 1] / F[ix[a] + 1] - 1, cols) if ix[b] + 1 < len(days) else None
def book(f, sign):
    o = {}
    for d in me: v = FS[d][f].dropna(); q = v.rank(pct=True); s = q[q > .7].index if sign > 0 else q[q <= .3].index; o[d] = pd.Series(1 / len(s), s)
    return mret(sim(o, cost=0.)[0])
FF = pd.DataFrame({f: book(f, 1) - book(f, -1) for f in ("규모", "저변동", "모멘텀", "한달반전")}); FF.insert(0, "지수", index(cost=0.)); print("요인 연수익", (FF.mean() * 1200).round(1).to_dict())
def reg(y, C): q = pd.concat([y.rename("y"), FF[C]], axis=1).dropna(); f = sm.OLS(q["y"], sm.add_constant(q[C])).fit(cov_type="HAC", cov_kwds={"maxlags": 6}); return f
G = []
for s, y in (("2005~", x0), ("2015~", x0["2015":]), ("2005~2014", x0[:"2014"])):
    for C in (["지수"], ["지수", "규모", "저변동", "모멘텀"], list(FF)): f = reg(y, C); G.append(dict(기간=s, 요인="+".join(C), 남는초과=f.params["const"] * 1200, t=f.tvalues["const"], R2=f.rsquared, **{"b_" + c: f"{f.params[c]:.3f}({f.tvalues[c]:.1f})" for c in C}))
G = pd.DataFrame(G); print(G.round(2).to_string(index=False)); G.to_csv(HERE / "results/4_factor.csv", index=False, encoding="utf-8-sig")
# 점수와 요인의 상관, 요인을 뺀 점수
print("점수-요인 순위상관", pd.DataFrame({d: FS[d].rank().corrwith(Z[d]) for d in me}).T.mean().round(2).to_dict()); ZR = {}
for d in me: A = FS[d].rank(pct=True).fillna(.5) * 2 - 1; A["c"] = 1.; b = np.linalg.lstsq(A.values, Z[d].values, rcond=None)[0]; e = pd.Series(Z[d].values - A.values @ b, A.index).rank(); ZR[d] = (2 * e - 1) / len(e) - 1
R.append(ev(weights(ZR), "요인 뺀 점수")[0])
for f in ("저변동", "모멘텀", "한달반전"): R.append(ev(weights({d: ((2 * FS[d][f].rank() - 1) / FS[d][f].notna().sum() - 1).fillna(0.) for d in me}), f"{f}만으로 기울임")[0])
o, xp = ev(weights(Z, prop=True), "⑨ 한도=0.5%p와 지수 비중 중 작은 쪽"); R.append(o); o2, _ = ev(weights(Z, prop=True), "⑨ 비용 2배", cost=2.); R.append(o2)
# 한도가 지수 비중에 비례(±50%), 액티브 비중을 기본판과 비슷하게
wr = {}
for d in me: b = (top[d] / top[d].sum()).values; s = Z[d].values; f = lambda q: (b * np.clip(1 + (s - q), 0, 2)).sum() - 1; q = brentq(f, -2, 2); wr[d] = pd.Series(b * np.clip(1 + .5 * (s - q), 0, None), top[d].index); wr[d] /= wr[d].sum()
R.append(ev(wr, "적기 한도를 지수 비중의 ±50%로")[0]); act = lambda v: np.mean([(v[d] - BW[d]).abs().sum() / 2 for d in me]); print("액티브 비중", {k: round(act(v) * 100, 1) for k, v in (("기본", w), ("비중 이하", weights(Z, prop=True)), ("±50%", wr))})
# 고친 가격
FC = D["fixC"]; Fq = FC.ffill(); RF_ = (Fq / Fq.shift(1) - 1).fillna(0).values; LF = FC.notna().values; o, xf = ev(w, "⑩ 고친 가격", ret=RF_, live=LF); R.append(o); R.append(ev(w, "⑩ 비용 2배", ret=RF_, live=LF, cost=2.)[0]); oe, xe = ev(w, "적기 고친 가격 2026-11까지", ret=RF_, live=LF, end="2026-11-30"); R.append(oe); print("고친 가격 9월 이후 월 초과 %p", (xe["2026-06":] * 100).round(2).to_dict()); n = (np.abs(RF_ - RET) > 1e-4) & (days >= S0)[:, None] & (days <= S1)[:, None]; print("바뀐 칸(상위 200에 든 적 있는 종목)", n.sum(), "종목", n.any(0).sum())
# 바뀐 칸이 실제 들고 있던 종목에 걸렸나
h = 0
for a, b in zip(me[:-1], me[1:]): j = [pos[c] for c in w[a][w[a] > 0].index]; h += n[ix[a] + 2:ix[b] + 2][:, j].sum()
print("그 중 들고 있던 때", h)
T_ = show(R, "5_other.csv")
# 기여(비용 전)
SEC = pd.read_pickle(ST / "enhanced_index/work/sector.pkl"); SEC = SEC if isinstance(SEC, pd.Series) else pd.Series(SEC); K = []
for d in me[:-1]:
    if hold[d] is None or d > pd.Timestamp("2026-07-31") or d < pd.Timestamp("2005-01-01"): continue
    a = w[d] - BW[d]; q = hold[d].reindex(a.index).fillna(0); m = (BW[d] * q).sum(); K.append(pd.DataFrame(dict(d=d, code=a.index, a=a.values, b=BW[d].values, c=(a * (q - m)).values, r=np.arange(1, len(a) + 1))))
K = pd.concat(K); nM = K["d"].nunique(); u = 1200 / nM; K["업종"] = K["code"].map(SEC).fillna("모름"); K["순위"] = pd.cut(K["r"], [0, 10, 50, 100, 200], labels=["1~10위", "11~50위", "51~100위", "101~200위"]); k15 = K[K["d"] >= "2014-12-01"]; u15 = 1200 / k15["d"].nunique()
print("비용 전 초과", round(K["c"].sum() * u, 2), "2015~", round(k15["c"].sum() * u15, 2)); OUT = []
for g in ("순위", "업종"): t = pd.DataFrame({"전체": K.groupby(g, observed=True)["c"].sum() * u, "2015~": k15.groupby(g, observed=True)["c"].sum() * u15, "평균 지수비중%": K.groupby(g, observed=True)["b"].sum() * 100 / nM, "평균 기울기%p": K.groupby(g, observed=True)["a"].sum() * 100 / nM}).round(2); print(t.sort_values("전체", ascending=False).to_string()); OUT.append(t.assign(구분=g))
pd.concat(OUT).to_csv(HERE / "results/6_contrib.csv", encoding="utf-8-sig")
s = K["c"].sort_values(ascending=False).values; cs = np.cumsum(s); N_ = len(s); tot = s.sum()
for p in (.01, .05): n = int(N_ * p); print(f"상위 {p:.0%} 종목-달 {n}개 뺌", round((tot - s[:n].sum()) * u, 2), "하위도 같이 뺌", round((tot - s[:n].sum() - s[-n:].sum()) * u, 2))
sc = K.groupby("code")["c"].sum().sort_values(ascending=False); print("종목", len(sc))
for p in (.01, .05): n = int(len(sc) * p); print(f"상위 {p:.0%} 종목 {n}개 뺌", round((sc.sum() - sc.iloc[:n].sum()) * u, 2), "하위도 같이", round((sc.sum() - sc.iloc[:n].sum() - sc.iloc[-n:].sum()) * u, 2))
print("플러스 종목 비율", round((sc > 0).mean() * 100)); sa = K.groupby(["d", "업종"]).agg(a=("a", "sum"), b=("b", "sum")); K["q"] = K["c"] / K["a"].replace(0, np.nan); K["qb"] = K["q"] * K["b"]; sr = K.groupby(["d", "업종"]).agg(a=("a", "sum"), b=("b", "sum"), qb=("qb", "sum")); al = (sr["a"] * sr["qb"] / sr["b"]); print("업종 배분 몫", round(al.sum() * u, 2), "업종 안 종목 고르기 몫", round((tot - al.sum()) * u, 2), "2015~", round(al[al.index.get_level_values(0) >= "2014-12-01"].sum() * u15, 2), round((k15["c"].sum() - al[al.index.get_level_values(0) >= "2014-12-01"].sum()) * u15, 2)); pd.to_pickle(dict(xp=xp, xf=xf, FF=FF), W / "c4.pkl")
