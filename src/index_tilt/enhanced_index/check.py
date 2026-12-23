from lib import *; import statsmodels.api as sm; R = []
def smooth(Z, k=6):
    o = np.zeros_like(Z)
    for i in range(i0, T): a = Z[max(i0, i - k + 1):i + 1]; m = u[max(i0, i - k + 1):i + 1]; o[i] = np.where(u[i], (a * m).sum(0) / np.maximum(m.sum(0), 1), 0)
    return z_(np.where(u, o, np.nan))
assert np.allclose(smooth(Zm), pd.read_pickle(W / "final.pkl")["Z"])
def pv(f): p = pd.read_pickle(f).dropna(subset=["p"]); p["k"] = p["d"].dt.to_period("M"); return p.pivot_table(index="k", columns="code", values="p").reindex(index=me.to_period("M"), columns=col).values
Q = ST / "model_leak_check/work"; V = [rk(pv(Q / f"p_mlp_sh{i}.pkl")) for i in range(10)] + [rk(pv(Q / f"p_ca_sh{i}.pkl")) for i in range(5)]; V += [(V[i] + V[10 + i]) / 2 for i in range(5)]
X = pd.DataFrame([ev(tilt(smooth(z_(v))), f"위약{i}")[0] for i, v in enumerate(V)]); X.to_csv(HERE / "results/6b_placebo_6달평균.csv", index=False, encoding="utf-8-sig"); print("보완판 위약 20개 초과 평균·최대", X["전체초과"].mean().round(2), X["전체초과"].max().round(2), "2015~", X["2015~초과"].mean().round(2), X["2015~초과"].max().round(2))
w = tilt(Zm); wf = tilt(smooth(Zm)); Y = {}
for nm, x in (("기본판", w), ("보완판", wf)):
    o, D = ev(x, nm); Y[nm] = D; yy = D.groupby(D.index.year).sum() * 100; top = yy.nlargest(3).index; print(nm, "좋은 해", list(top), "뺀 초과", np.round(nw(D[~D.index.year.isin(top)]), 2), "| 2015~2023", np.round(nw(D["2015":"2023"]), 2), "| 이긴 달", round((D > 0).mean() * 100), "%", "2015~", round((D["2015":] > 0).mean() * 100))
    r, _ = port(x); a, b = mon(r), mIX[1.]; f = sm.OLS(a.values, sm.add_constant(b.values)).fit(cov_type="HAC", cov_kwds={"maxlags": 6}); print("  베타", round(f.params[1], 3), "알파", round(f.params[0] * 1200, 2), round(f.tvalues[0], 2)); k = mon(d["bench"].reindex(idx).fillna(0)["2005-02-01":END]); print("  코스피 대비", np.round(nw(a - k), 2), np.round(nw((a - k)["2015":]), 2), "지수판−코스피", np.round(nw(b - k), 2))
    for lag in (1, 5):
        g = np.arange(i0, T); h = lambda q: pd.Series(L._pw(Rv, okv, rfv, q[g], np.minimum(M[g] + 1 + lag, len(idx) - 1).astype(np.int64), .0025)[0], idx)["2005-03-01":END]; e = mon(h(x)) - mon(h(B)); print("  체결", lag, "일 더 늦게", np.round(nw(e), 2), np.round(nw(e["2015":]), 2))
    A20 = d["A20"]; C = []
    for i in range(T - 38, T - 1): q = np.abs(x[i] - x[i - 1]); j = q > 1e-6; C.append(np.quantile(.5 * np.nan_to_num(A20[i, j]) / q[j], .1))
    print("  담을 수 있는 금액(억)", round(np.median(C) / 1e8), "| 지수 자체", end=" "); C = []
    for i in range(T - 38, T - 1): q = np.abs(B[i] - B[i - 1]); j = q > 1e-6; C.append(np.quantile(.5 * np.nan_to_num(A20[i, j]) / q[j], .1))
    print(round(np.median(C) / 1e8))
# 업종표 문제 크기
unk = SEC.values == "모름"; Zu = np.where(unk[None, :], 0, Zm); a = tilt(Zm, sector=True)
def ev2(x, n): o, D = ev(x, n); Y[n] = D; R.append(o)
ev2(tilt(Zm), "기본판"); ev2(a, "업종 중립(모름도 한 묶음)"); A = a.copy(); A[:, unk] = B[:, unk]; A[i0:] = np.where(u[i0:], A[i0:], 0); s = A.sum(1); print("모름 고정 뒤 합 차이", np.abs(s[i0:] - 1).max().round(6)); ev2(A, "업종 중립(모름은 지수 비중 그대로)")
import lib; f0 = SECv.copy(); G = []
for s in range(20): p = np.random.default_rng(s).permutation(np.where(~unk)[0]); q = f0.copy(); q[np.where(~unk)[0]] = f0[p]; lib.SECv = q; G.append(lib.ev(lib.tilt(Zm, sector=True), f"섞은 업종{s}")[0])
lib.SECv = f0; G = pd.DataFrame(G); print("섞은 업종 20번 평균 초과", G["전체초과"].mean().round(2), "TE", G["전체TE"].mean().round(2), "IR", G["전체IR"].mean().round(2), "2015~", G["2015~초과"].mean().round(2))
for nm, l in (("SPLIT 1", 0),): pass
top = np.abs(np.where(u, w - B, 0)); show(R, C1); pd.DataFrame(R).to_csv(HERE / "results/7_sector.csv", index=False, encoding="utf-8-sig"); pd.to_pickle(Y, W / "Yc.pkl")
