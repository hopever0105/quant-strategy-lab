from lib import *; from concurrent.futures import ThreadPoolExecutor; fin = pd.read_pickle(W / "final.pkl"); K = ["전체초과", "전체t", "전체IR", "2015~초과", "2015~t", "2015~IR", "학습초과", "회전율", "전체TE"]
def ac(Z): return np.mean([np.corrcoef(Z[i][u[i] & u[i - 1]], Z[i - 1][u[i] & u[i - 1]])[0, 1] for i in range(i0 + 1, T)])
cfg = {"기본판": (Zm, {})}
if fin["kw"] or not np.array_equal(fin["Z"], Zm): cfg["최종판"] = (fin["Z"], fin["kw"])
OUT = []
for nm, (Z, kw) in cfg.items():
    p = ac(Z); print(nm, "점수 월간 지속성", round(p, 3)); real, _ = ev(tilt(Z, **kw), nm)
    def one(s):
        g = np.random.default_rng(9000 + s); x = g.standard_normal(N); A = np.zeros((T, N))
        for i in range(i0, T): x = p * x + (1 - p * p) ** .5 * g.standard_normal(N); A[i] = x
        return ev(tilt(z_(A), **kw), f"무작위{s}")[0]
    X = pd.DataFrame([one(s) for s in range(200)]); X["구분"] = nm; OUT.append(X); q = X[K].astype(float).describe(percentiles=[.05, .5, .95]).loc[["mean", "5%", "95%", "max"]]; print(q.round(2).to_string()); print("진짜", {k: round(real[k], 2) for k in K}, "이긴 무작위 비율", {k: round((X[k] < real[k]).mean() * 100, 1) for k in ("전체초과", "전체IR", "2015~초과", "2015~IR")}, flush=True)
    a = tilt(Z, **kw) - B; fx = np.stack([np.prod(1 + Rv[M[i] + 2:(M[i + 1] + 2 if i + 1 < T else len(idx))], 0) - 1 for i in range(T)]); e = min(T - 1, int(np.where(me <= END)[0][-1]))
    ir = (B * fx).sum(1); c = [((np.where(s * a > 0, a, 0) * (fx - ir[:, None])).sum(1)[i0:e].mean() * 1200) for s in (1, -1)]; n = (np.where(u, a, 0) > 0).sum(1)[i0:].mean(); print("비용 전 기여: 더 담은 쪽", round(c[0], 2), "덜 담은 쪽", round(c[1], 2), "더 담은 종목 수", round(n)); P = np.where(u, a, 0) * (fx - ir[:, None])
    P = P[i0:e]; tot = P.sum() * 1200 / len(P); s = pd.Series(P.sum(0) * 1200 / len(P), col).sort_values(); print("종목 기여 상위", s.tail(6).round(2).to_dict(), "하위", s.head(4).round(2).to_dict(), "합", round(tot, 2)); big = B[i0:e] >= .005; print("지수 비중 0.5%p 이상 종목에서", round((P * big).sum() * 1200 / len(P), 2), "그 밖", round((P * ~big).sum() * 1200 / len(P), 2))
pd.concat(OUT).to_csv(HERE / "results/5_random.csv", index=False, encoding="utf-8-sig")
def pv(f): p = pd.read_pickle(f).dropna(subset=["p"]); p["k"] = p["d"].dt.to_period("M"); return p.pivot_table(index="k", columns="code", values="p").reindex(index=me.to_period("M"), columns=col).values
V = {}; Q = ST / "model_leak_check/work"
for i in range(10): V[f"57 위약{i}"] = rk(pv(Q / f"p_mlp_sh{i}.pkl"))
for i in range(5): V[f"51 위약{i}"] = rk(pv(Q / f"p_ca_sh{i}.pkl"))
for i in range(5): V[f"57+51 위약{i}"] = (V[f"57 위약{i}"] + V[f"51 위약{i}"]) / 2
PL = []
for nm, (_, kw) in cfg.items():
    for k, v in V.items(): o, _ = ev(tilt(z_(v), **kw), k); o["구분"] = nm; PL.append(o)
PL = pd.DataFrame(PL); PL.to_csv(HERE / "results/6_placebo.csv", index=False, encoding="utf-8-sig"); print(PL.assign(g=PL["판"].str[:5]).groupby(["구분", "g"])[K].agg(["mean", "max"]).round(2).T.to_string())
