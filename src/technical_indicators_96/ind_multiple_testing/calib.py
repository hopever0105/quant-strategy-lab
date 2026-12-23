# -*- coding: utf-8 -*-
"""4단계: 재표본 시험의 합격선 바로잡기(이중 부트스트랩) + 학습 상위권만의 검증 시험"""
src = open("analyze.py", encoding="utf-8").read().split("AUX = {")[0]; exec(src.replace("Path(__file__)", "Path('analyze.py')")); D = pd.read_csv(RES / "2_final_all.csv"); P = {k: pd.read_pickle(H / f"work/t_{k}.pkl") for k in IDS}; fin = np.concatenate([P[k]["T"]["최종판"].values for k in IDS]); F_ = np.flatnonzero(fin); NS = 1000; out, S2 = [], []
def fake(T, n, L=6):
    ix = np.empty((n, T), int); ix[:, 0] = rng.integers(0, T, n)
    for t in range(1, T): z = rng.random(n) < 1 / L; ix[:, t] = np.where(z, rng.integers(0, T, n), (ix[:, t - 1] + 1) % T)
    return ix
def tb(d, W): T = len(d); mu = d.mean(0); w = ((W @ d) / T - mu).std(0) * T ** .5; return T ** .5 * mu / np.where(w > 1e-9, w, np.inf)
for nm in MK:
    A = np.concatenate([P[k]["R"][nm].loc["2001-02":"2026-09"].fillna(0).values for k in IDS], 1).astype("float32"); G = np.concatenate([P[k]["G"][nm].loc["2001-02":"2026-09"].fillna(0).values for k in IDS], 1).astype("float32"); ew = monthly(pd.read_pickle(H.parent / FO[IDS[0]][0] / f"work/final_{nm}.pkl")["동일가중"]).loc["2001-02":"2026-09"].values; idx = P[IDS[0]]["R"][nm].loc["2001-02":"2026-09"].index.astype(str); va = np.asarray(idx >= "2015-01")
    for s, d in (("대조", A - G), ("동일", A - ew[:, None].astype("float32"))):
        T = len(d); t0 = D.loc[D["시장"] == nm, s + "_전체t"].values; ta = pd.read_csv(RES / "2_trials_all.csv")[f"{nm}_{s}_t"].values; z = d - d.mean(0); ix = fake(T, NS); mx = np.empty(NS); mf = np.empty(NS)
        for i in range(NS): q = tb(z[ix[i]], counts(T, 6, 400)); mx[i] = q.max()
        c = np.quantile(mx, .95); p = np.array([(mx >= x).mean() for x in t0]); D.loc[D["시장"] == nm, s + "_전체보정p"] = p; out.append(dict(시장=nm, 비교=s, 합격선_원래=float(pd.read_csv(RES / "3_multiple_tests.csv").query("시장==@nm and 비교.str.startswith(@s) == False or True")["임계t"].iloc[0]) if False else np.nan, 합격선_바로잡음=c, 최고t=ta.max(), 최고t의p=float((mx >= ta.max()).mean()), 통과한시도=int((ta > c).sum()), 통과한최종판=int((p < .05).sum()), 통과id=" ".join(np.array(IDS)[p < .05]), 유효시도수=float(np.log(.95) / np.log(stats.norm.cdf(c)))))
        tr = ~va; f = d[:, F_].astype(float); ir = f[tr].mean(0) / np.where(f[tr].std(0) > 1e-9, f[tr].std(0), np.nan); o = np.argsort(-np.nan_to_num(ir, nan=-9))
        for n in (1, 5, 10, 20, 96): y = f[va][:, o[:n]].mean(1); r = nw(y); S2.append(dict(시장=nm, 비교=s, 학습상위=n, 학습초과=f[tr][:, o[:n]].mean() * 1200, 검증초과=y.mean() * 1200, 검증t=r.tvalues[0], 검증p=1 - stats.norm.cdf(r.tvalues[0]), 고른것=" ".join(np.array(IDS)[o[:n]]) if n <= 10 else ""))
O = pd.DataFrame(out).drop(columns="합격선_원래"); O.to_csv(RES / "11_calibrated.csv", index=False, encoding="utf-8-sig"); print(O.round(3).to_string(index=False)); S2 = pd.DataFrame(S2); S2.to_csv(RES / "12_train_selected.csv", index=False, encoding="utf-8-sig"); print(S2.round(3).to_string(index=False))
a, b, c = D["대조_BH"] < .05, D["대조_전체보정p"] < .05, D["동일_검증"] > 0; D["보정뒤_바로잡음"] = np.where(a & b & c, "남음", np.where((a | b) & (D["대조_검증"] > 0), "일부 남음", "안 남음")); D.to_csv(RES / "2_final_all.csv", index=False, encoding="utf-8-sig"); print(D.groupby(["시장", "보정뒤", "보정뒤_바로잡음"]).size()); print(D[(D["보정뒤"] != "안 남음") | D["보조"]][["시장", "id", "폴더", "대조_전체t", "대조_전체RW", "대조_전체보정p", "동일_전체보정p", "보정뒤_바로잡음"]].round(3).to_string(index=False))
