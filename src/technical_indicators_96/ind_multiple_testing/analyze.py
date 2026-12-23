# -*- coding: utf-8 -*-
"""2단계: 다중검정. work/t_X-*.pkl + 각 폴더 work/final_*.pkl → results/"""
import sys; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "sig_lab")); from lab import *; from scipy import stats; from collect import folders
RES = H / "results"; FO = folders(); IDS = [k for k in FO if (H / f"work/t_{k}.pkl").exists()]; BN = 10000; rng = np.random.default_rng(20261223)
sv = lambda d, n: (d.to_csv(RES / n, index=False, encoding="utf-8-sig"), print("\n##", n), print(d.round(4).to_string(index=False) if len(d) < 60 else d.head(12).round(4).to_string(index=False)))
def counts(T, L, B=BN):
    """정상 블록 부트스트랩: 날짜별 뽑힌 횟수 (B × T). 평균 블록 L 개월"""
    ix = np.empty((B, T), int); ix[:, 0] = rng.integers(0, T, B); new = rng.random((B, T)) < 1 / L; st = rng.integers(0, T, (B, T))
    for t in range(1, T): ix[:, t] = np.where(new[:, t], st[:, t], (ix[:, t - 1] + 1) % T)
    W = np.zeros((B, T), "float32"); np.add.at(W, (np.arange(B)[:, None], ix), 1.); return W
def multi(d, W):
    """d: 월 × 전략. White RC, Hansen SPA(하한·일치·상한), Romano-Wolf 단계식 p, 최댓값 95% 임계 t"""
    d = d.astype("float64"); T = len(d); mu = d.mean(0); ms = (W @ d) / T - mu; w = ms.std(0) * T ** .5; w = np.where(w > 1e-9, w, np.inf); t = T ** .5 * mu / w; Z = T ** .5 * ms / w
    rc = float((ms.max(1) >= max(mu.max(), 0)).mean()); th = -np.sqrt(2 * np.log(np.log(T))); v = max(t.max(), 0); g = {"하한": np.minimum(t, 0) * 0 + np.where(t < 0, t, 0), "일치": np.where(t < th, t, 0), "상한": np.zeros_like(t)}
    spa = {k: float((np.maximum((Z + x).max(1), 0) >= v).mean()) for k, x in g.items()}   # 많이 나쁜 전략은 중심을 옮기지 않음(최댓값에 기여 못 하게)
    o = np.argsort(-t); M = np.maximum.accumulate(Z[:, o[::-1]], axis=1)[:, ::-1]; p = (M >= t[o]).mean(0); p = np.maximum.accumulate(p); rw = np.empty(len(t)); rw[o] = p; mx = Z.max(1); c95 = float(np.quantile(mx, .95))
    return dict(t=t, se=w / T ** .5, rc=rc, spa=spa, rw=rw, c95=c95, neff=float(np.log(.95) / np.log(stats.norm.cdf(c95))))
def bh(p): p = np.asarray(p); n = len(p); o = np.argsort(p); q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; r = np.empty(n); r[o] = np.minimum(q, 1); return r
def holm(p): p = np.asarray(p); n = len(p); o = np.argsort(p); q = np.maximum.accumulate(p[o] * (n - np.arange(n))); r = np.empty(n); r[o] = np.minimum(q, 1); return r
def dsr(r, V, N):
    r = r[np.isfinite(r)]; T = len(r); s = r.mean() / r.std(ddof=1); g3 = stats.skew(r); g4 = stats.kurtosis(r, fisher=False); em = .5772156649; N = max(N, 2); s0 = V ** .5 * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e))); return s * 12 ** .5, s0 * 12 ** .5, float(stats.norm.cdf((s - s0) * (T - 1) ** .5 / (1 - g3 * s + (g4 - 1) / 4 * s * s) ** .5))
AUX = {"S-030", "S-040", "S-064", "S-067", "S-102"}; P = {k: pd.read_pickle(H / f"work/t_{k}.pkl") for k in IDS}; TT = pd.concat([P[k]["T"] for k in IDS], ignore_index=True); fin = TT["최종판"].values; OUT, SUM, RK_, PW = [], [], [], []
TT["차이"] = (TT["평균"] - TT["저장값"]).abs(); chk = TT.groupby(["id", "폴더"]).agg(시도=("평균", "size"), 최대차이=("차이", "max"), 최종판=("최종판", "sum")).reset_index(); chk.insert(2, "이름", [FO[i][1] for i in chk["id"]]); sv(chk, "1_coverage.csv"); print("시도 합", len(TT), "최종 판", fin.sum(), "차이>0.0001 폴더", int((chk["최대차이"] > 1e-4).sum()), "최대", chk["최대차이"].max())
assert fin.sum() == len(IDS)
rfm = {}
for nm in MK:
    f = H / f"work/rf_{nm}.pkl"
    if not f.exists(): pd.to_pickle(load(nm)["rf"], f)
    rfm[nm] = monthly(pd.read_pickle(f))
for nm in MK:
    A = pd.concat([P[k]["R"][nm] for k in IDS], axis=1); G = pd.concat([P[k]["G"][nm] for k in IDS], axis=1); A.columns = G.columns = range(A.shape[1]); fp = {k: pd.read_pickle(H.parent / FO[k][0] / f"work/final_{nm}.pkl") for k in IDS}; EW = monthly(fp[IDS[0]]["동일가중"])
    A, G = A.loc["2001-02":"2026-09"], G.loc["2001-02":"2026-09"]; bad = A.isna().any(axis=0) | G.isna().any(axis=0); print(nm, "월", len(A), "빈 달 있는 시도", int(bad.sum())); A, G = A.fillna(0.), G.fillna(0.); ew = EW.reindex(A.index).values; rf = rfm[nm].reindex(A.index).values
    ff = np.array([(monthly(fp[k]["최종"]).reindex(A.index).values - A.values[:, np.flatnonzero(fin)[i]]) for i, k in enumerate(IDS)]); print("저장된 최종 판과 다시 만든 최종 판의 월 수익 최대 차이", np.nanmax(np.abs(ff)))
    X = {"신호 뺀 대조 대비": A.values - G.values, "동일가중 대비": A.values - ew[:, None], "단기 금리 대비": A.values - rf[:, None]}; tr = A.index <= pd.Period(SPLIT[0], "M") if isinstance(A.index, pd.PeriodIndex) else A.index <= SPLIT[0]; va = ~tr; F_ = np.flatnonzero(fin)
    D = pd.DataFrame(dict(시장=nm, id=IDS, 폴더=[FO[k][0] for k in IDS], 이름=[FO[k][1] for k in IDS], 보조=[k in AUX for k in IDS], 시도=[len(P[k]["T"]) for k in IDS]))
    for cn, d in X.items():
        s = cn.split()[0] if cn != "신호 뺀 대조 대비" else "대조"; s = {"동일가중": "동일", "단기": "금리"}.get(s, s)
        # 전체 시도 시험
        for L in (6, 3, 12):
            W = counts(len(d), L); M = multi(d, W); SUM.append(dict(시장=nm, 비교=cn, 묶음=f"모든 시도 {d.shape[1]}개·전체 구간", 블록=L, 최고t=M["t"].max(), 임계t=M["c95"], White=M["rc"], SPA하한=M["spa"]["하한"], SPA일치=M["spa"]["일치"], SPA상한=M["spa"]["상한"], RW통과=int((M["rw"] < .05).sum()), 유효시도수=M["neff"], 보통표준오차=np.median(M["se"][np.isfinite(M["se"])]) * 1200))
            if L == 6: M6 = M; TT[f"{nm}_{s}_t"], TT[f"{nm}_{s}_RW"] = M["t"], M["rw"]; D[s + "_전체t"], D[s + "_전체RW"] = M["t"][F_], M["rw"][F_]
        # 검증 구간: 최종 판만
        y = d[va][:, F_]; W = counts(len(y), 6); M = multi(y, W); z = [nw(y[:, j]) if y[:, j].std() > 1e-12 else None for j in range(y.shape[1])]; t = np.array([q.tvalues[0] if q is not None else 0. for q in z]); p = 1 - stats.norm.cdf(t)
        D[s + "_학습"] = d[tr][:, F_].mean(0) * 1200; D[s + "_검증"] = y.mean(0) * 1200; D[s + "_검증t"] = t; D[s + "_검증p"] = p; D[s + "_Bonf"] = np.minimum(p * len(p), 1); D[s + "_Holm"] = holm(p); D[s + "_BH"] = bh(p); D[s + "_검증RW"] = M["rw"]
        SUM.append(dict(시장=nm, 비교=cn, 묶음=f"최종 판 {len(F_)}개·검증 구간", 블록=6, 최고t=M["t"].max(), 임계t=M["c95"], White=M["rc"], SPA하한=M["spa"]["하한"], SPA일치=M["spa"]["일치"], SPA상한=M["spa"]["상한"], RW통과=int((M["rw"] < .05).sum()), 유효시도수=M["neff"], 보통표준오차=np.median(M["se"][np.isfinite(M["se"])]) * 1200, 보정전통과=int((p < .05).sum()), Bonferroni통과=int((D[s + "_Bonf"] < .05).sum()), Holm통과=int((D[s + "_Holm"] < .05).sum()), BH통과=int((D[s + "_BH"] < .05).sum()), 플러스비율=float((y.mean(0) > 0).mean() * 100)))
        for w_, sel, se, c in (("최종 판·검증", F_, M["se"], M["c95"]), ("모든 시도·전체", None, M6["se"], M6["c95"])): q = np.median(se[np.isfinite(se)]) * 1200; PW.append(dict(시장=nm, 비교=cn, 묶음=w_, 표준오차=q, 보정안한_80퍼센트=q * (1.645 + .842), 보정한_80퍼센트=q * (c + .842)))
        # 순위 이어짐
        sh = lambda x: x.mean(0) / np.where(x.std(0) > 1e-9, x.std(0), np.nan)
        for g, id_ in (("최종 판", F_), ("모든 시도", np.arange(d.shape[1]))):
            a, b = d[tr][:, id_], d[va][:, id_]; ok = (a.std(0) > 1e-9) & (b.std(0) > 1e-9); a, b = a[:, ok], b[:, ok]; r = stats.spearmanr(sh(a), sh(b))[0]; Wa, Wb = counts(len(a), 6, 2000), counts(len(b), 6, 2000)
            def sh_(W, x): n = len(x); m_ = W @ x / n; return m_ / np.sqrt(np.maximum(W @ (x * x) / n - m_ ** 2, 1e-12))
            rk = lambda m_: np.argsort(np.argsort(m_, 1), 1).astype("float32"); cc = lambda u, v: ((u - u.mean(1, keepdims=True)) * (v - v.mean(1, keepdims=True))).mean(1) / u.std(1) / v.std(1); bt = cc(rk(sh_(Wa, a)), rk(sh_(Wb, b))); nl = cc(rk(sh_(Wa, a - a.mean(0))), rk(sh_(Wb, b - b.mean(0)))); k = np.argsort(-sh(a)); n = max(1, len(k) // 10)
            RK_.append(dict(시장=nm, 비교=cn, 묶음=g, 개수=int(ok.sum()), 순위상관=r, 하한95=np.quantile(bt, .025), 상한95=np.quantile(bt, .975), 우연p=float((nl >= r).mean()), 학습상위10_검증초과=b[:, k[:n]].mean() * 1200, 학습하위10_검증초과=b[:, k[-n:]].mean() * 1200, 전체_검증초과=b.mean() * 1200, 상위10_학습초과=a[:, k[:n]].mean() * 1200))
        # 깎은 샤프
        V = np.nanvar(sh(d)); Vf = {k: np.nanvar(sh(P[k]["R"][nm].reindex(A.index).fillna(0).values - (P[k]["G"][nm].reindex(A.index).fillna(0).values if s == "대조" else (ew if s == "동일" else rf)[:, None]))) for k in IDS}
        for lab, vv, N in (("폴더", None, None), ("전체", V, d.shape[1]), ("유효", V, M6["neff"])):
            q = [dsr(d[:, j], Vf[k] if lab == "폴더" else V, len(P[k]["T"]) if lab == "폴더" else N) for k, j in zip(IDS, F_)]; D[f"{s}_깎은확률_{lab}"] = [x[2] for x in q]
            if lab == "폴더": D[s + "_샤프"] = [x[0] for x in q]
            else: D[f"{s}_기준샤프_{lab}"] = [x[1] for x in q]
        if s == "대조":
            C = np.corrcoef(d[:, d.std(0) > 1e-9].T); e = np.linalg.eigvalsh(C); e = e[e > 0]; Cf = np.corrcoef(d[:, F_][:, d[:, F_].std(0) > 1e-9].T); from scipy.cluster.hierarchy import linkage, fcluster; from scipy.spatial.distance import squareform; dd = 1 - Cf; np.fill_diagonal(dd, 0); cl = fcluster(linkage(squareform(np.clip((dd + dd.T) / 2, 0, 2), checks=False), "average"), .5, "distance"); print(nm, "시도 상관 평균", C[np.triu_indices(len(C), 1)].mean(), "참여 비율", e.sum() ** 2 / (e ** 2).sum(), "90% 설명 요인 수", int((np.cumsum(e[::-1]) / e.sum() < .9).sum() + 1), "최종 판 묶음 수(상관 0.5)", len(set(cl))); jj = np.flatnonzero(d[:, F_].std(0) > 1e-9); D["닮은묶음"] = pd.Series(cl, index=jj).reindex(range(len(F_))).values
    a, b, c = D["대조_BH"] < .05, D["대조_전체RW"] < .05, D["동일_검증"] > 0; D["보정뒤"] = np.where(a & b & c, "남음", np.where((a | b) & (D["대조_검증"] > 0), "일부 남음", "안 남음")); OUT.append(D)
D = pd.concat(OUT, ignore_index=True); D.to_csv(RES / "2_final_all.csv", index=False, encoding="utf-8-sig"); TT.drop(columns="차이").to_csv(RES / "2_trials_all.csv", index=False, encoding="utf-8-sig"); sv(pd.DataFrame(SUM), "3_multiple_tests.csv"); sv(pd.DataFrame(RK_), "4_rank_persistence.csv"); sv(pd.DataFrame(PW), "5_power.csv")
K_ = ["시장", "id", "폴더", "대조_학습", "대조_검증", "대조_검증t", "대조_Bonf", "대조_BH", "대조_검증RW", "대조_전체t", "대조_전체RW", "동일_검증", "동일_검증t", "동일_BH", "동일_전체t", "동일_전체RW", "금리_샤프", "금리_깎은확률_폴더", "금리_깎은확률_전체", "금리_깎은확률_유효", "대조_깎은확률_폴더", "대조_깎은확률_전체", "대조_깎은확률_유효", "보정뒤"]
sv(D[D["보조"]][K_], "6_aux.csv"); print(D.groupby(["시장", "보정뒤"]).size()); sv(D[D["보정뒤"] != "안 남음"][K_], "7_survivors.csv"); print(D.sort_values("대조_검증t", ascending=False).groupby("시장").head(12)[K_].round(3).to_string())
