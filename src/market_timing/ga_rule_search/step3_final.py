# -*- coding: utf-8 -*-
"""최종: 채택 설정(이웃 평균 적합도)으로 2001~2015 전체에서 진화(씨앗 10개) → 2016~ 검증 구간 1번.
+ 강건성(비용 2배, 2026 제외, 앞/뒤 반), 연도별, 시장 회귀, 순서 섞은 가짜 자료 GA, 디플레이티드 샤프."""
import numpy as np, pandas as pd, statsmodels.api as sm
from lib import *
from step1_base import make_fitness, grid

D = daily(); cfg = pd.read_pickle(WORK / "final_cfg.pkl"); print("설정", cfg)
G = grid(); rows = []; yearly = {}; eqs = {}; extra = []
for m in ("kospi", "spy", "ew"):
    mk = Market(D[m]["p"], D[m]["r"], D[m]["rf"])
    f = make_fitness(mk, TRAIN, "neigh", 0.001); f0 = make_fitness(mk, TRAIN, "plain", 0.001)
    res = []; ev = {}; hist = None
    for sd in range(10):
        g = ga(f, sd); ev.update(g["evaluated"]); b = g["best"]
        if sd == 0: hist = g["history"]
        res.append(dict(seed=sd, s=b[0], l=b[1], x=b[2], 학습샤프=float(score(mk, b, TRAIN)[0]), 검증샤프=float(score(mk, b, TEST)[0]),
                        검증샤프_2026제외=float(score(mk, b, (TEST[0], "2025-12-31"))[0]), 검증샤프_비용2배=float(score(mk, b, TEST, 0.002)[0])))
    R = pd.DataFrame(res); R.to_csv(RES / f"final_{m}_seeds.csv", index=False, encoding="utf-8-sig")
    # 대표 규칙: 씨앗 10개 중 가장 많이 나온 규칙(같으면 학습 샤프 높은 쪽)
    R["key"] = list(zip(R.s, R.l, R.x)); vc = R["key"].value_counts()
    best = max(vc.index, key=lambda k: (vc[k], R.loc[R.key == k, "학습샤프"].iloc[0]))
    ex, sw = mk.excess(*[np.array([v]) for v in best]); ex = ex[0]; sw = sw[0]
    idx = mk.idx; bh = mk.r - mk.rf
    d50, sw50 = mk.excess(np.array([50]), np.array([200]), np.array([10])); d50 = d50[0]
    gtr = np.concatenate([score(mk, G[i:i+3000], TRAIN) for i in range(0, len(G), 3000)])
    gte = np.concatenate([score(mk, G[i:i+3000], TEST) for i in range(0, len(G), 3000)])
    pd.DataFrame(dict(s=G[:, 0], l=G[:, 1], x=G[:, 2], 학습=gtr, 검증=gte)).to_pickle(WORK / f"grid_{m}.pkl")
    for nm, per in (("학습", TRAIN), ("검증", TEST)):
        mm = mk.mask(*per)
        for lab, e in (("GA 대표 규칙", ex), ("50/200일선", d50), ("매수 후 보유", bh)):
            p = perf(e[mm], idx[mm], mk.rf[mm]); p.update(시장=m, 구간=nm, 규칙=lab if lab != "GA 대표 규칙" else f"GA {best}")
            if lab == "GA 대표 규칙": p["연 전환"] = sw[mm].sum() / (mm.sum() / 252); p["보유 비율"] = float((mk.pos(*[np.array([v]) for v in best])[0][mm]).mean())
            rows.append(p)
    mm = mk.mask(*TEST)
    X = sm.add_constant(bh[mm]); o = sm.OLS(ex[mm], X).fit(cov_type="HAC", cov_kwds=dict(maxlags=5))
    # 디플레이티드 샤프: 시도 = GA가 평가한 서로 다른 설정 수(최종 진화) + 앞 단계 기록, 분산 = 격자 학습 샤프
    n_tr = len(ev)
    mt = mk.mask(*TRAIN)
    dsr_tr = deflated_sharpe(ex[mt], gtr, n_tr)
    dsr_te = deflated_sharpe(ex[mm], gte, n_tr)
    # 순서 섞은 가짜 자료(20일 묶음 섞기) 30번: 학습 구간 최고 샤프
    rng = np.random.default_rng(7); fake = []
    if m != "ew":
        rr = mk.r.copy(); T = len(rr); nb = T // 20
        for k in range(30):
            perm = rng.permutation(nb); rf_ = np.concatenate([rr[i*20:(i+1)*20] for i in perm] + [rr[nb*20:]])
            p_ = np.cumprod(1 + np.nan_to_num(rf_)) * 100
            mkf = Market(pd.Series(p_, index=mk.idx), pd.Series(rf_, index=mk.idx), pd.Series(mk.rf, index=mk.idx))
            gg = ga(make_fitness(mkf, TRAIN, "plain", 0.001), k, gens=30)
            fake.append((gg["best_fit"], float(sharpe((rf_ - mk.rf)[mt])), float(score(mkf, gg["best"], TEST)[0])))
    fake = np.array(fake) if fake else np.full((1, 3), np.nan)
    extra.append(dict(시장=m, 대표규칙=str(best), 씨앗_최다=int(vc[best]), 씨앗10_학습샤프평균=R.학습샤프.mean(), 씨앗10_검증샤프평균=R.검증샤프.mean(),
                      검증_2026제외=R.검증샤프_2026제외.mean(), 검증_비용2배=R.검증샤프_비용2배.mean(),
                      격자_학습최고=gtr.max(), 격자_학습최고의_검증=gte[gtr.argmax()], 격자_검증중앙=np.median(gte), 격자_순위상관=pd.Series(gtr).rank().corr(pd.Series(gte).rank()),
                      격자_학습상위1pct_검증평균=gte[gtr >= np.quantile(gtr, 0.99)].mean(),
                      알파_연=o.params[0] * 252, 알파_t=o.tvalues[0], 베타=o.params[1],
                      시도수=n_tr, 깎은샤프_학습=dsr_tr[2], DSR확률_학습=dsr_tr[0], 깎은샤프_검증=dsr_te[2], DSR확률_검증=dsr_te[0],
                      가짜_학습최고샤프_평균=np.nanmean(fake[:, 0]), 가짜_학습최고샤프_95=np.nanpercentile(fake[:, 0], 95), 가짜_보유샤프_평균=np.nanmean(fake[:, 1]), 가짜_검증샤프_평균=np.nanmean(fake[:, 2])))
    y = pd.DataFrame(dict(GA=ex + mk.rf, 기준=d50 + mk.rf, 보유=mk.r), index=idx)["2001":]
    yearly[m] = (1 + y).groupby(y.index.year).prod() - 1
    eqs[m] = dict(idx=idx, ga=ex + mk.rf, d50=d50 + mk.rf, bh=mk.r, hist=hist, best=best)
    print(m, "완료", best, R[["s", "l", "x", "학습샤프", "검증샤프"]].round(3).to_string(), sep="\n")
P = pd.DataFrame(rows); P.to_csv(RES / "final_perf.csv", index=False, encoding="utf-8-sig")
E = pd.DataFrame(extra); E.to_csv(RES / "final_extra.csv", index=False, encoding="utf-8-sig")
for m, yv in yearly.items(): yv.to_csv(RES / f"yearly_{m}.csv", encoding="utf-8-sig")
pd.to_pickle(eqs, WORK / "final_eq.pkl")
print(P.round(3).to_string()); print(E.round(3).T.to_string())
