# -*- coding: utf-8 -*-
"""1단계 기본: 시장별 유전 알고리즘(씨앗 10개) — 2001~2010 진화 → 2011~2015 학습 안 검증 점수.
대조: 같은 시험 수 무작위 탐색, 전체 격자, 기본 50/200(x=10), 매수 후 보유. 결과 work/base_*.pkl, results/base_summary.csv"""
import sys, time, numpy as np, pandas as pd
from lib import *

CFG = dict(name="base", fit="plain", cost=0.001)
if len(sys.argv) > 1: CFG["name"] = sys.argv[1]


def make_fitness(mk, period, kind, cost):
    m = mk.mask(*period)
    def f(G):
        if kind == "plain":
            return score(mk, G, period, cost)
        if kind == "neigh":  # 이웃 평균(s±1, l±10, x±1 의 7점 평균) — 뾰족한 봉우리 피하기
            offs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 10, 0], [0, -10, 0], [0, 0, 1], [0, 0, -1]])
            allg = fix((G[:, None, :] + offs[None]).reshape(-1, 3))
            return score(mk, allg, period, cost).reshape(len(G), -1).mean(1)
        if kind == "minhalf":  # 진화 구간을 반으로 나눠 낮은 쪽 샤프
            idx = np.where(m)[0]; h = len(idx) // 2
            ex, _ = mk.excess(G[:, 0], G[:, 1], G[:, 2], cost)
            return np.minimum(sharpe(ex[:, idx[:h]]), sharpe(ex[:, idx[h:]]))
        raise ValueError(kind)
    return f


def grid():
    s, l, x = np.meshgrid(np.arange(1, 31), np.arange(20, 251), np.arange(1, 11), indexing="ij")
    G = np.stack([s.ravel(), l.ravel(), x.ravel()], 1)
    return G[G[:, 1] > G[:, 0]]


def run(mk, fit_p, val_p, kind, cost, seeds=range(10)):
    fit = make_fitness(mk, fit_p, kind, cost)
    rows = []; ev_all = {}
    for sd in seeds:
        g = ga(fit, sd)
        ev_all.update(g["evaluated"])
        b = g["best"]
        rows.append(dict(seed=sd, s=b[0], l=b[1], x=b[2], 진화점수=g["best_fit"], 진화샤프=float(score(mk, b, fit_p, cost)[0]),
                         검증샤프=float(score(mk, b, val_p, cost)[0]), 평가수=len(g["evaluated"]),
                         top5검증=float(np.mean(score(mk, g["top"], val_p, cost)))))
    return pd.DataFrame(rows), ev_all


if __name__ == "__main__":
    D = daily(); t0 = time.time(); out = {}; summ = []
    G = grid()
    for mkt in ("kospi", "spy", "ew"):
        mk = Market(D[mkt]["p"], D[mkt]["r"], D[mkt]["rf"], CFG["cost"])
        df, ev = run(mk, INNER_FIT, INNER_VAL, CFG["fit"], CFG["cost"])
        # 격자 전체(진화 구간·검증 구간)
        gf = np.concatenate([score(mk, G[i:i+3000], INNER_FIT) for i in range(0, len(G), 3000)])
        gv = np.concatenate([score(mk, G[i:i+3000], INNER_VAL) for i in range(0, len(G), 3000)])
        # 무작위 탐색: 씨앗별 GA 평가 수만큼
        rng = np.random.default_rng(99); rs = []
        for n in df["평가수"]:
            ii = rng.choice(len(G), int(n), replace=False); j = ii[np.argmax(gf[ii])]
            rs.append((gf[j], gv[j]))
        rs = np.array(rs)
        d50 = np.array([[50, 200, 10]])
        bh_f = float(sharpe((mk.r - mk.rf)[mk.mask(*INNER_FIT)])); bh_v = float(sharpe((mk.r - mk.rf)[mk.mask(*INNER_VAL)]))
        rk = pd.Series(gf).rank().corr(pd.Series(gv).rank())
        gbest = int(np.argmax(gf))
        out[mkt] = dict(ga=df, grid_fit=gf, grid_val=gv, rand=rs)
        summ.append(dict(시장=mkt, GA진화샤프_평균=df["진화샤프"].mean(), GA검증샤프_평균=df["검증샤프"].mean(), GA검증샤프_중앙=df["검증샤프"].median(),
                         GA_top5검증=df["top5검증"].mean(), GA평가수_평균=df["평가수"].mean(),
                         격자최고_진화=gf[gbest], 격자최고_검증=gv[gbest], 격자최고_설정=str(G[gbest].tolist()),
                         GA가_격자최고_대비=df["진화샤프"].mean() / gf[gbest],
                         무작위_진화=rs[:, 0].mean(), 무작위_검증=rs[:, 1].mean(),
                         격자_검증_중앙=np.median(gv), 순위상관_진화vs검증=rk,
                         기본50_200_진화=float(score(mk, d50, INNER_FIT)[0]), 기본50_200_검증=float(score(mk, d50, INNER_VAL)[0]),
                         보유_진화=bh_f, 보유_검증=bh_v))
        print(mkt, f"{time.time()-t0:.0f}s"); print(df[["s", "l", "x", "진화샤프", "검증샤프", "평가수"]].round(3).to_string())
    pd.to_pickle(out, WORK / f"{CFG['name']}_detail.pkl")
    S = pd.DataFrame(summ); S.to_csv(RES / f"{CFG['name']}_summary.csv", index=False, encoding="utf-8-sig")
    print(S.round(3).T.to_string())
