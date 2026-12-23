# -*- coding: utf-8 -*-
"""보완 1~3 (B 방식: 학습 구간 안 2011~2015 검증 샤프로만 비교, +0.05 미만이면 원래 유지).
보완1 적합도=이웃 평균 / 보완2 적합도=진화 구간 반으로 나눈 낮은 쪽(앞 단계 채택 설정 위에) / 보완3 씨앗 10개 최고 규칙의 보유 비율 평균(묶음)."""
import numpy as np, pandas as pd
from lib import *
from step1_base import make_fitness, run

D = daily(); MK = {m: Market(D[m]["p"], D[m]["r"], D[m]["rf"]) for m in ("kospi", "spy")}


def kind_fit(mk, period, kinds, cost=0.001):
    fs = [make_fitness(mk, period, k, cost) for k in kinds]
    if len(fs) == 1: return fs[0]
    def f(G):  # 이웃 평균 위에 반 나눔: 이웃 7점 각각 반 나눔 낮은 쪽의 평균
        offs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 10, 0], [0, -10, 0], [0, 0, 1], [0, 0, -1]])
        allg = fix((G[:, None, :] + offs[None]).reshape(-1, 3))
        return make_fitness(mk, period, "minhalf", cost)(allg).reshape(len(G), -1).mean(1)
    return f


def ga_runs(mk, kinds, seeds=range(10)):
    f = kind_fit(mk, INNER_FIT, kinds); rows = []; tops = []; nev = 0; ev = {}
    for sd in seeds:
        g = ga(f, sd); b = g["best"]; ev.update(g["evaluated"])
        rows.append(dict(seed=sd, s=b[0], l=b[1], x=b[2], 진화샤프=float(score(mk, b, INNER_FIT)[0]), 검증샤프=float(score(mk, b, INNER_VAL)[0])))
    return pd.DataFrame(rows), len(ev)


def ens_val(mk, df, period):
    G = df[["s", "l", "x"]].values
    ex, _ = mk.excess(G[:, 0], G[:, 1], G[:, 2])
    # 보유 비율 평균 = 규칙별 초과수익 평균(같은 날 같은 시장이므로 선형)
    m = mk.mask(*period)
    return float(sharpe(ex.mean(0)[m]))


log = []
cur = ["plain"]
for rnd, cand in (("보완1", ["neigh"]), ("보완2", None)):
    if cand is None:
        cand = (["neigh", "minhalf"] if cur == ["neigh"] else ["minhalf"])
    res = {}
    for m, mk in MK.items():
        a, na = ga_runs(mk, cur); b, nb = ga_runs(mk, cand)
        res[m] = (a, b, na, nb)
    a, b, na, nb = res["kospi"]
    d = b["검증샤프"].mean() - a["검증샤프"].mean()
    keep = d >= 0.05
    log.append(dict(회차=rnd, 이전=" + ".join(cur), 후보=" + ".join(cand), 코스피_이전=a["검증샤프"].mean(), 코스피_후보=b["검증샤프"].mean(), 차이=d,
                    SPY_이전=res["spy"][0]["검증샤프"].mean(), SPY_후보=res["spy"][1]["검증샤프"].mean(),
                    코스피_후보_진화=b["진화샤프"].mean(), 후보_평가수=nb, 판정="채택" if keep else "되돌림(+0.05 미만)"))
    print(rnd, "후보 설정:\n", b[["s", "l", "x", "진화샤프", "검증샤프"]].round(3).to_string())
    print(log[-1])
    if keep: cur = cand
# 보완3 묶음
res3 = {}
for m, mk in MK.items():
    a, na = ga_runs(mk, cur)
    res3[m] = (a["검증샤프"].mean(), ens_val(mk, a, INNER_VAL))
d = res3["kospi"][1] - res3["kospi"][0]
log.append(dict(회차="보완3", 이전=" + ".join(cur) + " 1개 규칙", 후보="씨앗 10개 최고 규칙 묶음", 코스피_이전=res3["kospi"][0], 코스피_후보=res3["kospi"][1], 차이=d,
                SPY_이전=res3["spy"][0], SPY_후보=res3["spy"][1], 판정="채택" if d >= 0.05 else "되돌림(+0.05 미만)"))
print(log[-1])
L = pd.DataFrame(log); L.to_csv(RES / "rounds_log.csv", index=False, encoding="utf-8-sig")
final = dict(kinds=cur, ensemble=bool(d >= 0.05))
pd.to_pickle(final, WORK / "final_cfg.pkl"); print("최종 설정:", final)
