# -*- coding: utf-8 -*-
"""2회차: 1회차 보완점 전부 반영
① 비용 전(gross) 성과를 같이 → 신호 자체와 비용을 나눔
② 진입 깊이 k = 2 / 2.5 / 3
③ 청산선 z ≥ −0.5 / 0 / +1, 최대 보유 5 / 10 / 20일
④ 시장 국면(지수 > 200일선일 때만 새 진입)
⑤ 200일선 아래로 깨지면 손절
⑥ 무작위 진입 대조는 비용 전으로 비교(무작위는 바로 청산되는 종목이 많아 비용이 과장됨)
⑦ 횡단면: 신호 5일 평균(회전율 줄이기)
"""
import time

import numpy as np
import pandas as pd

import bb_lib as B


def gross_cagr(res):
    g = res["gross"]
    return (1 + g).prod() ** (252 / len(g)) - 1


rows, xs = [], []
for name in ["KR", "US"]:
    t0 = time.time()
    mk = B.market(name)
    z, up = pd.read_pickle(B.WORK / f"feat_{name}.pkl")
    grid = []
    for k in [2.0, 2.5, 3.0]:
        grid.append(dict(k=k))
    for ex in [-0.5, 1.0]:
        grid.append(dict(exit_z=ex))
    for H in [5, 20]:
        grid.append(dict(H=H))
    grid += [dict(regime=True), dict(stop_trend=True), dict(k=2.5, regime=True), dict(k=3.0, regime=True)]
    for g in grid:
        res = B.run(mk, z, up, **g)
        m = B.summarize(mk, res, f"{name} " + ", ".join(f"{a}={b}" for a, b in g.items()))
        m["비용 전 연수익"] = gross_cagr(res)
        rows.append(m)
        print(m["전략"], round(m["연수익(CAGR)"], 3), round(m["비용 전 연수익"], 3), flush=True)
    # ⑥ 무작위 대조(비용 0으로 비교)
    rnd = B.random_entries(mk, z, up, n_seed=3, cost=0.0)
    m = B.E.metrics(rnd, mk["rf"], bench=mk["bench"], name=f"{name} 무작위 진입 비용 전(3회 평균)")
    m["비용 전 연수익"] = m["연수익(CAGR)"]
    rows.append(m)
    # ⑦ 횡단면: 5일 평균 신호
    zs = z.rolling(5, min_periods=3).mean()
    for lab, zz in [("−z", z), ("−z 5일 평균", zs)]:
        sp, ic, tv = B.xs_test(mk, zz, up, cond=True)
        st = B.xs_stats(sp, ic, cost_bps=25 if name == "KR" else 10, turn=tv)
        st["구분"] = f"{name} 횡단면 {lab} 200일선 위"
        xs.append(st)
    print(name, "끝", round(time.time() - t0), "초", flush=True)

pd.DataFrame(rows).to_csv(B.OUT / "2_격자.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(xs).set_index("구분").to_csv(B.OUT / "2_횡단면.csv", encoding="utf-8-sig")
