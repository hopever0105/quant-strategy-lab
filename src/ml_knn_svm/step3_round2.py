# -*- coding: utf-8 -*-
"""3회차(보완 2): 보완 1 결과를 보고 떠오른 보완점 전부(모든 전략 버퍼 0.3)
1. knn_mkt 시장 특징 배율 주변값 2·5·10 (k 1,000) — 3 이 우연히 좋은 값인지, 배율을 키우면 '날짜 먼저 맞추기'로 수렴하는지
2. knn_mkt3 이웃 수 주변값 k 300·3,000 — 1,000 이 우연인지
3. knn_mkt3 위약: 날짜별 시장 특징을 다른 날짜 것으로 무작위로 바꿔 넣음(시드 0) — 성과가 실제 국면 정보에서 오는지
4. 국면 유사도 위약: 상태를 날짜끼리 섞기(시드 0·1·2) / 상태를 4주 늦추기 — 성과가 국면 정보에서 오는지, 한 달 늦은 정보로도 되는지
5. regime40 + 흩어짐 뺀 3개 상태(regime40_nd) — 보완 1 의 좋은 두 선택을 합친 것
6. 조합: knn_mkt3 + regime40_nd / knn_mkt3 + 1-4 후보(시장 특징 LightGBM) — KNN 이 최고 트리에 더해 주는 게 있는지
7. 무작위 점수 대조(시드 0~4) — 같은 버퍼·같은 비용에서 아무 정보 없는 선택이 얼마나 나오는지(잡음 바닥)
출력: results/3_전략.csv, work/p3_*.pkl, work/log3.txt
"""
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import ks_lib as K

sys.stdout.reconfigure(encoding="utf-8")
T, M, E, CB = K.T, K.M, K.E, K.CB
p = K.p
t0 = time.time()
ROWS = []
BUF = (0.3,)


def hb(stage):
    subprocess.run([sys.executable, str(K.WORK / "heartbeat.py"), stage], capture_output=True)


def cached(fn, f):
    fn = K.WORK / fn
    if fn.exists():
        return pd.read_pickle(fn)
    t1 = time.time()
    x = f()
    pd.to_pickle(x, fn)
    p(f"  {fn.name} {time.time() - t1:.0f}초")
    return x


def shuffle_mkt(df, seed):
    """날짜별 시장 특징(mkt_tr·mkt_v60·mkt_r21)을 무작위로 다른 날짜 값으로 바꿈(같은 날 종목끼리는 같은 값 유지)"""
    d = df.copy()
    g = d.groupby("d")[T.MKTF].first()
    rng = np.random.default_rng(seed)
    g2 = pd.DataFrame(g.values[rng.permutation(len(g))], index=g.index, columns=T.MKTF)
    for c in T.MKTF:
        d[c] = d["d"].map(g2[c]).values
    return d


def rand_pred(df, seed):
    rng = np.random.default_rng(seed)
    v = rng.random(len(df))
    return K._out(df, np.where(df["is_m"].values & (df["d"] >= "2005-01-01").values, v, np.nan))


for name in ["KR", "US"]:
    mk = M.market(name)
    cidx = mk["C"].index
    df = K.frame(mk)
    fa = T.feats_for(name)
    fm = T.feats_for(name, mkt=True)
    dtab = K.date_table(mk, df, fa)
    preds = {}
    # 4·5 국면 유사도 위약·늦춤·합친 설정(빠름)
    st3 = ("mkt_tr", "mkt_v60", "mkt_r21")
    rg = {}
    for tag, kw in [("regime20", dict(k=20)), ("regime40_nd", dict(k=40, state=st3)),
                    ("regime20_shuf0", dict(k=20, shuffle_seed=0)), ("regime20_shuf1", dict(k=20, shuffle_seed=1)),
                    ("regime20_shuf2", dict(k=20, shuffle_seed=2)), ("regime20_lag4", dict(k=20, lag_state=4))]:
        rg[tag], _ = K.regime_knn(df, dtab, fa, cidx, **kw)
        preds[tag] = rg[tag]
    pd.to_pickle(rg["regime40_nd"], K.WORK / f"p3pred_{name}_regime40_nd.pkl")
    p(f"{name} 국면 변형 {time.time() - t0:.0f}초")
    # 1 배율 주변값
    knn3 = pd.read_pickle(K.WORK / f"p2_{name}_knn_mkt3.pkl")
    preds["knn_mkt3"] = knn3
    for sc in (2, 5, 10):
        preds[f"knn_mkt{sc}"] = cached(f"p3_{name}_knn_mkt{sc}.pkl",
                                       lambda sc=sc: K.wf_knn(df, fm, cidx, ks=(1000,), mkt_scale=float(sc))[1000])
        hb(f"보완 2 계산 중 {name} 배율 {sc}")
    # 2 이웃 수 주변값(배율 3)
    fk = [K.WORK / f"p3_{name}_knn_mkt3_k{k}.pkl" for k in (300, 3000)]
    if not all(f.exists() for f in fk):
        t1 = time.time()
        r = K.wf_knn(df, fm, cidx, ks=(300, 3000), mkt_scale=3.0)
        for k, f in zip((300, 3000), fk):
            pd.to_pickle(r[k], f)
        p(f"  p3_{name}_knn_mkt3_k300·k3000 {time.time() - t1:.0f}초")
    preds["knn_mkt3_k300"] = pd.read_pickle(fk[0])
    preds["knn_mkt3_k3000"] = pd.read_pickle(fk[1])
    hb(f"보완 2 계산 중 {name} 이웃 수")
    # 3 위약(시장 특징 날짜 섞기)
    preds["knn_mkt3_shuf"] = cached(f"p3_{name}_knn_mkt3_shuf.pkl",
                                    lambda: K.wf_knn(shuffle_mkt(df, 0), fm, cidx, ks=(1000,), mkt_scale=3.0)[1000])
    hb(f"보완 2 계산 중 {name} 위약")
    # 6 조합
    lgbm = K.lgb_pred(name, K.LGB_MKT[name])
    preds["knn_mkt3+regime40_nd"] = K.rank_avg([knn3, rg["regime40_nd"]])
    preds["knn_mkt3+lgb_mkt"] = K.rank_avg([knn3, lgbm])
    preds["lgb_mkt(1-4 후보)"] = lgbm
    # 7 무작위 대조
    for sd in range(5):
        preds[f"random{sd}"] = rand_pred(df, sd)
    mm0 = CB.month_points(knn3)
    ew = CB.ew_ret(mk, mm0["d"].min())
    K.run_strats(mk, preds, ew, ROWS, buffers=BUF)
    pd.DataFrame(ROWS).to_csv(K.OUT / "3_전략.csv", index=False, encoding="utf-8-sig")
    hb(f"보완 2 계산 중 {name} 끝")
    p(f"{name} 끝 {time.time() - t0:.0f}초")

p(f"끝 {time.time() - t0:.0f}초")
