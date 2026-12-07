# -*- coding: utf-8 -*-
"""2회차(보완 1): 기본 결과를 보고 떠오른 보완점 전부(모든 전략 버퍼 0.3)
1. 국면 유사도 이웃 수 주변값: k 10·40·80·160 (20 이 우연히 좋은 값인지)
2. 가중 방식: 부호만(sign) / 평균÷표준편차(tstat) — 상관 크기를 믿을 수 있는지
3. 상태 변수 하나씩 + disp21 뺀 3개 — 어떤 시장 상태가 '비슷함'을 만드는지
4. 최근 가중 대조: 이웃 대신 최근 날짜일수록 큰 가중(반감기 26·104주). 국면 효과가 사실은 '요인 모멘텀(최근 통한 요인)'인지
5. KNN 차원 줄이기: 해마다 과거 상관 |평균| 상위 6개만(knn_top6) / 모든 특징을 |평균 상관| 비례로 축 가중(knn_w), k 1,000
6. KNN 에 시장 특징 3개 추가(배율 1·3), k 1,000 — 가설 ③ 앞부분(종목 거리 공간에 국면을 넣으면 묻히는지)
7. RBF SVR 시드 0·1·2 부분 표본 3개 순위 평균 — 2만 개 한 번의 운
8. 조합: regime20 + 1-4 LightGBM(시장 특징 없음) 순위 평균 / regime20 + knn1000 — 국면 정보가 비선형 모델에 더해지는지
출력: results/2_전략.csv, work/p2_*.pkl, work/log2.txt
"""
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


def cached(fn, f):
    fn = K.WORK / fn
    if fn.exists():
        return pd.read_pickle(fn)
    t1 = time.time()
    x = f()
    pd.to_pickle(x, fn)
    p(f"  {fn.name} {time.time() - t1:.0f}초")
    return x


for name in ["KR", "US"]:
    mk = M.market(name)
    cidx = mk["C"].index
    df = K.frame(mk)
    fa = T.feats_for(name)
    dtab = K.date_table(mk, df, fa)
    preds = {}
    reg = {}
    # 1~4 국면 유사도 변형(빠름)
    var = [("regime20", dict(k=20))] + [(f"regime{k}", dict(k=k)) for k in (10, 40, 80, 160)] + \
          [("regime20_sign", dict(k=20, weight="sign")), ("regime20_tstat", dict(k=20, weight="tstat"))] + \
          [(f"regime20_only_{s}", dict(k=20, state=(s,))) for s in ("mkt_tr", "mkt_v60", "mkt_r21", "disp21")] + \
          [("regime20_no_disp", dict(k=20, state=("mkt_tr", "mkt_v60", "mkt_r21")))] + \
          [("recent_hl26", dict(decay=26)), ("recent_hl104", dict(decay=104)), ("ic_all", dict(use_all=True))]
    for tag, kw in var:
        pr, Wd = K.regime_knn(df, dtab, fa, cidx, **kw)
        preds[tag] = pr
        reg[tag] = pr
    p(f"{name} 국면 변형 {len(var)}개 {time.time() - t0:.0f}초")
    # 5 KNN 차원 줄이기
    w6 = K.year_ic_weights(dtab, fa, cidx, top=6)
    pd.DataFrame({y: dict(zip(fa, w)) for y, w in w6.items()}).T.to_csv(K.OUT / f"2_knn_top6_특징_{name}.csv", encoding="utf-8-sig")
    ww = K.year_ic_weights(dtab, fa, cidx)
    preds["knn_top6"] = cached(f"p2_{name}_knn_top6.pkl", lambda: K.wf_knn(df, fa, cidx, ks=(1000,), col_w=w6)[1000])
    preds["knn_w"] = cached(f"p2_{name}_knn_w.pkl", lambda: K.wf_knn(df, fa, cidx, ks=(1000,), col_w=ww)[1000])
    # 6 KNN + 시장 특징
    fm = T.feats_for(name, mkt=True)
    preds["knn_mkt1"] = cached(f"p2_{name}_knn_mkt1.pkl", lambda: K.wf_knn(df, fm, cidx, ks=(1000,))[1000])
    preds["knn_mkt3"] = cached(f"p2_{name}_knn_mkt3.pkl", lambda: K.wf_knn(df, fm, cidx, ks=(1000,), mkt_scale=3.0)[1000])
    # 7 RBF SVR 시드 평균
    sv = [pd.read_pickle(K.WORK / f"p1_{name}_svr_rbf.pkl")]
    for sd in (1, 2):
        sv.append(cached(f"p2_{name}_svr_rbf_s{sd}.pkl", lambda sd=sd: K.wf_svr(df, fa, cidx, kind="rbf", seed=sd)))
    preds["svr_rbf_s3"] = K.rank_avg(sv)
    # 8 조합
    knn1000 = pd.read_pickle(K.WORK / f"p1_{name}_knn1000.pkl")
    lgba = K.lgb_pred(name, K.LGB_ALL[name])
    preds["regime20+lgb_all"] = K.rank_avg([reg["regime20"], lgba])
    preds["regime20+knn1000"] = K.rank_avg([reg["regime20"], knn1000])
    preds["knn1000"] = knn1000
    for tg, pr in preds.items():
        pd.to_pickle(pr, K.WORK / f"p2pred_{name}_{tg}.pkl") if tg.startswith(("regime", "recent", "ic_all")) else None
    mm0 = CB.month_points(knn1000)
    ew = CB.ew_ret(mk, mm0["d"].min())
    K.run_strats(mk, preds, ew, ROWS, buffers=BUF)
    pd.DataFrame(ROWS).to_csv(K.OUT / "2_전략.csv", index=False, encoding="utf-8-sig")
    p(f"{name} 끝 {time.time() - t0:.0f}초")

p(f"끝 {time.time() - t0:.0f}초")
