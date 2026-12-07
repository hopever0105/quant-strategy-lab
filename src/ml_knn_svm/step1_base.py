# -*- coding: utf-8 -*-
"""1회차(기본): 한국·미국, 1-4 와 같은 표본·특징·목표(다음 21일 수익 날짜별 순위)·walk-forward 2005~2026
모델
  knn{50,200,1000} : KNN 회귀(종목 특징 17~18개 공간, 이웃 목표 평균), 학습 = 주간 표본 전체
  svr_rbf          : RBF 커널 SVR, 해마다 학습 표본 중 무작위 2만 개(시드 0), C 1, ε 0.05
  svr_lin          : 선형 SVR(ε-무감 손실), 학습 표본 전체
  regime20         : 비슷한 과거 국면 20개 날짜의 특징별 상관 평균으로 특징 순위 가중합
  ic_all           : 같은 방식, 과거 전체 날짜 평균(국면 무시 대조)
비교: 1-4 LightGBM 시장 특징 없음(시드 3개 평균) / 시장 특징 넣은 후보(시드 평균) / 60일 저변동 10% 규칙
포트폴리오: 월 리밸런싱 상위 10% 동일가중(버퍼 없음·버퍼 0.3), 롱숏 = 상위 10% − 하위 10%
출력: results/1_전략.csv·1_IC연도별.csv·1_국면가중치_*.csv, work/p1_*.pkl, work/log1.txt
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
ROWS, ICY = [], []

for name in ["KR", "US"]:
    mk = M.market(name)
    cidx = mk["C"].index
    df = K.frame(mk)
    fa = T.feats_for(name)
    preds = {}
    # KNN
    fns = {k: K.WORK / f"p1_{name}_knn{k}.pkl" for k in (50, 200, 1000)}
    if all(f.exists() for f in fns.values()):
        for k, f in fns.items():
            preds[f"knn{k}"] = pd.read_pickle(f)
    else:
        t1 = time.time()
        r = K.wf_knn(df, fa, cidx, ks=(50, 200, 1000), log=p)
        for k, pr in r.items():
            pr.to_pickle(fns[k])
            preds[f"knn{k}"] = pr
        p(f"{name} KNN {time.time() - t1:.0f}초")
    # SVR
    for kind in ["rbf", "lin"]:
        fn = K.WORK / f"p1_{name}_svr_{kind}.pkl"
        if fn.exists():
            preds[f"svr_{kind}"] = pd.read_pickle(fn)
            continue
        t1 = time.time()
        pr = K.wf_svr(df, fa, cidx, kind=kind, log=p)
        pr.to_pickle(fn)
        preds[f"svr_{kind}"] = pr
        p(f"{name} SVR-{kind} {time.time() - t1:.0f}초")
    # 비슷한 과거 국면
    dtab = K.date_table(mk, df, fa)
    for tag, kw in [("regime20", dict(k=20)), ("ic_all", dict(use_all=True))]:
        pr, Wd = K.regime_knn(df, dtab, fa, cidx, **kw)
        preds[tag] = pr
        Wd.to_csv(K.OUT / f"1_국면가중치_{name}_{tag}.csv", encoding="utf-8-sig")
    # 비교
    preds["lgb_all(1-4)"] = K.lgb_pred(name, K.LGB_ALL[name])
    preds["lgb_mkt(1-4 후보)"] = K.lgb_pred(name, K.LGB_MKT[name])
    preds["lowvol"] = K.lowvol_pred(df)
    mm0 = CB.month_points(preds["knn200"])
    ew = CB.ew_ret(mk, mm0["d"].min())
    K.run_strats(mk, preds, ew, ROWS)
    for tag, pr in preds.items():
        _, _, ic = T.month_ic(pr)
        for y, v in ic.groupby(ic.index.year).mean().items():
            ICY.append({"시장": name, "모델": tag, "연도": y, "월 IC": v})
    ewm = E.metrics(ew, mk["rf"], bench=mk["bench"], name="동일가중")
    p(f"{name} 동일가중 연 {ewm['연수익(CAGR)']:.1%} 샤프 {ewm['샤프']:.2f} 낙폭 {ewm['최대낙폭']:.0%}")
    ROWS.append(dict(ewm, 시장=name, 설정="유니버스 동일가중"))
    pd.DataFrame(ROWS).to_csv(K.OUT / "1_전략.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ICY).to_csv(K.OUT / "1_IC연도별.csv", index=False, encoding="utf-8-sig")
    p(f"{name} 끝 {time.time() - t0:.0f}초")

p(f"끝 {time.time() - t0:.0f}초")
