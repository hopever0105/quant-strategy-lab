# -*- coding: utf-8 -*-
"""3회차(보완 2): 2회차 유지 설정 위에서(한국 선형·LightGBM 버퍼 20% 유지, 미국은 기본 그대로) 학습 샤프(2005~2018)로만 비교.
  e) 선형: 특징 × 시장 추세(mkt_tr) 교차항 — LightGBM 이 잡는 '국면에 따라 달라지는 효과'를 선형으로 흉내
  f) 선형: 최근 10년 이동 창 — 오래된 관계가 섞여 계수가 늦게 바뀌는 문제
  g) LightGBM: 얕은 나무(잎 7개) — 복잡도가 우위의 원천인지(재학습)
출력: results/3_시도.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import lv_lib as A
from step2_r1 import run, TRY

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
p = A.p
t0 = time.time()
KEEP = {"KR": dict(buffer=0.2), "US": dict(buffer=None)}

if __name__ == "__main__":
    TRY.clear()
    for name in ["KR", "US"]:
        mk = M.market(name)
        feats = T.feats_for(name)
        cidx = mk["C"].index
        df = T.base_frame(mk).copy()
        ols = pd.read_pickle(A.WORK / f"pred_{name}_ols.pkl")
        tree = A.restrict(A.tree_pred(name, "reg_all"), ols)
        ols = A.restrict(ols, tree)
        ew = CB.ew_ret(mk, CB.month_points(ols)["d"].min())
        bf = KEEP[name]["buffer"]
        best = run(mk, ols, ew, "선형", "보완1 유지", buffer=bf)
        cur, cur_pr = dict(inter=False, window=None), ols
        # e) 교차항
        # 시장 추세: 유니버스 동일가중 지수가 200일선 위면 +1, 아래면 −1(날짜 d 까지 자료만)
        ewd = CB.ew_ret(mk, pd.Timestamp("2000-01-01"))
        lvl = (1 + ewd).cumprod()
        up = (lvl > lvl.rolling(200, min_periods=150).mean()).astype(float) * 2 - 1
        sgn = up.reindex(pd.to_datetime(df["d"])).fillna(0).values
        # rank_feats 가 다시 날짜별 순위를 매기면 날짜마다 부호가 같은 교차항은 순위가 뒤집힐 뿐 → 그대로 쓰도록 별도 행렬
        X = A.rank_feats(df, feats)
        Xi = np.column_stack([X, X * sgn[:, None]])
        pr = A.restrict(A.wf_lin_X(df, Xi, cidx=cidx), tree)
        s = run(mk, pr, ew, "선형", "e 시장추세 교차항", buffer=bf)
        if s - best >= 0.05:
            best, cur["inter"], cur_pr = s, True, pr
        Xf = Xi if cur["inter"] else X
        pr = A.restrict(A.wf_lin_X(df, Xf, cidx=cidx, window=10), tree)
        s = run(mk, pr, ew, "선형", "f 최근 10년 창", buffer=bf)
        if s - best >= 0.05:
            best, cur["window"], cur_pr = s, 10, pr
        pd.to_pickle(cur_pr, A.WORK / f"pred_{name}_lin_r2.pkl")
        p(f"{name} 선형 보완2 뒤 {cur} 학습샤프 {best:.3f}")
        TRY.append(dict(시장=name, 모델="선형", 시도="== 유지 설정", 학습샤프=best, 비고=str(cur)))
        # g) 얕은 LightGBM
        bt = run(mk, tree, ew, "LightGBM", "보완1 유지", buffer=bf)
        t1 = time.time()
        sh = T.wf(df, feats, "reg", cidx, prm=dict(num_leaves=7))
        pd.to_pickle(sh, A.WORK / f"pred_{name}_lgbm_leaf7.pkl")
        sh = A.restrict(sh, tree)
        s = run(mk, sh, ew, "LightGBM", "g 잎 7개", buffer=bf)
        p(f"  학습 {time.time() - t1:.0f}초")
        keep = s - bt >= 0.05
        p(f"{name} LightGBM 보완2 뒤 잎7 {'유지' if keep else '버림'} 학습샤프 {max(bt, s) if keep else bt:.3f}")
        TRY.append(dict(시장=name, 모델="LightGBM", 시도="== 유지 설정", 학습샤프=s if keep else bt, 비고=f"leaf7={keep}"))
        pd.DataFrame(TRY).to_csv(A.OUT / "3_시도.csv", index=False, encoding="utf-8-sig")
    p(f"끝 {time.time() - t0:.0f}초")
