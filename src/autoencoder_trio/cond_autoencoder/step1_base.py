# -*- coding: utf-8 -*-
"""1회차(기본): 한국·미국 조건부 오토인코더(K=5, 노출 망 은닉 32, 시드 0·1·2 평균), walk-forward 2005~2026
월 리밸런싱 예측 상위 10% 동일가중(버퍼 없음) + 롱숏 + 월 IC
비교(같은 월말 표본): 1-4 LightGBM 순위 회귀(reg_all, 시장 특징 없음), 60일 저변동 10% 규칙, 유니버스 동일가중
진단: 해마다 표본 밖 전체 R²(β·f_t)·예측 R²(β·λ)
출력: results/1_전략.csv·1_R2.csv·1_IC연도별.csv, work/pred_*_base.pkl
"""
import sys
import time

import numpy as np
import pandas as pd

import ca_lib as A

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
p = A.p
t0 = time.time()
ROWS, R2S, ICY = [], [], []


def row(mk, pr, ew, tag):
    met, res, W, WS = T.strat(mk, pr, ew, tag)
    met2, _, _, _ = T.strat(mk, pr, ew, tag, cost_mult=2.0)
    met["비용 2배 연"] = met2["연수익(CAGR)"]
    ROWS.append(met)
    _, _, ic = T.month_ic(pr)
    for y, v in ic.groupby(ic.index.year).mean().items():
        ICY.append({"시장": mk["name"], "모델": tag, "연도": y, "월 IC": v})
    p(f"{mk['name']} {tag:10s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
      f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
      f"회전 {met['연 회전율(편도)']:.1f} 거래 {met.get('거래 수', np.nan)} 비용2배 {met['비용 2배 연']:.1%} "
      f"롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) 롱숏비용뒤 {met['롱숏 연 비용 뒤']:+.1%} IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")
    return met


for name in ["KR", "US"]:
    mk = M.market(name)
    feats = T.feats_for(name)
    t1 = time.time()
    pr, dg = A.wf_ca(mk, feats, K=5, hidden=(32,), seeds=(0, 1, 2), tag="base")
    p(f"{name} 학습·예측 {time.time() - t1:.0f}초")
    R2S.append(dg)
    tree = A.restrict(A.tree_pred(name, "reg_all"), pr)
    lv = tree[["d", "code", "ret", "rk", "t1"]].merge(T.base_frame(mk)[["d", "code", "vol60"]], on=["d", "code"], how="left")
    lv["p"] = 1 - lv["vol60"]
    lv = lv.drop(columns="vol60")
    pr_c = A.restrict(pr, tree)
    mm0 = CB.month_points(pr_c)
    ew = CB.ew_ret(mk, mm0["d"].min())
    for tag, x in [("CA 기본", pr_c), ("1-4 트리", tree), ("저변동 규칙", lv)]:
        row(mk, x, ew, tag)
    ewm = E.metrics(ew, mk["rf"], bench=mk["bench"], name="동일가중")
    p(f"{name} 동일가중 연 {ewm['연수익(CAGR)']:.1%} 샤프 {ewm['샤프']:.2f} 낙폭 {ewm['최대낙폭']:.0%}")
    ROWS.append(dict(ewm, 시장=name, 설정="유니버스 동일가중"))
    a = dg[dg["시드"] == "평균"]
    p(f"{name} 표본 밖 R² 평균: 전체 {a['전체 R2'].mean():.3f}, 예측 {a['예측 R2'].mean():+.4f} (예측 R²>0 인 해 {int((a['예측 R2'] > 0).sum())}/{len(a)})")
    b = dg[dg["시드"] != "평균"]
    p(f"{name} 학습 회수 중앙값 {b['회'].median():.0f}, 모델당 {b['초'].mean():.1f}초")
    pd.DataFrame(ROWS).to_csv(A.OUT / "1_전략.csv", index=False, encoding="utf-8-sig")

pd.concat(R2S).to_csv(A.OUT / "1_R2.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ICY).to_csv(A.OUT / "1_IC연도별.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
