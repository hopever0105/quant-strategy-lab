# -*- coding: utf-8 -*-
"""2회차(보완 1): 기본 결과를 보고 떠오른 보완점 전부
1. 버퍼 0.3(회전율 7.9·9.1)                       — 다시 학습 없음
2. 학습 회수 상한 200 → 600, 멈춤 기다림 15 → 30   — 기본에서 상한에 걸림
3. 요인 수 K = 1·3·6                               — 구조 민감도
4. 노출 망 은닉 2층(32·16) / 선형 노출(은닉층 없음)  — 비선형이 값어치 있는지
5. λ = 최근 12개월 요인 평균                        — 프리미엄이 바뀌는 국면(가설 ③)
6. 시장 특징 3개를 노출 망 입력에 추가               — 1-4 에서 가장 큰 개선(국면 × 종목 특징)
7. 목표에서 그달 횡단면 평균을 뺌                    — 시장 전체 등락이 복원 오차 대부분을 차지해 순위 정보가 묻히는지
8. 오토인코더 + 1-4 트리 순위 평균                    — IC 는 트리, 상위 10% 는 오토인코더가 나아서 섞으면 나은지
비교: 기본, 1-4 트리, 저변동 규칙(같은 표본)
출력: results/2_전략.csv·2_R2.csv·2_IC연도별.csv, work/pred_*.pkl, work/log2.txt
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

CFG = [  # tag, kwargs
    ("ep600", dict(epochs=600, patience=30)),
    ("K1", dict(K=1)),
    ("K3", dict(K=3)),
    ("K6", dict(K=6)),
    ("deep", dict(hidden=(32, 16))),
    ("linear", dict(beta_linear=True)),
    ("mkt", dict(mkt=True)),
    ("demean", dict(target="yd")),
]


def row(mk, pr, ew, tag, buffer=None):
    met, res, W, WS = T.strat(mk, pr, ew, tag, buffer=buffer)
    met2, _, _, _ = T.strat(mk, pr, ew, tag, buffer=buffer, cost_mult=2.0)
    met["비용 2배 연"] = met2["연수익(CAGR)"]
    met["버퍼"] = buffer
    ROWS.append(met)
    if buffer is None:
        _, _, ic = T.month_ic(pr)
        for y, v in ic.groupby(ic.index.year).mean().items():
            ICY.append({"시장": mk["name"], "모델": tag, "연도": y, "월 IC": v})
    p(f"{mk['name']} {tag:14s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
      f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
      f"회전 {met['연 회전율(편도)']:.1f} 거래 {met.get('거래 수', np.nan)} 비용2배 {met['비용 2배 연']:.1%} "
      f"롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) 롱숏비용뒤 {met['롱숏 연 비용 뒤']:+.1%} IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")
    return met


def rank_avg(a, b):
    x = a.merge(b[["d", "code", "p"]].rename(columns={"p": "q"}), on=["d", "code"], how="inner")
    x["p"] = (x.groupby("d")["p"].rank(pct=True) + x.groupby("d")["q"].rank(pct=True)) / 2
    return x.drop(columns="q")


for name in ["KR", "US"]:
    mk = M.market(name)
    feats = T.feats_for(name)
    base, dg0 = A.wf_ca(mk, feats, tag="base")
    tree = A.restrict(A.tree_pred(name, "reg_all"), base)
    base = A.restrict(base, tree)
    preds = {"기본": base}
    for tag, kw in CFG:
        t1 = time.time()
        pr, dg = A.wf_ca(mk, feats, tag=tag, **kw)
        R2S.append(dg)
        preds[tag] = A.restrict(pr, tree)
        a = dg[dg["시드"] == "평균"]
        b = dg[dg["시드"] != "평균"]
        p(f"{name} {tag} 학습 {time.time() - t1:.0f}초, 전체 R² {a['전체 R2'].mean():.3f}, 예측 R² {a['예측 R2'].mean():+.4f}, 회수 중앙값 {b['회'].median():.0f}")
    x = preds["ep600"].copy()
    x["p"] = x["p12"]
    preds["λ12(ep600)"] = x
    x = preds["mkt"].copy()
    x["p"] = x["p12"]
    preds["mkt+λ12"] = x
    preds["오토인코더+트리"] = rank_avg(base, tree)
    lv = tree[["d", "code", "ret", "rk", "t1"]].merge(T.base_frame(mk)[["d", "code", "vol60"]], on=["d", "code"], how="left")
    lv["p"] = 1 - lv["vol60"]
    preds["저변동 규칙"] = lv.drop(columns="vol60")
    preds["1-4 트리"] = tree
    mm0 = CB.month_points(base)
    ew = CB.ew_ret(mk, mm0["d"].min())
    for tag, pr in preds.items():
        row(mk, pr, ew, tag)
    for tag in ["기본", "ep600", "mkt", "오토인코더+트리", "1-4 트리", "저변동 규칙"]:
        row(mk, preds[tag], ew, tag + " 버퍼", buffer=0.3)
    pd.DataFrame(ROWS).to_csv(A.OUT / "2_전략.csv", index=False, encoding="utf-8-sig")
    pd.concat(R2S).to_csv(A.OUT / "2_R2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ICY).to_csv(A.OUT / "2_IC연도별.csv", index=False, encoding="utf-8-sig")

p(f"끝 {time.time() - t0:.0f}초")
