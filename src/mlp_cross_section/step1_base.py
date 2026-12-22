# -*- coding: utf-8 -*-
"""1회차(기본): 한국·미국 MLP(은닉 32-16, 시드 0·1·2 평균), walk-forward 2005~2026
월 리밸런싱 예측 상위 10% 동일가중(버퍼 없음) + 롱숏 + 월 IC, 비용 편도 한국 0.25%·미국 0.10%(tr_lib.strat)
비교(같은 월말 표본): LightGBM판 LightGBM(reg_all), LightGBM판 시장 특징 시드 평균, 조건부 오토인코더판 조건부 오토인코더 base·mkt600, 60일 저변동 10%, 동일가중
출력: results/1_전략.csv·1_R2.csv·1_IC연도별.csv, work/pred_*_base.pkl
"""
import sys
import time

import numpy as np
import pandas as pd

import mx_lib as A

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
p = A.p
t0 = time.time()
ROWS, R2S, ICY = [], [], []
OUTP = sys.argv[1] if len(sys.argv) > 1 else "1"


def row(mk, pr, ew, tag):
    met, res, W, WS = T.strat(mk, pr, ew, tag)
    met2, _, _, _ = T.strat(mk, pr, ew, tag, cost_mult=2.0)
    met["비용 2배 연"] = met2["연수익(CAGR)"]
    ROWS.append(met)
    _, _, ic = T.month_ic(pr)
    for y, v in ic.groupby(ic.index.year).mean().items():
        ICY.append({"시장": mk["name"], "모델": tag, "연도": y, "월 IC": v})
    p(f"{mk['name']} {tag:12s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
      f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
      f"회전 {met['연 회전율(편도)']:.1f} 비용2배 {met['비용 2배 연']:.1%} "
      f"롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) 롱숏비용뒤 {met['롱숏 연 비용 뒤']:+.1%} IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")
    return met


def compare(name, models):
    """models: [(이름, pr)] — 첫 번째 기준 표본(LightGBM판 트리)에 모두 맞춰 비교"""
    mk = M.market(name)
    tree = A.restrict(A.tree_pred(name, "reg_all"), models[0][1])
    lv = tree[["d", "code", "ret", "rk", "t1"]].merge(T.base_frame(mk)[["d", "code", "vol60"]], on=["d", "code"], how="left")
    lv["p"] = 1 - lv["vol60"]
    lv = lv.drop(columns="vol60")
    mm0 = CB.month_points(A.restrict(models[0][1], tree))
    ew = CB.ew_ret(mk, mm0["d"].min())
    out = []
    for tag, x in models:
        out.append(row(mk, A.restrict(x, tree), ew, tag))
    row(mk, tree, ew, "LightGBM판 트리")
    row(mk, A.restrict(A.tree_mkt_avg(name), tree), ew, "LightGBM판 트리 시장")
    for ct in ["base", "mkt600"]:
        row(mk, A.restrict(A.ca_pred(name, ct), tree), ew, f"조건부 오토인코더판 CA {ct}")
    row(mk, lv, ew, "저변동 규칙")
    ewm = E.metrics(ew, mk["rf"], bench=mk["bench"], name="동일가중")
    p(f"{name} 동일가중 연 {ewm['연수익(CAGR)']:.1%} 샤프 {ewm['샤프']:.2f} 낙폭 {ewm['최대낙폭']:.0%}")
    ROWS.append(dict(ewm, 시장=name, 설정="유니버스 동일가중"))
    return out


if __name__ == "__main__":
    for name in ["KR", "US"]:
        mk = M.market(name)
        feats = T.feats_for(name)
        t1 = time.time()
        pr, dg = A.wf_mlp(mk, feats, hidden=(32, 16), seeds=(0, 1, 2), tag="base")
        p(f"{name} 학습·예측 {time.time() - t1:.0f}초")
        R2S.append(dg)
        compare(name, [("MLP 기본", pr)])
        a = dg[dg["시드"] == "평균"]
        p(f"{name} 표본 밖 예측 R² 평균 {a['예측 R2'].mean():+.4f} (>0 인 해 {int((a['예측 R2'] > 0).sum())}/{len(a)})")
        b = dg[dg["시드"] != "평균"]
        p(f"{name} 학습 회수 중앙값 {b['회'].median():.0f}, 모델당 {b['초'].mean():.1f}초")
        pd.DataFrame(ROWS).to_csv(A.OUT / f"{OUTP}_전략.csv", index=False, encoding="utf-8-sig")
    pd.concat(R2S).to_csv(A.OUT / f"{OUTP}_R2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ICY).to_csv(A.OUT / f"{OUTP}_IC연도별.csv", index=False, encoding="utf-8-sig")
    p(f"끝 {time.time() - t0:.0f}초")
