# -*- coding: utf-8 -*-
"""2회차(보완 1): 과최적화 막는 법 4개 — 학습 구간(2005~2018) 샤프로만 비교, +0.05 이상이면 유지, 검증(2019~)은 마지막에만.
보완 1 후보(차례로 하나씩, 앞에서 유지된 설정 위에 쌓음) — 선형 쪽:
  a) 릿지(α=0.01): 특징끼리 겹침(vol20·vol60·ivol 등)으로 계수 흔들림 줄이기
  b) 제곱항 추가(특징² ): LightGBM 우위가 '곡선' 때문인지 확인
  c) 버퍼(상위 10% 들어오면 20% 밖으로 나갈 때까지 보유): 회전율 줄이기
  d) 상위 20%: 종목 수 늘려 잡음 줄이기
LightGBM 쪽은 c)·d)만(모델 재학습 없음, LightGBM판 예측 그대로).
출력: results/2_시도.csv (시도마다 학습 샤프·전체 숫자), 화면은 요약만.
"""
import sys
import time

import numpy as np
import pandas as pd

import lv_lib as A

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
p = A.p
t0 = time.time()
TR0, TR1 = "2005-01-01", "2019-01-01"
TRY = []


def train_sharpe(r, rf):
    rs = r[(r.index >= TR0) & (r.index < TR1)]
    ex = rs - rf.reindex(rs.index).fillna(0) if hasattr(rf, "reindex") else rs - rf / 252
    return ex.mean() / ex.std() * np.sqrt(252)


def run(mk, pr, ew, model, tag, q=0.1, buffer=None):
    met, res, _, _ = T.strat(mk, pr, ew, tag, q=q, buffer=buffer)
    s = train_sharpe(res["ret"], mk["rf"])
    TRY.append(dict(시장=mk["name"], 모델=model, 시도=tag, 학습샤프=s, 전체샤프=met["샤프"], 연수익=met["연수익(CAGR)"],
                    EW대비=met["동일가중 대비 알파"], EW대비t=met["동일가중 대비 t"], 회전=met["연 회전율(편도)"],
                    낙폭=met["최대낙폭"], IC=met["월 IC"]))
    p(f"  {mk['name']} {model:8s} {tag:22s} 학습샤프 {s:.3f} | 전체 {met['샤프']:.2f} 연 {met['연수익(CAGR)']:.1%} 회전 {met['연 회전율(편도)']:.1f}")
    return s


def add_sq(df, feats):
    X = A.rank_feats(df, feats)
    sq = []
    for i, f in enumerate(feats):
        df[f + "_sq"] = X[:, i] ** 2
        sq.append(f + "_sq")
    return df, sq


if __name__ == "__main__":
    for name in ["KR", "US"]:
        mk = M.market(name)
        feats = T.feats_for(name)
        df = T.base_frame(mk).copy()
        cidx = mk["C"].index
        ols = pd.read_pickle(A.WORK / f"pred_{name}_ols.pkl")
        tree = A.restrict(A.tree_pred(name, "reg_all"), ols)
        ols = A.restrict(ols, tree)
        ew = CB.ew_ret(mk, CB.month_points(ols)["d"].min())
        # ---- 선형
        best = run(mk, ols, ew, "선형", "기본 OLS")
        cur = dict(alpha=0.0, sq=False, buffer=None, q=0.1)
        cur_pr = ols
        s = None
        pr = A.restrict(A.wf_lin(df, feats, alpha=0.01, cidx=cidx), tree)
        s = run(mk, pr, ew, "선형", "a 릿지 0.01")
        if s - best >= 0.05:
            best, cur["alpha"], cur_pr = s, 0.01, pr
        df2, sq = add_sq(df, feats)
        # 제곱항은 이미 순위 변환 값이라 rank_feats 가 다시 순위 매김 → 단조 변환이라 같은 정보가 아님(U자 모양 순위)
        pr = A.restrict(A.wf_lin(df2, feats + sq, alpha=cur["alpha"], cidx=cidx), tree)
        s = run(mk, pr, ew, "선형", "b +제곱항")
        if s - best >= 0.05:
            best, cur["sq"], cur_pr = s, True, pr
        pd.to_pickle(cur_pr, A.WORK / f"pred_{name}_lin_r1.pkl")
        s = run(mk, cur_pr, ew, "선형", "c 버퍼 20%", buffer=0.2)
        if s - best >= 0.05:
            best, cur["buffer"] = s, 0.2
        s = run(mk, cur_pr, ew, "선형", "d 상위 20%", q=0.2, buffer=cur["buffer"])
        if s - best >= 0.05:
            best, cur["q"] = s, 0.2
        p(f"{name} 선형 보완1 뒤 설정 {cur} 학습샤프 {best:.3f}")
        TRY.append(dict(시장=name, 모델="선형", 시도="== 유지 설정", 학습샤프=best, 비고=str(cur)))
        # ---- LightGBM
        bt = run(mk, tree, ew, "LightGBM", "기본 reg_all")
        ct = dict(buffer=None, q=0.1)
        s = run(mk, tree, ew, "LightGBM", "c 버퍼 20%", buffer=0.2)
        if s - bt >= 0.05:
            bt, ct["buffer"] = s, 0.2
        s = run(mk, tree, ew, "LightGBM", "d 상위 20%", q=0.2, buffer=ct["buffer"])
        if s - bt >= 0.05:
            bt, ct["q"] = s, 0.2
        p(f"{name} LightGBM 보완1 뒤 설정 {ct} 학습샤프 {bt:.3f}")
        TRY.append(dict(시장=name, 모델="LightGBM", 시도="== 유지 설정", 학습샤프=bt, 비고=str(ct)))
        pd.DataFrame(TRY).to_csv(A.OUT / "2_시도.csv", index=False, encoding="utf-8-sig")
    p(f"끝 {time.time() - t0:.0f}초")
