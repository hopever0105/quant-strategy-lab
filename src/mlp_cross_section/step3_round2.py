# -*- coding: utf-8 -*-
"""3회차(보완 2): 보완 1 결과를 보고 떠오른 보완점 전부(모든 전략 버퍼 0.3 — LightGBM판·조건부 오토인코더판 와 같은 회전율 줄이기)
후보 = MLP 시장 특징 + 평균 뺀 목표(mkt_yd), 시드 0·1·2 평균
1. 위약: 월별 시장 특징 묶음을 무작위로 섞어 학습 — 개선이 진짜 국면 정보라면 사라져야 함
2. 시장 특징 1개월 늦춤 — 월말 값 우연인지
3. 시드 3·4·5 로 다시 학습 → 시드 운 / 시드 6개 평균
4. 조합: mkt_yd + 은닉 64-32-16 / mkt_yd + 드롭아웃 0.2 / mkt_yd + 은닉 16 (보완 1 에서 각각 조금 나았던 것)
5. 공정 비교: LightGBM판 트리 + 시장 특징(시드 평균), 조건부 오토인코더판 CA mkt600 같은 표본·버퍼
6. 묶음: MLP·트리·CA 세 예측의 월별 순위 평균(모델끼리 틀리는 곳이 다르면 나아짐)
7. 수익 원천: 요인 회귀(cv_bt.factors·freg) + 국면별(지수 200일선 위/아래) 고른 상위 10% 평균 특징 + 연도별 수익
   + 월 초과수익(동일가중 대비) 상관: MLP vs 트리 vs CA
출력: results/3_전략.csv·3_R2.csv·3_요인회귀.csv·3_국면별_고른종목특징.csv·3_연도별.csv·3_초과상관.csv, work/log3.txt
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
ROWS, R2S, FR, REG, YR, COR = [], [], [], [], [], []
# 공용 코드 경로 고침(원본 안 고침): denoise_lab/step5_decompose.py 의 QUANT 가 12-02 폴더 이동 뒤 project/quant 를 가리켜
# 미국 요인 파일(ff6_daily.pkl)을 못 찾음 → 실제 위치 2_포트폴리오/quant 로 실행 중에만 바꿈(공용코드_버그기록 2026-12-03)
CB.us_factors.__globals__["QUANT"] = A.STRAT.parent.parent / "quant"
CFG = [
    ("mkt_yd", dict(mkt=True, target="yd")),
    ("mkt_yd_placebo", dict(mkt=True, target="yd", mkt_shuffle=True)),
    ("mkt_yd_lag1", dict(mkt=True, target="yd", mkt_lag=1)),
    ("mkt_yd_s345", dict(mkt=True, target="yd", seeds=(3, 4, 5))),
    ("mkt_yd_h64", dict(mkt=True, target="yd", hidden=(64, 32, 16))),
    ("mkt_yd_drop02", dict(mkt=True, target="yd", dropout=0.2)),
    ("mkt_yd_h16", dict(mkt=True, target="yd", hidden=(16,))),
]
SHOW = ["liq20", "beta", "ivol", "vol60", "mom12_1", "r21", "hi52", "amihud", "mcap"]
FULL = ["기본", "mkt_yd", "mkt_yd 시드6", "mkt_yd_placebo", "LightGBM판 트리+시장", "조건부 오토인코더판 CA mkt600", "묶음 3모델"]


def row(mk, pr, ew, tag, buffer=0.3):
    met, res, W, WS = T.strat(mk, pr, ew, tag, buffer=buffer)
    met2, _, _, _ = T.strat(mk, pr, ew, tag, buffer=buffer, cost_mult=2.0)
    met["비용 2배 연"] = met2["연수익(CAGR)"]
    met["버퍼"] = buffer
    ROWS.append(met)
    p(f"{mk['name']} {tag:16s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
      f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
      f"회전 {met['연 회전율(편도)']:.1f} 비용2배 {met['비용 2배 연']:.1%} "
      f"롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")
    return met, res, W


def rank_avg(prs):
    """같은 (d, code) 에서 월별 순위(백분위) 평균"""
    out = None
    for i, x in enumerate(prs):
        y = x[["d", "code", "ret", "rk", "t1", "p"]].copy()
        y[f"q{i}"] = y.groupby("d")["p"].rank(pct=True)
        y = y.drop(columns="p")
        out = y if out is None else out.merge(y[["d", "code", f"q{i}"]], on=["d", "code"], how="inner")
    out["p"] = out[[f"q{i}" for i in range(len(prs))]].mean(axis=1)
    return out[["d", "code", "ret", "rk", "t1", "p"]]


for name in ["KR", "US"]:
    mk = M.market(name)
    feats = T.feats_for(name)
    base, _ = A.wf_mlp(mk, feats, tag="base")
    tree = A.restrict(A.tree_pred(name, "reg_all"), base)
    preds = {"기본": A.restrict(base, tree)}
    for tag, kw in CFG:
        t1 = time.time()
        kw2 = dict(hidden=(32, 16), seeds=(0, 1, 2))
        kw2.update(kw)
        pr, dg = A.wf_mlp(mk, feats, tag=tag, **kw2)
        R2S.append(dg)
        preds[tag] = A.restrict(pr, tree)
        a = dg[dg["시드"] == "평균"]
        p(f"{name} {tag} 학습 {time.time() - t1:.0f}초, 예측 R² {a['예측 R2'].mean():+.4f}")
    x = preds["mkt_yd"].merge(preds["mkt_yd_s345"][["d", "code", "p"]].rename(columns={"p": "q"}), on=["d", "code"])
    x["p"] = (x["p"] + x["q"]) / 2
    preds["mkt_yd 시드6"] = x.drop(columns=["q"])
    preds["LightGBM판 트리"] = tree
    preds["LightGBM판 트리+시장"] = A.restrict(A.tree_mkt_avg(name), preds["기본"])
    preds["조건부 오토인코더판 CA mkt600"] = A.restrict(A.ca_pred(name, "mkt600"), preds["기본"])
    preds["묶음 3모델"] = rank_avg([preds["mkt_yd 시드6"], preds["LightGBM판 트리+시장"], preds["조건부 오토인코더판 CA mkt600"]])
    mm0 = CB.month_points(preds["기본"])
    ew = CB.ew_ret(mk, mm0["d"].min())
    f, cols = CB.factors(mk)
    bf = T.base_frame(mk)
    ix = mk["idx"].astype("float64")
    above = (ix / ix.rolling(200, min_periods=200).mean() - 1 > 0)
    ye = (1 + ew).groupby(ew.index.year).prod() - 1
    YR.append(pd.DataFrame({"시장": name, "설정": "유니버스 동일가중", "연도": ye.index.values, "연도수익": ye.values}))
    exm = {}
    for tag, pr in preds.items():
        met, res, W = row(mk, pr, ew, tag)
        if tag in FULL:
            fr = CB.freg(res["ret"], f, cols)
            fr.update({"시장": name, "설정": tag})
            FR.append(fr)
            p(f"   요인 회귀 알파 {fr['알파(연)']:+.1%}(t {fr['알파t']:.2f}) R² {fr['R2']:.2f} " +
              ", ".join(f"{c} {fr[c]:+.2f}" for c in cols))
            r = res["ret"]
            yr = (1 + r).groupby(r.index.year).prod() - 1
            YR.append(pd.DataFrame({"시장": name, "설정": tag, "연도": yr.index.values, "연도수익": yr.values}))
            ex = (r - ew.reindex(r.index).fillna(0))
            exm[tag] = (1 + ex).groupby(ex.index.to_period("M")).prod() - 1
        if tag in ["기본", "mkt_yd 시드6", "LightGBM판 트리+시장"]:
            hold = pd.concat([pd.DataFrame({"d": d, "code": w.index}) for d, w in W.items()])
            hold = hold.merge(bf[["d", "code"] + [c for c in SHOW if c in bf.columns]], on=["d", "code"], how="left")
            hold["국면"] = np.where(above.reindex(hold["d"]).values, "200일선 위", "200일선 아래")
            g = hold.groupby("국면")[[c for c in SHOW if c in bf.columns]].mean()
            for k, v in g.iterrows():
                REG.append({"시장": name, "설정": tag, "국면": k, "보유 종목·월": int((hold["국면"] == k).sum()), **v.round(3).to_dict()})
            p("   국면별 " + " / ".join(f"{k}: " + ", ".join(f"{c} {v[c]:.2f}" for c in g.columns) for k, v in g.iterrows()))
    cm = pd.DataFrame(exm).corr()
    for a_ in ["mkt_yd 시드6"]:
        for b_ in ["LightGBM판 트리+시장", "조건부 오토인코더판 CA mkt600", "묶음 3모델", "mkt_yd_placebo"]:
            COR.append({"시장": name, "A": a_, "B": b_, "월 초과수익 상관": round(cm.loc[a_, b_], 3)})
            p(f"   월 초과수익 상관 {a_} vs {b_}: {cm.loc[a_, b_]:.2f}")
    pd.DataFrame(ROWS).to_csv(A.OUT / "3_전략.csv", index=False, encoding="utf-8-sig")
    pd.concat(R2S).to_csv(A.OUT / "3_R2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(FR).to_csv(A.OUT / "3_요인회귀.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(REG).to_csv(A.OUT / "3_국면별_고른종목특징.csv", index=False, encoding="utf-8-sig")
    pd.concat(YR).to_csv(A.OUT / "3_연도별.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(COR).to_csv(A.OUT / "3_초과상관.csv", index=False, encoding="utf-8-sig")

p(f"끝 {time.time() - t0:.0f}초")
