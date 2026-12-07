# -*- coding: utf-8 -*-
"""3회차(보완 2): 보완 1 결과를 보고 떠오른 보완점 전부(모든 전략 버퍼 0.3)
후보 = 시장 특징 + 학습 회수 600(멈춤 기다림 30), 시드 0·1·2 평균 (mkt600)
1. 위약: 월별 시장 특징 묶음을 무작위로 섞어 학습 — 개선이 진짜 국면 정보라면 사라져야 함
2. 시장 특징 1개월 늦춤 — 월말 하루 이틀 값에 기대는 우연인지
3. 시드 3·4·5 로 다시 학습 — 시드 운
4. 조합: 시장 특징 + 은닉 2층 / 시장 특징 + 평균 뺀 목표 — 보완 1 에서 각각 좋았던 것
5. 공정 비교: 1-4 최종 후보(트리 + 시장 특징, 시드 평균) 같은 표본·버퍼
6. 수익 원천: 요인 회귀(한국 시장·규모·모멘텀·1개월 반전·저변동, 미국 FF5+모멘텀+단기반전+저변동) + 국면별(지수 200일선 위/아래) 고른 상위 10% 평균 특징 백분위 + 연도별 수익
출력: results/3_전략.csv·3_R2.csv·3_요인회귀.csv·3_국면별_고른종목특징.csv·3_연도별.csv, work/log3.txt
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
ROWS, R2S, FR, REG, YR = [], [], [], [], []
EP = dict(epochs=600, patience=30)
CFG = [
    ("mkt600", dict(mkt=True, **EP)),
    ("mkt600_placebo", dict(mkt=True, mkt_shuffle=True, **EP)),
    ("mkt600_lag1", dict(mkt=True, mkt_lag=1, **EP)),
    ("mkt600_s345", dict(mkt=True, seeds=(3, 4, 5), **EP)),
    ("mkt600_deep", dict(mkt=True, hidden=(32, 16), **EP)),
    ("mkt600_demean", dict(mkt=True, target="yd", **EP)),
]
SHOW = ["liq20", "beta", "ivol", "vol60", "mom12_1", "r21", "hi52", "amihud", "mcap"]


def row(mk, pr, ew, tag, buffer=0.3):
    met, res, W, WS = T.strat(mk, pr, ew, tag, buffer=buffer)
    met2, _, _, _ = T.strat(mk, pr, ew, tag, buffer=buffer, cost_mult=2.0)
    met["비용 2배 연"] = met2["연수익(CAGR)"]
    met["버퍼"] = buffer
    ROWS.append(met)
    p(f"{mk['name']} {tag:16s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
      f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
      f"회전 {met['연 회전율(편도)']:.1f} 거래 {met.get('거래 수', np.nan)} 비용2배 {met['비용 2배 연']:.1%} "
      f"롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")
    return met, res, W


for name in ["KR", "US"]:
    mk = M.market(name)
    feats = T.feats_for(name)
    base, _ = A.wf_ca(mk, feats, tag="base")
    tree = A.restrict(A.tree_pred(name, "reg_all"), base)
    preds = {"기본": A.restrict(base, tree)}
    for tag in ["ep600", "mkt"]:
        preds[tag] = A.restrict(A.wf_ca(mk, feats, tag=tag)[0], tree)
    for tag, kw in CFG:
        t1 = time.time()
        pr, dg = A.wf_ca(mk, feats, tag=tag, **kw)
        R2S.append(dg)
        preds[tag] = A.restrict(pr, tree)
        a = dg[dg["시드"] == "평균"]
        b = dg[dg["시드"] != "평균"]
        p(f"{name} {tag} 학습 {time.time() - t1:.0f}초, 전체 R² {a['전체 R2'].mean():.3f}, 예측 R² {a['예측 R2'].mean():+.4f}, 회수 중앙값 {b['회'].median():.0f}")
    # 시드 6개 평균(0~5)
    x = preds["mkt600"].merge(preds["mkt600_s345"][["d", "code", "p"]].rename(columns={"p": "q"}), on=["d", "code"])
    x["p"] = (x["p"] + x["q"]) / 2
    preds["mkt600 시드6"] = x.drop(columns=["q", "p12"], errors="ignore")
    preds["1-4 트리"] = tree
    preds["1-4 트리+시장 특징(시드 평균)"] = A.restrict(A.tree_mkt_avg(name), preds["기본"])
    mm0 = CB.month_points(preds["기본"])
    ew = CB.ew_ret(mk, mm0["d"].min())
    f, cols = CB.factors(mk)
    bf = T.base_frame(mk)
    ix = mk["idx"].astype("float64")
    above = (ix / ix.rolling(200, min_periods=200).mean() - 1 > 0)
    ye = (1 + ew).groupby(ew.index.year).prod() - 1
    YR.append(pd.DataFrame({"시장": name, "설정": "유니버스 동일가중", "연도": ye.index.values, "연도수익": ye.values}))
    for tag, pr in preds.items():
        met, res, W = row(mk, pr, ew, tag)
        if tag in ["기본", "mkt", "mkt600", "mkt600 시드6", "1-4 트리", "1-4 트리+시장 특징(시드 평균)", "mkt600_placebo"]:
            fr = CB.freg(res["ret"], f, cols)
            fr.update({"시장": name, "설정": tag})
            FR.append(fr)
            p(f"   요인 회귀 알파 {fr['알파(연)']:+.1%}(t {fr['알파t']:.2f}) R² {fr['R2']:.2f} " +
              ", ".join(f"{c} {fr[c]:+.2f}" for c in cols))
            r = res["ret"]
            yr = (1 + r).groupby(r.index.year).prod() - 1
            YR.append(pd.DataFrame({"시장": name, "설정": tag, "연도": yr.index.values, "연도수익": yr.values}))
        if tag in ["기본", "mkt600", "mkt600 시드6", "1-4 트리+시장 특징(시드 평균)"]:
            hold = pd.concat([pd.DataFrame({"d": d, "code": w.index}) for d, w in W.items()])
            hold = hold.merge(bf[["d", "code"] + [c for c in SHOW if c in bf.columns]], on=["d", "code"], how="left")
            hold["국면"] = np.where(above.reindex(hold["d"]).values, "200일선 위", "200일선 아래")
            g = hold.groupby("국면")[[c for c in SHOW if c in bf.columns]].mean()
            for k, v in g.iterrows():
                REG.append({"시장": name, "설정": tag, "국면": k, "보유 종목·월": int((hold["국면"] == k).sum()), **v.round(3).to_dict()})
            p("   국면별 " + " / ".join(f"{k}: " + ", ".join(f"{c} {v[c]:.2f}" for c in g.columns) for k, v in g.iterrows()))
    pd.DataFrame(ROWS).to_csv(A.OUT / "3_전략.csv", index=False, encoding="utf-8-sig")
    pd.concat(R2S).to_csv(A.OUT / "3_R2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(FR).to_csv(A.OUT / "3_요인회귀.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(REG).to_csv(A.OUT / "3_국면별_고른종목특징.csv", index=False, encoding="utf-8-sig")
    pd.concat(YR).to_csv(A.OUT / "3_연도별.csv", index=False, encoding="utf-8-sig")

p(f"끝 {time.time() - t0:.0f}초")
