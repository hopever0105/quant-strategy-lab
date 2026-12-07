# -*- coding: utf-8 -*-
"""1회차(기본): 한국·미국, 주간 표본으로 학습 → 월 리밸런싱 상위 10%·롱숏
모델 3개(walk-forward 2005~2026, 확장 창, embargo 5거래일)
  reg_all  : 순위 회귀(다음 21일 수익 날짜별 순위), 가격 10 + 추가 특징
  rank_all : 순위 학습(lambdarank, 10분위 관련도), 같은 특징
  reg_price: 순위 회귀, 가격 10 개만(1-3 과 같은 특징) → 추가 특징의 값어치
비교: 60일 저변동 10% 규칙(예측 = −vol60 순위), 1-3 후보(트리플 배리어 분류 + 고유도 가중, 시드 평균)
출력: results/1_전략.csv·1_중요도.csv·1_IC연도별.csv, work/pred1_*.pkl, work/log1.txt
"""
import sys
import time

import numpy as np
import pandas as pd

import tr_lib as T

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB = T.M, T.E, T.CB
t0 = time.time()
ROWS, IMP, ICY = [], [], []


def p(s):
    print(s, flush=True)


for name in ["KR", "US"]:
    mk = M.market(name)
    cidx = mk["C"].index
    df = T.base_frame(mk)
    fa = T.feats_for(name)
    preds = {}
    for tag, kind, feats in [("reg_all", "reg", fa), ("rank_all", "rank", fa), ("reg_price", "reg", T.PRICE)]:
        fn = T.WORK / f"pred1_{name}_{tag}.pkl"
        if fn.exists():
            preds[tag] = pd.read_pickle(fn)
            continue
        t1 = time.time()
        if tag == "reg_all":
            pr, models = T.wf(df, feats, kind, cidx, keep=True)
            last = max(models)
            g = models[last].booster_.feature_importance("gain")
            for f, v in zip(feats, g / g.sum()):
                IMP.append({"시장": name, "모델": tag, "학습 끝 해": last, "특징": f, "이득 비중": v})
        else:
            pr = T.wf(df, feats, kind, cidx)
        pr.to_pickle(fn)
        preds[tag] = pr
        p(f"{name} {tag} 학습·예측 {time.time() - t1:.0f}초")
    lv = preds["reg_all"][["d", "code", "ret", "rk", "t1"]].copy()
    lv = lv.merge(df[["d", "code", "vol60"]], on=["d", "code"], how="left")
    lv["p"] = np.where(preds["reg_all"]["p"].notna(), 1 - lv["vol60"], np.nan)
    preds["lowvol"] = lv.drop(columns="vol60")
    preds["cand13"] = T.cand13(name)
    mm0 = CB.month_points(preds["reg_all"])
    ew = CB.ew_ret(mk, mm0["d"].min())
    for tag, pr in preds.items():
        met, res, W, WS = T.strat(mk, pr, ew, tag)
        met2, _, _, _ = T.strat(mk, pr, ew, tag, cost_mult=2.0)
        met["비용 2배 연"] = met2["연수익(CAGR)"]
        ROWS.append(met)
        _, _, ic = T.month_ic(pr)
        for y, v in ic.groupby(ic.index.year).mean().items():
            ICY.append({"시장": name, "모델": tag, "연도": y, "월 IC": v})
        p(f"{name} {tag:9s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
          f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
          f"회전 {met['연 회전율(편도)']:.1f} 비용2배 {met['비용 2배 연']:.1%} 롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) "
          f"롱숏비용뒤 {met['롱숏 연 비용 뒤']:+.1%} IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")
    ewm = E.metrics(ew, mk["rf"], bench=mk["bench"], name="동일가중")
    p(f"{name} 동일가중 연 {ewm['연수익(CAGR)']:.1%} 샤프 {ewm['샤프']:.2f}")
    ROWS.append(dict(ewm, 시장=name, 설정="유니버스 동일가중"))
    pd.DataFrame(ROWS).to_csv(T.OUT / "1_전략.csv", index=False, encoding="utf-8-sig")

pd.DataFrame(IMP).to_csv(T.OUT / "1_중요도.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ICY).to_csv(T.OUT / "1_IC연도별.csv", index=False, encoding="utf-8-sig")
imp = pd.DataFrame(IMP)
for name, g in imp.groupby("시장"):
    p(f"{name} 중요도 상위: " + ", ".join(f"{r['특징']} {r['이득 비중']:.0%}" for _, r in g.nlargest(8, "이득 비중").iterrows()))
p(f"끝 {time.time() - t0:.0f}초")
