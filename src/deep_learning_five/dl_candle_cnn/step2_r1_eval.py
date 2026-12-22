# -*- coding: utf-8 -*-
"""보완 1회차 평가: python step2_r1_eval.py a|b
a (기본 5일 모델 예측 그대로, 쓰는 법만 바꿈 — 회전율 줄이기)
  - 월간(월 마지막 표본일만, 21일 보유) 상위 10%
  - 주간 + 버퍼(보유 종목이 상위 30% 안이면 계속 보유)
  - 하위 10%·20% 제외 나머지 동일가중(주간·월간) — 정보가 하위 피하기에 몰렸는지
  - CNN 잔차: 날짜별로 CNN 확률 순위를 단순 특징 순위(r5·r20·vol20·cl20·cl1·vsurge)에 회귀한 잔차 → 단순 규칙 위에 더하는 정보
  - 대조(월간): 20일 저변동, 20일 반전
b (21일 목표로 다시 학습한 모델, 시드 0·1 평균: work/pred_r1_y21_<시장>.pkl)
  - 월간 상위 10%, 월간 + 버퍼 30%, 하위 10·20% 제외(월간), CNN 잔차(월간)
출력: results/2a_*.csv, results/2b_*.csv (+ 2x_특징상관.csv)
"""
import sys
import time

import numpy as np
import pandas as pd

import cc_lib as C
import eval_common as EC

sys.stdout.reconfigure(encoding="utf-8")
part = sys.argv[1]
t0 = time.time()
FEATS = ["r5", "r20", "vol20", "cl20", "cl1", "vsurge"]


def resid_score(pr):
    """날짜별: rank(p) ~ rank(단순 특징 6개) 최소제곱 잔차"""
    out = pd.Series(np.nan, index=pr.index)
    for d, g in pr.groupby("d"):
        g = g.dropna(subset=["p"] + FEATS)
        if len(g) < 50:
            continue
        y = g["p"].rank(pct=True).values - 0.5
        Xf = np.column_stack([g[c].rank(pct=True).values - 0.5 for c in FEATS] + [np.ones(len(g))])
        b, *_ = np.linalg.lstsq(Xf, y, rcond=None)
        out.loc[g.index] = y - Xf @ b
    return out


def with_score(pr, s):
    b = pr.copy()
    b["p"] = s
    return b[b["p"].notna()].reset_index(drop=True)


items, corr_rows = [], []
for name in ["KR", "US"]:
    EC.mk_of(name)
    if part == "a":
        pr = EC.with_simple(name, pd.read_pickle(C.WORK / f"pred_base_{name}.pkl"))
        items += [("5일모델 월간", name, pr, {"freq": "M", "target": "ret21"}),
                  ("5일모델 주간 버퍼30", name, pr, {"buffer": 0.3}),
                  ("5일모델 하위10 제외 주간", name, pr, {"q": 0.9}),
                  ("5일모델 하위20 제외 주간", name, pr, {"q": 0.8}),
                  ("5일모델 하위10 제외 월간", name, pr, {"q": 0.9, "freq": "M", "target": "ret21"})]
        rs = with_score(pr, resid_score(pr))
        items.append(("5일모델 잔차 주간", name, rs, {}))
        items.append(("대조 20일 저변동 월간", name, with_score(pr, -pr["vol20"]), {"freq": "M", "target": "ret21"}))
        items.append(("대조 20일 반전 월간", name, with_score(pr, -pr["r20"]), {"freq": "M", "target": "ret21"}))
        items.append(("대조 저변동 하위10 제외 주간", name, with_score(pr, -pr["vol20"]), {"q": 0.9}))
        tgt = "ret"
        src = pr
    else:
        pr = EC.with_simple(name, pd.read_pickle(C.WORK / f"pred_r1_y21_{name}.pkl"))
        items += [("21일모델 월간", name, pr, {"freq": "M", "target": "ret21"}),
                  ("21일모델 월간 버퍼30", name, pr, {"freq": "M", "target": "ret21", "buffer": 0.3}),
                  ("21일모델 하위10 제외 월간", name, pr, {"q": 0.9, "freq": "M", "target": "ret21"}),
                  ("21일모델 하위20 제외 월간", name, pr, {"q": 0.8, "freq": "M", "target": "ret21"})]
        rs = with_score(pr, resid_score(pr))
        items.append(("21일모델 잔차 월간", name, rs, {"freq": "M", "target": "ret21"}))
        tgt = "ret21"
        src = pr
    for col in FEATS:
        ic = src.groupby("d").apply(lambda g: g["p"].rank().corr(g[col].rank())).mean()
        corr_rows.append({"시장": name, "특징": col, "CNN 확률과 순위 상관(날짜별 평균)": ic})
    ric = C.ic_series(rs, "p", tgt)
    corr_rows.append({"시장": name, "특징": f"잔차 IC({tgt})", "CNN 확률과 순위 상관(날짜별 평균)": ric.mean(),
                      "t": ric.mean() / ric.std() * np.sqrt(len(ric))})
    C.p(f"  [잔차] {name}: 잔차 IC {ric.mean():.4f} t {ric.mean() / ric.std() * np.sqrt(len(ric)):.2f}")
df = EC.run(f"2{part}", items, cost_mults=(1.0, 2.0), log=C.p)
pd.DataFrame(corr_rows).to_csv(C.OUT / f"2{part}_특징상관.csv", index=False, encoding="utf-8-sig")
for r in corr_rows:
    C.p(f"  [상관] {r['시장']} {r['특징']}: {r['CNN 확률과 순위 상관(날짜별 평균)']:+.3f}")
C.p(f"끝 {time.time() - t0:.0f}초")
