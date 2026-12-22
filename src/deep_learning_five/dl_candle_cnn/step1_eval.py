# -*- coding: utf-8 -*-
"""1단계(기본) 평가: CNN 기본 예측 vs 단순 규칙 대조군(2005~, 같은 주간 상위 10% 방식)
대조군 점수: 5일 반전(−r5), 창 안 종가 위치 낮은 쪽(−cl20), 20일 저변동(−vol20), 거래대금 급증(vsurge), 20일 반전(−r20)
출력: results/1_전략.csv·1_분위.csv·1_연도별.csv·1_데이터검사_포트.csv·1_특징상관.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import cc_lib as C
import eval_common as EC

sys.stdout.reconfigure(encoding="utf-8")
t0 = time.time()
items = []
corr_rows = []
for name in ["KR", "US"]:
    EC.mk_of(name)
    pr = pd.read_pickle(C.WORK / f"pred_base_{name}.pkl")
    pr = EC.with_simple(name, pr)
    items.append(("CNN 기본", name, pr, {}))
    base = pr.copy()
    for tag, col, sgn in [("대조 5일 반전", "r5", -1), ("대조 종가 위치 낮음", "cl20", -1), ("대조 20일 저변동", "vol20", -1),
                          ("대조 거래대금 급증", "vsurge", 1), ("대조 20일 반전", "r20", -1)]:
        b = base.copy()
        b["s"] = sgn * b[col]
        items.append((tag, name, b, {"score": "s"}))
    # CNN 점수와 단순 특징의 날짜별 순위 상관 평균
    for col in ["r5", "r20", "vol20", "cl20", "cl1", "vsurge"]:
        ic = pr.groupby("d").apply(lambda g: g["p"].rank().corr(g[col].rank())).mean()
        corr_rows.append({"시장": name, "특징": col, "CNN 확률과 순위 상관(날짜별 평균)": ic})
df = EC.run("1", items, cost_mults=(1.0, 2.0), log=C.p)
pd.DataFrame(corr_rows).to_csv(C.OUT / "1_특징상관.csv", index=False, encoding="utf-8-sig")
for r in corr_rows:
    C.p(f"  [상관] {r['시장']} p vs {r['특징']}: {r['CNN 확률과 순위 상관(날짜별 평균)']:+.3f}")
dec = pd.read_csv(C.OUT / "1_분위.csv")
for (n, t), g in dec[dec["설정"] == "CNN 기본"].groupby(["시장", "설정"]):
    C.p(f"  [분위] {n} {t}: " + " ".join(f"{v:+.1%}" for v in g["연 초과(주간×52)"]))
C.p(f"끝 {time.time() - t0:.0f}초")
