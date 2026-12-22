# -*- coding: utf-8 -*-
"""연도별 표·수익 원천(코스피 베타·알파)·상위 5% 달 제거"""
import numpy as np, pandas as pd
import statsmodels.api as sm
import lib as L
a = pd.read_csv(L.RES / "3_보완2_고른지표_월수익.csv", index_col=0, parse_dates=True)
b = pd.read_csv(L.RES / "4_보완3_롤링_월수익.csv", index_col=0, parse_dates=True)
Y = pd.DataFrame({"학습1등 고정(동일가중-코스피 3개월)": a["고른지표_월수익"], "매년 재선정": b["롤링재선정"], "코스피": a["코스피"]})
yr = (1 + Y).groupby(Y.index.year).prod() - 1
yr.to_csv(L.RES / "6_연도별.csv", encoding="utf-8-sig"); print((yr * 100).round(1).to_string())
for c in Y.columns[:2]:
    for nm, sl in (("학습", slice(*L.TRAIN)), ("이후", slice(*L.TEST))):
        d = Y[[c, "코스피"]][sl].dropna()
        if len(d) < 24: continue
        X = sm.add_constant(d["코스피"]); f = sm.OLS(d[c], X).fit()
        inn = (d[c] != 0).mean()
        top = d[c].nlargest(int(len(d) * 0.05)).index
        rest = L.perf(d[c].drop(top))
        print(f"{c} {nm}: 월 알파 {f.params['const']*100:.3f}%(t {f.tvalues['const']:.2f}), 베타 {f.params['코스피']:.2f}, 보유 비율 {inn:.2f}, 상위 5% 달 뺀 샤프 {rest['샤프']:.2f}, 이긴 해 {(yr.loc[sorted(set(d.index.year)), c] > yr.loc[sorted(set(d.index.year)), '코스피']).sum()}/{len(set(d.index.year))}")
