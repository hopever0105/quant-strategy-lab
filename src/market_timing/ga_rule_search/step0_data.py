# -*- coding: utf-8 -*-
"""0단계: 코스피·SPY·한국 동일가중(상폐 포함) 일간 자료 + 기준값 점검 + 데이터 검사. 전부 출력."""
import numpy as np, pandas as pd
from _paths import RES, WORK
import ohlc_panel as OP
import data as DM

d = OP.load(log=lambda *a: None)
c = d["c"]
print("종가 패널:", c.shape, c.index.min().date(), "~", c.index.max().date(), "수정주가 보정 건수:", len(d["breaks"]))
r = c.pct_change(fill_method=None)
lim = OP.price_limit(r.index)
print("가격제한폭 초과 일수익 건수:", int((r.abs().gt(lim + 0.005, axis=0)).sum().sum()))
ew = r.mean(axis=1, skipna=True)
ksp = DM.load_kospi(); ks = ksp.pct_change().reindex(r.index)
yrs = r.index >= "2001-01-01"
cg = lambda x: (1 + x.fillna(0)).prod() ** (252 / len(x)) - 1
print(f"기준값: 동일가중 연 {cg(ew[yrs]):.4f} / 코스피 연 {cg(ks[yrs]):.4f} / 일수익 상관 {ew[yrs].corr(ks[yrs]):.3f}")
print(f"변동성 배수(동일가중/코스피): {ew[yrs].std()/ks[yrs].std():.2f}")
print("동일가중 상위 5일:", {str(k.date()): round(v, 4) for k, v in ew[yrs].nlargest(5).items()})
print("동일가중 하위 5일:", {str(k.date()): round(v, 4) for k, v in ew[yrs].nsmallest(5).items()})
print("코스피 상위 5일:", {str(k.date()): round(v, 4) for k, v in ks[yrs].nlargest(5).items()})
print("코스피 하위 5일:", {str(k.date()): round(v, 4) for k, v in ks[yrs].nsmallest(5).items()})
spy = DM.load_spy(); sr = spy.pct_change()
s01 = spy["2001-01-01":]
eng = (1 + sr["2001-01-01":].iloc[1:]).prod() ** (252 / (len(s01) - 1)) - 1
direct = (s01.iloc[-1] / s01.iloc[0]) ** (252 / (len(s01) - 1)) - 1
print(f"SPY 기준값: 엔진식 연 {eng:.4f} / 직접 {direct:.4f}  ({s01.index[0].date()}~{s01.index[-1].date()})")
print("SPY 상위 5일:", {str(k.date()): round(v, 4) for k, v in sr["2001":].nlargest(5).items()})
print("SPY 하위 5일:", {str(k.date()): round(v, 4) for k, v in sr["2001":].nsmallest(5).items()})
print(f"비용 점검: 1,000만 원 × 0.10% = {1e7*0.001:,.0f}원")
kr_idx = ks.dropna().index.intersection(ew.index); kr_idx = kr_idx[kr_idx >= "2000-01-01"]
rfk = DM.load_rf_kr(kr_idx)
us_idx = sr.dropna().index; us_idx = us_idx[us_idx >= "2000-01-01"]
rfu = DM.load_rf_us(us_idx)
ewp = (1 + ew.reindex(kr_idx).fillna(0)).cumprod()
out = dict(
    kospi=dict(p=ksp.reindex(kr_idx), r=ks.reindex(kr_idx), rf=rfk),
    ew=dict(p=ewp, r=ew.reindex(kr_idx).fillna(0), rf=rfk),
    spy=dict(p=spy.reindex(us_idx), r=sr.reindex(us_idx), rf=rfu.reindex(us_idx).ffill().fillna(0)),
)
for k, v in out.items():
    print(k, "기간", v["p"].index.min().date(), "~", v["p"].index.max().date(), "일수", len(v["p"]), "결측 p", int(v["p"].isna().sum()), "rf 평균 연", round(float(v["rf"].mean() * 252), 4))
pd.to_pickle(out, WORK / "daily.pkl")
