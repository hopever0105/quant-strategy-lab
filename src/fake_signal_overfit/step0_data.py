# -*- coding: utf-8 -*-
"""0단계: load() 패널 → 월간 자료(시장 동일가중·코스피·종목 월수익) + 기준값 점검 + 데이터 검사. 전부 출력."""
import numpy as np, pandas as pd
from _paths import RES, WORK
import ohlc_panel as OP
import data as DM

d = OP.load(log=lambda *a: None)
print("load() 키:", list(d.keys()))
c = d["c"]
print("종가 패널:", c.shape, c.index.min().date(), "~", c.index.max().date(), "수정주가 보정 건수:", len(d["breaks"]))
r = c.pct_change(fill_method=None)
lim = OP.price_limit(r.index)
over = (r.abs().gt(lim + 0.005, axis=0)).sum().sum()
print("가격제한폭 초과 일수익 건수:", int(over))
ew = r.mean(axis=1, skipna=True)
ks = DM.load_kospi().pct_change().reindex(r.index)
yrs = r.index >= "2001-01-01"
cg = lambda x: (1 + x.fillna(0)).prod() ** (252 / len(x)) - 1
print(f"기준값: 동일가중 연 {cg(ew[yrs]):.4f} / 코스피 연 {cg(ks[yrs]):.4f} / 일수익 상관 {ew[yrs].corr(ks[yrs]):.3f}")
print(f"변동성 배수(동일가중/코스피): {ew[yrs].std()/ks[yrs].std():.2f}")
print("동일가중 일수익 상위 5일:", {str(k.date()): round(v, 4) for k, v in ew[yrs].nlargest(5).items()})
print("동일가중 일수익 하위 5일:", {str(k.date()): round(v, 4) for k, v in ew[yrs].nsmallest(5).items()})
print(f"비용 점검: 1,000만 원 × 0.10% = {1e7*0.001:,.0f}원")
# 월간
cm = c.resample("ME").last()
alive = c.notna().resample("ME").sum() >= 15
rm = cm.pct_change(fill_method=None).where(alive)
rm = rm.where(rm.abs() < 3)  # 월 +300% 넘는 값은 제외(검사 후 건수 출력)
print("월수익 |r|≥300% 제외 건수:", int((cm.pct_change(fill_method=None).abs() >= 3).sum().sum()))
ksm = DM.load_kospi().resample("ME").last().pct_change()
ewm = (1 + ew).resample("ME").prod() - 1
vol = d.get("v")
out = {"rm": rm, "ksm": ksm, "ewm": ewm, "cm": cm}
if vol is not None:
    out["vm"] = vol.resample("ME").sum()
pd.to_pickle(out, WORK / "monthly.pkl")
n = rm.notna().sum(axis=1)
print("월별 종목 수: 2006-01", int(n.get(pd.Timestamp("2006-01-31"), 0)), "/ 2015-12", int(n.get(pd.Timestamp("2015-12-31"), 0)), "/ 2025-12", int(n.get(pd.Timestamp("2025-12-31"), 0)))
print("코스피 월수익 기간:", ksm.dropna().index.min().date(), "~", ksm.dropna().index.max().date())
