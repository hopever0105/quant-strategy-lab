# -*- coding: utf-8 -*-
"""글렌 웰링 보고서용 추가 점검(B-18) 미국: 진입 월별 평균 t값(Newey-West 6개월), 필터 효과 월간 t값. 새 규칙 없음.
실행: GW_FIX=1 python step6_us_checks.py → results_fix/6_*.csv"""
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm

import gw_lib as G

assert G.FIX
out = G.Out()
src = (G.HERE / "step4_rev3.py").read_text(encoding="utf-8")
US_ACT = eval(re.search(r"US_ACT = (\[.*?\])", src, re.S).group(1))   # 보완 3 과 같은 이름 목록
U = pd.read_csv(G.RES / "us_events_bhar_base.csv", parse_dates=["date", "entry"])
U["act"] = U["filer"].fillna("").str.upper().apply(lambda s: any(a in s for a in US_ACT))


def nwt(x, lag=6):
    x = pd.Series(x).dropna()
    m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return m.params[0], m.tvalues[0]


d13 = U["kind"] == "13D"
rows = []
for nm, m in [("13D 전체", d13), ("13D 알려진 행동주의", d13 & U["act"]), ("13D 그 밖", d13 & ~U["act"]), ("13G 전체", U["kind"] == "13G"),
              ("Engaged Capital 13D", d13 & U["filer"].fillna("").str.upper().str.contains("ENGAGED CAPITAL"))]:
    x = U[m].dropna(subset=["ab120"])
    v = x["ab120"].clip(-1, 5)
    mon = v.groupby(x["date"].dt.to_period("M")).mean()
    mu, t = nwt(mon) if len(mon) > 24 else (np.nan, np.nan)
    rows.append({"묶음": nm, "건수": len(v), "평균": v.mean(), "건별 t": v.mean() / v.std() * np.sqrt(len(v)), "월 수": len(mon), "월평균": mu, "월평균 t": t, "중앙값": v.median()})
T = pd.DataFrame(rows)
T.to_csv(G.RES / "6_us_event_month_t.csv", index=False, encoding="utf-8-sig")
out(T.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
F = pd.read_csv(G.RES / "us_filter_rev3.csv", index_col=0, parse_dates=True)
mo = (1 + F).groupby(F.index.to_period("M")).prod() - 1
mu, t = nwt(mo["소형EW−13D제외"] - mo["미국 소형EW"])
out(f"미국 필터 효과 월간 {mu * 12:+.2%}/년, t {t:+.2f}, {F.index[0].date()}~{F.index[-1].date()}")
pd.DataFrame([{"월간 효과(연)": mu * 12, "t": t}]).to_csv(G.RES / "6_us_filter_month_t.csv", index=False, encoding="utf-8-sig")
out.save("6_us_checks.txt")
