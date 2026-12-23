# -*- coding: utf-8 -*-
"""공통점 겹치기: 52주 고점 근처 + 저변동 + 큰 시총 + 200일선 위 를 겹치면 상위 확률이 얼마나 오르나 (연도 안 상위 40% 기준)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parent / "results"
P = pd.read_pickle(R / "panel.pkl")
g = P.groupby("연도")
P["고점근처"] = g["52주고점대비"].rank(pct=True) >= 0.6
P["저변동"] = g["60일변동성"].rank(pct=True) <= 0.4
P["큰시총"] = g["log시총"].rank(pct=True) >= 0.6
P["추세위"] = P["200일선대비"] > 0
rows = []
for name, cond in [("전체", pd.Series(True, index=P.index)), ("고점근처", P.고점근처), ("저변동", P.저변동),
                   ("큰시총", P.큰시총), ("추세위", P.추세위), ("고점근처+저변동", P.고점근처 & P.저변동),
                   ("고점근처+저변동+큰시총", P.고점근처 & P.저변동 & P.큰시총),
                   ("4개 모두", P.고점근처 & P.저변동 & P.큰시총 & P.추세위)]:
    x = P[cond]
    for flag in ["시장상위", "섹터상위"]:
        rows.append({"조건": name, "대상": flag, "종목·연도 수": len(x), "상위 비율": x[flag].mean(),
                     "배율": x[flag].mean() / P[flag].mean(), "상위 중 포함 비율": x[flag].sum() / P[flag].sum()})
O = pd.DataFrame(rows)
O.to_csv(R / "combo_lift.csv", index=False, encoding="utf-8-sig")
print(O.round(3).to_string(index=False))
S = pd.read_csv(R / "traits_by_sector.csv")
S = S[S["t(연도)"].notna()]
S["abs"] = S["t(연도)"].abs()
top = S.sort_values("abs", ascending=False).groupby("그룹").head(3)[["그룹", "특징", "상위_평균백분위", "t(연도)", "5분위배율(높음)", "1분위배율(낮음)"]]
print(top.sort_values("그룹").round(2).to_string(index=False))
