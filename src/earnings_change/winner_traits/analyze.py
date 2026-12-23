# -*- coding: utf-8 -*-
"""상위 종목 vs 나머지: 연초 특징 비교.
- 백분위: 각 연도 안에서 0~100 (50 = 보통). 상위 종목 평균 백분위의 연도별 값으로 t값(연도 수 기준).
- 배율: 특징 5분위(연도 안)별 상위 종목 비율 ÷ 전체 상위 비율. 1.0 = 효과 없음.
- 이진 특징(흑자전환·적자): 상위 종목 비율 vs 나머지 비율.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parent / "results"
P = pd.read_pickle(R / "panel.pkl")
CONT = ["12개월수익_최근1개월제외", "직전1개월수익", "52주고점대비", "200일선대비", "60일변동성", "거래대금증가_20대120",
        "3년고점대비", "log거래대금", "log시총", "매출증가율", "영업이익증가율", "영업이익률", "ROE", "부채비율", "PBR", "PER",
        "영업현금흐름_자산", "사후_그해영업이익증가"]
BIN = ["흑자전환", "적자", "사후_그해흑자전환"]


def pct(df, col):
    return df.groupby("연도")[col].rank(pct=True) * 100


def study(P, flag, label, by_sector=False):
    out = []
    groups = [("전체", P)] if not by_sector else list(P[P["섹터"].notna()].groupby("섹터"))
    for gname, D in groups:
        D = D.copy()
        for col in CONT:
            x = D.dropna(subset=[col])
            if x[flag].sum() < 10:
                continue
            x = x.assign(p=pct(x, col))
            yr = x[x[flag]].groupby("연도")["p"].mean()
            q = x.groupby("연도")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
            rate = x[flag].mean()
            lift = x.groupby(q)[flag].mean() / rate
            w = x[x[flag]]
            out.append({"대상": label, "그룹": gname, "특징": col, "연도수": yr.size, "상위종목수": len(w),
                        "상위_중앙값": w[col].median(), "나머지_중앙값": x[~x[flag]][col].median(),
                        "상위_평균백분위": yr.mean(),
                        "t(연도)": (yr.mean() - 50) / (yr.std(ddof=1) / np.sqrt(len(yr))) if len(yr) > 2 else np.nan,
                        "1분위배율(낮음)": lift.get(1), "2분위": lift.get(2), "3분위": lift.get(3), "4분위": lift.get(4),
                        "5분위배율(높음)": lift.get(5)})
        for col in BIN:
            x = D.dropna(subset=[col])
            if x[flag].sum() < 10:
                continue
            a, b = x[x[flag]][col].mean(), x[~x[flag]][col].mean()
            out.append({"대상": label, "그룹": gname, "특징": col, "연도수": x["연도"].nunique(), "상위종목수": int(x[flag].sum()),
                        "상위_중앙값": a, "나머지_중앙값": b, "상위_평균백분위": np.nan, "t(연도)": np.nan,
                        "5분위배율(높음)": (x[x[col] == 1][flag].mean() / x[flag].mean()) if (x[col] == 1).any() else np.nan})
    return pd.DataFrame(out)


A = study(P, "시장상위", "시장별 상위20")
B = study(P, "섹터상위", "섹터별 상위3")
Cs = study(P, "섹터상위", "섹터별 상위3", by_sector=True)
# 구간 나눠 같은 방향인지
E = pd.concat([study(P[P["연도"] <= 2013], "시장상위", "시장상위 2002~2013"),
               study(P[P["연도"] >= 2014], "시장상위", "시장상위 2014~2025")])
res = pd.concat([A, B, E], ignore_index=True)
res.to_csv(R / "traits_summary.csv", index=False, encoding="utf-8-sig")
Cs.to_csv(R / "traits_by_sector.csv", index=False, encoding="utf-8-sig")

# 섹터 쏠림: 시장 상위 20이 어느 섹터에서 나왔나 (전체 대비 비율)
sh = P.groupby("섹터").agg(전체비중=("시장상위", "size"), 상위=("시장상위", "sum"))
sh["전체비중"] = sh["전체비중"] / sh["전체비중"].sum()
sh["상위비중"] = sh["상위"] / sh["상위"].sum()
sh["배율"] = sh["상위비중"] / sh["전체비중"]
sh.to_csv(R / "sector_share.csv", encoding="utf-8-sig")

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
cols = ["특징", "연도수", "상위종목수", "상위_중앙값", "나머지_중앙값", "상위_평균백분위", "t(연도)", "1분위배율(낮음)", "3분위",
        "5분위배율(높음)"]
for lab in ["시장별 상위20", "섹터별 상위3", "시장상위 2002~2013", "시장상위 2014~2025"]:
    print("==", lab)
    print(res[res["대상"] == lab][cols].round(2).to_string(index=False))
print(sh.round(2).sort_values("배율", ascending=False).to_string())
