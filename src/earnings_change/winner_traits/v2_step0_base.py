# -*- coding: utf-8 -*-
"""
0단계(기본): 기준값 점검 + 연초(전년 말 다음 날) 기준으로 이미 공시된 직전 분기 실적 변화가 그해 상위 종목을 가르는지 (2020~2025)
상위 정의는 11-13 분석과 같음: 그해 PSR·소르티노·칼마5·정보비율 순위 평균 — 시장(코스피·코스닥)별 상위 20, 섹터별 상위 3. 추가로 '그해 수익 상위 10%'.
비교 방법(11-13 analyze.py 와 같음): 특징 5분위(연도 안)별 상위 비율 ÷ 전체 상위 비율 = 배율, 상위 종목 평균 백분위의 연도별 t
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_lib as V  # noqa: E402

OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


QF = ["분기영업이익증가율", "분기매출증가율", "분기영업이익변화_매출", "분기영업이익률"]
QB = ["분기흑자전환", "분기적자전환"]
OLD = ["52주고점대비", "60일변동성", "log시총", "200일선대비", "12개월수익_최근1개월제외", "사후_그해영업이익증가"]


def lift_table(D, flag, feats, bins=()):
    out = []
    for col in feats:
        x = D.dropna(subset=[col])
        if x[flag].sum() < 10:
            continue
        p = x.groupby("연도")[col].rank(pct=True) * 100
        yr = p[x[flag]].groupby(x.loc[x[flag], "연도"]).mean()
        q = x.groupby("연도")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
        rate = x[flag].mean()
        lift = x.groupby(q)[flag].mean() / rate
        out.append({"특징": col, "연도수": yr.size, "상위종목수": int(x[flag].sum()), "표본": len(x),
                    "상위_중앙값": x[x[flag]][col].median(), "나머지_중앙값": x[~x[flag]][col].median(),
                    "평균백분위": yr.mean(), "t(연도)": (yr.mean() - 50) / (yr.std(ddof=1) / np.sqrt(len(yr))) if len(yr) > 2 else np.nan,
                    "1분위": lift.get(1), "2분위": lift.get(2), "3분위": lift.get(3), "4분위": lift.get(4), "5분위": lift.get(5)})
    for col in bins:
        x = D.dropna(subset=[col])
        if x[flag].sum() < 10:
            continue
        a, b = x[x[flag]][col].mean(), x[~x[flag]][col].mean()
        yrl = x.groupby("연도").apply(lambda g: g[g[col] == 1][flag].mean() / g[flag].mean() if (g[col] == 1).any() and g[flag].mean() > 0 else np.nan)
        out.append({"특징": col, "연도수": x["연도"].nunique(), "상위종목수": int(x[flag].sum()), "표본": len(x),
                    "상위_중앙값": a, "나머지_중앙값": b, "5분위": (x[x[col] == 1][flag].mean() / x[flag].mean()) if (x[col] == 1).any() else np.nan,
                    "1분위": float((yrl > 1).sum()), "2분위": float(yrl.notna().sum())})
    return pd.DataFrame(out).set_index("특징")


# ---------------------------------------------------------------- 패널
Pn = pd.read_pickle(V.WORK / "panel.pkl")
Po = pd.read_pickle(HERE / "results" / "panel.pkl")
P("== 기준값 점검 ==")
m = Pn.merge(Po[["종목코드", "연도", "그해수익", "시장상위", "섹터상위"]], on=["종목코드", "연도"], suffixes=("", "_옛"))
P(f"load() 로 다시 만든 패널 {Pn.shape} vs 11-13 패널 {Po.shape}: 그해수익 상관 {m['그해수익'].corr(m['그해수익_옛']):.4f}, "
  f"최대 차 {np.nanmax(np.abs(m['그해수익'] - m['그해수익_옛'])):.4f}, 시장상위 같은 비율 {(m['시장상위'] == m['시장상위_옛']).mean():.4f}, 섹터상위 같은 비율 {(m['섹터상위'] == m['섹터상위_옛']).mean():.4f}")
import data as DM  # noqa: E402
ks = DM.load_kospi()
yr_ks = ks.groupby(ks.index.year).last().pct_change()
ew = Pn.groupby("연도")["그해수익"].mean()
med = Pn.groupby("연도")["그해수익"].median()
bt = pd.DataFrame({"대상종목 평균": ew, "대상종목 중앙값": med, "코스피": yr_ks.reindex(ew.index)})
bt["평균-코스피"] = bt["대상종목 평균"] - bt["코스피"]
bt.to_csv(V.RES / "0_기준값_대상vs코스피.csv", encoding="utf-8-sig")
P(f"대상 종목(전년 말 거래 중·거래대금 3억 원 이상) 그해 수익 평균 vs 코스피 연수익: 상관 {bt['대상종목 평균'].corr(bt['코스피']):.3f}, "
  f"차이 평균 {bt['평균-코스피'].mean():+.1%}, 최대 {bt['평균-코스피'].max():+.1%}({bt['평균-코스피'].idxmax()}), 최소 {bt['평균-코스피'].min():+.1%}({bt['평균-코스피'].idxmin()})")

# ---------------------------------------------------------------- 분기 특징 붙이기
Q = V.load_quarters()
rows = []
for Y in range(2019, 2027):
    t = pd.Timestamp(f"{Y}-01-01")
    f = V.asof(Q, t)
    f["연도"] = Y
    rows.append(f.reset_index().rename(columns={"code": "종목코드"}))
F = pd.concat(rows, ignore_index=True)
D = Pn.merge(F, on=["종목코드", "연도"], how="left")
D["수익상위10%"] = D.groupby("연도")["그해수익"].rank(pct=True, ascending=False) <= 0.10
D = D[D["연도"] >= 2020].copy()
D.to_pickle(V.WORK / "panel_q.pkl")

P("\n== 데이터 ==")
cov = D.groupby("연도").agg(대상=("종목코드", "size"), 분기있음=("분기", lambda s: s.notna().sum()), 전년비교=("분기영업이익증가율", lambda s: s.notna().sum()),
                          흑자전환판단=("분기흑자전환", lambda s: s.notna().sum()), 시장상위=("시장상위", "sum"), 섹터상위=("섹터상위", "sum"))
P(V.md(cov))
P("연초 기준 가장 최근 분기: " + ", ".join(f"{y}: {D[D['연도'] == y]['분기'].value_counts().index[0]}({D[D['연도'] == y]['분기'].value_counts().iloc[0] / D[D['연도'] == y]['분기'].notna().sum():.0%})" for y in sorted(D["연도"].unique())))
P(f"분기영업이익증가율 |값| > 100배(단위·기저 이상) {int((D['분기영업이익증가율'].abs() > 100).sum())}건, 분기매출증가율 > 10배 {int((D['분기매출증가율'] > 10).sum())}건 — 순위(5분위)로 비교해 영향 줄임")
dl = D[D["종목명"].notna()]
L = pd.read_csv(V.QUANT / "cache" / "larry" / "listing_info_v4.csv", dtype=str).drop_duplicates("code").set_index("code")
D["상장폐지"] = D["종목코드"].map(L["delist"]).notna()
P(f"2020~2025 대상 {len(D):,}건 중 이후 상장폐지 종목 {int(D['상장폐지'].sum())}건(분기 자료 있음 {int(D[D['상장폐지']]['분기'].notna().sum())}건)")

# ---------------------------------------------------------------- 배율
res = []
for flag, lab in (("시장상위", "시장별 상위20"), ("섹터상위", "섹터별 상위3"), ("수익상위10%", "그해 수익 상위 10%")):
    T = lift_table(D, flag, QF + OLD, QB)
    T.insert(0, "대상", lab)
    res.append(T)
    P(f"\n[{lab}] 2020~2025 (배율 = 5분위별 상위 비율 ÷ 전체, 이진 특징은 5분위 칸에 '해당 종목 배율', 1분위 칸 = 배율>1인 해 수 / 2분위 칸 = 해 수)")
    P(V.md(T[["상위종목수", "표본", "상위_중앙값", "나머지_중앙값", "평균백분위", "t(연도)", "1분위", "2분위", "3분위", "4분위", "5분위"]]))
R0 = pd.concat(res)
R0.to_csv(V.RES / "0_배율.csv", encoding="utf-8-sig")
open(V.RES / "0_base_console.txt", "w", encoding="utf-8").write("\n".join(OUT))
