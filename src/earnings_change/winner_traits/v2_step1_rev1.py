# -*- coding: utf-8 -*-
"""
보완 1 (기본 회차를 보고 고친 것 전부)
 A. '분기 자료 없음' 묶음의 상위 비율 — 생존편향(상장폐지 종목은 분기 자료가 거의 없음) 크기 확인
 B. 겹침: 52주 고점 근처·큰 시총과 실적 변화가 같은 종목을 가리키는지(순위상관), 둘 다 상위 40%일 때 배율
 C. 섹터별(진행상황 할 것 3): 섹터마다 '분기 영업이익 변화 ÷ 매출' 상위 40% 배율 (섹터 상위 3 / 수익 상위 10%)
 D. 매달 시험(표본 늘리기, 실적 발표 뒤 표류 확인): 2019-04 ~ 2026-09 월말마다 그날 전 접수된 최근 분기 기준 5분위 → 다음 달 수익
    대상: 월말 거래 중 보통주, 20일 평균 거래대금 3억 원 이상(상장폐지 포함 — 다음 달 중 폐지되면 정리매매까지 수익 반영)
    5분위 동일가중, 상위 − 전체, 상위 − 하위, 편도 0.25% 비용(상위 묶음 교체분), Newey-West t(3개월)
    공시 직후 달(3·5·8·11월 말 신호) vs 나머지
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_lib as V  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import warnings  # noqa: E402
warnings.filterwarnings("ignore")

OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def nw(x, lags=3):
    x = pd.Series(x).dropna()
    m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.params[0]), float(m.tvalues[0])


D = pd.read_pickle(V.WORK / "panel_q.pkl")
FEAT = "분기영업이익변화_매출"

# ---------------------------------------------------------------- A. 자료 없음
P("== A. 분기 자료 없음 묶음 ==")
L = pd.read_csv(V.QUANT / "cache" / "larry" / "listing_info_v4.csv", dtype=str).drop_duplicates("code").set_index("code")
D["상장폐지"] = D["종목코드"].map(L["delist"]).notna()
D["자료없음"] = D[FEAT].isna()
rows = []
for flag in ("섹터상위", "시장상위", "수익상위10%"):
    rate = D[flag].mean()
    for g, nm in ((D["자료없음"], "분기 비교 자료 없음"), (~D["자료없음"], "자료 있음"), (D["상장폐지"], "이후 상장폐지")):
        rows.append(dict(대상=flag, 묶음=nm, 건수=int(g.sum()), 상위비율=D[g][flag].mean(), 배율=D[g][flag].mean() / rate,
                         그해수익중앙값=D[g]["그해수익"].median()))
gA = pd.DataFrame(rows).set_index("대상")
P(V.md(gA, pct=("상위비율", "그해수익중앙값")))
gA.to_csv(V.RES / "1_A_자료없음.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- B. 겹침
P("\n== B. 겹침 (연도 안 순위상관 평균, 둘 다 상위 40% 배율) ==")
pairs = [("52주고점대비", FEAT), ("log시총", FEAT), ("60일변동성", FEAT), ("12개월수익_최근1개월제외", FEAT)]
for a, b in pairs:
    x = D.dropna(subset=[a, b])
    rc = x.groupby("연도").apply(lambda g: g[a].rank().corr(g[b].rank())).mean()
    P(f"  {a} vs {b}: 순위상관 평균 {rc:+.3f}")
rows = []
x = D.dropna(subset=["52주고점대비", FEAT, "log시총"]).copy()
for c in ("52주고점대비", FEAT, "log시총"):
    x[c + "_상위40"] = x.groupby("연도")[c].rank(pct=True) > 0.6
x["저변동_상위40"] = x.groupby("연도")["60일변동성"].rank(pct=True) <= 0.4
combos = {"실적변화 상위40": [FEAT + "_상위40"], "고점근처 상위40": ["52주고점대비_상위40"], "고점근처+실적변화": ["52주고점대비_상위40", FEAT + "_상위40"],
          "고점근처+큰시총": ["52주고점대비_상위40", "log시총_상위40"], "고점근처+큰시총+실적변화": ["52주고점대비_상위40", "log시총_상위40", FEAT + "_상위40"],
          "고점근처+큰시총+저변동+실적변화": ["52주고점대비_상위40", "log시총_상위40", "저변동_상위40", FEAT + "_상위40"]}
for nm, cols in combos.items():
    g = x[cols].all(axis=1)
    for flag in ("섹터상위", "시장상위", "수익상위10%"):
        rows.append(dict(조합=nm, 대상=flag, 종목비율=g.mean(), 상위포함비율=x[x[flag]][cols].all(axis=1).mean(), 배율=x[g][flag].mean() / x[flag].mean(),
                         배율1넘는해=int((x.groupby("연도").apply(lambda gg: gg[gg[cols].all(axis=1)][flag].mean() / gg[flag].mean()) > 1).sum())))
gB = pd.DataFrame(rows).set_index("조합")
P(V.md(gB, pct=("종목비율", "상위포함비율")))
gB.to_csv(V.RES / "1_B_겹침.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- C. 섹터별
P("\n== C. 섹터별: '분기 영업이익 변화 ÷ 매출' 상위 40% 배율 (2020~2025) ==")
rows = []
x = D.dropna(subset=[FEAT, "섹터"]).copy()
x["top40"] = x.groupby(["연도", "섹터"])[FEAT].rank(pct=True) > 0.6
for sec, g in x.groupby("섹터"):
    d = dict(섹터=sec, 표본=len(g))
    for flag in ("섹터상위", "수익상위10%"):
        rate = g[flag].mean()
        d[f"{flag} 수"] = int(g[flag].sum())
        d[f"{flag} 배율"] = g[g["top40"]][flag].mean() / rate if rate > 0 else np.nan
    d["사후 그해영업이익증가 상위40 배율(섹터상위)"] = (g[g.groupby("연도")["사후_그해영업이익증가"].rank(pct=True) > 0.6]["섹터상위"].mean() / g["섹터상위"].mean()) if g["섹터상위"].mean() > 0 else np.nan
    rows.append(d)
gC = pd.DataFrame(rows).set_index("섹터").sort_values("수익상위10% 배율", ascending=False)
P(V.md(gC))
gC.to_csv(V.RES / "1_C_섹터별.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- D. 매달 시험
P("\n== D. 매달 시험 (월말 신호 → 다음 달 수익, 2019-04 ~ 2026-09) ==")
import ohlc_panel  # noqa: E402
o = ohlc_panel.load(log=lambda *a: None)
c = o["c"].astype("float64").where(o["c"] > 0)
amt20 = o["amt"].astype("float64").rolling(20, min_periods=10).mean()
RR = (Path(__file__).resolve().parent / "risk_ratio_rank")
sys.path.insert(0, str(RR))
from data import load_info  # noqa: E402
info = load_info(c.columns)
common = info["common"] & (info["market"].fillna("?") != "KONEX")
cf = c.ffill()
me = c.loc["2019-03-01":"2026-10-31"].resample("ME").last().index
me = [c.index[c.index <= d][-1] for d in me]
Q = V.load_quarters()
rows, hold_prev, turn = [], set(), []
for i in range(len(me) - 1):
    t, t1 = me[i], me[i + 1]
    U = c.columns[c.loc[t].notna() & (amt20.loc[t] >= 3e8) & common.reindex(c.columns).fillna(False).values]
    f = pd.to_numeric(V.asof(Q, t, codes=set(U))[FEAT], errors="coerce").dropna()   # 접수일 < t (t 전날까지 접수분) → t 종가 매수
    if len(f) < 50:
        continue
    # 다음 달 수익: t 종가 → t1 종가, 그 사이 상장폐지면 마지막 거래 가격까지(정리매매 포함)
    seg = cf.loc[t:t1, U]
    last = c.loc[t:t1, U].ffill().iloc[-1]
    r = (last / c.loc[t, U] - 1)
    qn = pd.qcut(f.rank(method="first"), 5, labels=False) + 1
    d = dict(월=t, 대상=len(U), 신호종목=len(f), 전체=r.mean(), 자료없음=r.drop(f.index, errors="ignore").mean())
    for k in range(1, 6):
        d[f"Q{k}"] = r.reindex(qn[qn == k].index).mean()
    top = set(qn[qn == 5].index)
    turn.append(len(top - hold_prev) / max(len(top), 1) if hold_prev else 1.0)
    hold_prev = top
    rows.append(d)
M = pd.DataFrame(rows).set_index("월")
M["회전율"] = turn
M["Q5 비용뒤"] = M["Q5"] - M["회전율"] * 0.0025 * 2
M["Q5-전체"] = M["Q5"] - M["전체"]
M["Q5비용뒤-전체"] = M["Q5 비용뒤"] - M["전체"]
M["Q5-Q1"] = M["Q5"] - M["Q1"]
M.to_csv(V.RES / "1_D_매달_5분위.csv", encoding="utf-8-sig")
P(f"달 수 {len(M)}, 대상 평균 {M['대상'].mean():.0f}종목, 신호 있는 종목 평균 {M['신호종목'].mean():.0f}")
tab = []
for col in ("Q1", "Q2", "Q3", "Q4", "Q5", "전체", "자료없음", "Q5 비용뒤", "Q5-전체", "Q5비용뒤-전체", "Q5-Q1"):
    mu, tt = nw(M[col])
    s = M[col].dropna()
    tab.append(dict(묶음=col, 월평균=mu, t=tt, 연환산=(1 + s).prod() ** (12 / len(s)) - 1 if not col.startswith("Q5-") and "-" not in col else mu * 12,
                    플러스달=(s > 0).mean()))
gD = pd.DataFrame(tab).set_index("묶음")
P(V.md(gD, pct=("월평균", "연환산", "플러스달")))
P(f"상위 5분위 월 회전율 평균 {M['회전율'].iloc[1:].mean():.1%}")
after = M.index.month.isin([3, 5, 8, 11])
for nm, msk in (("공시 직후 달(3·5·8·11월 말 신호)", after), ("나머지 달", ~after)):
    a, b = nw(M.loc[msk, "Q5-전체"])
    c2, d2 = nw(M.loc[msk, "Q5-Q1"])
    P(f"  {nm}: Q5−전체 월 {a:+.2%}(t {b:.2f}), Q5−Q1 월 {c2:+.2%}(t {d2:.2f}), {int(msk.sum())}달")
yr = M.groupby(M.index.year)[["Q5", "전체", "Q5-전체", "Q5-Q1"]].apply(lambda g: (1 + g).prod() - 1)
yr.index.name = "연도"
P("\n[연도별 (다음 달 수익을 이어 붙임)]")
P(V.md(yr, pct="all"))
open(V.RES / "1_rev1_console.txt", "w", encoding="utf-8").write("\n".join(OUT))
