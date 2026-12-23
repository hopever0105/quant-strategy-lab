# -*- coding: utf-8 -*-
"""
보완 2 (보완 1 결과를 보고 고친 것 전부) — 매달 시험을 기준으로
 A. 체결 엄격화: 월말 신호 → 다음 거래일 종가 매수 → 다음 달 월말 다음 거래일 종가 (보완 1은 월말 종가)
 B. 요인 회귀: 같은 대상 안 시장(동일가중−금리)·규모(시총 하위30−상위30)·모멘텀(12-1)·단기반전(1개월)·52주 고점 근처 요인, NW 3개월
 C. 나누기: 시총 상위/하위 절반, 코스피/코스닥, 거래대금 10억 원 이상
 D. 다른 실적 신호: 영업이익 증가율, 매출 증가율, 흑자전환(이진), 영업이익 변화 ÷ 시총
 E. 비용 편도 0.5%(2배), 3개월 보유(매달 1/3 교체)
 F. 52주 고점 근처 상위·하위 절반 안에서 실적 변화 5분위 (이중 정렬)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_lib as V  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import ohlc_panel  # noqa: E402
import data as DM  # noqa: E402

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


FEAT = "분기영업이익변화_매출"
o = ohlc_panel.load(log=lambda *a: None)
c = o["c"].astype("float64").where(o["c"] > 0)
amt20 = o["amt"].astype("float64").rolling(20, min_periods=10).mean()
RR = (Path(__file__).resolve().parent / "risk_ratio_rank")
import importlib.util as _iu  # noqa: E402
_sp = _iu.spec_from_file_location("rr_data", RR / "data.py")
_rr = _iu.module_from_spec(_sp)
_sp.loader.exec_module(_rr)
load_info = _rr.load_info
info = load_info(c.columns)
common = (info["common"] & (info["market"].fillna("?") != "KONEX")).reindex(c.columns).fillna(False).values
cf = c.ffill()
days = c.index
me = [days[days <= d][-1] for d in c.loc["2018-01-01":"2026-10-31"].resample("ME").last().index]
mcap = DM.load_mcap_kr(me)
rf_m = DM.load_rf_kr(days).groupby(days.to_period("M")).sum()
Q = V.load_quarters()

# ---------------------------------------------------------------- 달마다 자료 (특징·다음 달 수익)
fn = V.WORK / "monthly_v2.pkl"
if fn.exists():
    MON = pd.read_pickle(fn)
else:
    MON = {}
    for i in range(12, len(me) - 1):
        t, t1 = me[i], me[i + 1]
        it, it1 = days.get_loc(t), days.get_loc(t1)
        U = c.columns[c.loc[t].notna().values & (amt20.loc[t] >= 3e8).values & common]
        a = V.asof(Q, t, codes=set(U))
        if a[FEAT].notna().sum() < 50:
            continue
        df = pd.DataFrame(index=U)
        for col in (FEAT, "분기영업이익증가율", "분기매출증가율", "분기흑자전환"):
            df[col] = pd.to_numeric(a[col], errors="coerce").reindex(U)
        df["영업이익변화_시총"] = ((a["_op"] - a["_op_py"]) / 1.0).reindex(U)
        mc = mcap.loc[t].reindex(U) if t in mcap.index else pd.Series(np.nan, index=U)
        df["시총"] = mc
        df["영업이익변화_시총"] = df["영업이익변화_시총"] / mc.where(mc > 0)
        df["시장"] = info["market"].reindex(U).values
        df["거래대금20"] = amt20.loc[t, U]
        df["고점대비"] = c.loc[t, U] / c.iloc[it - 251:it + 1][U].max() - 1
        df["12-1"] = c.iloc[it - 21][U] / c.iloc[it - 252][U] - 1
        df["1개월"] = c.loc[t, U] / c.iloc[it - 21][U] - 1
        last = c.iloc[it:it1 + 1][U].ffill().iloc[-1]
        df["r"] = last / c.loc[t, U] - 1                                  # 월말 종가 → 다음 월말 종가
        e0 = cf.iloc[it + 1][U] if it + 1 < len(days) else np.nan
        last2 = c.iloc[it + 1:min(it1 + 2, len(days))][U].ffill().iloc[-1]
        df["r_next"] = last2 / e0 - 1                                       # 다음 거래일 종가 → 다음 월말 다음 거래일 종가
        df["r3"] = np.nan
        if i + 3 < len(me):
            it3 = days.get_loc(me[i + 3])
            df["r3"] = c.iloc[it:it3 + 1][U].ffill().iloc[-1] / c.loc[t, U] - 1
        MON[t] = df
    pd.to_pickle(MON, fn)
P(f"달 수 {len(MON)}: {min(MON).date()} ~ {max(MON).date()}")


def quint(s):
    s = s.dropna()
    return pd.qcut(s.rank(method="first"), 5, labels=False) + 1


def run(sig=FEAT, ret="r", filt=None, cost=0.0025, hold=1, bin_=False):
    rows, prev = [], set()
    for t, df in MON.items():
        d = df if filt is None else df[filt(df)]
        if d[sig].notna().sum() < 50:
            continue
        r = d[ret]
        if bin_:
            top = d.index[d[sig] == 1]
            bot = d.index[d[sig] == 0]
            q5, q1 = r.reindex(top).mean(), r.reindex(bot).mean()
            topset = set(top)
        else:
            q = quint(d[sig])
            q5, q1 = r.reindex(q[q == 5].index).mean(), r.reindex(q[q == 1].index).mean()
            topset = set(q[q == 5].index)
        to = len(topset - prev) / max(len(topset), 1) if prev else 1.0
        prev = topset
        rows.append(dict(월=t, Q5=q5, Q1=q1, 전체=r.mean(), 회전=to))
    M = pd.DataFrame(rows).set_index("월")
    M["Q5비용뒤"] = M["Q5"] - M["회전"] * cost * 2 / hold
    if hold == 3:          # 3개월 보유: r3 를 3으로 나눈 월 환산(겹치는 묶음 평균과 같은 기대값), 비용은 1/3
        pass
    M["Q5-전체"] = M["Q5"] - M["전체"]
    M["Q5비용뒤-전체"] = M["Q5비용뒤"] - M["전체"]
    M["Q5-Q1"] = M["Q5"] - M["Q1"]
    return M


def summ(M, lab, lags=3):
    d = dict(설정=lab, 달=len(M))
    for col in ("Q5-Q1", "Q5-전체", "Q5비용뒤-전체"):
        mu, t = nw(M[col], lags)
        d[col] = mu
        d[col + " t"] = t
    d["Q5 비용뒤 연환산"] = (1 + M["Q5비용뒤"]).prod() ** (12 / len(M)) - 1
    d["전체 연환산"] = (1 + M["전체"]).prod() ** (12 / len(M)) - 1
    d["회전"] = M["회전"].iloc[1:].mean()
    return d


rows = []
base = run()
rows.append(summ(base, "보완 1 기준(월말 종가 체결)"))
# A
rows.append(summ(run(ret="r_next"), "A. 다음 거래일 종가 체결"))
# C
for lab, f in (("C. 시총 상위 절반", lambda d: d["시총"] >= d["시총"].median()), ("C. 시총 하위 절반", lambda d: d["시총"] < d["시총"].median()),
               ("C. 코스피", lambda d: d["시장"] == "KOSPI"), ("C. 코스닥", lambda d: d["시장"] == "KOSDAQ"),
               ("C. 거래대금 10억 원 이상", lambda d: d["거래대금20"] >= 1e9)):
    rows.append(summ(run(ret="r_next", filt=f), lab))
# D
for sig, lab in (("분기영업이익증가율", "D. 영업이익 증가율"), ("분기매출증가율", "D. 매출 증가율"), ("영업이익변화_시총", "D. 영업이익 변화 ÷ 시총")):
    rows.append(summ(run(sig=sig, ret="r_next"), lab))
rows.append(summ(run(sig="분기흑자전환", ret="r_next", bin_=True, filt=lambda d: d["분기흑자전환"].notna()), "D. 흑자전환(해당 vs 아님, 이진)"))
# E
rows.append(summ(run(ret="r_next", cost=0.005), "E. 비용 편도 0.5%"))
M3 = run(ret="r3")
M3 = M3.assign(**{c_: M3[c_] / 3 for c_ in ("Q5", "Q1", "전체")})
M3["Q5비용뒤"] = M3["Q5"] - M3["회전"] * 0.0025 * 2 / 3
M3["Q5-전체"] = M3["Q5"] - M3["전체"]
M3["Q5비용뒤-전체"] = M3["Q5비용뒤"] - M3["전체"]
M3["Q5-Q1"] = M3["Q5"] - M3["Q1"]
rows.append(summ(M3.dropna(), "E. 3개월 보유(월 환산, 겹치는 3묶음)", lags=6))
# F
for lab, f in (("F. 52주 고점 근처 상위 절반 안", lambda d: d["고점대비"] >= d["고점대비"].median()), ("F. 52주 고점 근처 하위 절반 안", lambda d: d["고점대비"] < d["고점대비"].median())):
    rows.append(summ(run(ret="r_next", filt=f), lab))
G = pd.DataFrame(rows).set_index("설정")
G.to_csv(V.RES / "2_설정비교.csv", encoding="utf-8-sig")
P("== 매달 시험 설정 비교 (월평균, NW t) ==")
P(V.md(G, pct=("Q5-Q1", "Q5-전체", "Q5비용뒤-전체", "Q5 비용뒤 연환산", "전체 연환산", "회전")))

# ---------------------------------------------------------------- B. 요인 회귀
P("\n== B. 요인 회귀 (다음 거래일 체결 기준, 월간, NW 3개월) ==")
fac = []
for t, df in MON.items():
    r = df["r_next"]
    d = dict(월=t, 시장=r.mean() - float(rf_m.get(t.to_period("M"), 0.0)))
    for nm, col, sign in (("규모", "시총", -1), ("모멘텀", "12-1", 1), ("단기반전", "1개월", -1), ("고점근처", "고점대비", 1)):
        s = df[col].dropna()
        if len(s) < 50:
            d[nm] = np.nan
            continue
        q = s.rank(pct=True)
        d[nm] = sign * (r.reindex(q[q >= 0.7].index).mean() - r.reindex(q[q <= 0.3].index).mean())
    fac.append(d)
FAC = pd.DataFrame(fac).set_index("월")
MA = run(ret="r_next")
rowsB = []
for col in ("Q5-Q1", "Q5-전체"):
    y = MA[col].reindex(FAC.index).dropna()
    for cols in (["시장", "규모", "모멘텀", "단기반전"], ["시장", "규모", "모멘텀", "단기반전", "고점근처"]):
        X = sm.add_constant(FAC.loc[y.index, cols])
        m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        d = dict(대상=col, 요인=" + ".join(cols), 월알파=m.params["const"], 알파t=m.tvalues["const"], R2=m.rsquared)
        for k in cols:
            d[k] = m.params[k]
            d[k + " t"] = m.tvalues[k]
        rowsB.append(d)
gB = pd.DataFrame(rowsB).set_index("대상")
gB.to_csv(V.RES / "2_B_요인회귀.csv", encoding="utf-8-sig")
P(V.md(gB, pct=("월알파",)))
P("요인 월평균(t): " + ", ".join(f"{k} {nw(FAC[k])[0]:+.2%}({nw(FAC[k])[1]:.2f})" for k in FAC.columns))
FAC.to_csv(V.RES / "2_요인_월수익.csv", encoding="utf-8-sig")
MA.to_csv(V.RES / "2_다음날체결_월수익.csv", encoding="utf-8-sig")
open(V.RES / "2_rev2_console.txt", "w", encoding="utf-8").write("\n".join(OUT))
