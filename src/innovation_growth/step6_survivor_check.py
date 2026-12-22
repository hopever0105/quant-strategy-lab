# -*- coding: utf-8 -*-
"""빠진 회사(생존편향) 크기 점검(B-19).
 ① 재무가 비어 있는 S&P500 구성종목 비율(연도별) ② 같은 업종의 동일가중 ETF(상장폐지 회사가 그대로 들어 있던 실제 펀드)와 비교
 ③ 티커가 바뀌어 빠진 페이스북(FB→META)을 채우고, 넷플릭스를 개편 전 분기에서 뺀 '고친 자료'로 다시 계산
실행: python step6_survivor_check.py → results/v2_mcapfix/6_*.csv"""
import sys
import warnings
import numpy as np
import pandas as pd
import cw_lib as W
warnings.filterwarnings("ignore")
A = W.A
W.RES, W.WORK = W.HERE / "results" / "v2_mcapfix", W.HERE / "work" / "v2_mcapfix"
sys.path.insert(0, str(A.DR))
from fundamentals import Company, snapshot  # noqa: E402
S = W.us_panel()
ff, D = A.ff6(), pd.read_csv(W.RES / "4_daily.csv", index_col=0, parse_dates=True)
rf = A.rf_daily(D.index)
m = S.assign(y=S["t0"].dt.year, u=S["sector"].eq("미분류")).groupby("y")["u"].agg(["mean", "sum", "size"])
m.to_csv(W.RES / "6_missing.csv", encoding="utf-8-sig")
print(m["mean"].round(3).to_dict(), S.loc[S["sector"].eq("미분류"), "yf"].nunique(), S["yf"].nunique())
fn = W.WORK / "sector_etf.pkl"
if not fn.exists():
    import yfinance as yf
    yf.download(["RSPT", "RSPH", "XLK", "XLV"], start="2011-09-01", auto_adjust=True, progress=False)["Close"].to_pickle(fn)
E = pd.read_pickle(fn)
E.index = pd.to_datetime(E.index).tz_localize(None)
print(E.notna().sum().to_dict(), E.index[[0, -1]])
E = E.pct_change().reindex(D.index).fillna(0.0)
R = {}
for sec, etf in (("IT", "RSPT"), ("헬스케어", "RSPH")):
    s = S.copy()
    s["innov"] = s["sector"].eq(sec)
    r, _ = A.follow(W.us_books(s, dict(rev=None, rnd=None, name=sec)), sec)
    R["자료 " + sec] = r.reindex(D.index)
    R["ETF " + etf] = E[etf]
sa = S[S["sector"] != "미분류"].copy()
sa["innov"] = True
r, _ = A.follow(W.us_books(sa, dict(rev=None, rnd=None, name="a")), "a")
R["자료 S&P500 전체"], R["ETF RSP"] = r.reindex(D.index), D["RSP"]
rows = [{"이름": k, "구간": g, **A.metrics(v[a:b], rf, D["SPY"])} for k, v in R.items() for g, a, b in (("전체", "2011", "2026"), ("~2018", "2011", "2018"), ("2019~", "2019", "2026"))]
T = pd.DataFrame(rows)
T.to_csv(W.RES / "6_sector_etf.csv", index=False, encoding="utf-8-sig")
print(T[["이름", "구간", "CAGR", "MDD"]].round(4).to_string(index=False))
co = Company(1326801)
F = S.copy()
for i in F.index[F["yf"] == "FB"]:
    x = snapshot(co, F.at[i, "t0"])
    F.loc[i, ["rev_g_ttm", "rnd_sales"]] = [x.get("rev_g_ttm", np.nan), x["rnd_sales"]]
    F.at[i, "sector"], F.at[i, "innov"], F.at[i, "yf"] = "IT", True, "META"
print("FB 채운 분기", F[(F.yf == "META") & (F.t0 < "2022-05")][["t0", "rev_g_ttm", "rnd_sales"]].iloc[::6].to_string())
for c in ("rev_g_ttm", "rnd_sales"):
    F["p_" + c] = F.groupby("t0")[c].rank(pct=True) * 100
G = F.copy()
G.loc[(G["yf"] == "NFLX") & (G["t0"] < "2018-09-28"), "innov"] = False
rows, DD = [], {}
q = D["QQQ"]
import statsmodels.api as sm  # noqa: E402
for nm, s in (("원래 자료", S), ("페이스북 채움", F), ("페이스북 채움 + 넷플릭스 바로잡음", G)):
    for k, P in (("기본", {}), ("업종 + R&D", dict(rev=None)), ("업종 + 성장", dict(rnd=None)), ("혁신 업종 전체", dict(rev=None, rnd=None))):
        r, _ = A.follow(W.us_books(s, {**P, "name": k}), k)
        r = r.reindex(D.index)
        DD[f"{nm}|{k}"] = r
        mm = sm.OLS(r - rf, sm.add_constant((q - rf).rename("q"))).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        rows.append({"자료": nm, "전략": k, **A.metrics(r, rf, D["SPY"]), **A.ff_alpha(r, ff), "QQQ알파": mm.params["const"] * 252, "QQQt": mm.tvalues["const"]})
T = pd.DataFrame(rows)
T.to_csv(W.RES / "6_fixed.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DD).to_csv(W.RES / "6_daily.csv", encoding="utf-8-sig")
print(T[["자료", "전략", "CAGR", "MDD", "샤프", "FF6알파", "FF6t", "QQQ알파", "QQQt"]].round(4).to_string(index=False))
# ④ 바로잡은 규칙과 ARKK를 같은 기간으로
K = pd.read_csv(W.RES / "4_arkk_daily.csv", index_col=0, parse_dates=True).iloc[:, 0]
x = DD["페이스북 채움 + 넷플릭스 바로잡음|기본"].reindex(K.index)
pd.DataFrame([{"구간": g, "이름": "기본", **A.metrics(x[a:b], rf, D["SPY"]), **A.ff_alpha(x[a:b], ff), "ARKK와 상관": x[a:b].corr(K[a:b])}
              for g, a, b in (("전체", "2014", "2026"), ("2014-11~2020", "2014", "2020"), ("2021~2026", "2021", "2026"))]).to_csv(W.RES / "6_arkk.csv", index=False, encoding="utf-8-sig")
