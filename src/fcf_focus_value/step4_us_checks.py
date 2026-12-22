# -*- coding: utf-8 -*-
"""그린버그 보고서용 추가 점검 — 미국(B-20). 규칙 그대로, 고친 패널. 실제 매매 없음. KRX 요청 없음.
 1) 구글 두 종류 주식(GOOG·GOOGL) 이중 선택 제거  2) 이름이 바뀌어 빠진 페이스북(FB) 채움
 3) 후보 전체 동일가중(같은 자료의 생존편향을 똑같이 가진 기준) 대비 알파·월간 초과 t  4) 무작위 1,000개: 최고 5% 종목·연을 양쪽에서 똑같이 빼기
 5) 사는 날 1주·1개월 늦추기
실행: python step4_us_checks.py → results/4_us_*.csv"""
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import gb_lib as M
warnings.filterwarnings("ignore")
A = M.A
S0 = M.us_panel(True)
spy = A.adj("SPY")
rf, ff = A.rf_daily(spy.index), A.ff6()
spr, rsp = spy.pct_change().dropna(), A.adj("RSP").pct_change().dropna()
K = "그린버그"
PS = {"기본 15종목": {}, "ROE 강화 15종목": dict(roe=70), "30종목": dict(n=30, hold_keep=60)}
sys.path.insert(0, str(A.DR))
from fundamentals import Company, snapshot  # noqa: E402


def dedupe(S):
    return S[~S["yf"].isin(["GOOG", "FOX", "NWS", "UA", "DISCK"])].copy()


def fill_fb(S):
    co, px = Company(1326801), A.adj("META")
    F, w = S.copy(), co.d[co.d["concept"].eq("us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding")]
    n = 0
    for i in F.index[F["yf"] == "FB"]:
        t = F.at[i, "t0"]
        x = snapshot(co, t)
        sh = w[w["filed"] <= t].sort_values(["end", "filed"])
        if not len(sh):
            continue
        mc = float(sh["val"].iloc[-1]) * px[:t].iloc[-1]
        F.loc[i, ["mcap", "fcf_yield", "roe", "debt_equity"]] = [mc, (x["cfo_ttm"] - abs(x["capex_ttm"])) / mc, x["roe"], np.nan]
        F.at[i, "sector"], F.at[i, "yf"], n = "IT", "META", n + 1
        if t.month == 3:
            print("FB", t.date(), f"시총 {mc / 1e9:.0f}십억달러 FCF수익률 {(x['cfo_ttm'] - abs(x['capex_ttm'])) / mc:.3f} ROE {x['roe']:.2f}")
    for c in ("mcap", "fcf_yield", "roe"):
        F["p_" + c] = F.groupby("t0")[c].rank(pct=True) * 100
    return F


SS = {"원래": S0, "구글 한 종류만": dedupe(S0)}
SS["구글 한 종류 + 페이스북"] = fill_fb(SS["구글 한 종류만"])


def pool_of(S, k):
    g = S[(S["t0"] == k) & (S["p_mcap"] >= 50) & (~S["sector"].isin(["금융", "미분류"]))]
    return [t for t in g["yf"] if A.adj(t) is not None]


rows, DD, BK = [], {}, {}
for sn, S in SS.items():
    for n, P in PS.items():
        bk = M.us_books(S, P)
        BK[sn, n] = bk
        r, rec = A.follow(bk, K, "filed")
        DD[f"{sn}|{n}"] = r
    # 후보 전체 동일가중
    ew = {k: (v[0], {K: pd.Series(1.0, index=pool_of(S, k))}, None) for k, v in bk.items()}
    DD[f"{sn}|후보 전체"], _ = A.follow(ew, K, "filed")
D = pd.DataFrame(DD)
D["SPY"], D["RSP"] = spr.reindex(D.index), rsp.reindex(D.index)
D.to_csv(M.RES / "4_us_daily.csv", encoding="utf-8-sig")
for c in D:
    r = D[c].dropna()
    m = A.metrics(r, rf, spr[r.index[0]:])
    m.update(A.ff_alpha(r, ff))
    base = D[c.split("|")[0] + "|후보 전체"] if "|" in c else D["원래|후보 전체"]
    for lab, b in (("SPY", D["SPY"]), ("후보", base)):
        if c == "SPY" and lab == "SPY" or c.endswith("후보 전체") and lab == "후보":
            continue
        mm = sm.OLS(r - rf, sm.add_constant((b - rf).rename("b")), missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        e = np.log1p(r).resample("ME").sum() - np.log1p(b).resample("ME").sum()
        m[lab + " 알파"], m[lab + " t"], m[lab + " 월간초과t"] = mm.params["const"] * 252, mm.tvalues["const"], e.mean() / e.std() * np.sqrt(len(e))
    rows.append({"이름": c, **m})
T = pd.DataFrame(rows)
T.to_csv(M.RES / "4_us_core.csv", index=False, encoding="utf-8-sig")
print(T[["이름", "CAGR", "MDD", "샤프", "이긴 해", "FF6알파", "FF6t", "SPY 월간초과t", "후보 알파", "후보 t", "후보 월간초과t"]].round(4).to_string(index=False))
A.yearly({c: D[c] for c in D}).to_csv(M.RES / "4_us_yearly.csv", encoding="utf-8-sig")

# 무작위
S, sn = SS["구글 한 종류 + 페이스북"], "구글 한 종류 + 페이스북"
ks = sorted(BK[sn, "기본 15종목"])


def mat(lag):
    e = [spy.index[spy.index.get_loc(BK[sn, "기본 15종목"][k][0]) + lag] for k in ks] + [spy.index[-1]]
    names = sorted(set(sum((pool_of(S, k) for k in ks), [])))
    PX = pd.DataFrame({t: A.adj(t).reindex(spy.index) for t in names}).ffill()
    q = PX.loc[e[1:]].values / PX.loc[e[:-1]].values - 1
    s = spy.loc[e].values
    return names, q, s[1:] / s[:-1] - 1, (e[-1] - e[0]).days / 365.25


names, Q, qs, y = mat(0)
ci = {t: i for i, t in enumerate(names)}
pool = [np.array([ci[t] for t in pool_of(S, k) if np.isfinite(Q[i, ci[t]])]) for i, k in enumerate(ks)]
pk = {n: [np.array([ci[t] for t in BK[sn, n][k][1][K].index]) for k in ks] for n in PS}


def cg(p, Q, y, cut=False):
    v = [Q[i, x] for i, x in enumerate(p)]
    if cut:
        a = np.concatenate(v)
        th = np.sort(a)[-max(1, int(len(a) * .05))]
        v = [x[x < th] for x in v]
    return np.prod([1 + x.mean() for x in v]) ** (1 / y) - 1


rng, rows, DS = np.random.default_rng(20261222), [], {}
for n in PS:
    z = []
    for _ in range(1000):
        u = rng.random(len(names))     # 한번 뽑으면 이어 갖는 무작위
        p = [x[np.argsort(u[x])[:len(a)]] for x, a in zip(pool, pk[n])]
        z.append((cg(p, Q, y), cg(p, Q, y, True)))
    z = np.array(z)
    a, b = cg(pk[n], Q, y), cg(pk[n], Q, y, True)
    rows.append({"전략": n, "실제": a, "무작위 중앙": np.median(z[:, 0]), "백분위": (z[:, 0] < a).mean(), "실제 제거 뒤": b, "무작위 제거 뒤": np.median(z[:, 1]), "제거 뒤 백분위": (z[:, 1] < b).mean()})
    DS[n], DS[n + "|제거"] = z[:, 0], z[:, 1]
pd.DataFrame(DS).to_csv(M.RES / "4_us_random_dist.csv", index=False, encoding="utf-8-sig")
T = pd.DataFrame(rows)
T.to_csv(M.RES / "4_us_random.csv", index=False, encoding="utf-8-sig")
print(T.round(4).to_string(index=False))
rows = []
for lag in (0, 5, 21):
    nm, q, s, yy = mat(lag)
    rows.append({"늦춘 거래일": lag, **{n: cg(pk[n], q, yy) for n in PS}, "SPY": np.prod(1 + s) ** (1 / yy) - 1})
T = pd.DataFrame(rows)
T.to_csv(M.RES / "4_us_lag.csv", index=False, encoding="utf-8-sig")
print(T.round(4).to_string(index=False))
