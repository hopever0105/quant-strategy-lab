# -*- coding: utf-8 -*-
"""장기 고배당주 보고서용 추가 점검 — 미국(B-21). 규칙 그대로. 실제 매매 없음. KRX 요청 없음.
 1) 자료 점검: 배당수익률 10% 넘는 선택, SCHD 시세, 업종 미분류 비율
 2) 후보 전체(3년 유지·증가) 동일가중·RSP·SCHD 대비 알파  3) 무작위 1,000개와 최고 5% 제거를 양쪽에 똑같이
 4) 2020년 3월 신호 한 해를 SPY로 바꾸기  5) 최종 규칙의 교체 달  6) 늦게 사기  7) 이익 필터 통과·탈락 차이의 기간별 값
실행: python step4_us_checks.py → results/4_us_*.csv"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import dv_lib as M
warnings.filterwarnings("ignore")
A, KEY = M.A, M.KEY
spy = A.adj("SPY")
rf, ff = A.rf_daily(spy.index), A.ff6()
spr = spy.pct_change().dropna()
S = M.us_panel()
S = S[S["t0"] >= "2013-01-01"].copy()
S["p_dy_sec"] = S.groupby(["t0", "sector"])["dy"].rank(pct=True) * 100
ST = pd.Timestamp("2013-04-02")
PS = {"처음 기본": {}, "필터 없음": dict(trap=None), "최종": dict(trap=None, score="p_dy_sec")}
stat = lambda x: (1 + x).prod() ** (252 / len(x)) - 1

# 1) 자료
s = pd.read_pickle(M.WORK / "bench_SCHD.pkl")
r = s.pct_change()
print("SCHD 큰 움직임:", r[r.abs() > .06].round(3).to_dict(), "마지막", s.index[-1], "연말값", s.resample("YE").last().tail(4).round(2).to_dict())
c = A.adj("SCHD")
if c is not None:
    print("야후 캐시 SCHD 연도별", c.resample("YE").last().pct_change().tail(4).round(3).to_dict())
BK, DD = {}, {}
for n, P in PS.items():
    BK[n] = M.us_books(S, P)
    DD[n] = A.follow(BK[n], KEY, "filed")[0]
pk = pd.concat([v[2].assign(t0=k) for k, v in BK["최종"].items()])
print("배당수익률 10% 초과 선택:", [(k.year, t, round(d, 3)) for t, k, d in zip(pk.index, pk.t0, pk.dy) if d > .10])
print("최종 업종 미분류 비율", (pk["sector"] == "미분류").mean().round(3), "| 필터 없음", np.mean([(v[2]["sector"] == "미분류").mean() for v in BK["필터 없음"].values()]).round(3))
big = pk[pk["dy"] > pk["div_ttm"] * 0]
mask = lambda g: g.index[M.us_mask(g, {**M.UDEF, "trap": None})].tolist()
pool0 = {t: mask(g.set_index("yf")) for t, g in S.groupby("t0")}

# 2) 후보 전체
ew = {k: (v[0], {KEY: pd.Series(1.0, index=pool0[k])}, None) for k, v in BK["최종"].items()}
DD["후보 전체"] = A.follow(ew, KEY, "filed")[0]
# 구글·폭스 같은 두 종류 주식 제거
S2 = S[~S["yf"].isin(["GOOG", "FOX", "NWS", "UA", "DISCK"])]
DD["최종(두 종류 주식 하나만)"] = A.follow(M.us_books(S2, PS["최종"]), KEY, "filed")[0]
# 업종 미분류 제거
DD["최종(업종 미분류 제외)"] = A.follow(M.us_books(S[S["sector"] != "미분류"], PS["최종"]), KEY, "filed")[0]
# 특별배당 의심 제외
S3 = S[~(S["div_ttm"] > 1.5 * S["dps_y0"])]
DD["최종(특별배당 의심 제외)"] = A.follow(M.us_books(S3, PS["최종"]), KEY, "filed")[0]
# 4) 2020-03 신호만 SPY
for n in ("필터 없음", "최종"):
    b = {k: ((v[0], {KEY: pd.Series({"SPY": 1.0})}, None) if (k.year, k.month) == (2020, 3) else v) for k, v in BK[n].items()}
    DD[n + "(2020년 신호만 SPY)"] = A.follow(b, KEY, "filed")[0]
D = pd.DataFrame(DD)
D = D[D.index >= ST]
D["SPY"], D["RSP"] = spr.reindex(D.index), A.adj("RSP").pct_change().reindex(D.index)
for e in ("SCHD", "VIG", "DVY"):
    D[e] = M.us_bench(e, D.index)
D.to_csv(M.RES / "4_us_daily.csv", encoding="utf-8-sig")
rows = []
for c in D:
    r = D[c].dropna()
    m = A.metrics(r, rf, spr[r.index[0]:])
    m.update(A.ff_alpha(r, ff))
    for lab in ("후보 전체", "SCHD", "RSP"):
        if c == lab:
            continue
        x = pd.concat([r - rf, D[lab] - rf], axis=1).dropna()
        mm = sm.OLS(x.iloc[:, 0], sm.add_constant(x.iloc[:, 1].rename("b"))).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        e = (np.log1p(r).resample("ME").sum() - np.log1p(D[lab]).resample("ME").sum()).dropna()
        m[lab + " 알파"], m[lab + " t"], m[lab + " 월간초과t"] = mm.params["const"] * 252, mm.tvalues["const"], e.mean() / e.std() * np.sqrt(len(e))
    for a, b, l in (("2013", "2019-12-31", "~2019"), ("2020", "2026-12-31", "2020~")):
        m[l] = stat(r[a:b])
    rows.append({"이름": c, **m})
T = pd.DataFrame(rows)
T.to_csv(M.RES / "4_us_core.csv", index=False, encoding="utf-8-sig")
print(T[["이름", "CAGR", "MDD", "샤프", "변동성", "이긴 해", "FF6알파", "FF6t", "후보 전체 알파", "후보 전체 t", "후보 전체 월간초과t", "SCHD 알파", "SCHD t", "SCHD 월간초과t", "RSP t", "~2019", "2020~"]].round(3).to_string(index=False))
A.yearly({c: D[c] for c in D}).to_csv(M.RES / "4_us_yearly.csv", encoding="utf-8-sig")

# 5) 교체 달 (2014-01 이후 같은 기간)
rows = []
for mo in (3, 6, 9, 12):
    x = {n: A.follow(M.us_books(S, {**P, "months": (mo,)}), KEY, "filed")[0]["2014-01-02":] for n, P in PS.items()}
    e = {k: (v[0], {KEY: pd.Series(1.0, index=pool0[k])}, None) for k, v in M.us_books(S, {**PS["최종"], "months": (mo,)}).items()}
    x["후보 전체"] = A.follow(e, KEY, "filed")[0]["2014-01-02":]
    # 12월 교체는 2014년 1월부터, 9월·6월은 2013년에 산 것
    rows.append({"달": mo, **{k: stat(v) for k, v in x.items()}, "최종 FF6t": A.ff_alpha(x["최종"], ff)["FF6t"], "SPY": stat(spr["2014-01-02":]), "SCHD": stat(D["SCHD"]["2014-01-02":])})
T = pd.DataFrame(rows)
T.to_csv(M.RES / "4_us_month.csv", index=False, encoding="utf-8-sig")
print(T.round(4).to_string(index=False))

# 3) 무작위
ks = sorted(BK["최종"])


def mat(lag):
    e = [spy.index[spy.index.get_loc(BK["최종"][k][0]) + lag] for k in ks] + [spy.index[-1]]
    names = sorted(set(sum((pool0[k] for k in ks), [])) | {t for n in PS for v in BK[n].values() for t in v[1][KEY].index})
    PX = pd.DataFrame({t: A.adj(t).reindex(spy.index) for t in names}).ffill()
    q = PX.loc[e[1:]].values / PX.loc[e[:-1]].values - 1
    v = spy.loc[e].values
    return names, q, v[1:] / v[:-1] - 1, (e[-1] - e[0]).days / 365.25


names, Q, qs, y = mat(0)
ci = {t: i for i, t in enumerate(names)}
pool = [np.array([ci[t] for t in pool0[k] if np.isfinite(Q[i, ci[t]])]) for i, k in enumerate(ks)]
pk = {n: [np.array([ci[t] for t in BK[n][k][1][KEY].index]) for k in ks] for n in PS}
i20 = [k.year for k in ks].index(2020)


def cg(p, Q, y, cut=False, skip=None):
    v = [Q[i, x] for i, x in enumerate(p)]
    if cut:
        a = np.concatenate(v)
        th = np.sort(a)[-max(1, int(len(a) * .05))]
        v = [x[x < th] for x in v]
    g = [1 + np.nanmean(x) for x in v]
    if skip is not None:
        g, y = [x for i, x in enumerate(g) if i != skip], y - 1
    return np.prod(g) ** (1 / y) - 1


rng, z = np.random.default_rng(20261222), []
for _ in range(1000):
    u = rng.random(len(names))
    p = [x[np.argsort(u[x])[:20]] for x in pool]
    z.append((cg(p, Q, y), cg(p, Q, y, True), cg(p, Q, y, skip=i20)))
z = np.array(z)
rows = []
for n in PS:
    v = [cg(pk[n], Q, y), cg(pk[n], Q, y, True), cg(pk[n], Q, y, skip=i20)]
    rows.append({"전략": n, **{f"{l} {k}": w for j, l in enumerate(("그대로", "5% 제거", "2020 빼고")) for k, w in (("실제", v[j]), ("무작위", np.median(z[:, j])), ("백분위", (z[:, j] < v[j]).mean()))}})
pd.DataFrame(z, columns=["그대로", "제거", "2020 빼고"]).to_csv(M.RES / "4_us_random_dist.csv", index=False, encoding="utf-8-sig")
T = pd.DataFrame(rows)
T.to_csv(M.RES / "4_us_random.csv", index=False, encoding="utf-8-sig")
print(T.round(4).T.to_string())
V = pd.DataFrame({"해": [k.year for k in ks], **{n: [np.nanmean(Q[i, x]) for i, x in enumerate(pk[n])] for n in PS}, "후보 전체": [Q[i, x].mean() for i, x in enumerate(pool)], "SPY": qs})
V.to_csv(M.RES / "4_us_vintage.csv", index=False, encoding="utf-8-sig")
print(V.round(3).to_string(index=False))
rows = []
for lag in (0, 5, 21, 63):
    nm, q, v, yy = mat(lag)
    rows.append({"늦춘 거래일": lag, **{n: cg(pk[n], q, yy) for n in PS}, "후보 전체": cg(pool, q, yy), "SPY": np.prod(1 + v) ** (1 / yy) - 1})
T = pd.DataFrame(rows)
T.to_csv(M.RES / "4_us_lag.csv", index=False, encoding="utf-8-sig")
print(T.round(4).to_string(index=False))

# 7) 함정 필터 통과 − 탈락
ls = pd.read_csv(M.RES / "1_ls_us.csv", index_col=0, parse_dates=True)
rows = []
for l, x in (("전체", ls), ("~2019", ls[:"2019"]), ("2020~", ls["2020":]), ("2020-04~2021-03 빼고", ls[(ls.index < "2020-04-01") | (ls.index > "2021-03-31")])):
    d = (x["fail"] - x["pass"]).dropna()
    rows.append({"구간": l, "통과": stat(x["pass"].dropna()), "탈락": stat(x["fail"].dropna()), "차이(연)": d.mean() * 252, "t": d.mean() / d.std() * np.sqrt(len(d))})
T = pd.DataFrame(rows)
T.to_csv(M.RES / "4_us_trap.csv", index=False, encoding="utf-8-sig")
print(T.round(4).to_string(index=False))
