# -*- coding: utf-8 -*-
"""장기 고배당주 보고서용 추가 점검 — 한국(B-21). 무작위 1,000개에도 최고 5% 종목·연을 똑같이 빼기, 연도별 묶음, 배당 ETF 총수익 근사. KRX 요청 없음.
실행: python step4_kr_checks.py → results/4_kr_*.csv"""
import warnings
import numpy as np
import pandas as pd
import dv_lib as M
warnings.filterwarnings("ignore")
A = M.A
L, KR = A.kr_ctx()
sec, nm = M.GB.kr_sector()
G = M.kr_G(KR, [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")])
G = G[G["t"] >= "2017-04-01"]
PS = {"최종(이익 필터)": {}, "이익 필터 없음": dict(trap=None)}
W = {n: M.kr_pick(G, sec, P)[0] for n, P in PS.items()}
ts = sorted(W["최종(이익 필터)"])
PL = {"통과 종목": [], "시총 상위 200": []}
for t in ts:
    g = G[G["t"] == t].set_index("code")
    g = g[g["mcap"].rank(ascending=False) <= 200]
    ok = (g["dy"] > 0) & (g["streak"] >= 3) & (g["ni"] > 0) & (g["ni"] >= g["ni_prev"]) & (g["payout"] <= 1)
    PL["통과 종목"].append(list(g.index[ok.fillna(False)]))
    PL["시총 상위 200"].append(list(g.index))
names = sorted(set(sum(PL["시총 상위 200"], [])) | {c for w in W.values() for x in w.values() for c in x.index})
ci = {c: i for i, c in enumerate(names)}
e = ts + [KR["end"]]
PX = np.array([[KR["cf"][c][:t].iloc[-1] if c in KR["cf"] and len(KR["cf"][c][:t]) else np.nan for c in names] for t in e])
Q = PX[1:] / PX[:-1] - 1
y = (e[-1] - e[0]).days / 365.25


def cg(p, cut=False):
    v = [Q[i, x] for i, x in enumerate(p)]
    if cut:
        a = np.concatenate(v)
        th = np.sort(a)[-max(1, int(len(a) * .05))]
        v = [x[x < th] for x in v]
    return np.prod([1 + np.nanmean(x) for x in v]) ** (1 / y) - 1


rng, rows, DS = np.random.default_rng(20261222), [], {}
for pn, pl in PL.items():
    pool = [np.array([ci[c] for c in p if np.isfinite(Q[i, ci[c]])]) for i, p in enumerate(pl)]
    z = []
    for _ in range(1000):
        u = rng.random(len(names))
        p = [x[np.argsort(u[x])[:20]] for x in pool]
        z.append((cg(p), cg(p, True)))
    z = np.array(z)
    DS[pn], DS[pn + "|제거"] = z[:, 0], z[:, 1]
    for n in PS:
        pk = [np.array([ci[c] for c in W[n][t].index]) for t in ts]
        a, b = cg(pk), cg(pk, True)
        rows.append({"비교 대상": pn, "전략": n, "실제": a, "무작위 중앙": np.median(z[:, 0]), "백분위": (z[:, 0] < a).mean(), "실제 제거 뒤": b, "무작위 제거 뒤": np.median(z[:, 1]), "제거 뒤 백분위": (z[:, 1] < b).mean()})
pd.DataFrame(DS).to_csv(M.RES / "4_kr_random_dist.csv", index=False, encoding="utf-8-sig")
T = pd.DataFrame(rows)
T.to_csv(M.RES / "4_kr_random.csv", index=False, encoding="utf-8-sig")
print(T.round(4).to_string(index=False))
R = {n: L.run(KR, {t: w for t, w in W[n].items() if len(w)})[0]["ret"] for n in PS}
R["코스피"] = KR["bench"].reindex(R["최종(이익 필터)"].index)
pd.DataFrame(R).to_csv(M.RES / "4_kr_daily.csv", encoding="utf-8-sig")
print(A.yearly(R).round(3).to_string())
