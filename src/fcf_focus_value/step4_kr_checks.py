# -*- coding: utf-8 -*-
"""그린버그 보고서용 추가 점검 — 한국(B-20). 무작위 1,000개에도 최고 5% 종목·연을 똑같이 빼기, 4월 말 교체. KRX 요청 없음.
실행: python step4_kr_checks.py → results/4_kr_*.csv"""
import warnings
import numpy as np
import pandas as pd
import gb_lib as M
warnings.filterwarnings("ignore")
A = M.A
L, KR = A.kr_ctx()
sec, nm = M.kr_sector()
G = M.kr_G(KR, [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")])
PS = {"기본 15종목": {}, "상한 20%": dict(fy_cap=.2), "현금흐름·ROE 반반": dict(score="combo")}
W = {n: M.kr_pick(G, sec, P)[0] for n, P in PS.items()}
ts = sorted(W["기본 15종목"])
pool = []
for t in ts:
    g = G[G["t"] == t].set_index("code")
    g = g[g["mcap"].rank(ascending=False) <= 200]
    pool.append([c for c in g.index if sec.get(c, "분류 없음") != "금융"])
names = sorted(set(sum(pool, [])) | {c for w in W.values() for x in w.values() for c in x.index})
ci = {c: i for i, c in enumerate(names)}
e = ts + [KR["end"]]
PX = np.array([[KR["cf"][c][:t].iloc[-1] if len(KR["cf"][c][:t]) else np.nan for c in names] for t in e])
Q = PX[1:] / PX[:-1] - 1
y = (e[-1] - e[0]).days / 365.25
pool = [np.array([ci[c] for c in p if np.isfinite(Q[i, ci[c]])]) for i, p in enumerate(pool)]


def cg(p, cut=False):
    v = [Q[i, x] for i, x in enumerate(p)]
    if cut:
        a = np.concatenate(v)
        th = np.sort(a)[-max(1, int(len(a) * .05))]
        v = [x[x < th] for x in v]
    return np.prod([1 + np.nanmean(x) for x in v]) ** (1 / y) - 1


rng, rows, DS = np.random.default_rng(20261222), [], {}
z = []
for _ in range(1000):
    u = rng.random(len(names))
    p = [x[np.argsort(u[x])[:15]] for x in pool]
    z.append((cg(p), cg(p, True)))
z = np.array(z)
for n in PS:
    pk = [np.array([ci[c] for c in W[n][t].index]) for t in ts]
    a, b = cg(pk), cg(pk, True)
    rows.append({"전략": n, "실제": a, "무작위 중앙": np.median(z[:, 0]), "백분위": (z[:, 0] < a).mean(), "실제 제거 뒤": b, "무작위 제거 뒤": np.median(z[:, 1]), "제거 뒤 백분위": (z[:, 1] < b).mean()})
pd.DataFrame(z, columns=["그대로", "제거"]).to_csv(M.RES / "4_kr_random_dist.csv", index=False, encoding="utf-8-sig")
T = pd.DataFrame(rows)
T.to_csv(M.RES / "4_kr_random.csv", index=False, encoding="utf-8-sig")
print(T.round(4).to_string(index=False))
