# -*- coding: utf-8 -*-
"""
보고서 전 추가 점검 (2-24) - 저장된 잠재좌표·공적분 행렬만 씀(다시 학습하지 않음). 최종 두 칸(보완 3에서 미리 정한 것) 기준
 A 비용 0~0.4% 와 손익분기 비용
 B 공적분은 이어지나: 형성 1년에 통과한 짝이 겹치지 않는 다음 1년에도 통과하는 비율 vs 전체 짝의 비율
 C 닮음은 이어지나: 고른 짝의 형성 기간 상관 vs 다음 126일 상관 (무작위 짝과 비교)
 D 돈이 실제로 일한 비율, 매매 단위 통계 (무작위 짝 60번과 비교)
 E 자주 뽑힌 짝
실매매 없음.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_lib as A

SEEDS = [42, 43, 44, 45, 46]
KW = dict(forms=(252,), delay=1, fix_last=True)
D = A.load_data("panel", "2005-01-01")
CO = A.Coint(D).preload(D, A.WORK / "coint_panel_F252.pkl", 252).preload(D, A.WORK / "coint_panel2005_F252.pkl", 252)
lat = {}
for sd in SEEDS:
    lt = {s: x for s, x in A.load_lat("panel2005", 252, sd, "ae")["lat"].items() if s < pd.Timestamp("2013-01-01")}
    lt.update(A.load_lat("panel", 252, sd, "ae")["lat"])
    lat[sd] = lt
avg = lambda univ, x, s, F: np.mean([A.euclid(lt[s]) for lt in lat.values()], axis=0)
FINAL = {"(가)": ("업종+공적분", (2.0, 4.0)), "(나)": ("기본", (2.0, None))}


def sv(d, f):
    d.to_csv(A.RES / f, encoding="utf-8-sig")
    print("\n" + f + "\n" + d.round(4).to_string(), flush=True)


def go(rule, g, dist, cost=0.002, kp=False):
    r, t, p = A.run(D, {}, CO=CO, methods=["X"], rules=[rule], grid=[g], sector=D["sec_krx"], cost=cost, extra_dist={"X": dist}, keep_pairs=kp, **KW)
    k = list(r)[0]
    return r[k], pd.DataFrame(t[k]), p


# E
sec = D["sec_krx"]
p = go(*FINAL["(나)"], avg, .002, kp=True)[2]
p = p.assign(짝=[" · ".join(sorted((str(D["names"].get(x, x)), str(D["names"].get(y, y))))) for x, y in zip(p["a"], p["b"])],
             같은업종=[sec.get(x) is not None and sec.get(x) == sec.get(y) for x, y in zip(p["a"], p["b"])])
print("기본 규칙 짝 수", len(p), "같은 업종 비율 %.3f" % p["같은업종"].mean(), "서로 다른 짝", p["짝"].nunique())
q = p.groupby("짝").agg(횟수=("기간", "size"), 형성상관=("형성상관", "mean"), 매매기간수익=("매매기간수익", "mean")).sort_values("횟수", ascending=False)
sv(q.head(12), "4_자주뽑힌짝.csv")
if "E" in sys.argv:          # 짝 목록만 다시 볼 때
    sys.exit()


# A
rows, keep = [], {}
for nm, (rule, g) in FINAL.items():
    for c in (0, .001, .002, .003, .004):
        r, t, p = go(rule, g, avg, c, kp=True)
        keep[nm, c] = (r, t, p)
        m, tt = A.nw_t(r)
        rows.append(dict(칸=nm, 비용=c, 연평균=m, t=tt, 샤프=A.perf(r)["샤프"], 매매=len(t), 회평균=t["수익"].mean()))
a = pd.DataFrame(rows).set_index(["칸", "비용"])
for nm in FINAL:
    a.loc[(nm, 0.0), "손익분기 비용"] = .002 * a.loc[(nm, 0.0), "연평균"] / (a.loc[(nm, 0.0), "연평균"] - a.loc[(nm, .002), "연평균"])
sv(a, "4_비용.csv")

# B
M = pickle.load(open(A.WORK / "coint_panel2005_F252.pkl", "rb"))
M.update(pickle.load(open(A.WORK / "coint_panel_F252.pkl", "rb")))
ss = sorted(M)
B = []
sec = D["sec_krx"]
for i, s in enumerate(ss):
    u, P = M[s]
    iu = np.triu_indices(len(u), 1)
    o = dict(기간=s.date(), 짝수=len(iu[0]), 통과율=(P[iu] < .05).mean())
    if i + 2 < len(ss) and (ss[i + 2] - s).days < 400:
        u2, P2 = M[ss[i + 2]]
        ix = {c: j for j, c in enumerate(u2)}
        a_, b_ = [], []
        for x, y in zip(*iu):
            if u[x] in ix and u[y] in ix:
                a_.append(P[x, y] < .05)
                j, k = ix[u[x]], ix[u[y]]
                b_.append((P2[j, k] < .05, sec.get(u[x]) is not None and sec.get(u[x]) == sec.get(u[y])))
        a_, b2 = np.array(a_), np.array(b_)
        o.update(다음해전체=b2[:, 0].mean(), 통과짝다음해=b2[a_, 0].mean(), 같은업종다음해=b2[b2[:, 1] == 1, 0].mean(), 통과짝수=a_.sum(), 통과짝다음해건=b2[a_, 0].sum())
    B.append(o)
B = pd.DataFrame(B).set_index("기간")
sv(B, "4_공적분지속.csv")
print("평균 통과율 %.4f, 다음 해: 전체 %.4f, 통과했던 짝 %.4f (%d/%d), 같은 업종 %.4f" % (B["통과율"].mean(), B["다음해전체"].mean(), B["통과짝다음해건"].sum() / B["통과짝수"].sum(), B["통과짝다음해건"].sum(), B["통과짝수"].sum(), B["같은업종다음해"].mean()))

# C
C = []
for s in A.starts(D):
    bx = A.build_x(D, s, 252)
    if bx is None:
        continue
    u, x, fi, ti, fr = bx
    cf = np.corrcoef(x)
    nx = D["ret"].loc[ti, u].fillna(0.0)
    cn = nx.corr().values
    iu = np.triu_indices(len(u), 1)
    o = dict(기간=s.date(), 전체형성=np.nanmean(cf[iu]), 전체다음=np.nanmean(cn[iu]))
    for nm, dd in (("오토인코더", avg(u, x, s, 252)), ("PCA", A.pca_dist(x)), ("상관계수", A.corr_dist(x))):
        ps = A.pick(dd, u, 10, "기본", fi, CO, sec)
        j = [(u.index(a1), u.index(b1)) for a1, b1, _, _ in ps]
        o[nm + "형성"], o[nm + "다음"] = np.mean([cf[q] for q in j]), np.nanmean([cn[q] for q in j])
    C.append(o)
C = pd.DataFrame(C).set_index("기간")
C.loc["평균"] = C.mean()
sv(C.tail(1).T, "4_닮음지속.csv")

# D
rng = np.random.default_rng(0)


def stat(r, t):
    w = t["수익"].sort_values(ascending=False)
    n5 = max(1, int(round(len(w) * .05)))
    return dict(매매=len(t), 승률=(w > 0).mean(), 회평균=w.mean(), 수렴비율=(t["사유"] == "수렴").mean(), 손절비율=(t["사유"] == "손절").mean(), 보유일=t["보유일"].mean(),
                일한돈=(t["보유일"].sum() / 10) / len(r), 합=w.sum(), 상위5뺀합=w.iloc[n5:].sum(), 샤프=A.perf(r)["샤프"], 연평균=r.mean() * 252)


E = []
for nm, (rule, g) in FINAL.items():
    r, t, _ = keep[nm, .002]
    E.append(dict(칸=nm, 종류="실제", **stat(r, t)))
    R = []
    for _ in range(60):
        def rd(univ, x, s, F):
            z = rng.random((len(univ),) * 2)
            return (z + z.T) / 2
        rr, tt, _ = go(rule, g, rd)
        R.append(stat(rr, tt))
    R = pd.DataFrame(R)
    E.append(dict(칸=nm, 종류="무작위 평균", **R.mean()))
    e = E[-2]
    E.append(dict(칸=nm, 종류="실제가 높은 비율", **{k: (R[k] < e[k]).mean() for k in R}))
sv(pd.DataFrame(E).set_index(["칸", "종류"]), "4_매매비교.csv")
