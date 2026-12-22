# -*- coding: utf-8 -*-
"""
보고서 전 추가 점검 (2-23) - 모델은 다시 학습하지 않고 저장된 예측(work/)만 씀
 A 무위험 금리를 뺀 샤프: 1994~2011 / 2012~2026 / 1994~2026 합침, 2008년 빼기, 같은 평균 비중을 고정으로 든 SPY 와 비교
 B 변동성 맞춤 비중을 실제로 할 수 있게: 비중이 일정 폭 넘게 벌어질 때만 조정, 매주·매달만 조정
 C 목표 변동성 10·12·15%, 변동성 재는 날수 10·20·60일
 D 다른 시장(IEV·EWJ·EEM)에 변동성 맞춤 적용
 E 급락 AUC 의 95% 구간(63일 묶음 다시 뽑기)과 해마다 AUC
실매매 없음.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hm_lib as H

px = H.load_px()
spy = px["SPY"].dropna()


def sv(d, f):
    d.to_csv(os.path.join(H.RES, f), encoding="utf-8-sig")
    print("\n" + f + "\n" + d.round(4).to_string())


def rules(p, target=0.12, win=20):
    r = p.pct_change(fill_method=None)
    v = r.rolling(20).std()
    vv = r.rolling(win).std()
    hv = (v > v.expanding(250).quantile(0.8).shift(1)).values
    ab = (p > p.rolling(200).mean()).values
    vt = np.clip(target / (vv * np.sqrt(252)), 0, 1).fillna(0).values
    return r, dict(보유=np.ones(len(p)), 이평200=ab, 변동성넣고빼기=~hv, 이평과변동성=ab & ~hv, 변동성맞춤=vt)


def sim(p, r, h, s, e, cost=0.0005):
    d = p.index[(p.index >= s) & (p.index <= e)]
    m = np.isin(p.index, d)
    x, inm, n = H.bt(np.asarray(h, float)[m], r, d, cost=cost, delay=1, cash=H.cash_daily(d))
    return x, inm, n


def st(x, cash):
    ex = (x - cash.reindex(x.index)).dropna()
    c = (1 + x).cumprod()
    return dict(연수익=c.iloc[-1] ** (252 / len(x)) - 1, 변동성=x.std() * 252 ** .5, 최대낙폭=(c / c.cummax().clip(lower=1) - 1).min(),
                샤프=x.mean() / x.std() * 252 ** .5, 샤프무위험뺌=ex.mean() / ex.std() * 252 ** .5)


cash = H.cash_daily(spy.index)
r, R = rules(spy)
PER = [("1994~2011", "1994-01-01", "2011-12-31"), ("2012~2026", "2012-01-01", "2026-12-31"), ("1994~2026", "1994-01-01", "2026-12-31")]
rows, full = [], {}
for lab, s, e in PER:
    base = None
    for k, h in R.items():
        x, inm, n = sim(spy, r, h, s, e)
        base = x if k == "보유" else base
        fx = pd.Series(inm, index=x.index) * base + (1 - inm) * cash.reindex(x.index)   # 같은 평균 비중을 매일 고정(비용 없음)
        a = st(x, cash)
        a.update(기간=lab, 규칙=k, 평균비중=inm, 매매=n, 고정비중연수익=st(fx, cash)["연수익"], 고정비중낙폭=st(fx, cash)["최대낙폭"],
                 뺀2008샤프=st(x[x.index.year != 2008], cash)["샤프무위험뺌"])
        d, t = H.diff_t(x, fx)
        a.update(고정비중대비=d, 고정비중대비t=t)
        rows.append(a)
        if lab == "1994~2026":
            full[k] = x
sv(pd.DataFrame(rows).set_index(["기간", "규칙"]), "5_무위험뺀샤프.csv")
pd.DataFrame(full).to_csv(os.path.join(H.RES, "5_일수익_1994_2026.csv"), encoding="utf-8-sig")

# 부트스트랩: 변동성 맞춤 - 보유 (무위험 뺀 샤프), 63일 묶음
rng = np.random.default_rng(0)
E = pd.DataFrame(full).sub(cash, axis=0).dropna()
sh = lambda a: a.mean(0) / a.std(0) * 252 ** .5
A = E[["보유", "이평200", "변동성넣고빼기", "이평과변동성", "변동성맞춤"]].values
bs = []
for _ in range(2000):
    i = (rng.integers(0, len(A), len(A) // 63 + 1)[:, None] + np.arange(63)).ravel()[:len(A)] % len(A)
    q = sh(A[i])
    bs.append(q[1:] - q[0])
bs = np.array(bs)
sv(pd.DataFrame({"차이": sh(A)[1:] - sh(A)[0], "2.5%": np.percentile(bs, 2.5, 0), "97.5%": np.percentile(bs, 97.5, 0), "차이>0": (bs > 0).mean(0)},
                index=["200일선", "변동성 넣고 빼기", "200일선+변동성", "변동성 맞춤"]), "5_부트스트랩.csv")


# B 조정 폭
def band(h, w):
    o, cur = np.empty(len(h)), 0.0
    for i, x in enumerate(h):
        if abs(x - cur) > w or (x >= 1 and cur < 1 and w and abs(x - cur) > w / 2):
            cur = x
        o[i] = cur
    return o


def every(h, idx, f):
    g = pd.Series(h, index=idx)
    last = pd.Series(idx, index=idx).groupby(idx.to_period(f)).transform("max")
    return g.where(last.values == idx).ffill().fillna(0).values


vt = R["변동성맞춤"]
B = []
for nm, h in [("매일", vt), ("5%p 넘게 벌어질 때", band(vt, .05)), ("10%p", band(vt, .10)), ("20%p", band(vt, .20)), ("매주 말", every(vt, spy.index, "W")), ("매달 말", every(vt, spy.index, "M"))]:
    o = {"방법": nm}
    for lab, s, e in PER[:2]:
        for c in (0.0005, 0.002):
            x, inm, n = sim(spy, r, h, s, e, c)
            a = st(x, cash)
            o[f"{lab} 샤프 비용{c * 100:.2f}"] = a["샤프무위험뺌"]
            if c == 0.0005:
                o[f"{lab} 낙폭"], o[f"{lab} 연수익"] = a["최대낙폭"], a["연수익"]
        o[f"{lab} 연 매매"] = n / (len(x) / 252)
    B.append(o)
sv(pd.DataFrame(B).set_index("방법"), "5_조정폭.csv")

# C 목표·창
C = []
for tg in (.10, .12, .15):
    for w in (10, 20, 60):
        h = rules(spy, tg, w)[1]["변동성맞춤"]
        o = {"목표": tg, "변동성 날수": w}
        for lab, s, e in PER[:2]:
            a = st(sim(spy, r, h, s, e)[0], cash)
            o[lab + " 샤프"], o[lab + " 낙폭"], o[lab + " 연수익"] = a["샤프무위험뺌"], a["최대낙폭"], a["연수익"]
        C.append(o)
sv(pd.DataFrame(C).set_index(["목표", "변동성 날수"]), "5_목표주변값.csv")

# D 다른 시장
D = []
for t in ("SPY", "IEV", "EWJ", "EEM"):
    p = px[t].dropna()
    rr, RR = rules(p)
    for lab, s, e in (("상장~2011", str(p.index[260].date()), "2011-12-31"), ("2012~2026", "2012-01-01", "2026-12-31")):
        for k in ("보유", "변동성넣고빼기", "변동성맞춤"):
            a = st(sim(p, rr, RR[k], s, e)[0], cash)
            D.append({"대상": t, "기간": lab, "시작": s[:7], "규칙": k, **a})
sv(pd.DataFrame(D).set_index(["대상", "기간", "규칙"]), "5_다른시장.csv")

# E AUC
Z = H.build(px, "SPY")
dt = Z["dates"]
S = pd.DataFrame({s: pickle.load(open(os.path.join(H.WORK, f"cnn_base_s{s}.pkl"), "rb"))["prob"] for s in range(42, 47)}).rank(pct=True).mean(axis=1)
Q = pd.DataFrame({"y": Z["y"], "ok": Z["has_y"], "CNN": S.values, "20일 변동성": Z["ret"]["SPY"].rolling(20).std().reindex(dt).values, "VIX": H.load_vix(dt).values}, index=dt)
Q = Q[Q["ok"] & Q["CNN"].notna()]
ks = ["CNN", "20일 변동성", "VIX"]
au = lambda q: [roc_auc_score(q["y"], q[k]) for k in ks]
bb = []
for _ in range(1000):
    i = (rng.integers(0, len(Q), len(Q) // 63 + 1)[:, None] + np.arange(63)).ravel()[:len(Q)] % len(Q)
    bb.append(au(Q.iloc[i]))
bb = np.array(bb)
sv(pd.DataFrame({"AUC": au(Q), "2.5%": np.percentile(bb, 2.5, 0), "97.5%": np.percentile(bb, 97.5, 0), "CNN보다 높은 비율": [np.nan] + [(bb[:, j] > bb[:, 0]).mean() for j in (1, 2)]}, index=ks), "5_AUC구간.csv")
Y = {y: [q["y"].sum(), q["y"].mean()] + (au(q) if 5 <= q["y"].sum() else [np.nan] * 3) for y, q in Q.groupby(Q.index.year)}
sv(pd.DataFrame(Y, index=["급락일", "급락비율"] + ks).T, "5_연도별AUC.csv")
# 급락일은 며칠씩 겹치므로 따로 떨어진 사건 수(5거래일 넘게 떨어진 것)
pos = np.where(Q["y"].values == 1)[0]
print("급락일", len(pos), "떨어진 사건 수", 1 + (np.diff(pos) > 5).sum())
