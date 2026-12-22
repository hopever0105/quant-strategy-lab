# -*- coding: utf-8 -*-
"""보고서용 보완 — 같은 출발선에서 다시 비교.

왜: 미국은 3년 평균 ROIC 자료가 부족해 2012-04~2013-03 이 현금이었다. 보완 1·2의 미국 변형 표와 교체 달 비교에는 이 1년이 섞여 있고,
    무작위 대조는 재무 자료가 없는 종목까지 뽑아 조건이 달랐다. 규칙은 바꾸지 않고 비교 조건만 맞춘다.
  4-1 미국 변형 전부를 2013-04 이후 같은 기간으로(구간·6요인 포함)
  4-2 미국 교체 달 비교를 네 달 모두 종목이 있는 2013-07 이후로
  4-3 무작위 대조: 자료가 있는 종목 안에서 15종목 300번(기본·결합), 대박 상위 5% 제거도 무작위에 똑같이 적용
  4-4 ROIC × 이익수익률 3×3 묶음(무엇이 수익을 만들었나, 미국·한국, 비용 전)
  4-5 한국 무작위에도 대박 상위 5% 제거 적용
실행(고친 자료): r2_mcapfix 폴더에서 python v2_run_mcapfix.py munger step4_common.py
결과: results/v2_mcapfix/4_*.csv, 4_common_console.txt
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_lib as M  # noqa: E402

A = M.A
T0 = time.time()
p = M.Out()
L, KR = A.kr_ctx()
spy = A.adj("SPY")
rf, ff = A.rf_daily(spy.index), A.ff6()
spr = spy.pct_change().dropna()
S = M.us_panel().copy()
S["combo"] = ((S["p_roic3"] + S["p_ey"]) / 2).where(S["roic3"] > 0)
S["p_combo"] = S.groupby("t0")["combo"].rank(pct=True) * 100
S["combo1"] = ((S["p_roic"] + S["p_ey"]) / 2).where(S["roic"] > 0)
S["p_combo1"] = S.groupby("t0")["combo1"].rank(pct=True) * 100
S["roic3_sec"] = S["roic3"]
S["p_roic3_sec"] = S.groupby(["t0", "sector"])["roic3"].rank(pct=True) * 100
G = pd.read_pickle(M.WORK / "kr_G.pkl").copy()
a0 = "2013-04-02"
p(f"6요인 자료 마지막 날 {ff.dropna().index[-1]:%Y-%m-%d}")


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1, (x - rf.reindex(x.index).fillna(0)).mean() / x.std() * np.sqrt(252)


# ---------------- 4-1
SEG = (("전체", a0, None), ("앞 2013-04~2018", a0, "2018-12-31"), ("뒤 2019~", "2019-01-01", None), ("2025 제외", "x", None))
ROWS, RET, BK = [], {}, {}


def run(nm, P=None, books=None, cost=0.001, segs=SEG[:1]):
    bk = books if books is not None else M.us_books(S, P)
    r, rec = A.follow(bk, "멍거", "filed", cost=cost)
    for sg, a, b in segs:
        x = r[a0:][r[a0:].index.year != 2025] if a == "x" else r[a:b]
        m = A.metrics(x, rf, spr)
        m.update(A.ff_alpha(x, ff))
        if sg == "전체":
            q = rec[pd.to_datetime(rec["t0"]) >= "2013-04-01"]
            m["회전율"] = q["turnover"].sum() / (len(x) / 252) / 2
            m["거래 수"], m["평균 종목"], m["최소 종목"] = q["trades"].sum(), q["n"].mean(), q["n"].min()
        ROWS.append(dict(전략=nm, 구간=sg, **m))
        p(f"  {nm:22s} {sg:14s} " + A.fmt_row(m))
    RET[nm], BK[nm] = r[a0:], bk
    return r


p("[4-1 미국 2013-04 이후 같은 기간]")
run("기본", segs=SEG)
run("결합 점수", dict(q="p_combo", ey=0), segs=SEG)
for nm, P in [("1년 ROIC", dict(q="p_roic")), ("3년 최소 ROIC", dict(q="p_roic_min3")), ("가격 조건 없음", dict(ey=0)), ("가격 강화", dict(ey=50)),
              ("부채 조건 없음", dict(de=100)), ("10종목", dict(n=10, hold_keep=20)), ("20종목", dict(n=20, hold_keep=40)), ("30종목", dict(n=30, hold_keep=60)),
              ("분기 교체", dict(months=(3, 6, 9, 12))), ("매년 상위 15", dict(hold_keep=0)),
              ("결합 점수 30종목", dict(q="p_combo", ey=0, n=30, hold_keep=60)), ("결합 점수 1년 ROIC", dict(q="p_combo1", ey=0)), ("업종 안 ROIC 순위", dict(q="p_roic3_sec"))]:
    run(nm, P)
bk = BK["기본"]
run("2년 교체(짝수 해)", books={k: v for k, v in bk.items() if k.year % 2 == 0})
run("2년 교체(홀수 해)", books={k: v for k, v in bk.items() if k.year % 2 == 1})
run("기본 비용 2배", cost=0.002)
run("결합 점수 비용 2배", dict(q="p_combo", ey=0), cost=0.002)
for nm, x in [("SPY", spr[a0:]), ("RSP", A.adj("RSP").pct_change().dropna()[a0:])]:
    for sg, a, b in SEG:
        y = x[x.index.year != 2025] if a == "x" else x[a:b]
        m = A.metrics(y, rf, spr)
        m.update(A.ff_alpha(y, ff))
        ROWS.append(dict(전략=nm, 구간=sg, **m))
        p(f"  {nm:22s} {sg:14s} " + A.fmt_row(m))
pd.DataFrame(ROWS).to_csv(M.RES / "4_us_common.csv", index=False, encoding="utf-8-sig")
for nm in ("기본", "결합 점수"):
    x, y = RET[nm], spr[a0:].reindex(RET[nm].index).fillna(0)
    d = ((1 + x).rolling(756).apply(np.prod, raw=True) - (1 + y).rolling(756).apply(np.prod, raw=True)).dropna()
    p(f"  {nm} 36개월 누적이 SPY보다 높은 날 {(d > 0).mean():.0%}")

# ---------------- 4-2
p("\n[4-2 미국 교체 달, 2013-07-02 이후 같은 기간]")
MON = []
for mth in (3, 6, 9, 12):
    for nm, P in [("기본", {}), ("결합", dict(q="p_combo", ey=0))]:
        r, rec = A.follow(M.us_books(S, {**P, "months": (mth,)}), "멍거", "filed")
        x = r["2013-07-02":]
        m = A.metrics(x, rf, spr)
        m.update(A.ff_alpha(x, ff))
        MON.append(dict(규칙=nm, 달=mth, **m))
        p(f"  {nm} {mth}월 말 " + A.fmt_row(m))
pd.DataFrame(MON).to_csv(M.RES / "4_us_month_common.csv", index=False, encoding="utf-8-sig")

# ---------------- 4-3
p("\n[4-3 무작위 대조, 2013-04 이후, 자료가 있는 종목 안에서 15종목 300번]")


def yr_ret(b_):
    ks, out = sorted(b_), {}
    for i, k in enumerate(ks):
        f = pd.Timestamp(b_[k][0])
        t1 = pd.Timestamp(b_[ks[i + 1]][0]) if i + 1 < len(ks) else spy.index[-1]
        for t in b_[k][1]["멍거"].index:
            s = A.adj(t)
            if s is not None and len(s[:f]):
                out[(k, t)] = s[:t1].iloc[-1] / s[:f].iloc[-1] - 1
    return pd.Series(out)


def drop_top(b_):
    v = yr_ret(b_)
    best = v.nlargest(max(1, int(len(v) * 0.05)))
    top = set(best.index)
    return {k: (f, {"멍거": b["멍거"].drop([t for t in b["멍거"].index if (k, t) in top])}, None) for k, (f, b, h) in b_.items()}, best


rng = np.random.default_rng(20261222)
S3 = S[(S["t0"].dt.month == 3) & (S["p_mcap"] >= 50) & S["roic3"].notna() & S["ey"].notna()]
pool = {t: g["yf"].dropna().tolist() for t, g in S3.groupby("t0") if t.year >= 2013}
p("  자료가 있는 후보 수: " + ", ".join(f"{t.year} {len(v)}" for t, v in pool.items()))
base = {k: v for k, v in bk.items() if k.year >= 2013}
sims = []
for _ in range(300):
    b_ = {t: (base[t][0], {"멍거": pd.Series(1.0, index=list(rng.choice(v, 15, replace=False)))}, None) for t, v in pool.items()}
    r = A.follow(b_, "멍거", "filed")[0][a0:]
    r2 = A.follow(drop_top(b_)[0], "멍거", "filed")[0][a0:]
    sims.append((*stat(r), stat(r2)[0]))
R = pd.DataFrame(sims, columns=["CAGR", "샤프", "대박제거CAGR"])
R.to_csv(M.RES / "4_random_us_pool.csv", index=False, encoding="utf-8-sig")
OUT = []
for nm in ("기본", "결합 점수"):
    bb = {k: v for k, v in BK[nm].items() if k.year >= 2013}
    bx, top = drop_top(bb)
    rx = A.follow(bx, "멍거", "filed")[0][a0:]
    m = A.metrics(rx, rf, spr)
    m.update(A.ff_alpha(rx, ff))
    c, s = stat(RET[nm])
    OUT.append(dict(시장="미국", 전략=nm, CAGR=c, 샤프=s, 무작위중앙=R["CAGR"].median(), 백분위=(R["CAGR"] < c).mean(),
                    샤프중앙=R["샤프"].median(), 샤프백분위=(R["샤프"] < s).mean(), 제거건수=len(top), 제거CAGR=m["CAGR"], 제거FF6t=m["FF6t"],
                    무작위제거중앙=R["대박제거CAGR"].median(), 제거백분위=(R["대박제거CAGR"] < m["CAGR"]).mean()))
    p(f"  {nm}: " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in OUT[-1].items()))
    p("    뺀 것: " + ", ".join(f"{k.year} {t} {v:+.0%}" for (k, t), v in top.items()))

# ---------------- 4-4
p("\n[4-4 ROIC × 이익수익률 3×3 묶음, 동일가중, 연 1회, 비용 전]")
CUT = [(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01)]
GR = []
for i, (qa, qb) in enumerate(CUT):
    for j, (ea, eb) in enumerate(CUT):
        b_, ns = {}, []
        for t, g in S3[S3["t0"].dt.year >= 2013].groupby("t0"):
            g = g.set_index("yf")
            x, y = g["roic3"].rank(pct=True), g["ey"].rank(pct=True)
            pk = g.index[(x > qa) & (x <= qb) & (y > ea) & (y <= eb)]
            b_[t] = (base[t][0], {"멍거": pd.Series(1.0, index=pk)}, None)
            ns.append(len(pk))
        m = A.metrics(A.follow(b_, "멍거", "filed", cost=0.0)[0][a0:], rf, spr)
        GR.append(dict(시장="미국", ROIC=i, 가격=j, 종목=np.mean(ns), CAGR=m["CAGR"], 샤프=m["샤프"], MDD=m["MDD"]))
        Wk, ns = {}, []
        for t, g in G[G["t"].dt.month == 4].groupby("t"):
            g = g.set_index("code")
            g = g[g["mcap"].rank(ascending=False) <= 200]
            g = g[g["roic3"].notna() & g["ey"].notna()]
            x, y = g["roic3"].rank(pct=True), g["ey"].rank(pct=True)
            pk = g.index[(x > qa) & (x <= qb) & (y > ea) & (y <= eb)]
            Wk[t] = pd.Series(1 / len(pk), index=pk)
            ns.append(len(pk))
        rr = L.E.backtest(KR["r"], KR["rf_d"], Wk, cost=0.0, end=KR["end"])["ret"]
        m = A.metrics(rr, KR["rf_d"], KR["bench"])
        GR.append(dict(시장="한국", ROIC=i, 가격=j, 종목=np.mean(ns), CAGR=m["CAGR"], 샤프=m["샤프"], MDD=m["MDD"]))
GR = pd.DataFrame(GR)
GR.to_csv(M.RES / "4_grid.csv", index=False, encoding="utf-8-sig")
for mk in ("미국", "한국"):
    for v in ("CAGR", "샤프", "종목"):
        p(f"  {mk} {v} (행 ROIC 낮음→높음, 열 비쌈→쌈)\n" + GR[GR["시장"] == mk].pivot(index="ROIC", columns="가격", values=v).round(4).to_string())

# ---------------- 4-5
p("\n[4-5 한국 무작위 300번에도 대박 상위 5% 제거]")


def kr_drop(W):
    ts, v = sorted(W), {}
    for i, t in enumerate(ts):
        t1 = ts[i + 1] if i + 1 < len(ts) else KR["end"]
        for c in W[t].index:
            s = KR["cf"][c]
            v[(t, c)] = s[:t1].iloc[-1] / s[:t].iloc[-1] - 1
    v = pd.Series(v)
    top = set(v.nlargest(max(1, int(len(v) * 0.05))).index)
    o = {}
    for t, w in W.items():
        w2 = w.drop([c for c in w.index if (t, c) in top])
        o[t] = w2 / w2.sum() if len(w2) else w2
    return o


def krun(W):
    return L.E.backtest(KR["r"], KR["rf_d"], W, cost=KR["cost"], end=KR["end"])["ret"]


def kst(x):
    return (1 + x).prod() ** (252 / len(x)) - 1


WK, _ = M.kr_pick(G)
rK, rKx = kst(krun(WK)), kst(krun(kr_drop(WK)))
poolk = {}
for t, g in G[G["t"].dt.month == 4].groupby("t"):
    g = g.set_index("code")
    g = g[g["mcap"].rank(ascending=False) <= 200]
    poolk[t] = g.index[g["roic3"].notna() & g["ey"].notna()].tolist()
sims = []
for _ in range(300):
    W = {t: pd.Series(1 / 15, index=list(rng.choice(v, 15, replace=False))) for t, v in poolk.items()}
    sims.append((kst(krun(W)), kst(krun(kr_drop(W)))))
RK = pd.DataFrame(sims, columns=["CAGR", "대박제거CAGR"])
RK.to_csv(M.RES / "4_random_kr_pool.csv", index=False, encoding="utf-8-sig")
OUT.append(dict(시장="한국", 전략="기본", CAGR=rK, 무작위중앙=RK["CAGR"].median(), 백분위=(RK["CAGR"] < rK).mean(), 제거CAGR=rKx,
                무작위제거중앙=RK["대박제거CAGR"].median(), 제거백분위=(RK["대박제거CAGR"] < rKx).mean()))
p("  " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in OUT[-1].items()))
pd.DataFrame(OUT).to_csv(M.RES / "4_random_summary.csv", index=False, encoding="utf-8-sig")
p(f"\n소요 {time.time() - T0:.0f}s")
p.save("4_common_console.txt")
