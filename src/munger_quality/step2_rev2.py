# -*- coding: utf-8 -*-
"""보완 2 — 보완 1 결과를 보고 떠오른 보완점 전부.

  2-1 '훌륭한 기업을 적정 가격에' 결합 점수: 3년 평균 ROIC 백분위와 이익수익률 백분위 평균(ROIC > 0만) 높은 순 → 보완 1에서 가격 조건이 수익을 좌우했으므로
  2-2 교체 달 운: 연 1회 교체 달을 미국 3·6·9·12월 / 한국 4·5·6·7·10월로 바꿔 보기(2년 교체가 크게 나빠 시점 운 의심)
  2-3 업종 안 ROIC 순위(업종 중립): 업종 쏠림이 성과인지 품질 선택인지
  2-4 결합 점수 무작위 대조(같은 유니버스·교체 주기 무작위 300번)
  2-5 한국: 1년 ROIC가 3년 평균보다 나았으므로 1년 ROIC + 결합 점수
결과: results/2_rev2_console.txt, 2_rev2_summary.csv, 2_random_*.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_lib as M  # noqa: E402

A = M.A
t0_ = time.time()
p = M.Out()
M.touch_queue("보완 2 실행 중")
L, KR = A.kr_ctx()
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()
S = M.us_panel().copy()
G = pd.read_pickle(M.WORK / "kr_G.pkl").copy()
bi = KR["bench"]
rng = np.random.default_rng(20261125)
ROWS = []
SEGU = (("전체", None, None), ("앞 ~2018", None, "2018-12-31"), ("뒤 2019~", "2019-01-01", None), ("2025 제외", "x", None))
SEGK = (("전체", None, None), ("앞 ~2020", None, "2020-12-31"), ("뒤 2021~", "2021-01-01", None), ("2025 제외", "x", None))

# 결합 점수·업종 중립 열
S["combo"] = ((S["p_roic3"] + S["p_ey"]) / 2).where(S["roic3"] > 0)
S["p_combo"] = S.groupby("t0")["combo"].rank(pct=True) * 100
S["combo1"] = ((S["p_roic"] + S["p_ey"]) / 2).where(S["roic"] > 0)
S["p_combo1"] = S.groupby("t0")["combo1"].rank(pct=True) * 100
S["roic3_sec"] = S["roic3"]
S["p_roic3_sec"] = S.groupby(["t0", "sector"])["roic3"].rank(pct=True) * 100
for q in ("roic3", "roic", "ey"):
    G["r_" + q] = G.groupby("t")[q].rank(pct=True)
G["combo"] = ((G["r_roic3"] + G["r_ey"]) / 2).where(G["roic3"] > 0)
G["combo1"] = ((G["r_roic"] + G["r_ey"]) / 2).where(G["roic"] > 0)


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1, x.mean() / x.std() * np.sqrt(252)


def us_run(nm, P=None, show_all=False, books=None):
    bk = books if books is not None else M.us_books(S, P)
    r, rec = A.follow(bk, "멍거", "filed")
    for sg, a, b in (SEGU if show_all else SEGU[:1]):
        x = r[r.index.year != 2025] if a == "x" else r[a:b]
        m = A.metrics(x, rf, spr)
        m.update(A.ff_alpha(x, ff))
        if sg == "전체":
            m["회전율"] = rec["turnover"].sum() / (len(r) / 252) / 2
            m["거래 수"] = rec["trades"].sum()
        ROWS.append(dict(시장="미국", 전략=nm, 구간=sg, **m))
        p(f"  {nm:30s} {sg:8s} " + A.fmt_row(m))
    return r, bk


def kr_run(nm, P=None, show_all=False):
    W, rec = M.kr_pick(G, P)
    bt, m0 = L.run(KR, W)
    r = bt["ret"]
    for sg, a, b in (SEGK if show_all else SEGK[:1]):
        x = r[r.index.year != 2025] if a == "x" else r[a:b]
        m = A.metrics(x, KR["rf_d"], bi)
        m2 = L.E.metrics(x, KR["rf_d"], bi)
        m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
        if sg == "전체":
            m["회전율"], m["거래 수"] = m0.get("연 회전율(편도)"), m0.get("거래 수")
        ROWS.append(dict(시장="한국", 전략=nm, 구간=sg, **m))
        p(f"  {nm:30s} {sg:8s} " + A.fmt_row(m))
    return r, W


p("[미국 — 보완 2]")
rC, bkC = us_run("결합 점수(ROIC 3년 + 이익수익률) 15", dict(q="p_combo", ey=0), show_all=True)
us_run("결합 점수 30", dict(q="p_combo", ey=0, n=30, hold_keep=60))
us_run("결합 점수(1년 ROIC) 15", dict(q="p_combo1", ey=0))
us_run("업종 안 ROIC 순위 15", dict(q="p_roic3_sec"))
p("  교체 달 바꾸기(연 1회):")
MON = []
for mth in (3, 6, 9, 12):
    for nm, P in [("기본", {}), ("결합", dict(q="p_combo", ey=0))]:
        r, _ = us_run(f"{nm} {mth}월 말 교체", {**P, "months": (mth,)})
        MON.append(dict(시장="미국", 규칙=nm, 달=mth, CAGR=stat(r)[0]))
pool = {t: g.loc[g["p_mcap"] >= 50, "yf"].dropna().tolist() for t, g in S.groupby("t0") if t.month == 3}
sims = []
for k in range(300):
    bkr = {t0: (f, {"멍거": pd.Series(1.0, index=list(rng.choice(pool[t0], size=15, replace=False)))}, None) for t0, (f, b, h) in bkC.items()}
    rr, _ = A.follow(bkr, "멍거", "filed")
    sims.append(stat(rr))
c = np.array([s[0] for s in sims])
sh = np.array([s[1] for s in sims])
pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(M.RES / "2_random_us.csv", index=False, encoding="utf-8-sig")
real = stat(rC)
p(f"  결합 점수 무작위 대조(시총 상위 절반 15종목, 3월, 300번): {real[0]:.1%} vs 중앙 {np.median(c):.1%} (백분위 {(c < real[0]).mean():.0%}), 샤프 백분위 {(sh < real[1]).mean():.0%}")
m6 = A.ff_alpha(rC, ff)
p("  결합 점수 6요인 노출: " + ", ".join(f"{k} {m6['β' + k]:+.2f}(t {m6['t' + k]:+.1f})" for k in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))

p("\n[한국 — 보완 2]")
rKC, WKC = kr_run("결합 점수(ROIC 3년 + 이익수익률) 15", dict(q="combo", ey=0), show_all=True)
kr_run("결합 점수(1년 ROIC) 15", dict(q="combo1", ey=0), show_all=True)
kr_run("1년 ROIC 15", dict(q="roic"), show_all=True)
kr_run("결합 점수 30", dict(q="combo", ey=0, n=30, hold_keep=60))
p("  교체 달 바꾸기(연 1회):")
for mth in (4, 5, 6, 7, 10):
    for nm, P in [("기본", {}), ("결합", dict(q="combo", ey=0))]:
        r, _ = kr_run(f"{nm} {mth}월 말 교체", {**P, "months": (mth,)})
        MON.append(dict(시장="한국", 규칙=nm, 달=mth, CAGR=stat(r)[0]))
pd.DataFrame(MON).to_csv(M.RES / "2_month_luck.csv", index=False, encoding="utf-8-sig")
tops = {t: g.set_index("code")["mcap"].nlargest(200).index.tolist() for t, g in G.groupby("t") if t.month == 4}
sims = []
for k in range(300):
    Wr = {t: pd.Series(1 / 15, index=list(rng.choice(v, size=15, replace=False))) for t, v in tops.items()}
    bt = L.E.backtest(KR["r"], KR["rf_d"], Wr, cost=KR["cost"], end=KR["end"])
    sims.append(stat(bt["ret"]))
c = np.array([s[0] for s in sims])
pd.DataFrame(dict(CAGR=c)).to_csv(M.RES / "2_random_kr.csv", index=False, encoding="utf-8-sig")
real = stat(rKC)
p(f"  결합 점수 무작위 대조(시총 상위 200 15종목, 4월, 300번): {real[0]:.1%} vs 중앙 {np.median(c):.1%} (백분위 {(c < real[0]).mean():.0%})")

pd.DataFrame(ROWS).to_csv(M.RES / "2_rev2_summary.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(us=rC, kr=rKC), M.WORK / "ret2.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("2_rev2_console.txt")
M.touch_queue("보완 2까지")
M.log("보완 2 완료 → results/2_rev2_console.txt")
