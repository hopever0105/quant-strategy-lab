# -*- coding: utf-8 -*-
"""보완 2 — 보완 1 결과에서 나온 보완점 전부.

미국: 보완 1에서 FCF 수익률 요인 롱숏은 약하게 플러스(t 1.3)인데 15종목 상위 집중은 무작위 26% 백분위
      → 맨 위 극단값(GM 2020 25%, 정유·철강 2023 20% 안팎 = 경기 고점 이익)이 문제라는 의심.
  2-1 너무 싼 종목 빼기: FCF 수익률 상한 15%·10%
  2-2 일시 급등 빼기: 이번 FCF 수익률이 3년 평균의 2배 넘으면 제외
  2-3 업종 안 FCF 수익률 순위(업종 쏠림 없이 '그 업종에서 싼 것')
  2-4 ROE 순위만(FCF 수익률은 > 0 조건만) — 보완 1에서 ROE 강화가 나았던 이유가 품질인지
  2-5 좋았던 설정 결합: ROE ≥ 70 + 30종목, FCF·ROE 반반 + 30종목, 상한 15% + ROE ≥ 70
  2-6 교체 달 운: 3·6·9·12월(기본·ROE ≥ 70)
  2-7 좋은 설정의 무작위 대조(같은 종목 수의 무작위, 300번)
한국: 보완 1에서 FCF 수익률 요인 자체는 마이너스(t −0.63), ROE 조건이 성과를 좌우(FCF·ROE 반반 10.1%)
  2-8 ROE 순위만 / FCF·ROE 가중 0.3·0.7 / 반반 20·30종목 / 반반 + 시총 상위 100 / ROE ≥ 70 + 20종목
  2-9 일시 급등 빼기·FCF 수익률 상한 20%(한국 분포 맞춤)
  2-10 교체 달 운: 4·5·6·7·10월(기본·반반)
  2-11 반반 점수 무작위 대조(보완 1과 같은 무작위 분포 재사용 — 같은 유니버스·같은 교체) + 20종목 무작위
결과: results/2_rev2_console.txt, 2_rev2_summary.csv, 2_month_luck.csv, 2_random_*.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gb_lib as M  # noqa: E402

A = M.A
t0_ = time.time()
p = M.Out()
M.touch_queue("보완 2 실행 중")
L, KR = A.kr_ctx()
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()
S = M.us_panel(True)
sec, nmK = M.kr_sector()
rbk = [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")]
G = M.kr_G(KR, rbk)
bi = KR["bench"]
rng = np.random.default_rng(20261125)
ROWS, LUCK = [], []
SEGU = (("전체", None, None), ("앞 ~2018", None, "2018-12-31"), ("뒤 2019~", "2019-01-01", None), ("2025 제외", "x", None))
SEGK = (("전체", None, None), ("앞 ~2020", None, "2020-12-31"), ("뒤 2021~", "2021-01-01", None), ("2025 제외", "x", None))
KEY = "그린버그"


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1, x.mean() / x.std() * np.sqrt(252)


def seg_str(r, segs, bench_rf, bench):
    o = []
    for sg, a, b in segs[1:]:
        x = r[r.index.year != 2025] if a == "x" else r[a:b]
        o.append(f"{sg} {stat(x)[0]:.1%}")
    return " / ".join(o)


def us_run(nm, P=None, cost=0.001, books=None, segs=True):
    bk = books if books is not None else M.us_books(S, P)
    r, rec = A.follow(bk, KEY, "filed", cost=cost)
    m = A.metrics(r, rf, spr)
    m.update(A.ff_alpha(r, ff))
    m["회전율"] = rec["turnover"].sum() / (len(r) / 252) / 2
    m["거래 수"] = rec["trades"].sum()
    ROWS.append(dict(시장="미국", 전략=nm, 구간="전체", **m))
    p(f"  {nm:34s} " + A.fmt_row(m))
    if segs:
        p(f"  {'':34s} 구간: " + seg_str(r, SEGU, rf, spr))
    return r, bk


def kr_run(nm, P=None, cost=None, W=None, segs=True):
    if W is None:
        W, _ = M.kr_pick(G, sec, P)
    bt, m0 = L.run(KR, W, cost=cost)
    r = bt["ret"]
    m = A.metrics(r, KR["rf_d"], bi)
    m2 = L.E.metrics(r, KR["rf_d"], bi)
    m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
    m["회전율"], m["거래 수"] = m0.get("연 회전율(편도)"), m0.get("거래 수")
    ROWS.append(dict(시장="한국", 전략=nm, 구간="전체", **m))
    p(f"  {nm:34s} " + A.fmt_row(m))
    if segs:
        p(f"  {'':34s} 구간: " + seg_str(r, SEGK, KR["rf_d"], bi))
    return r, W


def us_random(bk, n, tag, real):
    pool = {t: g.loc[(g["p_mcap"] >= 50) & (g["sector"] != "금융"), "yf"].dropna().tolist() for t, g in S.groupby("t0")}
    sims = []
    for k in range(300):
        bkr = {t0: (f, {KEY: pd.Series(1.0, index=list(rng.choice(pool[t0], size=n, replace=False)))}, None) for t0, (f, b, h) in bk.items()}
        rr, _ = A.follow(bkr, KEY, "filed")
        sims.append(stat(rr))
    c = np.array([s_[0] for s_ in sims])
    sh = np.array([s_[1] for s_ in sims])
    pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(M.RES / f"2_random_us_{tag}.csv", index=False, encoding="utf-8-sig")
    rs = stat(real)
    p(f"  무작위 {n}종목 대조({tag}, 300번): 실제 {rs[0]:.1%} vs 중앙 {np.median(c):.1%} → CAGR 백분위 {(c < rs[0]).mean():.0%}, 샤프 백분위 {(sh < rs[1]).mean():.0%}")


# ======================= 미국
p("[미국 — 보완 2] (고친 패널, SPY 14.1%)")
rB, bkB = us_run("기본(보완 1과 같음)")
for nm, P in [("FCF 수익률 상한 15%", dict(fy_cap=0.15)), ("FCF 수익률 상한 10%", dict(fy_cap=0.10)),
              ("일시 급등 제외(3년 평균의 2배 초과)", dict(spike=2.0)), ("상한 15% + 일시 급등 제외", dict(fy_cap=0.15, spike=2.0)),
              ("업종 안 FCF 수익률 순위", dict(score="fy_sec")), ("ROE 순위만(FCF > 0 조건)", dict(score="roe")),
              ("ROE ≥ 70 + 30종목", dict(roe=70, n=30, hold_keep=60)), ("FCF·ROE 반반 + 30종목", dict(score="combo", n=30, hold_keep=60)),
              ("상한 15% + ROE ≥ 70", dict(fy_cap=0.15, roe=70)), ("업종 안 순위 + ROE ≥ 70", dict(score="fy_sec", roe=70))]:
    us_run(nm, P)
p("\n  교체 달 운(연 1회, 신호 달)")
for nm, P in [("기본", {}), ("ROE ≥ 70", dict(roe=70)), ("30종목", dict(n=30, hold_keep=60))]:
    o = []
    for mth in (3, 6, 9, 12):
        r, _ = A.follow(M.us_books(S, {**P, "months": (mth,)}), KEY, "filed")
        r = r[r.index >= pd.Timestamp("2013-01-01")]
        c, _ = stat(r)
        o.append(f"{mth}월 {c:.1%}")
        LUCK.append(dict(시장="미국", 설정=nm, 달=mth, CAGR_2013부터=c))
    p(f"  {nm:14s} " + ", ".join(o) + f"  (2013-01 이후, SPY {stat(spr['2013-01-01':])[0]:.1%})")
p("")
r70, bk70 = us_run("ROE ≥ 70(무작위 대조용)", dict(roe=70), segs=False)
us_random(bk70, 15, "roe70_15", r70)
r30, bk30 = us_run("30종목(무작위 대조용)", dict(n=30, hold_keep=60), segs=False)
us_random(bk30, 30, "n30", r30)

# ======================= 한국
p("\n[한국 — 보완 2] (코스피 8.9%)")
rKB, _ = kr_run("기본(보완 1과 같음)")
rKC, WC = kr_run("FCF·ROE 반반(보완 1)", dict(score="combo"))
for nm, P in [("ROE 순위만(FCF > 0 조건)", dict(score="roe")), ("FCF 0.3·ROE 0.7", dict(score="combo", wscore=0.3)),
              ("FCF 0.7·ROE 0.3", dict(score="combo", wscore=0.7)), ("반반 20종목", dict(score="combo", n=20, hold_keep=40)),
              ("반반 30종목", dict(score="combo", n=30, hold_keep=60)), ("반반 + 시총 상위 100", dict(score="combo", top=100)),
              ("ROE ≥ 70 + 20종목", dict(roe=70, n=20, hold_keep=40)), ("기본 + 일시 급등 제외", dict(spike=2.0)),
              ("기본 + FCF 수익률 상한 20%", dict(fy_cap=0.20)), ("반반 + 일시 급등 제외", dict(score="combo", spike=2.0)),
              ("반반 + 비용 2배", dict(score="combo"))]:
    kr_run(nm, P, cost=0.005 if "비용" in nm else None)
p("\n  교체 달 운(연 1회, 리밸런싱 달)")
for nm, P in [("기본", {}), ("반반", dict(score="combo")), ("ROE 순위만", dict(score="roe"))]:
    o = []
    for mth in (4, 5, 6, 7, 10):
        W_, _ = M.kr_pick(G, sec, {**P, "months": (mth,)})
        bt, _ = L.run(KR, W_)
        r = bt["ret"]
        r = r[r.index >= pd.Timestamp("2016-01-01")]
        c, _ = stat(r)
        o.append(f"{mth}월 {c:.1%}")
        LUCK.append(dict(시장="한국", 설정=nm, 달=mth, CAGR_2016부터=c))
    p(f"  {nm:14s} " + ", ".join(o) + f"  (2016-01 이후, 코스피 {stat(bi['2016-01-01':KR['end']])[0]:.1%})")
# 무작위: 보완 1 분포(15종목) 재사용 + 20종목 새로
R1 = pd.read_csv(M.RES / "1_random_kr.csv")
for nm, r in [("반반 15종목", rKC)]:
    c0, s0 = stat(r)
    p(f"  무작위 15종목 대조(보완 1 분포 재사용): {nm} {c0:.1%} vs 중앙 {R1['CAGR'].median():.1%} → CAGR 백분위 {(R1['CAGR'] < c0).mean():.0%}, 샤프 백분위 {(R1['샤프'] < s0).mean():.0%}")
tops = {}
for t, g in G.groupby("t"):
    if t.month != 4:
        continue
    g = g.set_index("code")
    g = g[g["mcap"].rank(ascending=False) <= 200]
    tops[t] = [c_ for c_ in g.index if sec.get(c_, "분류 없음") != "금융"]
W20, _ = M.kr_pick(G, sec, dict(score="combo", n=20, hold_keep=40))
r20 = L.run(KR, W20)[0]["ret"]
sims = []
for k in range(300):
    Wr = {t: pd.Series(1 / 20, index=list(rng.choice(v, size=20, replace=False))) for t, v in tops.items()}
    sims.append(stat(L.E.backtest(KR["r"], KR["rf_d"], Wr, cost=KR["cost"], end=KR["end"])["ret"]))
c = np.array([s_[0] for s_ in sims])
sh = np.array([s_[1] for s_ in sims])
pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(M.RES / "2_random_kr_n20.csv", index=False, encoding="utf-8-sig")
c0, s0 = stat(r20)
p(f"  무작위 20종목 대조(300번): 반반 20종목 {c0:.1%} vs 중앙 {np.median(c):.1%} → CAGR 백분위 {(c < c0).mean():.0%}, 샤프 백분위 {(sh < s0).mean():.0%}")

pd.DataFrame(ROWS).to_csv(M.RES / "2_rev2_summary.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(LUCK).to_csv(M.RES / "2_month_luck.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(us_base=rB, us_roe70=r70, us_n30=r30, kr_base=rKB, kr_combo=rKC, kr_combo20=r20), M.WORK / "ret2.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("2_rev2_console.txt")
M.touch_queue("보완 2까지")
M.log("보완 2 완료 → results/2_rev2_console.txt")
