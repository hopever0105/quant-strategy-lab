# -*- coding: utf-8 -*-
"""보완 2 — 보완 1 결과에서 나온 보완점 전부.

미국: 함정 필터를 빼면 12.1% → 17.6%(6요인 t 2.18), 고배당 안에서 필터 탈락 종목이 통과 종목보다 연 +4.0%(t 2.24)
      → 진짜인지 의심부터. 선택 업종 유틸리티 21%·부동산 18%·에너지 17%, 자주 뽑힌 VZ·MO·OKE·T·PPL, 특별배당(TDG 7.8%) 섞임.
  2-1 필터 없음판의 무작위 대조(같은 통과 종목 = 3년 유지·증가 중 무작위 20, 300번)
  2-2 에너지 제외, 2021~2022(에너지·가치 반등) 제외, 특별배당 의심 제외(배당수익률이 직전 연도 정기 배당 기준보다 1.5배 넘으면 = 최근 1년 배당 ÷ 직전 연도 DPS > 1.5)
  2-3 업종 안 배당수익률 순위(업종 쏠림 없이)
  2-4 교체 달 운 3·6·9·12월(기본·필터 없음)
  2-5 '이익 감소 고배당'만 따로(필터 탈락 종목 중 배당수익률 상위 20) — 되돌림이 진짜면 이것도 좋아야 함
  2-6 필터 없음 + 순이익 > 0(적자 고배당만 빼기) + 30종목
한국: 함정 필터·연속 3년이 일하고 성과가 2022 이후에 몰림
  2-7 교체 달 운 4·5·6·7·10월(기본)
  2-8 연속 5년 + 시총 상위 300, 연속 3년 + 시총 상위 300 + 30종목, 배당성향 ≤ 60%, 순이익 증가 대신 '감소 30% 이내'
  2-9 2022 이후만 / 2021까지만 따로 무작위 대조 백분위(기간 쏠림 확인)
결과: results/2_rev2_console.txt, 2_rev2_summary.csv, 2_month_luck.csv, 2_random_*.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dv_lib as M  # noqa: E402

A = M.A
KEY = M.KEY
t0_ = time.time()
p = M.Out()
M.touch_queue("보완 2 실행 중")
L, KR = A.kr_ctx()
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()
S = M.us_panel()
S = S[S["t0"] >= pd.Timestamp("2013-01-01")].copy()
S["dy_jump"] = (S["div_ttm"] / S["dps_y0"]).where(S["dps_y0"] > 0)
S["p_dy_sec"] = S.groupby(["t0", "sector"])["dy"].rank(pct=True) * 100
sec, nmK = M.GB.kr_sector()
rbk = [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")]
G = M.kr_G(KR, rbk)
G = G[G["t"] >= pd.Timestamp("2017-04-01")]
bi = KR["bench"]
rng = np.random.default_rng(20261125)
ROWS, LUCK = [], []
SCHD = M.us_bench("SCHD", spr.index)


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1, x.mean() / x.std() * np.sqrt(252)


def us_run(nm, P=None, data=None, books=None, segs=True):
    bk = books if books is not None else M.us_books(S if data is None else data, P)
    r, rec = A.follow(bk, KEY, "filed")
    r = r[r.index >= pd.Timestamp("2013-04-02")]
    m = A.metrics(r, rf, spr.reindex(r.index))
    m.update(A.ff_alpha(r, ff))
    ex = (r - SCHD.reindex(r.index)).dropna()
    m["SCHD초과"], m["SCHDt"] = ex.mean() * 252, ex.mean() / ex.std() * np.sqrt(len(ex))
    m["회전율"] = rec["turnover"].sum() / (len(r) / 252) / 2
    m["거래 수"] = rec["trades"].sum()
    ROWS.append(dict(시장="미국", 전략=nm, **m))
    p(f"  {nm:34s} " + A.fmt_row(m) + f" | SCHD 대비 {m['SCHD초과']:+.1%}(t {m['SCHDt']:+.2f})")
    if segs:
        p(f"  {'':34s} 구간: 앞 ~2019 {stat(r[:'2019-12-31'])[0]:.1%} / 뒤 2020~ {stat(r['2020-01-01':])[0]:.1%} / 2021~22 제외 {stat(r[~r.index.year.isin([2021, 2022])])[0]:.1%} / 2025 제외 {stat(r[r.index.year != 2025])[0]:.1%}")
    return r, bk


def kr_run(nm, P=None, cost=None, W=None):
    if W is None:
        W, _ = M.kr_pick(G, sec, P)
    W = {t: w for t, w in W.items() if len(w)}
    bt, m0 = L.run(KR, W, cost=cost)
    r = bt["ret"]
    m = A.metrics(r, KR["rf_d"], bi)
    m2 = L.E.metrics(r, KR["rf_d"], bi)
    m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
    m["회전율"], m["거래 수"] = m0.get("연 회전율(편도)"), m0.get("거래 수")
    ROWS.append(dict(시장="한국", 전략=nm, **m))
    p(f"  {nm:34s} " + A.fmt_row(m))
    p(f"  {'':34s} 구간: 앞 ~2021 {stat(r[:'2021-12-31'])[0]:.1%} / 뒤 2022~ {stat(r['2022-01-01':])[0]:.1%} / 2025 제외 {stat(r[r.index.year != 2025])[0]:.1%}")
    return r, W


# ======================= 미국
p("[미국 — 보완 2] (2013-04~2026-11, SPY 14.2%, SCHD 13.0%)")
rB, bkB = us_run("기본(함정 필터)")
rN, bkN = us_run("필터 없음(보완 1)", dict(trap=None))
for nm, P in [("필터 없음 + 에너지 제외", dict(trap=None, sector_ex=("에너지",))),
              ("필터 없음 + 유틸·부동산·에너지 제외", dict(trap=None, sector_ex=("에너지", "유틸리티", "부동산"))),
              ("필터 없음 + 순이익 > 0 + 30종목", dict(trap="ni_pos", payout_max=99, n=30, hold_keep=60)),
              ("필터 없음 + 업종 안 배당수익률 순위", dict(trap=None, score="p_dy_sec"))]:
    us_run(nm, P)
Sx = S[~(S["dy_jump"] > 1.5)]
us_run("필터 없음 + 특별배당 의심 제외", dict(trap=None), data=Sx)
Sf = S.copy()
fail = ~((Sf["ni_ttm"] > 0) & (Sf["ni_g_ttm"].fillna(-1) >= 0) & (Sf["payout"] <= 1.0)).fillna(False)
Sf = Sf[fail]
us_run("이익 감소·함정 판정 종목만(배당 상위 20)", dict(trap=None), data=Sf)
p(f"  특별배당 의심(최근 1년 배당 ÷ 직전 연도 DPS > 1.5) 행 비율 {(S['dy_jump'] > 1.5).mean():.1%}")
# 무작위(필터 없음 통과 종목 중)
P0 = {**M.UDEF, "trap": None}
pool = {t: g.set_index("yf").index[M.us_mask(g.set_index("yf"), P0)].tolist() for t, g in S.groupby("t0") if t.month == 3}
sims = []
for k in range(300):
    bkr = {t0: (f, {KEY: pd.Series(1.0, index=list(rng.choice(pool[t0], size=min(20, len(pool[t0])), replace=False)))}, None)
           for t0, (f, b, h) in bkN.items() if len(pool[t0])}
    rr, _ = A.follow(bkr, KEY, "filed")
    sims.append(stat(rr[rr.index >= pd.Timestamp("2013-04-02")]))
c = np.array([s_[0] for s_ in sims])
sh = np.array([s_[1] for s_ in sims])
pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(M.RES / "2_random_us_nofilter.csv", index=False, encoding="utf-8-sig")
rs = stat(rN)
p(f"  무작위 20종목(3년 유지·증가 종목 중, 필터 없음과 같은 풀, 300번): 필터 없음 {rs[0]:.1%} vs 중앙 {np.median(c):.1%} → CAGR 백분위 {(c < rs[0]).mean():.0%}, 샤프 백분위 {(sh < rs[1]).mean():.0%}")
p("\n  교체 달 운(2014-01 이후, 신호 달)")
for nm, P in [("기본", {}), ("필터 없음", dict(trap=None))]:
    o = []
    for mth in (3, 6, 9, 12):
        r, _ = A.follow(M.us_books(S, {**P, "months": (mth,)}), KEY, "filed")
        r = r[r.index >= pd.Timestamp("2014-01-01")]
        cc, _ = stat(r)
        o.append(f"{mth}월 {cc:.1%}")
        LUCK.append(dict(시장="미국", 설정=nm, 달=mth, CAGR=cc))
    p(f"  {nm:10s} " + ", ".join(o) + f"  (SPY {stat(spr['2014-01-01':])[0]:.1%}, SCHD {stat(SCHD['2014-01-01':].dropna())[0]:.1%})")
m6 = A.ff_alpha(rN, ff)
p("  필터 없음 6요인 노출: " + ", ".join(f"{c_} {m6['β' + c_]:+.2f}(t {m6['t' + c_]:+.1f})" for c_ in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
YU = A.yearly({"기본": rB, "필터 없음": rN, "SPY": spr.reindex(rB.index), "SCHD": SCHD.reindex(rB.index)})
p("  연도별: " + "; ".join(f"{y.year if hasattr(y, 'year') else y} 기본 {r_['기본']:+.0%}·없음 {r_['필터 없음']:+.0%}·SPY {r_['SPY']:+.0%}" for y, r_ in YU.iterrows()))

# ======================= 한국
p("\n[한국 — 보완 2] (2017-05~2026-10, 코스피 10.5%)")
rKB, WKB = kr_run("기본(보완 1과 같음)")
for nm, P in [("연속 5년 + 시총 상위 300", dict(streak=5, top=300)), ("연속 3년 + 시총 상위 300 + 30종목", dict(top=300, n=30, hold_keep=60)),
              ("배당성향 ≤ 60%", dict(payout_max=0.6))]:
    kr_run(nm, P)
G2 = G.copy()
G2["ni_prev"] = G2["ni_prev"] * 0.7          # '순이익 감소 30% 이내'를 같은 함수로: ni ≥ 0.7 × ni_prev
_G = G
G = G2
kr_run("순이익 감소 30% 이내 허용", {})
G = _G
p("\n  교체 달 운(2018-01 이후, 리밸런싱 달)")
o = []
for mth in (4, 5, 6, 7, 10):
    W_, _ = M.kr_pick(G, sec, {"months": (mth,)})
    W_ = {t: w for t, w in W_.items() if len(w)}
    r = L.run(KR, W_)[0]["ret"]
    r = r[r.index >= pd.Timestamp("2018-01-01")]
    cc, _ = stat(r)
    o.append(f"{mth}월 {cc:.1%}")
    LUCK.append(dict(시장="한국", 설정="기본", 달=mth, CAGR=cc))
p(f"  기본 " + ", ".join(o) + f"  (코스피 {stat(bi['2018-01-01':KR['end']])[0]:.1%})")
# 기간별 무작위 백분위(보완 1 분포와 같은 방식, 기간만 나눠 다시)
pools = {}
for t, g in G.groupby("t"):
    if t.month != 4:
        continue
    g = g.set_index("code")
    g = g[g["mcap"].rank(ascending=False) <= 200]
    ok = (g["dy"] > 0) & (g["streak"] >= 3) & (g["ni"] > 0) & (g["ni"] >= g["ni_prev"]) & (g["payout"] <= 1.0)
    pools[t] = g.index[ok.fillna(False)].tolist()
simA, simB = [], []
for k in range(300):
    Wr = {t: pd.Series(1 / min(20, len(v)), index=list(rng.choice(v, size=min(20, len(v)), replace=False))) for t, v in pools.items() if len(v)}
    rr = L.E.backtest(KR["r"], KR["rf_d"], Wr, cost=KR["cost"], end=KR["end"])["ret"]
    simA.append(stat(rr[:"2021-12-31"])[0])
    simB.append(stat(rr["2022-01-01":])[0])
simA, simB = np.array(simA), np.array(simB)
pd.DataFrame(dict(앞=simA, 뒤=simB)).to_csv(M.RES / "2_random_kr_split.csv", index=False, encoding="utf-8-sig")
a0, b0 = stat(rKB[:"2021-12-31"])[0], stat(rKB["2022-01-01":])[0]
p(f"  기간별 무작위(같은 통과 종목 중 20, 300번): 앞 ~2021 기본 {a0:.1%} vs 중앙 {np.median(simA):.1%}(백분위 {(simA < a0).mean():.0%}), 뒤 2022~ {b0:.1%} vs {np.median(simB):.1%}(백분위 {(simB < b0).mean():.0%})")

pd.DataFrame(ROWS).to_csv(M.RES / "2_rev2_summary.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(LUCK).to_csv(M.RES / "2_month_luck.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(us_base=rB, us_nofilter=rN, kr_base=rKB), M.WORK / "ret2.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("2_rev2_console.txt")
M.touch_queue("보완 2까지")
M.log("보완 2 완료 → results/2_rev2_console.txt")
