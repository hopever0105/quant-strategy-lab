# -*- coding: utf-8 -*-
"""보완 1 — 기본 결과를 보고 떠오른 보완점 전부.

미국(기본 12.1%, SPY 14.2%, SCHD와 같은 것, MDD −48.6%, 유틸리티·금융·부동산 55%):
  1-1 연속 유지·증가 햇수 1(배당만 줌)·5, 함정 필터 없음 / 순이익 > 0만 / 배당성향 ≤ 80%
  1-2 금리 민감 업종(유틸리티·부동산) 제외, 금융도 제외, 시총 상위 절반만
  1-3 종목 수 10·30·50, 분기 교체, 버퍼 없음, 배당수익률 상한 10%
  1-4 비용 2배, 기간 앞·뒤·2025 제외, 6요인 노출 비교
  1-5 무작위 대조: 같은 통과 조건 종목(3년 유지·증가 + 함정 필터) 중 무작위 20 / 배당 주는 S&P500 종목 중 무작위 20 (300번씩)
  1-6 배당수익률 요인 자체: 배당 주는 종목 중 배당수익률 상위 30% − 하위 30%(분기, 비용 전), 함정 필터 통과 vs 탈락 종목 비교
한국(기본 11.4%, 코스피 10.5%, MDD −52.7%):
  1-7 연속 햇수 1·5, 함정 필터 없음 / 순이익 > 0만 / 배당성향 ≤ 80%, 금융 제외, 종목 수 10·30, 시총 상위 100·300·500, 버퍼 없음, 비용 2배, 기간 분할
  1-8 무작위 대조(같은 통과 조건 중 무작위 20 / 시총 상위 200 무작위 20), 배당수익률 롱숏, 업종 비중 확인
결과: results/1_rev1_console.txt, 1_rev1_summary.csv, 1_random_*.csv, 1_ls_*.csv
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
M.touch_queue("보완 1 실행 중")
L, KR = A.kr_ctx()
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()
S = M.us_panel()
S = S[S["t0"] >= pd.Timestamp("2013-01-01")]
sec, nmK = M.GB.kr_sector()
rbk = [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")]
G = M.kr_G(KR, rbk)
G = G[G["t"] >= pd.Timestamp("2017-04-01")]
bi = KR["bench"]
rng = np.random.default_rng(20261124)
ROWS = []
SEGU = (("전체", None, None), ("앞 ~2019", None, "2019-12-31"), ("뒤 2020~", "2020-01-01", None), ("2025 제외", "x", None))
SEGK = (("전체", None, None), ("앞 ~2021", None, "2021-12-31"), ("뒤 2022~", "2022-01-01", None), ("2025 제외", "x", None))
SCHD = M.us_bench("SCHD", spr.index)


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1, x.mean() / x.std() * np.sqrt(252)


def us_run(nm, P=None, cost=0.001, books=None, show_all=False):
    bk = books if books is not None else M.us_books(S, P)
    r, rec = A.follow(bk, KEY, "filed", cost=cost)
    r = r[r.index >= pd.Timestamp("2013-04-02")]
    out = []
    for sg, a, b in (SEGU if show_all else SEGU[:1]):
        x = r[r.index.year != 2025] if a == "x" else r[a:b]
        m = A.metrics(x, rf, spr.reindex(x.index))
        m.update(A.ff_alpha(x, ff))
        ex = (x - SCHD.reindex(x.index)).dropna()
        m["SCHD초과"], m["SCHDt"] = ex.mean() * 252, ex.mean() / ex.std() * np.sqrt(len(ex))
        if sg == "전체":
            m["회전율"] = rec["turnover"].sum() / (len(r) / 252) / 2
            m["거래 수"] = rec["trades"].sum()
        ROWS.append(dict(시장="미국", 전략=nm, 구간=sg, **m))
        out.append((sg, m))
    for sg, m in out:
        p(f"  {nm:28s} {sg:8s} " + A.fmt_row(m) + f" | SCHD 대비 {m['SCHD초과']:+.1%}(t {m['SCHDt']:+.2f})")
    return r, bk


def kr_run(nm, P=None, cost=None, show_all=False, W=None):
    if W is None:
        W, _ = M.kr_pick(G, sec, P)
    W = {t: w for t, w in W.items() if len(w)}
    bt, m0 = L.run(KR, W, cost=cost)
    r = bt["ret"]
    for sg, a, b in (SEGK if show_all else SEGK[:1]):
        x = r[r.index.year != 2025] if a == "x" else r[a:b]
        m = A.metrics(x, KR["rf_d"], bi)
        m2 = L.E.metrics(x, KR["rf_d"], bi)
        m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
        if sg == "전체":
            m["회전율"], m["거래 수"] = m0.get("연 회전율(편도)"), m0.get("거래 수")
        ROWS.append(dict(시장="한국", 전략=nm, 구간=sg, **m))
        p(f"  {nm:28s} {sg:8s} " + A.fmt_row(m))
    return r, W


# ======================= 미국
p("[미국 — 보완 1] (2013-04~2026-11, SPY 14.2%, SCHD 13.0%)")
rU, bkU = us_run("기본(3년·함정 필터·20)", show_all=True)
for nm, P in [("연속 1년(배당만 줌)", dict(streak=1)), ("연속 5년", dict(streak=5)), ("함정 필터 없음", dict(trap=None)),
              ("함정: 순이익 > 0만", dict(trap="ni_pos")), ("배당성향 ≤ 80%", dict(payout_max=0.8)),
              ("유틸리티·부동산 제외", dict(sector_ex=("유틸리티", "부동산"))), ("유틸리티·부동산·금융 제외", dict(sector_ex=("유틸리티", "부동산", "금융"))),
              ("시총 상위 절반만", dict(mcap=50)), ("10종목", dict(n=10, hold_keep=20)), ("30종목", dict(n=30, hold_keep=60)),
              ("50종목", dict(n=50, hold_keep=100)), ("분기 교체", dict(months=(3, 6, 9, 12))), ("버퍼 없음", dict(hold_keep=0)),
              ("배당수익률 상한 10%", dict(dy_cap=0.10))]:
    us_run(nm, P)
us_run("비용 2배", cost=0.002)
m6 = A.ff_alpha(rU, ff)
p("  기본 6요인 노출: " + ", ".join(f"{c} {m6['β' + c]:+.2f}(t {m6['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
ms = A.ff_alpha(SCHD.reindex(rU.index).dropna(), ff)
p("  SCHD 6요인 노출: " + ", ".join(f"{c} {ms['β' + c]:+.2f}" for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]) + f", 알파 {ms['FF6알파']:+.1%}(t {ms['FF6t']:+.2f})")
# 무작위 대조
P0 = M.UDEF
real = stat(rU)
for tag, poolf in [("통과종목", lambda g: g.index[M.us_mask(g, P0)].tolist()), ("배당주", lambda g: g.index[(g["dy"] > 0)].tolist())]:
    pool = {t: poolf(g.set_index("yf")) for t, g in S.groupby("t0") if t.month == 3}
    sims = []
    for k in range(300):
        bkr = {t0: (f, {KEY: pd.Series(1.0, index=list(rng.choice(pool[t0], size=min(20, len(pool[t0])), replace=False)))}, None)
               for t0, (f, b, h) in bkU.items() if len(pool[t0])}
        rr, _ = A.follow(bkr, KEY, "filed")
        sims.append(stat(rr[rr.index >= pd.Timestamp("2013-04-02")]))
    c = np.array([s_[0] for s_ in sims])
    sh = np.array([s_[1] for s_ in sims])
    pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(M.RES / f"1_random_us_{tag}.csv", index=False, encoding="utf-8-sig")
    p(f"  무작위 20종목({tag} 중, 3월 연 1회, 300번): 기본 {real[0]:.1%} vs 중앙 {np.median(c):.1%} (CAGR 백분위 {(c < real[0]).mean():.0%}), 샤프 {real[1]:.2f} vs {np.median(sh):.2f} (백분위 {(sh < real[1]).mean():.0%})")
# 배당수익률 요인 롱숏(분기) + 함정 필터 통과/탈락(고배당 상위 30% 안에서)
hi, lo, tp, tf = {}, {}, {}, {}
for t0, g in S.groupby("t0"):
    g = g.set_index("yf")
    x = g.loc[g["dy"] > 0, "dy"]
    nxt = spy.index[spy.index > t0]
    if len(nxt) == 0 or len(x) < 50:
        continue
    xr = x.rank(pct=True)
    hi[t0] = (nxt[0], {KEY: pd.Series(1.0, index=xr[xr >= 0.7].index)}, None)
    lo[t0] = (nxt[0], {KEY: pd.Series(1.0, index=xr[xr <= 0.3].index)}, None)
    top = g.loc[xr[xr >= 0.7].index]
    passm = (top["ni_ttm"] > 0) & (top["ni_g_ttm"].fillna(-1) >= 0) & (top["payout"] <= 1.0)
    tp[t0] = (nxt[0], {KEY: pd.Series(1.0, index=top.index[passm.fillna(False)])}, None)
    tf[t0] = (nxt[0], {KEY: pd.Series(1.0, index=top.index[~passm.fillna(False)])}, None)
rr = {}
for nm, bk in [("hi", hi), ("lo", lo), ("pass", tp), ("fail", tf)]:
    rr[nm], _ = A.follow(bk, KEY, "filed", cost=0.0)
pd.DataFrame(rr).to_csv(M.RES / "1_ls_us.csv", encoding="utf-8-sig")
for a, b, lab in [("hi", "lo", "배당수익률 상위 30% − 하위 30%(배당 주는 종목)"), ("pass", "fail", "고배당 상위 30% 안: 함정 필터 통과 − 탈락")]:
    ls = (rr[a] - rr[b]).dropna()
    m6 = A.ff_alpha(ls, ff)
    yr = (1 + rr[a]).groupby(rr[a].index.year).prod() - (1 + rr[b]).groupby(rr[b].index.year).prod()
    p(f"  롱숏 {lab}(분기, 비용 전): 연 {ls.mean() * 252:+.1%} (t {ls.mean() / ls.std() * np.sqrt(len(ls)):+.2f}), {a} {stat(rr[a])[0]:.1%}·{b} {stat(rr[b])[0]:.1%}, 플러스 해 {int((yr > 0).sum())}/{len(yr)}, 6요인 알파 {m6['FF6알파']:+.1%}(t {m6['FF6t']:+.2f}), 가치 {m6['βHML']:+.2f}·수익성 {m6['βRMW']:+.2f}")

# ======================= 한국
p("\n[한국 — 보완 1] (2017-05~2026-10, 코스피 10.5%)")
rK, WK = kr_run("기본(3년·함정 필터·20)", show_all=True)
for nm, P in [("연속 1년(배당만 줌)", dict(streak=1)), ("연속 5년", dict(streak=5)), ("함정 필터 없음", dict(trap=None)),
              ("함정: 순이익 > 0만", dict(trap="ni_pos")), ("배당성향 ≤ 80%", dict(payout_max=0.8)), ("금융 제외", dict(sector_ex=("금융",))),
              ("10종목", dict(n=10, hold_keep=20)), ("30종목", dict(n=30, hold_keep=60)), ("시총 상위 100", dict(top=100)),
              ("시총 상위 300", dict(top=300)), ("시총 상위 500", dict(top=500)), ("버퍼 없음", dict(hold_keep=0))]:
    kr_run(nm, P)
kr_run("비용 2배", cost=0.005)
real = stat(rK)
for tag in ["통과종목", "시총200"]:
    pools = {}
    for t, g in G.groupby("t"):
        if t.month != 4:
            continue
        g = g.set_index("code")
        g = g[g["mcap"].rank(ascending=False) <= 200]
        if tag == "통과종목":
            ok = (g["dy"] > 0) & (g["streak"] >= 3) & (g["ni"] > 0) & (g["ni"] >= g["ni_prev"]) & (g["payout"] <= 1.0)
            pools[t] = g.index[ok.fillna(False)].tolist()
        else:
            pools[t] = g.index.tolist()
    sims = []
    for k in range(300):
        Wr = {t: pd.Series(1 / min(20, len(v)), index=list(rng.choice(v, size=min(20, len(v)), replace=False))) for t, v in pools.items() if len(v)}
        bt = L.E.backtest(KR["r"], KR["rf_d"], Wr, cost=KR["cost"], end=KR["end"])
        sims.append(stat(bt["ret"]))
    c = np.array([s_[0] for s_ in sims])
    sh = np.array([s_[1] for s_ in sims])
    pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(M.RES / f"1_random_kr_{tag}.csv", index=False, encoding="utf-8-sig")
    p(f"  무작위 20종목({tag} 중, 4월, 300번): 기본 {real[0]:.1%} vs 중앙 {np.median(c):.1%} (CAGR 백분위 {(c < real[0]).mean():.0%}), 샤프 백분위 {(sh < real[1]).mean():.0%}")
Wh, Wl = {}, {}
for t, g in G.groupby("t"):
    if t.month != 4:
        continue
    g = g.set_index("code")
    g = g[g["mcap"].rank(ascending=False) <= 200]
    x = g.loc[g["dy"] > 0, "dy"].rank(pct=True)
    h, l_ = x[x >= 0.7].index, x[x <= 0.3].index
    Wh[t] = pd.Series(1 / len(h), index=h)
    Wl[t] = pd.Series(1 / len(l_), index=l_)
rh = L.E.backtest(KR["r"], KR["rf_d"], Wh, cost=0.0, end=KR["end"])["ret"]
rl = L.E.backtest(KR["r"], KR["rf_d"], Wl, cost=0.0, end=KR["end"])["ret"]
ls = (rh - rl).dropna()
yr = (1 + rh).groupby(rh.index.year).prod() - (1 + rl).groupby(rl.index.year).prod()
pd.DataFrame(dict(hi=rh, lo=rl)).to_csv(M.RES / "1_ls_kr.csv", encoding="utf-8-sig")
p(f"  롱숏 배당수익률 상위 30% − 하위 30%(시총 상위 200 배당 주는 종목, 4월 연 1회, 비용 전): 연 {ls.mean() * 252:+.1%} (t {ls.mean() / ls.std() * np.sqrt(len(ls)):+.2f}), 상위 {stat(rh)[0]:.1%}·하위 {stat(rl)[0]:.1%}, 플러스 해 {int((yr > 0).sum())}/{len(yr)}: " + ", ".join(f"{a} {b:+.0%}" for a, b in yr.items()))
v = pd.Series([sec.get(c, "분류 없음") for w in WK.values() for c in w.index]).value_counts(normalize=True)
p("  기본 선택 업종(kor_sector 최신): " + ", ".join(f"{a} {b:.0%}" for a, b in v.items()))
nos = pd.Series([nmK.get(c, c) for w in WK.values() for c in w.index if sec.get(c) is None]).value_counts().head(12)
p("  업종 분류 없는 선택 종목(빈도): " + ", ".join(f"{a} {b}" for a, b in nos.items()))
last = max(WK)
gl = G[G.t == last].set_index("code")
p(f"  최근({last.date()}) 선택 배당수익률(고친 단위): " + ", ".join(f"{nmK.get(c, c)} {gl.loc[c, 'dy']:.1%}" for c in WK[last].index))

pd.DataFrame(ROWS).to_csv(M.RES / "1_rev1_summary.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(us=rU, kr=rK), M.WORK / "ret1.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("1_rev1_console.txt")
M.touch_queue("보완 1까지")
M.log("보완 1 완료 → results/1_rev1_console.txt")
