# -*- coding: utf-8 -*-
"""보완 1 — 기본 결과를 보고 떠오른 보완점 전부.

공통(미국·한국):
  1-1 품질 지표: 1년 ROIC / 3년 평균(기본) / 3년 최소(지속성 강조)
  1-2 가격 조건 없음·강화(이익수익률 백분위 ≥ 50), 부채 조건 없음
  1-3 종목 수 10·20·30
  1-4 교체 주기: 분기 / 연 1회(기본) / 2년, 장기 보유 버퍼 없음(매년 상위 15로 교체)
  1-5 비용 2배, 기간 앞·뒤·2025 제외
  1-6 무작위 대조: 같은 유니버스(미국 시총 상위 절반 / 한국 시총 상위 200)에서 무작위 15종목, 같은 교체 주기, 300번
  1-7 품질 요인 자체 확인: ROIC 3년 평균 상위 30% − 하위 30% 동일가중(분기 교체, 비용 전) 롱숏
결과: results/1_rev1_console.txt, 1_rev1_summary.csv, 1_random_*.csv, 1_ls_*.csv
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
M.touch_queue("보완 1 실행 중")
L, KR = A.kr_ctx()
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()
S = M.us_panel()
G = pd.read_pickle(M.WORK / "kr_G.pkl")
bi = KR["bench"]
rng = np.random.default_rng(20261124)
ROWS = []
SEGU = (("전체", None, None), ("앞 ~2018", None, "2018-12-31"), ("뒤 2019~", "2019-01-01", None), ("2025 제외", "x", None))
SEGK = (("전체", None, None), ("앞 ~2020", None, "2020-12-31"), ("뒤 2021~", "2021-01-01", None), ("2025 제외", "x", None))


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1, x.mean() / x.std() * np.sqrt(252)


def us_run(nm, P=None, cost=0.001, books=None, show_all=False):
    bk = books if books is not None else M.us_books(S, P)
    r, rec = A.follow(bk, "멍거", "filed", cost=cost)
    out = []
    for sg, a, b in (SEGU if show_all else SEGU[:1]):
        x = r[r.index.year != 2025] if a == "x" else r[a:b]
        m = A.metrics(x, rf, spr)
        m.update(A.ff_alpha(x, ff))
        if sg == "전체":
            m["회전율"] = rec["turnover"].sum() / (len(r) / 252) / 2
            m["거래 수"] = rec["trades"].sum()
        ROWS.append(dict(시장="미국", 전략=nm, 구간=sg, **m))
        out.append((sg, m))
    for sg, m in out:
        p(f"  {nm:24s} {sg:8s} " + A.fmt_row(m))
    return r


def kr_run(nm, P=None, cost=None, show_all=False, W=None):
    if W is None:
        W, _ = M.kr_pick(G, P)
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
        p(f"  {nm:24s} {sg:8s} " + A.fmt_row(m))
    return r


# ======================= 미국
p("[미국 — 보완 1]")
rU = us_run("기본(3년 평균, 15, 연 1회)", show_all=True)
for nm, P in [("1년 ROIC", dict(q="p_roic")), ("3년 최소 ROIC", dict(q="p_roic_min3")),
              ("가격 조건 없음", dict(ey=0)), ("가격 강화(이익수익률 ≥ 50)", dict(ey=50)), ("부채 조건 없음", dict(de=100)),
              ("10종목", dict(n=10, hold_keep=20)), ("20종목", dict(n=20, hold_keep=40)), ("30종목", dict(n=30, hold_keep=60)),
              ("분기 교체", dict(months=(3, 6, 9, 12))), ("버퍼 없음(매년 상위 15)", dict(hold_keep=0))]:
    us_run(nm, P)
# 2년 교체: 3월 말 신호 중 짝수 해만
bk = M.us_books(S)
bk2 = {k: v for k, v in bk.items() if k.year % 2 == 0}
us_run("2년 교체", books=bk2)
us_run("비용 2배", cost=0.002)
# 무작위
pool = {t: g.loc[g["p_mcap"] >= 50, "yf"].dropna().tolist() for t, g in S.groupby("t0") if t.month == 3}
real = stat(rU)
sims = []
for k in range(300):
    bkr = {t0: (f, {"멍거": pd.Series(1.0, index=list(rng.choice(pool[t0], size=15, replace=False)))}, None) for t0, (f, b, h) in bk.items()}
    rr, _ = A.follow(bkr, "멍거", "filed")
    sims.append(stat(rr))
c = np.array([s[0] for s in sims])
sh = np.array([s[1] for s in sims])
pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(M.RES / "1_random_us.csv", index=False, encoding="utf-8-sig")
p(f"  무작위 15종목(시총 상위 절반, 연 1회, 300번): 기본 {real[0]:.1%} vs 중앙 {np.median(c):.1%} (CAGR 백분위 {(c < real[0]).mean():.0%}), 샤프 {real[1]:.2f} vs {np.median(sh):.2f} (백분위 {(sh < real[1]).mean():.0%})")
# 롱숏 (분기, 다음 분기 수익: 패널 ret 은 없으므로 follow 로 상위·하위 각각)
for q in ["p_roic3", "p_roic"]:
    hi, lo = {}, {}
    spy_idx = spy.index
    for t0, g in S.groupby("t0"):
        g = g[(g["p_mcap"] >= 50)].set_index("yf")
        x = g[q].dropna()
        nxt = spy_idx[spy_idx > t0]
        if len(nxt) == 0 or len(x) < 30:
            continue
        hi[t0] = (nxt[0], {"멍거": pd.Series(1.0, index=x[x >= 70].index)}, None)
        lo[t0] = (nxt[0], {"멍거": pd.Series(1.0, index=x[x <= 30].index)}, None)
    rh, _ = A.follow(hi, "멍거", "filed", cost=0.0)
    rl, _ = A.follow(lo, "멍거", "filed", cost=0.0)
    ls = (rh - rl).dropna()
    m6 = A.ff_alpha(ls, ff)
    ann = ls.mean() * 252
    tt = ls.mean() / ls.std() * np.sqrt(len(ls))
    pd.DataFrame(dict(hi=rh, lo=rl)).to_csv(M.RES / f"1_ls_us_{q}.csv", encoding="utf-8-sig")
    p(f"  롱숏 {q} 상위 30% − 하위 30%(시총 상위 절반, 분기, 비용 전): 연 {ann:+.1%} (t {tt:+.2f}), 상위 {stat(rh)[0]:.1%}·하위 {stat(rl)[0]:.1%}, 6요인 알파 {m6['FF6알파']:+.1%}(t {m6['FF6t']:+.2f}), 수익성 노출 {m6['βRMW']:+.2f}")

# ======================= 한국
p("\n[한국 — 보완 1]")
rK = kr_run("기본(3년 평균, 15, 연 1회)", show_all=True)
for nm, P in [("1년 ROIC", dict(q="roic")), ("3년 최소 ROIC", dict(q="roic_min3")),
              ("가격 조건 없음", dict(ey=0)), ("가격 강화(이익수익률 ≥ 50)", dict(ey=50)), ("부채 조건 없음", dict(de=100)),
              ("10종목", dict(n=10, hold_keep=20)), ("20종목", dict(n=20, hold_keep=40)), ("30종목", dict(n=30, hold_keep=60)),
              ("분기 교체", dict(months=(1, 4, 7, 10))), ("버퍼 없음(매년 상위 15)", dict(hold_keep=0)),
              ("시총 상위 100", dict(top=100)), ("시총 상위 300", dict(top=300))]:
    kr_run(nm, P)
W, _ = M.kr_pick(G)
W2 = {t: w for t, w in W.items() if t.year % 2 == 1}
kr_run("2년 교체", W=W2)
kr_run("비용 2배", cost=0.005)
tops = {t: g.set_index("code")["mcap"].nlargest(200).index.tolist() for t, g in G.groupby("t") if t.month == 4}
real = stat(rK)
sims = []
for k in range(300):
    Wr = {t: pd.Series(1 / 15, index=list(rng.choice(v, size=15, replace=False))) for t, v in tops.items()}
    bt = L.E.backtest(KR["r"], KR["rf_d"], Wr, cost=KR["cost"], end=KR["end"])
    sims.append(stat(bt["ret"]))
c = np.array([s[0] for s in sims])
sh = np.array([s[1] for s in sims])
pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(M.RES / "1_random_kr.csv", index=False, encoding="utf-8-sig")
p(f"  무작위 15종목(시총 상위 200, 4월 교체, 300번): 기본 {real[0]:.1%} vs 중앙 {np.median(c):.1%} (CAGR 백분위 {(c < real[0]).mean():.0%}), 샤프 백분위 {(sh < real[1]).mean():.0%}")
# 한국 롱숏(분기)
for q in ["roic3", "roic"]:
    Wh, Wl = {}, {}
    for t, g in G.groupby("t"):
        if t.month not in (1, 4, 7, 10):
            continue
        g = g.set_index("code")
        g = g[g["mcap"].rank(ascending=False) <= 200]
        x = g[q].rank(pct=True).dropna()
        h, l_ = x[x >= 0.7].index, x[x <= 0.3].index
        Wh[t] = pd.Series(1 / len(h), index=h)
        Wl[t] = pd.Series(1 / len(l_), index=l_)
    rh = L.E.backtest(KR["r"], KR["rf_d"], Wh, cost=0.0, end=KR["end"])["ret"]
    rl = L.E.backtest(KR["r"], KR["rf_d"], Wl, cost=0.0, end=KR["end"])["ret"]
    ls = (rh - rl).dropna()
    tt = ls.mean() / ls.std() * np.sqrt(len(ls))
    pd.DataFrame(dict(hi=rh, lo=rl)).to_csv(M.RES / f"1_ls_kr_{q}.csv", encoding="utf-8-sig")
    yr = (1 + rh).groupby(rh.index.year).prod() - (1 + rl).groupby(rl.index.year).prod()
    p(f"  롱숏 {q} 상위 30% − 하위 30%(시총 상위 200, 분기, 비용 전): 연 {ls.mean() * 252:+.1%} (t {tt:+.2f}), 상위 {stat(rh)[0]:.1%}·하위 {stat(rl)[0]:.1%}, 플러스 해 {int((yr > 0).sum())}/{len(yr)}")

pd.DataFrame(ROWS).to_csv(M.RES / "1_rev1_summary.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(us=rU, kr=rK), M.WORK / "ret1.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("1_rev1_console.txt")
M.touch_queue("보완 1까지")
M.log("보완 1 완료 → results/1_rev1_console.txt")
