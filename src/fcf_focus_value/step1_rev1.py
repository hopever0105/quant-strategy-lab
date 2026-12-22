# -*- coding: utf-8 -*-
"""보완 1 — 기본 결과를 보고 떠오른 보완점 전부.

0) 미국 자료 고침: 기본 실행 뒤 S&P500 패널 시총 오류(분할 직후·주식 종류 여럿)와 설비투자 계정 없는 행의 FCF 과대를 발견
   → druckenmiller_13f/panel_mcap_fix.py 로 고친 패널 + 설비투자 있는 행만 FCF 수익률 사용(gb_lib.us_panel(fixed=True)).
   고치기 전·후 기본을 나란히 보여 준다.
미국·한국 공통:
  1-1 순위 지표: FCF 수익률(기본) / 3년 평균 FCF 수익률 / FCF 3년 연속 양(+)만 / FCF 수익률·ROE 반반 / 이익수익률(FCF 대신 회계 이익 — FCF가 특별한지)
  1-2 품질 조건: ROE 조건 없음·강화(백분위 ≥ 70), 부채 조건 없음
  1-3 업종: 금융 포함 / 에너지·소재 제외(예측 3 경기 함정)
  1-4 종목 수 10·20·30, 교체 주기 분기·2년, 장기 보유 버퍼 없음
  1-5 비용 2배, 기간 앞·뒤·2025 제외
  1-6 무작위 대조: 같은 유니버스(미국 시총 상위 절반 금융 제외 / 한국 시총 상위 200 금융 제외)에서 무작위 15종목, 같은 교체, 300번
  1-7 FCF 수익률 요인 자체: 상위 30% − 하위 30% 동일가중(분기, 비용 전) 롱숏
  한국 추가: 시총 상위 100·300
결과: results/1_rev1_console.txt, 1_rev1_summary.csv, 1_random_*.csv, 1_ls_*.csv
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
M.touch_queue("보완 1 실행 중")
L, KR = A.kr_ctx()
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()
S0 = M.us_panel(False)
S = M.us_panel(True)
sec, nmK = M.kr_sector()
rbk = [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")]
G = M.kr_G(KR, rbk)
bi = KR["bench"]
rng = np.random.default_rng(20261124)
ROWS = []
SEGU = (("전체", None, None), ("앞 ~2018", None, "2018-12-31"), ("뒤 2019~", "2019-01-01", None), ("2025 제외", "x", None))
SEGK = (("전체", None, None), ("앞 ~2020", None, "2020-12-31"), ("뒤 2021~", "2021-01-01", None), ("2025 제외", "x", None))
KEY = "그린버그"


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1, x.mean() / x.std() * np.sqrt(252)


def us_run(nm, P=None, cost=0.001, books=None, show_all=False, panel=None):
    bk = books if books is not None else M.us_books(S if panel is None else panel, P)
    r, rec = A.follow(bk, KEY, "filed", cost=cost)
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
        p(f"  {nm:30s} {sg:8s} " + A.fmt_row(m))
    return r, bk


def kr_run(nm, P=None, cost=None, show_all=False, W=None):
    if W is None:
        W, _ = M.kr_pick(G, sec, P)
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
        p(f"  {nm:30s} {sg:8s} " + A.fmt_row(m))
    return r


# ======================= 미국
p("[미국 — 자료 고침 전·후]")
p(f"- 고친 패널: FCF 수익률 있는 행 {S0['fcf_yield'].notna().mean():.0%} → {S['fcf_yield'].notna().mean():.0%} (설비투자 계정 없는 행 제외), 시총 과소 의심(거래대금/시총이 분기 중앙의 4배 초과) {S['susp'].mean():.1%}")
us_run("고치기 전 기본(원래 패널)", panel=S0)
rU, bkU = us_run("기본(고친 패널)", show_all=True)
m6 = A.ff_alpha(rU, ff)
p("  6요인 노출: " + ", ".join(f"{c} {m6['β' + c]:+.2f}(t {m6['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
pk = pd.concat([v[2].assign(t0=k_) for k_, v in bkU.items() if v[2] is not None])
pk.to_csv(M.RES / "1_us_picks_fixed.csv", encoding="utf-8-sig")
p("  통과 종목 수(해마다): " + ", ".join(f"{k_.year} {int(v[2]['n_pass'].iloc[0])}" for k_, v in bkU.items() if v[2] is not None))
p("  업종 비중: " + ", ".join(f"{a} {b:.0%}" for a, b in pk["sector"].value_counts(normalize=True).head(7).items()))
p("  최근 선택: " + ", ".join(f"{t}({v:.1%})" for t, v in pk[pk.t0 == pk.t0.max()]["fcf_yield"].items()))
p("  FCF 수익률 가장 높았던 선택 10건: " + ", ".join(f"{r.Index} {r.t0.year} {r.fcf_yield:.1%}" for r in pk.sort_values("fcf_yield", ascending=False).head(10).itertuples()))

p("\n[미국 — 보완 1 변형]")
for nm, P in [("3년 평균 FCF 수익률", dict(score="fy3")), ("FCF 3년 연속 양(+)만", dict(pos3=True)),
              ("FCF·ROE 반반 점수", dict(score="combo")), ("이익수익률 순위(FCF 대신)", dict(score="ey")),
              ("ROE 조건 없음", dict(roe=0)), ("ROE 강화(백분위 ≥ 70)", dict(roe=70)), ("부채 조건 없음", dict(de=100)),
              ("금융 포함", dict(sector_ex=())), ("에너지·소재도 제외", dict(sector_ex=("금융", "에너지", "소재"))),
              ("10종목", dict(n=10, hold_keep=20)), ("20종목", dict(n=20, hold_keep=40)), ("30종목", dict(n=30, hold_keep=60)),
              ("분기 교체", dict(months=(3, 6, 9, 12))), ("버퍼 없음(매년 상위 15)", dict(hold_keep=0))]:
    us_run(nm, P)
bk2 = {k: v for k, v in bkU.items() if k.year % 2 == 0}
us_run("2년 교체", books=bk2)
us_run("비용 2배", cost=0.002)
# 무작위: 같은 유니버스(시총 상위 절반, 금융 제외)
pool = {t: g.loc[(g["p_mcap"] >= 50) & (g["sector"] != "금융"), "yf"].dropna().tolist() for t, g in S.groupby("t0") if t.month == 3}
real = stat(rU)
sims = []
for k in range(300):
    bkr = {t0: (f, {KEY: pd.Series(1.0, index=list(rng.choice(pool[t0], size=15, replace=False)))}, None) for t0, (f, b, h) in bkU.items()}
    rr, _ = A.follow(bkr, KEY, "filed")
    sims.append(stat(rr))
c = np.array([s_[0] for s_ in sims])
sh = np.array([s_[1] for s_ in sims])
pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(M.RES / "1_random_us.csv", index=False, encoding="utf-8-sig")
p(f"  무작위 15종목(시총 상위 절반·금융 제외, 연 1회, 300번): 기본 {real[0]:.1%} vs 중앙 {np.median(c):.1%} (CAGR 백분위 {(c < real[0]).mean():.0%}), 샤프 {real[1]:.2f} vs {np.median(sh):.2f} (백분위 {(sh < real[1]).mean():.0%})")
# FCF 수익률 요인 롱숏(분기, 시총 상위 절반·금융 제외)
for q in ["p_fcf_yield", "p_fy_avg3"]:
    hi, lo = {}, {}
    for t0, g in S.groupby("t0"):
        g = g[(g["p_mcap"] >= 50) & (g["sector"] != "금융")].set_index("yf")
        x = g[q].dropna()
        nxt = spy.index[spy.index > t0]
        if len(nxt) == 0 or len(x) < 30:
            continue
        xr = x.rank(pct=True)
        hi[t0] = (nxt[0], {KEY: pd.Series(1.0, index=xr[xr >= 0.7].index)}, None)
        lo[t0] = (nxt[0], {KEY: pd.Series(1.0, index=xr[xr <= 0.3].index)}, None)
    rh, _ = A.follow(hi, KEY, "filed", cost=0.0)
    rl, _ = A.follow(lo, KEY, "filed", cost=0.0)
    ls = (rh - rl).dropna()
    m6 = A.ff_alpha(ls, ff)
    tt = ls.mean() / ls.std() * np.sqrt(len(ls))
    yr = (1 + rh).groupby(rh.index.year).prod() - (1 + rl).groupby(rl.index.year).prod()
    pd.DataFrame(dict(hi=rh, lo=rl)).to_csv(M.RES / f"1_ls_us_{q}.csv", encoding="utf-8-sig")
    p(f"  롱숏 {q} 상위 30% − 하위 30%(분기, 비용 전): 연 {ls.mean() * 252:+.1%} (t {tt:+.2f}), 상위 {stat(rh)[0]:.1%}·하위 {stat(rl)[0]:.1%}, 플러스 해 {int((yr > 0).sum())}/{len(yr)}, "
      f"6요인 알파 {m6['FF6알파']:+.1%}(t {m6['FF6t']:+.2f}), 가치 노출 {m6['βHML']:+.2f}·수익성 {m6['βRMW']:+.2f}")

# ======================= 한국
p("\n[한국 — 보완 1]")
rK = kr_run("기본(FCF 수익률, 15, 연 1회)", show_all=True)
for nm, P in [("3년 평균 FCF 수익률", dict(score="fy3")), ("FCF 3년 연속 양(+)만", dict(pos3=True)),
              ("FCF·ROE 반반 점수", dict(score="combo")),
              ("ROE 조건 없음", dict(roe=0)), ("ROE 강화(백분위 ≥ 70)", dict(roe=70)), ("부채 조건 없음", dict(de=100)),
              ("금융 포함", dict(sector_ex=())), ("에너지·소재도 제외", dict(sector_ex=("금융", "에너지", "소재"))),
              ("10종목", dict(n=10, hold_keep=20)), ("20종목", dict(n=20, hold_keep=40)), ("30종목", dict(n=30, hold_keep=60)),
              ("분기 교체", dict(months=(1, 4, 7, 10))), ("버퍼 없음(매년 상위 15)", dict(hold_keep=0)),
              ("시총 상위 100", dict(top=100)), ("시총 상위 300", dict(top=300))]:
    kr_run(nm, P)
W, _ = M.kr_pick(G, sec)
kr_run("2년 교체", W={t: w for t, w in W.items() if t.year % 2 == 1})
kr_run("비용 2배", cost=0.005)
tops = {}
for t, g in G.groupby("t"):
    if t.month != 4:
        continue
    g = g.set_index("code")
    g = g[g["mcap"].rank(ascending=False) <= 200]
    tops[t] = [c_ for c_ in g.index if sec.get(c_, "분류 없음") != "금융"]
real = stat(rK)
sims = []
for k in range(300):
    Wr = {t: pd.Series(1 / 15, index=list(rng.choice(v, size=15, replace=False))) for t, v in tops.items()}
    bt = L.E.backtest(KR["r"], KR["rf_d"], Wr, cost=KR["cost"], end=KR["end"])
    sims.append(stat(bt["ret"]))
c = np.array([s_[0] for s_ in sims])
sh = np.array([s_[1] for s_ in sims])
pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(M.RES / "1_random_kr.csv", index=False, encoding="utf-8-sig")
p(f"  무작위 15종목(시총 상위 200·금융 제외, 4월 교체, 300번): 기본 {real[0]:.1%} vs 중앙 {np.median(c):.1%} (CAGR 백분위 {(c < real[0]).mean():.0%}), 샤프 백분위 {(sh < real[1]).mean():.0%}")
for q in ["fy", "fy3"]:
    Wh, Wl = {}, {}
    for t, g in G.groupby("t"):
        if t.month not in (1, 4, 7, 10):
            continue
        g = g.set_index("code")
        g = g[g["mcap"].rank(ascending=False) <= 200]
        g = g[~g.index.map(lambda c_: sec.get(c_, "분류 없음")).isin(["금융"])]
        x = g[q].rank(pct=True).dropna()
        h, l_ = x[x >= 0.7].index, x[x <= 0.3].index
        if len(h) < 10 or len(l_) < 10:
            continue
        Wh[t] = pd.Series(1 / len(h), index=h)
        Wl[t] = pd.Series(1 / len(l_), index=l_)
    rh = L.E.backtest(KR["r"], KR["rf_d"], Wh, cost=0.0, end=KR["end"])["ret"]
    rl = L.E.backtest(KR["r"], KR["rf_d"], Wl, cost=0.0, end=KR["end"])["ret"]
    ls = (rh - rl).dropna()
    tt = ls.mean() / ls.std() * np.sqrt(len(ls))
    pd.DataFrame(dict(hi=rh, lo=rl)).to_csv(M.RES / f"1_ls_kr_{q}.csv", encoding="utf-8-sig")
    yr = (1 + rh).groupby(rh.index.year).prod() - (1 + rl).groupby(rl.index.year).prod()
    p(f"  롱숏 {q} 상위 30% − 하위 30%(시총 상위 200·금융 제외, 분기, 비용 전): 연 {ls.mean() * 252:+.1%} (t {tt:+.2f}), 상위 {stat(rh)[0]:.1%}·하위 {stat(rl)[0]:.1%}, 플러스 해 {int((yr > 0).sum())}/{len(yr)}")

pd.DataFrame(ROWS).to_csv(M.RES / "1_rev1_summary.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(us=rU, kr=rK), M.WORK / "ret1.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("1_rev1_console.txt")
M.touch_queue("보완 1까지")
M.log("보완 1 완료 → results/1_rev1_console.txt")
