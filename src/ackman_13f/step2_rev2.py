# -*- coding: utf-8 -*-
"""보완 2 — 보완 1 결과를 보고 떠오른 보완점 전부.

(가) 13F
  2-1 A3 상위 3 무작위 대조: 같은 분기 그 시점 S&P500 시총 상위 20%에서 무작위 3종목(300번) → 집중 자체 효과인지
  2-2 국면 조건: 진입일 SPY가 200일선 아래면 그 분기 현금(수익 0) → 큰 낙폭 줄이나
  2-3 최악 기여 종목(BHC, Valeant) 제외 → 최고 기여 제외와 대칭으로
  2-4 A7 확신 비중(13F 비중 15% 이상)만 동일가중
(나) 미국 프로필
  2-5 '닮은꼴' 규칙(그 사람 없이, 실제 스타일): 매 분기말 t0에 그때까지 공시된(공시일 ≤ t0) 최근 8개 분기 13F 보유의 특징 백분위 평균(중심) →
      S&P500에서 그 중심과 가장 가까운 10종목(그가 이미 보유한 종목 제외), 다음 거래일 진입·분기 교체.
      특징 7개: 시총, 장부가/시총, FCF 수익률, ROE, 매출 성장, FCF 이익률, 12개월 수익(결측은 50).
  2-6 철학형 업종 제외: 원자재·금융처럼 '단순·예측 가능'과 거리가 먼 에너지·소재·금융·유틸리티·부동산 빼고 프로필
(다) 한국
  2-7 연 1회(4월 말) + 업종 제외(금융·에너지·소재·유틸리티, kor_sector 최신 분류 — 과거 분류 없음, 분류 없는 종목은 남김)
  2-8 연 1회 무작위 대조: 시총 상위 200에서 무작위 10종목(4월 말 교체) 300번
결과: results/2_rev2_console.txt, 2_rev2_summary.csv, 2_lookalike_picks.csv, 2_random_*.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ack_lib as A  # noqa: E402

t_start = time.time()
p = A.Out()
A.touch_queue("보완 2 실행 중")
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()
T = A.holdings()
bk = A.books(T)
S = A.sp_panel()
MAIN = "2015-08-14"
ROWS = []
rng = np.random.default_rng(20261124)
SEG13 = (("전체", None, None), ("주 구간 2015-08~", MAIN, None), ("2015-08~2018", MAIN, "2018-12-31"), ("2019~", "2019-01-01", None))
SEGB = (("전체", None, None), ("앞 ~2018", None, "2018-12-31"), ("뒤 2019~", "2019-01-01", None))


def rowm(group, name, r, segs, rec=None):
    out = []
    for sg, a, b in segs:
        x = r[a:b]
        m = A.metrics(x, rf, spr)
        if not m:
            continue
        m.update(A.ff_alpha(x, ff))
        if rec is not None and sg == "전체":
            yrs = len(r) / 252
            m["회전율"] = rec["turnover"].sum() / yrs / 2
            m["거래 수"] = rec["trades"].sum()
        ROWS.append(dict(묶음=group, 전략=name, 구간=sg, **m))
        out.append((sg, m))
    p(f"  {name}")
    for sg, m in out:
        p(f"    {sg:16s} " + A.fmt_row(m))
    return out


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1, x.mean() / x.std() * np.sqrt(252)


# ======================= (가)
p("[(가) 13F — 보완 2]")
r3, rec3 = A.follow(bk, "A3 상위 3", "filed")
rowm("13F", "A3 상위 3", r3, SEG13, rec3)
pool20 = {t: g.loc[g["pr_mcap"] >= 80, "yf"].dropna().tolist() for t, g in S.groupby("t0")}
keys = sorted(pool20)
real = {sg: stat(r3[a:b]) for sg, a, b in SEG13}
sims = []
for k in range(300):
    bkr = {}
    for pq, (f, b, h) in bk.items():
        kk = [t for t in keys if t <= pq]
        cand = pool20[kk[-1]] if kk else pool20[keys[0]]
        bkr[pq] = (f, {"R": pd.Series(1.0, index=list(rng.choice(cand, size=3, replace=False)))}, None)
    rr, _ = A.follow(bkr, "R", "filed")
    sims.append({sg: stat(rr[a:b]) for sg, a, b in SEG13})
RD = []
for sg in real:
    c = np.array([s[sg][0] for s in sims])
    sh = np.array([s[sg][1] for s in sims])
    RD.append(dict(구간=sg, 실제CAGR=real[sg][0], 무작위중앙=np.median(c), 백분위=(c < real[sg][0]).mean(), 샤프백분위=(sh < real[sg][1]).mean()))
    p(f"    무작위 3종목(시총 상위 20%) {sg}: 실제 {real[sg][0]:.1%} vs 중앙 {np.median(c):.1%} (CAGR 백분위 {(c < real[sg][0]).mean():.0%}, 샤프 백분위 {(sh < real[sg][1]).mean():.0%})")
pd.DataFrame(RD).to_csv(A.RES / "2_random_top3.csv", index=False, encoding="utf-8-sig")

# 국면
ma = spy.rolling(200).mean()
on = spy > ma
for nm in ["A1 전체 복제(평가액 비중)", "A3 상위 3"]:
    bkg = {}
    for pq, (f, b, h) in bk.items():
        d = spy.index[spy.index <= pd.Timestamp(f)][-1]
        bb = dict(b)
        if not bool(on.loc[d]):
            bb[nm] = pd.Series(dtype=float)
        bkg[pq] = (f, bb, h)
    r, rec = A.follow(bkg, nm, "filed")
    rowm("13F", nm.split("(")[0].strip() + " + 200일선 국면", r, SEG13, rec)
    p(f"    현금 분기 {(rec['n'] == 0).sum()}개 / {len(rec)}")
# 최악 기여 제외
bkd = {pq: (f, {"X": b["A1 전체 복제(평가액 비중)"].drop([t for t in ["BHC"] if t in b["A1 전체 복제(평가액 비중)"].index])}, None) for pq, (f, b, h) in bk.items()}
r, rec = A.follow(bkd, "X", "filed")
rowm("13F", "A1 최악 기여(BHC) 제외", r, SEG13, rec)
# 확신 비중 15%+
bk7 = {}
for pq, (f, b, h) in bk.items():
    w = b["A1 전체 복제(평가액 비중)"]
    bk7[pq] = (f, {"X": pd.Series(1.0, index=w[w >= 0.15].index)}, None)
r, rec = A.follow(bk7, "X", "filed")
rowm("13F", "A7 비중 15%+만 동일가중", r, SEG13, rec)
p(f"    평균 종목 {rec['n'].mean():.1f}, 빈 분기 {(rec['n'] == 0).sum()}")

# ======================= (나) 닮은꼴
p("\n[(나) 닮은꼴 규칙 — 그때까지 공시된 최근 8분기 13F 보유 특징의 중심에 가장 가까운 S&P500 10종목]")
F7 = ["pr_mcap", "pr_bm", "pr_fcf_yield", "pr_roe", "pr_rev_g_ttm", "pr_fcf_margin", "pr_r12m"]
Sg = {t: g.set_index("yf") for t, g in S.groupby("t0")}
hold = T[(T.shares > 0) & T.yf.notna()][["period", "filed", "yf", "weight"]]
LK, CEN = {}, []
for t0 in sorted(Sg):
    known = hold[hold["filed"] <= t0]
    if known.empty:
        continue
    pers = sorted(known["period"].unique())[-8:]
    vecs = []
    for pq in pers:
        if pq not in Sg:
            continue
        g = Sg[pq]
        hs = known[known.period == pq]
        for t in hs["yf"]:
            if t in g.index:
                vecs.append(g.loc[t, F7].astype(float).fillna(50.0).values)
    if len(vecs) < 5:
        continue
    cen = np.mean(vecs, axis=0)
    CEN.append(dict(t0=t0, n=len(vecs), **dict(zip(F7, cen))))
    g = Sg[t0]
    X = g[F7].astype(float)
    ok = X.notna().sum(axis=1) >= 5
    X = X[ok].fillna(50.0)
    mine = set(known[known.period == pers[-1]]["yf"])
    X = X[~X.index.isin(mine)]
    dist = np.sqrt(((X.values - cen) ** 2).sum(axis=1))
    picks = list(pd.Series(dist, index=X.index).nsmallest(10).index)
    nxt = spy.index[spy.index > t0]
    LK[t0] = (nxt[0], {"닮은꼴": pd.Series(1.0, index=picks)}, None)
pd.DataFrame(CEN).to_csv(A.RES / "2_lookalike_center.csv", index=False, encoding="utf-8-sig")
pd.DataFrame([dict(t0=k, picks=",".join(v[1]["닮은꼴"].index)) for k, v in LK.items()]).to_csv(A.RES / "2_lookalike_picks.csv", index=False, encoding="utf-8-sig")
p("  최근 분기 닮은꼴: " + ", ".join(LK[max(LK)][1]["닮은꼴"].index))
rL, recL = A.follow(LK, "닮은꼴", "filed")
rowm("미국 프로필", "B2 닮은꼴 10종목", rL, SEGB, recL)
m6 = A.ff_alpha(rL, ff)
p("    6요인 노출: " + ", ".join(f"{c} {m6['β' + c]:+.2f}(t {m6['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
# 닮은꼴이 이후 그가 실제로 사는 종목을 맞히나: 닮은꼴로 뽑힌 종목 중 이후 4분기 안에 13F 신규 편입된 비율 vs S&P500 평균
hits, base = [], []
newb = T[T.action == "신규"][["period", "yf"]]
for t0, v in LK.items():
    fut = set(newb[(newb.period > t0) & (newb.period <= t0 + pd.DateOffset(months=12))]["yf"])
    pk = set(v[1]["닮은꼴"].index)
    hits.append(len(pk & fut) / len(pk))
    base.append(len(fut & set(Sg[t0].index)) / len(Sg[t0]))
p(f"    닮은꼴 10종목이 이후 1년 안에 실제 13F 신규 편입된 비율 {np.mean(hits):.2%} vs S&P500 아무 종목 {np.mean(base):.2%} ({np.mean(hits) / max(np.mean(base), 1e-9):.1f}배)")
# 닮은꼴 무작위 대조 비교용(보완 1의 시총 상위 절반 무작위 중앙과 비교)
rnd = pd.read_csv(A.RES / "1_random_prof.csv")
c = stat(rL)
p(f"    무작위 10종목(보완 1, 300번) 대비: CAGR 백분위 {(rnd['CAGR'] < c[0]).mean():.0%}, 샤프 백분위 {(rnd['샤프'] < c[1]).mean():.0%}")

p("\n[(나) 철학형 업종 제외 프로필]")
EXS = {"에너지", "소재", "금융", "유틸리티", "부동산"}
for nm, P in [("B3 업종 제외 10종목", {}), ("B3 업종 제외 20종목", dict(n=20))]:
    bk3 = A.prof_us_books(S, P, extra_mask=lambda g: ~g["sector"].isin(EXS))
    r, rec = A.follow(bk3, "프로필", "filed")
    rowm("미국 프로필", nm, r, SEGB, rec)

# ======================= (다) 한국
p("\n[(다) 한국 — 연 1회 + 업종 제외, 무작위 대조]")
L, KR = A.kr_ctx()
sys.path.insert(0, str(A.STRAT / "oneil_canslim"))
import cs_data as F  # noqa: E402
sec = pd.read_sql("SELECT CMP_CD, SEC_NM_KOR, 기준일 FROM kor_sector", F._con())
sec = sec.sort_values("기준일").drop_duplicates("CMP_CD", keep="last").set_index("CMP_CD")["SEC_NM_KOR"]
p(f"  kor_sector 최신 분류 {len(sec)}종목, 업종: {sec.value_counts().to_dict()}")
G = pd.read_pickle(A.WORK / "kr_G.pkl")
EXK = {"금융", "에너지", "소재", "유틸리티"}
G2 = G[~G["code"].map(sec).isin(EXK)]
bi = KR["bench"]
SEGK = (("전체", None, None), ("앞 ~2020", None, "2020-12-31"), ("뒤 2021~", "2021-01-01", None), ("2025 제외", "x", None))
RK = {}
for nm, GG, P in [("C 연 1회", G, dict(months=(4,))), ("C 연 1회 + 업종 제외", G2, dict(months=(4,))),
                  ("C 분기 + 업종 제외", G2, {})]:
    W, rec = A.kr_pick(GG, P)
    bt, m0 = L.run(KR, W)
    r = bt["ret"]
    RK[nm] = r
    p(f"  {nm} (회전율 {m0.get('연 회전율(편도)'):.0%}, 거래 {m0.get('거래 수')}, 통과 평균 {rec['n_pass'].mean():.0f})")
    for sg, a, b in SEGK:
        x = r[r.index.year != 2025] if a == "x" else r[a:b]
        m = A.metrics(x, KR["rf_d"], bi)
        m2 = L.E.metrics(x, KR["rf_d"], bi)
        m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
        if sg == "전체":
            m["회전율"], m["거래 수"] = m0.get("연 회전율(편도)"), m0.get("거래 수")
        ROWS.append(dict(묶음="한국 프로필", 전략=nm, 구간=sg, **m))
        p(f"    {sg:10s} " + A.fmt_row(m))
# 무작위 대조: 시총 상위 200에서 무작위 10, 4월 말 교체
real = {"연 1회": stat(RK["C 연 1회"]), "연 1회 + 업종 제외": stat(RK["C 연 1회 + 업종 제외"])}
sims = []
tops = {t: g.set_index("code")["mcap"].nlargest(200).index.tolist() for t, g in G.groupby("t") if t.month == 4}
for k in range(300):
    W = {t: pd.Series(0.1, index=list(rng.choice(v, size=10, replace=False))) for t, v in tops.items()}
    bt = L.E.backtest(KR["r"], KR["rf_d"], W, cost=KR["cost"], end=KR["end"])
    sims.append(stat(bt["ret"]))
c = np.array([s[0] for s in sims])
sh = np.array([s[1] for s in sims])
pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(A.RES / "2_random_kr.csv", index=False, encoding="utf-8-sig")
for k_, v in real.items():
    p(f"  무작위(시총 상위 200 중 10종목, 4월 교체, 300번) 대비 {k_}: CAGR {v[0]:.1%} vs 중앙 {np.median(c):.1%} (백분위 {(c < v[0]).mean():.0%}), 샤프 백분위 {(sh < v[1]).mean():.0%}")

pd.DataFrame(ROWS).to_csv(A.RES / "2_rev2_summary.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(lk=rL, k=RK), A.WORK / "ret2.pkl")
p(f"\n소요 {time.time() - t_start:.0f}s")
p.save("2_rev2_console.txt")
A.touch_queue("보완 2까지")
A.log("보완 2 완료 → results/2_rev2_console.txt")
