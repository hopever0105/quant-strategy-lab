# -*- coding: utf-8 -*-
"""보완 1 — 기본 결과를 보고 떠오른 보완점 전부 반영.

(가) 13F
  1-1 주 구간: 시세 빠짐 0%인 2015-08-14 공시 이후만 따로(2015-08~2018 / 2019~ 나눔)
  1-2 시세 없는 종목을 SPY 대신 '빼고 재가중' → 2011~2014 민감도
  1-3 비용 2배(0.20%)
  1-4 진입 지연: 공시일 +5일·+20일
  1-5 신규 편입 보유 기간 2·4·8분기, 신규 비중 3% 이상만
  1-6 확대(주식수 +10% 이상)·신규 종목만 따라 사기
  1-7 무작위 대조: 같은 분기 같은 종목 수를 그 시점 S&P500 시총 상위 절반에서 무작위(300번), 동일가중 → A2와 비교 백분위
(나) 미국 프로필
  1-8 실제 보유 특징: 애크먼 13F 보유(S&P500 안)의 특징 백분위 중앙값 → '공개 철학'과 어디가 다른지
  1-9 버퍼(상위 20 안이면 유지)·종목 수 20·연 1회 교체(4번째 분기마다)·비용 2배
  1-10 무작위 대조: 시총 상위 절반에서 무작위 10종목(300번)
(다) 한국 프로필
  1-11 버퍼·종목 수 20·연 1회(4월 말)·비용 2배·2025 제외·앞/뒤 나눔
결과: results/1_rev1_console.txt, 1_rev1_summary.csv, 1_random_13f.csv, 1_random_prof.csv, 1_traits.csv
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
A.touch_queue("보완 1 실행 중")
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr_all = spy.pct_change().dropna()
T = A.holdings()
bk = A.books(T)
MAIN = "2015-08-14"
ROWS = []


def rowm(group, name, r, seg_list=(("전체", None, None), ("주 구간 2015-08~", MAIN, None),
                                     ("2015-08~2018", MAIN, "2018-12-31"), ("2019~", "2019-01-01", None)), rec=None, bench=None):
    bench = spr_all if bench is None else bench
    out = []
    for sg, a, b in seg_list:
        x = r[a:b] if a or b else r
        m = A.metrics(x, rf, bench)
        if not m:
            continue
        m.update(A.ff_alpha(x, ff))
        if rec is not None and sg == "전체":
            yrs = len(r) / 252
            m["회전율"] = rec["turnover"].sum() / yrs / 2
            m["거래 수"] = rec["trades"].sum()
        ROWS.append(dict(묶음=group, 전략=name, 구간=sg, **m))
        out.append((sg, m))
    return out


def show(name, res):
    p(f"  {name}")
    for sg, m in res:
        p(f"    {sg:16s} " + A.fmt_row(m))


# ======================= (가) 13F
p("[(가) 13F 따라 사기 — 보완 1]")
A1 = "A1 전체 복제(평가액 비중)"
CUR = {}
for nm, kw in [("A1 기본", {}), ("A1 시세 없는 종목 빼고 재가중", dict(missing="drop")), ("A1 비용 2배", dict(cost=0.002)),
               ("A1 공시일+5일", dict(lag_days=5)), ("A1 공시일+20일", dict(lag_days=20))]:
    r, rec = A.follow(bk, A1, "filed", **kw)
    CUR[nm] = r
    show(nm, rowm("13F", nm, r, rec=rec))
for nm in ["A2 동일가중", "A3 상위 3", "A4 상위 5"]:
    r, rec = A.follow(bk, nm, "filed")
    CUR[nm] = r
    show(nm, rowm("13F", nm, r, rec=rec))
r, rec = A.follow(bk, "A3 상위 3", "filed", missing="drop")
show("A3 상위 3 (빼고 재가중)", rowm("13F", "A3 상위 3 (빼고 재가중)", r, rec=rec))
for hq in (2, 4, 8):
    for mw in (0.0, 0.03):
        nb = A.new_buy_books(T, hq, mw)
        r, rec = A.follow(nb, "신규", "filed")
        nm = f"A5 신규 {hq}분기 보유" + (" (비중 3%+)" if mw else "")
        CUR[nm] = r
        show(nm, rowm("13F", nm, r, rec=rec))
# 확대·신규만
ps = sorted(T["period"].unique())
bk6 = {}
for i, pq in enumerate(ps):
    g = T[(T.period == pq) & T.action.isin(["신규", "확대"])]
    names = list(g["yf"].where(g["yf"].notna(), "__NA__:" + g["key"].astype(str)))
    bk6[pq] = (T.loc[T.period == pq, "filed"].iloc[0], {"확대": pd.Series(1.0, index=names) if names else pd.Series(dtype=float)}, None)
r, rec = A.follow(bk6, "확대", "filed")
CUR["A6 신규·확대만(다음 공시까지)"] = r
show("A6 신규·확대만(다음 공시까지)", rowm("13F", "A6 신규·확대만(다음 공시까지)", r, rec=rec))
p(f"    A6 빈 분기 비율 {(rec['n'] == 0).mean():.0%}, 평균 종목 {rec['n'].mean():.1f}")

# 무작위 대조 (A2 동일가중과 비교, 주 구간)
p("\n[무작위 대조: 같은 분기·같은 종목 수, 그 시점 S&P500 시총 상위 절반에서 무작위 300번, 동일가중, 공시일 진입]")
S = A.sp_panel()
pool = {t: g.loc[g["pr_mcap"] >= 50, "yf"].dropna().tolist() for t, g in S.groupby("t0")}
rng = np.random.default_rng(20261124)
r_a2 = CUR["A2 동일가중"]
stat = lambda x: ((1 + x).prod() ** (252 / len(x)) - 1, x.mean() / x.std() * np.sqrt(252))  # noqa: E731
real = {sg: stat(r_a2[a:b]) for sg, a, b in [("전체", None, None), ("주 구간", MAIN, None), ("2019~", "2019-01-01", None)]}
sims = []
for k in range(300):
    bkr = {}
    for pq, (f, b, h) in bk.items():
        n = len(b["A2 동일가중"])
        cand = pool.get(pq) or pool[max(t for t in pool if t <= pq)] if any(t <= pq for t in pool) else []
        pick = list(rng.choice(cand, size=min(n, len(cand)), replace=False)) if cand else []
        bkr[pq] = (f, {"R": pd.Series(1.0, index=pick)}, None)
    rr, _ = A.follow(bkr, "R", "filed")
    sims.append({sg: stat(rr[a:b]) for sg, a, b in [("전체", None, None), ("주 구간", MAIN, None), ("2019~", "2019-01-01", None)]})
RD = []
for sg in real:
    c = np.array([s[sg][0] for s in sims])
    sh = np.array([s[sg][1] for s in sims])
    RD.append(dict(구간=sg, 실제CAGR=real[sg][0], 무작위중앙CAGR=np.median(c), CAGR백분위=(c < real[sg][0]).mean(),
                   실제샤프=real[sg][1], 무작위중앙샤프=np.median(sh), 샤프백분위=(sh < real[sg][1]).mean()))
    p(f"  {sg}: A2 실제 CAGR {real[sg][0]:.1%} vs 무작위 중앙 {np.median(c):.1%} (백분위 {(c < real[sg][0]).mean():.0%}), "
      f"샤프 {real[sg][1]:.2f} vs {np.median(sh):.2f} (백분위 {(sh < real[sg][1]).mean():.0%})")
pd.DataFrame(RD).to_csv(A.RES / "1_random_13f.csv", index=False, encoding="utf-8-sig")
p("  ※ 2011~2014는 무작위는 실제 시세, 실제 포트는 SPY 대체가 섞여 비교가 불리·유리 모두 가능 → 주 구간을 봄")

# 종목 기여: 주 구간 A1에서 종목별 기여(보유 기간 수익 × 비중 근사) 상위
p("\n[A1 주 구간 종목별 기여(공시일 비중 × 그 분기 수익의 합, 근사)]")
contrib = {}
for pq, (f, b, h) in bk.items():
    if pd.Timestamp(f) < pd.Timestamp(MAIN):
        continue
    w = b[A1] / b[A1].sum()
    i = sorted(bk).index(pq)
    t1 = pd.Timestamp(bk[sorted(bk)[i + 1]][0]) if i + 1 < len(bk) else spy.index[-1]
    for t, wt in w.items():
        s = A.adj(t)
        if s is None or len(s[:f]) == 0:
            continue
        rr = s[:t1].iloc[-1] / s[:f].iloc[-1] - 1
        contrib[t] = contrib.get(t, 0.0) + wt * rr
C = pd.Series(contrib).sort_values()
p("  상위 5: " + ", ".join(f"{k} {v:+.1%}" for k, v in C.tail(5)[::-1].items()))
p("  하위 5: " + ", ".join(f"{k} {v:+.1%}" for k, v in C.head(5).items()))
C.to_csv(A.RES / "1_contrib_13f.csv", encoding="utf-8-sig")
# 상위 1·2 종목 빼고
for drop in (1, 2):
    top = list(C.tail(drop).index)
    bkd = {pq: (f, {"X": b[A1].drop([t for t in top if t in b[A1].index])}, None) for pq, (f, b, h) in bk.items()}
    r, rec = A.follow(bkd, "X", "filed")
    show(f"A1 최고 기여 {drop}종목({','.join(top)}) 빼고", rowm("13F", f"A1 최고 기여 {drop}종목 제외", r, rec=rec))

# ======================= (나) 미국 프로필
p("\n[(나) 실제 보유 특징 — 13F 보유(그 분기말 S&P500 안)의 특징 백분위(그 분기 S&P500 안), 중앙값]")
hold = T[(T.shares > 0) & T.yf.notna()]
feats = ["pr_mcap", "pr_fcf_margin", "pr_roe", "pr_debt_equity", "pr_fcf_yield", "pr_op_margin", "pr_rev_g_ttm", "pr_vol60",
         "pr_r12m", "pr_bm", "pr_gross_margin"]
rows = []
for t0, g in S.groupby("t0"):
    g = g.set_index("yf")
    hs = hold[hold.period == t0]
    for h in hs.itertuples():
        if h.yf in g.index:
            d = g.loc[h.yf, feats].to_dict()
            d.update(t0=t0, yf=h.yf, w=h.weight, action=h.action)
            rows.append(d)
TR = pd.DataFrame(rows)
TR.to_csv(A.RES / "1_traits.csv", index=False, encoding="utf-8-sig")
lab = {"pr_mcap": "시총", "pr_fcf_margin": "FCF 이익률", "pr_roe": "ROE", "pr_debt_equity": "부채/자본", "pr_fcf_yield": "FCF 수익률",
       "pr_op_margin": "영업이익률", "pr_rev_g_ttm": "매출 성장", "pr_vol60": "60일 변동성", "pr_r12m": "12개월 수익",
       "pr_bm": "장부가/시총", "pr_gross_margin": "매출총이익률"}
for f in feats:
    x = TR[f].dropna()
    a_ = TR[TR.t0 <= "2018-12-31"][f].dropna()
    b_ = TR[TR.t0 > "2018-12-31"][f].dropna()
    tt = (x.mean() - 50) / (x.std() / np.sqrt(x.nunique())) if len(x) > 2 else np.nan
    p(f"  {lab[f]:10s} 중앙 {x.median():5.1f} (앞 {a_.median():5.1f} / 뒤 {b_.median():5.1f}), 값 있는 {len(x)}건, 50 대비 t≈{tt:+.1f}(종목·분기 중복으로 과대)")
p(f"  표본 {len(TR)}건(분기×종목), 서로 다른 종목 {TR['yf'].nunique()}개")

p("\n[(나) 미국 프로필 변형]")
CURB = {}
for nm, P in [("B 기본", {}), ("B 버퍼(상위 20 유지)", dict(buffer=20)), ("B 20종목", dict(n=20)),
              ("B 30종목", dict(n=30)), ("B 조건 완화(60→50·50→40)", dict(fcfm=50, roe=40, fy=30, de=70)),
              ("B 조건 강화", dict(fcfm=70, roe=60, fy=50, de=50))]:
    bkp = A.prof_us_books(S, P)
    r, rec = A.follow(bkp, "프로필", "filed")
    CURB[nm] = r
    show(nm, rowm("미국 프로필", nm, r, seg_list=(("전체", None, None), ("앞 ~2018", None, "2018-12-31"), ("뒤 2019~", "2019-01-01", None)), rec=rec))
# 연 1회 교체: 매년 3월 말 신호만 쓰고 나머지 분기는 그대로 → books 를 연 1회로
bkp = A.prof_us_books(S, {})
bky = {k: v for k, v in bkp.items() if k.month == 3}
r, rec = A.follow(bky, "프로필", "filed")
CURB["B 연 1회(3월 말 신호)"] = r
show("B 연 1회(3월 말 신호)", rowm("미국 프로필", "B 연 1회(3월 말 신호)", r, seg_list=(("전체", None, None), ("앞 ~2018", None, "2018-12-31"), ("뒤 2019~", "2019-01-01", None)), rec=rec))
r, rec = A.follow(bkp, "프로필", "filed", cost=0.002)
show("B 비용 2배", rowm("미국 프로필", "B 비용 2배", r, seg_list=(("전체", None, None),), rec=rec))

p("\n[(나) 무작위 대조: 시총 상위 절반에서 무작위 10종목, 분기 교체, 300번]")
real_b = stat(CURB["B 기본"])
sims = []
for k in range(300):
    bkr = {}
    for t0, (f, b, h) in bkp.items():
        cand = pool.get(t0, [])
        bkr[t0] = (f, {"R": pd.Series(1.0, index=list(rng.choice(cand, size=10, replace=False)))}, None)
    rr, _ = A.follow(bkr, "R", "filed")
    sims.append(stat(rr))
c = np.array([s[0] for s in sims])
sh = np.array([s[1] for s in sims])
p(f"  B 기본 CAGR {real_b[0]:.1%} vs 무작위 중앙 {np.median(c):.1%} (백분위 {(c < real_b[0]).mean():.0%}), 샤프 {real_b[1]:.2f} vs {np.median(sh):.2f} (백분위 {(sh < real_b[1]).mean():.0%})")
pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(A.RES / "1_random_prof.csv", index=False, encoding="utf-8-sig")

# ======================= (다) 한국
p("\n[(다) 한국 프로필 변형]")
L, KR = A.kr_ctx()
G = pd.read_pickle(A.WORK / "kr_G.pkl")
bi = KR["bench"]
SEGK = (("전체", None, None), ("앞 ~2020", None, "2020-12-31"), ("뒤 2021~", "2021-01-01", None), ("2025 제외", "x", None))
CURK = {}
for nm, P, cost in [("C 기본", {}, None), ("C 버퍼(상위 20 유지)", dict(buffer=20), None), ("C 20종목", dict(n=20), None),
                    ("C 연 1회(4월 말)", dict(months=(4,)), None), ("C 비용 2배", {}, 0.005),
                    ("C 코스피 대형 100", dict(top=100), None)]:
    W, rec = A.kr_pick(G, P)
    bt, m0 = L.run(KR, W, cost=cost)
    r = bt["ret"]
    CURK[nm] = r
    p(f"  {nm}  (회전율 {m0.get('연 회전율(편도)', np.nan):.0%}, 거래 {m0.get('거래 수')})")
    for sg, a, b in SEGK:
        x = r[r.index.year != 2025] if a == "x" else r[a:b]
        m = A.metrics(x, KR["rf_d"], bi)
        m2 = L.E.metrics(x, KR["rf_d"], bi)
        m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
        if sg == "전체":
            m["회전율"], m["거래 수"] = m0.get("연 회전율(편도)"), m0.get("거래 수")
        ROWS.append(dict(묶음="한국 프로필", 전략=nm, 구간=sg, **m))
        p(f"    {sg:10s} " + A.fmt_row(m))
pd.DataFrame(ROWS).to_csv(A.RES / "1_rev1_summary.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(c13=CUR, b=CURB, k=CURK), A.WORK / "ret1.pkl")
p(f"\n소요 {time.time() - t_start:.0f}s")
p.save("1_rev1_console.txt")
A.touch_queue("보완 1까지")
A.log("보완 1 완료 → results/1_rev1_console.txt")
