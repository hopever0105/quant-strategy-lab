# -*- coding: utf-8 -*-
"""0단계: 기준값 점검(규칙 9) → 재무 점검 → 기본 실행(미국·한국) → 데이터 검사.

기본(멍거): 대형(미국 S&P500 시총 백분위 ≥ 50 / 한국 시총 상위 200) · 3년 평균 ROIC > 0 & 백분위 ≥ 70 · 부채/자본 백분위 ≤ 50(미국은 값 없으면 허용)
 · 이익수익률 백분위 ≥ 30(가장 비싼 30% 제외 = '적정 가격') → 3년 평균 ROIC 높은 순 15종목 동일가중.
 연 1회 교체(미국 3월 말 신호 → 다음 거래일, 한국 4월 말), 보유 종목은 조건 통과 + ROIC 순위 30 안이면 계속 보유(장기 보유).
 비용 편도 미국 0.10%·한국 0.25%. 벤치마크 SPY·RSP / 코스피·시총500 동일가중.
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
M.touch_queue("0단계 기본 실행 중")
L, KR = A.kr_ctx()
E = L.E
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()

p("[기준값 점검 — 규칙 9]")
sb = {pd.Timestamp("2012-03-30"): (pd.Timestamp("2012-04-02"), {"X": pd.Series({"SPY": 1.0})}, None)}
r_eng, _ = A.follow(sb, "X", cost=0.0)
s = spy[spy.index >= pd.Timestamp("2012-04-02")]
direct = (s.iloc[-1] / s.iloc[0]) ** (252 / (len(s) - 1)) - 1
eng = (1 + r_eng).prod() ** (252 / len(r_eng)) - 1
p(f"- SPY 매수 후 보유(2012-04-02~{s.index[-1].date()}) CAGR 직접 {direct:.4%} / 엔진 {eng:.4%} → {'일치' if abs(direct - eng) < 5e-5 else '불일치'}")
r1, _ = A.follow(sb, "X", cost=0.001, end=pd.Timestamp("2012-04-20"))
r0, _ = A.follow(sb, "X", cost=0.0, end=pd.Timestamp("2012-04-20"))
p(f"- 비용 1,000만 원 × 0.10% = 10,000원 / 엔진 {(r0.iloc[0] - r1.iloc[0]) * 1e7:,.0f}원")
p(f"- 국내 수정주가 단절 보정 {len(KR['breaks']):,}건 (이전 항목 4,088건)")
rb = [t for t in KR["rebal"] if t >= pd.Timestamp("2001-01-01")]
bt, _ = L.run(KR, L.ew_universe(KR, rb))
ew = bt["ret"]
k = KR["bench"].reindex(ew.index)
ya = (1 + ew).groupby(ew.index.year).prod() - (1 + k).groupby(k.index.year).prod()
p(f"- 시총 상위 500 동일가중 vs 코스피(2001~): 상관 {ew.corr(k):.3f}, 연수익 차이 평균 {ya.mean():+.1%}p (이전 0.852, −4.9%p)")
R2 = pd.DataFrame({"X": np.zeros(30)}, index=pd.bdate_range("2020-01-01", periods=30))
b2 = E.backtest(R2, pd.Series(0.0, index=R2.index), {R2.index[0]: pd.Series({"X": 1.0})}, cost=0.0025)
p(f"- 비용 1,000만 원 × 0.25% = 25,000원 / 엔진 {-b2['ret'].iloc[0] * 1e7:,.0f}원")

p("\n[재무 점검]")
S = M.us_panel()
p(f"- 미국 S&P500 패널 {S['t0'].min().date()}~{S['t0'].max().date()}, 값 있는 비율 ROIC {S['roic'].notna().mean():.0%}·3년 평균 {S['roic3'].notna().mean():.0%}·이익수익률 {S['ey'].notna().mean():.0%}·부채/자본 {S['debt_equity'].notna().mean():.0%}")
p(f"  ROIC 분포(전체): 중앙 {S['roic'].median():.1%}, 상위 30% 경계 {S['roic'].quantile(0.7):.1%}, 3년 평균 상위 30% 경계 {S['roic3'].quantile(0.7):.1%}")
x = S[S.yf.isin(["AAPL", "MSFT", "KO"])].groupby("yf").tail(1)
p("  표본: " + "; ".join(f"{r.yf} {r.t0.date()} ROIC {r.roic:.1%} 3년 {r.roic3:.1%} 부채/자본 {r.debt_equity:.2f} 이익수익률 {r.ey:.1%}" for r in x.itertuples()))
fin = M.kr_fin()
p(f"- 한국 dart_fs {len(fin):,}행, ROIC 있는 비율 {fin['roic'].notna().mean():.0%}, 장기차입(ltd) 결측 {fin['ltd'].isna().mean():.1%}")
x = fin[fin.code.isin(["005930", "000660", "035420"])].groupby("code").tail(1)
p("  표본(최근 사업연도): " + "; ".join(f"{r.code} {int(r.fy)} ROIC {r.roic:.1%} 3년 {r.roic3:.1%}" for r in x.itertuples()))

ROWS, CUR = [], {}
p("\n[기본 실행 — 미국]")
bk = M.us_books(S)
r, rec = A.follow(bk, "멍거", "filed")
CUR["미국 멍거"] = r
sp_ = spr[r.index[0]:]
rsp = A.adj("RSP").pct_change().dropna()[r.index[0]:]
yrs = len(r) / 252
for nm, x in [("미국 멍거 15종목", r), ("SPY", sp_), ("RSP 동일가중", rsp)]:
    m = A.metrics(x, rf, sp_)
    m.update(A.ff_alpha(x, ff))
    if nm.startswith("미국"):
        m["회전율"] = rec["turnover"].sum() / yrs / 2
        m["거래 수"] = rec["trades"].sum()
        m["SPY대체"] = rec["spy_sub"].mean()
    ROWS.append(dict(시장="미국", 전략=nm, **m))
    p(f"  {nm:14s} " + A.fmt_row(m))
m6 = A.ff_alpha(r, ff)
p("  6요인 노출: " + ", ".join(f"{c} {m6['β' + c]:+.2f}(t {m6['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
p(f"  평균 종목 {rec['n'].mean():.1f}, 시세 없어 SPY 대체 비중 평균 {rec['spy_sub'].mean():.1%}(최대 {rec['spy_sub'].max():.1%}), 해마다 바뀐 종목 수 평균 {rec['trades'].iloc[1:].mean():.1f}")
pk = pd.concat([v[2].assign(t0=k_) for k_, v in bk.items() if v[2] is not None])
pk.to_csv(M.RES / "0_us_picks.csv", encoding="utf-8-sig")
p("  최근 선택: " + ", ".join(pk[pk.t0 == pk.t0.max()].index))
p("  업종 비중: " + ", ".join(f"{a} {b:.0%}" for a, b in pk["sector"].value_counts(normalize=True).head(6).items()))

p("\n[기본 실행 — 한국]")
rbk = [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")]
G = M.kr_signals(KR, rbk, fin)
G.to_pickle(M.WORK / "kr_G.pkl")
W, recK = M.kr_pick(G)
recK.to_csv(M.RES / "0_kr_picks.csv", index=False, encoding="utf-8-sig")
btk, mk = L.run(KR, W)
rk = btk["ret"]
CUR["한국 멍거"] = rk
bi = KR["bench"].reindex(rk.index)
bew, _ = L.run(KR, {t: pd.Series(1.0 / len(KR["uni"][t]), index=KR["uni"][t]) for t in W})
for nm, x, ex in [("한국 멍거 15종목", rk, btk), ("코스피", bi, None), ("시총500 동일가중", bew["ret"], bew)]:
    m = A.metrics(x, KR["rf_d"], bi)
    m2 = E.metrics(x, KR["rf_d"], KR["bench"], None if ex is None else ex["turn"], None if ex is None else ex["trades"])
    m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
    if ex is not None:
        m["회전율"], m["거래 수"] = m2.get("연 회전율(편도)"), m2.get("거래 수")
    ROWS.append(dict(시장="한국", 전략=nm, **m))
    p(f"  {nm:14s} " + A.fmt_row(m))
p(f"  통과 평균 {recK['n_pass'].mean():.0f}(최소 {recK['n_pass'].min()}), 보유 평균 {recK['n'].mean():.1f}, 최근 선택 {recK.iloc[-1]['picks']}")

p("\n[데이터 검사]")
for nm, x, bb in [("미국", r, sp_), ("한국", rk, bi)]:
    p(f"  {nm} 일간 상위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in x.nlargest(5).items()))
    p(f"  {nm} 일간 하위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in x.nsmallest(5).items()))
    p(f"  {nm} 변동성/지수 배수 {x.std() / bb.reindex(x.index).std():.2f}")
held = sorted(set().union(*[set(w.index) for w in W.values()]))
rr = KR["r"].loc[rk.index, held]
lim = np.where(rr.index < pd.Timestamp("2015-06-15"), 0.15, 0.30)
p(f"  한국 보유 {len(held)}종목 가격제한폭 초과 {int((rr.abs().values > lim[:, None] + 0.005).sum())}건")
big = []
for t in sorted(set(pk.index)):
    a = A.adj(t)
    if a is None:
        continue
    q = a.pct_change()[r.index[0]:]
    big += [(t, d.date(), v) for d, v in q[q.abs() >= 0.5].items()]
p(f"  미국 선택 {pk.index.nunique()}종목 일간 ±50% 이상 {len(big)}건 " + ", ".join(f"{t} {d} {v:+.0%}" for t, d, v in big[:8]))
pd.DataFrame(ROWS).to_csv(M.RES / "0_base_summary.csv", index=False, encoding="utf-8-sig")
Y = A.yearly({"미국 멍거": r, "SPY": sp_, "RSP": rsp})
YK = A.yearly({"한국 멍거": rk, "코스피": bi, "시총500 동일가중": bew["ret"]})
p("\n연도별 미국:\n" + Y.apply(lambda c: c.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")).to_string())
p("\n연도별 한국:\n" + YK.apply(lambda c: c.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")).to_string())
pd.to_pickle(CUR, M.WORK / "ret0.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("0_base_console.txt")
M.touch_queue("0단계(기본)까지")
M.log("0단계 완료 → results/0_base_console.txt")
