# -*- coding: utf-8 -*-
"""0단계 (나)(다) '그 사람 없이' 프로필 기본 실행 + 한국 기준값 점검.

(나) 미국: S&P500 그 시점 구성종목(분기말), 시총 백분위 ≥ 50, FCF 이익률 > 0·백분위 ≥ 60, ROE > 0·백분위 ≥ 50,
    부채/자본 백분위 ≤ 60(값 없으면 허용), FCF 수익률 백분위 ≥ 40 → 네 백분위 평균(부채는 뒤집음) 상위 10종목 동일가중,
    분기말 다음 거래일 종가 진입, 분기마다 교체, 비용 편도 0.10%. 시세 없는 종목은 SPY 대체(비중 기록).
(다) 한국: 시총 상위 500(cs_lib, load() 수정주가·상장폐지 포함) 중 시총 상위 200, 같은 조건(FCF = 영업현금흐름 − 설비투자,
    부채비율 = 부채/자본, FCF 수익률 = FCF/시총), 상위 10종목 동일가중, 1·4·7·10월 말 리밸런싱, 비용 편도 0.25%.
결과: results/0b_console.txt, 0b_summary.csv, 0b_us_picks.csv, 0b_kr_picks.csv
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
A.touch_queue("0단계 프로필 기본 실행 중")
L, KR = A.kr_ctx()
E = L.E

# ---------------- 한국 기준값 점검(규칙 9)
p("[기준값 점검 — 한국]")
p(f"- 국내 수정주가 단절 보정 {len(KR['breaks']):,}건 (이전 항목 4,088건)")
rb = [t for t in KR["rebal"] if t >= pd.Timestamp("2001-01-01")]
bt, _ = L.run(KR, L.ew_universe(KR, rb))
ew = bt["ret"]
k = KR["bench"].reindex(ew.index)
ya = (1 + ew).groupby(ew.index.year).prod() - (1 + k).groupby(k.index.year).prod()
p(f"- 시총 상위 500 동일가중 vs 코스피(2001~): 일수익 상관 {ew.corr(k):.3f}, 연수익 차이 평균 {ya.mean():+.1%}p (2-14·2-15 기록 0.852, −4.9%p)")
R2 = pd.DataFrame({"X": np.zeros(30)}, index=pd.bdate_range("2020-01-01", periods=30))
b2 = E.backtest(R2, pd.Series(0.0, index=R2.index), {R2.index[0]: pd.Series({"X": 1.0})}, cost=0.0025)
p(f"- 비용 1,000만 원 × 0.25% = 25,000원 / 엔진 {-b2['ret'].iloc[0] * 1e7:,.0f}원")

# ---------------- 재무 점검
p("\n[재무 점검]")
S = A.sp_panel()
p(f"- 미국 S&P500 분기 패널: {S['t0'].min().date()}~{S['t0'].max().date()} {S['t0'].nunique()}분기, 분기당 {len(S) / S['t0'].nunique():.0f}종목, "
  f"값 있는 비율 FCF 이익률 {S['fcf_margin'].notna().mean():.0%}·ROE {S['roe'].notna().mean():.0%}·부채/자본 {S['debt_equity'].notna().mean():.0%}·FCF 수익률 {S['fcf_yield'].notna().mean():.0%}·시총 {S['mcap'].notna().mean():.0%}")
p(f"  재무 나이(분기말 − 최근 재무 기간 끝) 중앙 {S['fs_age_days'].median():.0f}일 (공시된 것만 쓰므로 > 0)")
x = S[S.yf == "AAPL"].tail(2)
p("  표본 AAPL: " + "; ".join(f"{r.t0.date()} FCF이익률 {r.fcf_margin:.1%} ROE {r.roe:.1%} 부채/자본 {r.debt_equity:.2f} FCF수익률 {r.fcf_yield:.1%}" for r in x.itertuples()))
fin = A.kr_fin()
p(f"- 한국 dart_fs: {len(fin):,}행 {fin['code'].nunique():,}종목 사업연도 {fin['fy'].min()}~{fin['fy'].max()}, 결측 영업현금흐름 {fin['cfo'].isna().mean():.1%}·설비투자 {fin['capex'].isna().mean():.1%}·부채 {fin['liab'].isna().mean():.1%}, 설비투자 음수 비율 {(fin['capex'] < 0).mean():.1%}")
x = fin[fin.code == "005930"].tail(2)
p("  표본 삼성전자(억 원): " + "; ".join(f"{int(r.fy)} 매출 {r.sales:,.0f} 영업현금 {r.cfo:,.0f} 설비투자 {r.capex:,.0f} 순이익 {r.ni:,.0f} 자본 {r.equity:,.0f} 부채 {r.liab:,.0f}" for r in x.itertuples()))

ROWS, CUR = [], {}
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()

# ---------------- (나) 미국 프로필
p("\n[(나) 미국 프로필 기본]")
bk = A.prof_us_books(S)
r, rec = A.follow(bk, "프로필", "filed")
CUR["B 미국 프로필"] = r
spr = spy.pct_change()[r.index[0]:].dropna()
rsp = A.adj("RSP").pct_change()[r.index[0]:].dropna()
yrs = len(r) / 252
for nm, x in [("B 미국 프로필", r), ("SPY", spr), ("RSP 동일가중 S&P500", rsp)]:
    m = A.metrics(x, rf, spr)
    m.update(A.ff_alpha(x, ff))
    if nm == "B 미국 프로필":
        m["회전율"] = rec["turnover"].sum() / yrs / 2
        m["거래 수"] = rec["trades"].sum()
        m["SPY 대체 비중 평균"] = rec["spy_sub"].mean()
    ROWS.append(dict(시장="미국", 전략=nm, **m))
    p(f"  {nm:16s} " + A.fmt_row(m))
p(f"  평균 종목 수 {rec['n'].mean():.1f}, 빈 분기 {(rec['n'] == 0).sum()}, 시세 없어 SPY 대체 비중 평균 {rec['spy_sub'].mean():.1%} 최대 {rec['spy_sub'].max():.1%}")
m6 = A.ff_alpha(r, ff)
p("  6요인 노출: " + ", ".join(f"{c} {m6['β' + c]:+.2f}(t {m6['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
pk = pd.concat([v[2].assign(t0=k) for k, v in bk.items() if v[2] is not None])
pk.to_csv(A.RES / "0b_us_picks.csv", encoding="utf-8-sig")
p("  최근 분기 선택: " + ", ".join(pk[pk.t0 == pk.t0.max()].index))
p("  업종 분포(전체 선택 횟수 상위): " + ", ".join(f"{k} {v:.0%}" for k, v in pk["sector"].value_counts(normalize=True).head(6).items()))
# 애크먼 실제 보유와 겹침: 그 분기 13F(분기말 기준) 보유 종목이 프로필을 통과했나, 프로필 점수 백분위
T = A.holdings()
hold = T[(T.shares > 0) & T.yf.notna()]
ov = []
for t0, g in S.groupby("t0"):
    g = g.set_index("yf")
    m = A.prof_mask(g, A.PDEF)
    sc = A.prof_score(g, A.PDEF).rank(pct=True)
    hs = hold[hold.period == t0]
    for h in hs.itertuples():
        if h.yf in g.index:
            ov.append(dict(t0=t0, yf=h.yf, w=h.weight, passed=bool(m.get(h.yf, False)), score_pct=sc.get(h.yf, np.nan),
                           top10=h.yf in set(bk[t0][1]["프로필"].index) if t0 in bk else False))
OV = pd.DataFrame(ov)
OV.to_csv(A.RES / "0b_overlap_us.csv", index=False, encoding="utf-8-sig")
p(f"  애크먼 13F 보유 중 S&P500 안에 있는 것 {len(OV)}건(분기×종목): 프로필 통과 {OV['passed'].mean():.0%}, 프로필 상위 10 안 {OV['top10'].mean():.0%}, "
  f"프로필 점수 백분위 중앙 {OV['score_pct'].median():.0%} (무작위면 50%)")

# ---------------- (다) 한국 프로필
p("\n[(다) 한국 프로필 기본]")
rbk = [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")]
G = A.kr_signals(KR, rbk, fin)
G.to_pickle(A.WORK / "kr_G.pkl")
W, recK = A.kr_pick(G)
recK.to_csv(A.RES / "0b_kr_picks.csv", index=False, encoding="utf-8-sig")
btk, mk = L.run(KR, W, name="C 한국 프로필")
rk = btk["ret"]
CUR["C 한국 프로필"] = rk
bew, mew = L.run(KR, {t: pd.Series(1.0 / len(KR["uni"][t]), index=KR["uni"][t]) for t in W})
bi = KR["bench"].reindex(rk.index)
for nm, x, extra in [("C 한국 프로필", rk, btk), ("코스피", bi, None), ("시총500 동일가중(분기)", bew["ret"], bew)]:
    m = A.metrics(x, KR["rf_d"], bi)
    m2 = E.metrics(x, KR["rf_d"], KR["bench"], None if extra is None else extra["turn"], None if extra is None else extra["trades"])
    m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
    if extra is not None:
        m["회전율"] = m2.get("연 회전율(편도)")
        m["거래 수"] = m2.get("거래 수")
    ROWS.append(dict(시장="한국", 전략=nm, **m))
    p(f"  {nm:16s} " + A.fmt_row(m))
p(f"  통과 종목 수 평균 {recK['n_pass'].mean():.1f}(최소 {recK['n_pass'].min()}), 보유 평균 {recK['n'].mean():.1f}")
p("  최근 선택: " + recK.iloc[-1]["picks"])
# 데이터 검사
p("\n[데이터 검사]")
for nm, x, bb in [("B 미국 프로필", r, spr), ("C 한국 프로필", rk, bi)]:
    p(f"  {nm} 일간 상위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in x.nlargest(5).items()))
    p(f"  {nm} 일간 하위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in x.nsmallest(5).items()))
    p(f"  {nm} 변동성/지수 배수 {x.std() / bb.reindex(x.index).std():.2f}")
held = sorted(set().union(*[set(w.index) for w in W.values()]))
rr = KR["r"].loc[rk.index, held]
lim = np.where(rr.index < pd.Timestamp("2015-06-15"), 0.15, 0.30)
p(f"  한국 보유 종목({len(held)}개) 가격제한폭 초과 {int((rr.abs().values > lim[:, None] + 0.005).sum())}건")
big = []
for t in sorted(set(pk.index)):
    a = A.adj(t)
    if a is None:
        continue
    q = a.pct_change()[r.index[0]:]
    big += [(t, d.date(), v) for d, v in q[q.abs() >= 0.5].items()]
p(f"  미국 선택 종목({pk.index.nunique()}개) 일간 ±50% 이상 {len(big)}건 " + ", ".join(f"{t} {d} {v:+.0%}" for t, d, v in big[:8]))
SM = pd.DataFrame(ROWS)
SM.to_csv(A.RES / "0b_summary.csv", index=False, encoding="utf-8-sig")
Y = A.yearly({"B 미국 프로필": r, "SPY": spr, "RSP": rsp})
YK = A.yearly({"C 한국 프로필": rk, "코스피": bi, "시총500 동일가중": bew["ret"]})
p("\n연도별 미국:\n" + Y.apply(lambda c: c.map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")).to_string())
p("\n연도별 한국:\n" + YK.apply(lambda c: c.map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")).to_string())
pd.to_pickle(CUR, A.WORK / "ret0b.pkl")
p(f"\n소요 {time.time() - t_start:.0f}s")
p.save("0b_console.txt")
A.touch_queue("0단계(기본 3부분)까지")
A.log("0단계 프로필(미국·한국) 기본 완료 → results/0b_console.txt")
