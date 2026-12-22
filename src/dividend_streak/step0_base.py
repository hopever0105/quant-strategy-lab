# -*- coding: utf-8 -*-
"""0단계: 기준값 점검(규칙 9) → 배당 자료 점검 → 기본 실행(미국·한국) → 데이터 검사.

기본(장기 고배당주)
 미국: S&P500 그 시점 구성(시총 고친 패널), 직전 달력연도까지 주당 배당 3년 연속 유지·증가(전년의 98% 이상) + 이익 감소 함정 필터
       (최근 4분기 순이익 > 0, 전년 대비 ≥ 0, 배당성향 ≤ 100%) → 배당수익률(최근 1년 주당 배당 ÷ 종가) 높은 순 20종목 동일가중,
       3월 말 신호 → 다음 거래일 진입, 연 1회, 보유 종목은 조건 통과 + 순위 40 안이면 계속 보유. 편도 0.10%.
       벤치마크 SPY, RSP, 배당 ETF SCHD·VIG·NOBL·SDY·DVY·HDV(us_price 수정종가, 배당 포함).
 한국: 시총 상위 500(상장폐지 포함) 중 시총 상위 200, DART 현금배당총액 3년 연속 유지·증가 + 순이익 > 0·전년 이상·배당성향 ≤ 100%
       → 배당수익률(최근 사업연도 배당총액 ÷ 시총) 높은 순 20종목, 4월 말 연 1회(사업연도 다음 해 4월 1일부터 사용). 편도 0.25%.
       벤치마크 코스피, 시총500 동일가중, TIGER 코스피고배당·TIGER 배당성장(krx_etf_daily 종가 — 분배금 빠진 가격 수익, 참고만).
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
M.touch_queue("0단계 기본 실행 중")
L, KR = A.kr_ctx()
E = L.E
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()

p("[기준값 점검 — 규칙 9]")
sb = {pd.Timestamp("2013-03-28"): (pd.Timestamp("2013-04-01"), {"X": pd.Series({"SPY": 1.0})}, None)}
r_eng, _ = A.follow(sb, "X", cost=0.0)
s = spy[spy.index >= pd.Timestamp("2013-04-01")]
direct = (s.iloc[-1] / s.iloc[0]) ** (252 / (len(s) - 1)) - 1
eng = (1 + r_eng).prod() ** (252 / len(r_eng)) - 1
p(f"- SPY 매수 후 보유(2013-04-01~{s.index[-1].date()}) CAGR 직접 {direct:.4%} / 엔진 {eng:.4%} → {'일치' if abs(direct - eng) < 5e-5 else '불일치'}")
r1, _ = A.follow(sb, "X", cost=0.001, end=pd.Timestamp("2013-04-20"))
r0, _ = A.follow(sb, "X", cost=0.0, end=pd.Timestamp("2013-04-20"))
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
sch = M.us_bench("SPY", spy.index)
x = pd.concat([sch, spr], axis=1).dropna()
p(f"- us_price SPY 수정종가 vs 야후 캐시 SPY 일간 수익 상관 {x.corr().iloc[0, 1]:.4f}, 연수익 차이 {((1 + x.iloc[:, 0]).prod() ** (252 / len(x)) - (1 + x.iloc[:, 1]).prod() ** (252 / len(x))):+.2%}p (벤치마크 ETF 출처 점검)")

p("\n[배당 자료 점검]")
for t in ["KO", "JNJ", "PG", "XOM", "AAPL", "T"]:
    D = M.us_divs(t)
    if D is None:
        continue
    y = D.groupby(D.index.year).agg(["sum", "count"])
    p(f"- {t} 복원 주당 배당(분할 반영): " + ", ".join(f"{yy} {v['sum']:.2f}({int(v['count'])}회)" for yy, v in y.loc[2019:2025].iterrows()))
S = M.us_panel()
p(f"- 미국 패널 {S['t0'].min().date()}~{S['t0'].max().date()}, 배당수익률 있는 행 {S['dy'].notna().mean():.0%}(배당 > 0 {(S['dy'] > 0).mean():.0%}), 3년 연속 유지·증가 {(S['streak'] >= 3).mean():.0%}, 이익 증가 판정 가능 {S['ni_g_ttm'].notna().mean():.0%}")
p(f"  배당수익률 분포(배당 > 0): 중앙 {S.loc[S.dy > 0, 'dy'].median():.2%}, 상위 10% 경계 {S.loc[S.dy > 0, 'dy'].quantile(0.9):.2%}, 25% 넘어 제외 처리 행 수는 패널 생성 때 NaN")
fin_k = M.kr_div()
p(f"- 한국 dart_div_raw 현금배당총액 {len(fin_k):,}건(회사·사업연도), 사업연도 {fin_k.fy.min()}~{fin_k.fy.max()}, 회사 {fin_k.code.nunique():,}")
for c, nm in [("005930", "삼성전자"), ("000660", "SK하이닉스"), ("033780", "KT&G"), ("105560", "KB금융")]:
    x = fin_k[fin_k.code == c].set_index("fy")["div"].sort_index() / 1e8
    p(f"  {nm} 배당총액(억 원): " + ", ".join(f"{int(a)} {b:,.0f}" for a, b in x.loc[2019:].items()))

ROWS, CUR = [], {}
p("\n[기본 실행 — 미국]")
bk = M.us_books(S)
r, rec = A.follow(bk, KEY, "filed")
first = min(k_ for k_, v in bk.items() if v[2] is not None)
r = r[r.index > bk[first][0]]
CUR["미국 고배당"] = r
sp_ = spr.reindex(r.index)
yrs = len(r) / 252
bench = {"SPY": sp_, "RSP": A.adj("RSP").pct_change().reindex(r.index)}
for tk in ["SCHD", "VIG", "NOBL", "SDY", "DVY", "HDV"]:
    bench[tk] = M.us_bench(tk, r.index)
for nm, x in [("미국 고배당 20종목", r)] + list(bench.items()):
    x = x.dropna()
    m = A.metrics(x, rf, sp_)
    m.update(A.ff_alpha(x, ff))
    if nm.startswith("미국"):
        m["회전율"] = rec["turnover"].sum() / yrs / 2
        m["거래 수"] = rec["trades"].sum()
    ROWS.append(dict(시장="미국", 전략=nm, **m))
    p(f"  {nm:16s} " + A.fmt_row(m))
m6 = A.ff_alpha(r, ff)
p("  6요인 노출: " + ", ".join(f"{c} {m6['β' + c]:+.2f}(t {m6['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
for tk in ["SCHD", "VIG", "NOBL"]:
    ex = (r - bench[tk]).dropna()
    p(f"  {tk} 대비 일간 초과 연 {ex.mean() * 252:+.1%} (t {ex.mean() / ex.std() * np.sqrt(len(ex)):+.2f})")
p(f"  첫 종목 보유 신호 {first.date()} (주당 배당 3년 연속 판정에 2009~ 시세 필요), 평균 종목 {rec['n'].mean():.1f}(최소 {rec['n'].min()}), SPY 대체 비중 평균 {rec['spy_sub'].mean():.1%}")
pk = pd.concat([v[2].assign(t0=k_) for k_, v in bk.items() if v[2] is not None])
pk.to_csv(M.RES / "0_us_picks.csv", encoding="utf-8-sig")
p("  통과 종목 수(해마다): " + ", ".join(f"{k_.year} {int(v[2]['n_pass'].iloc[0])}" for k_, v in bk.items() if v[2] is not None))
p("  최근 선택: " + ", ".join(f"{t}({v:.1%})" for t, v in pk[pk.t0 == pk.t0.max()]["dy"].items()))
p("  업종 비중: " + ", ".join(f"{a} {b:.0%}" for a, b in pk["sector"].value_counts(normalize=True).head(8).items()))

p("\n[기본 실행 — 한국]")
rbk = [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")]
G = M.kr_G(KR, rbk)
W, recK = M.kr_pick(G)
Wn = {t: w for t, w in W.items() if len(w)}
recK.to_csv(M.RES / "0_kr_picks.csv", index=False, encoding="utf-8-sig")
btk, mk = L.run(KR, Wn)
rk = btk["ret"]
CUR["한국 고배당"] = rk
bi = KR["bench"].reindex(rk.index)
bew, _ = L.run(KR, {t: pd.Series(1.0 / len(KR["uni"][t]), index=KR["uni"][t]) for t in Wn})
sys.path.insert(0, str(A.STRAT / "oneil_canslim"))
import cs_data as F  # noqa: E402
etf = {}
for cd, nm in [("210780", "TIGER 코스피고배당(가격)"), ("211560", "TIGER 배당성장(가격)")]:
    x = pd.read_sql(f"SELECT BAS_DD, TDD_CLSPRC FROM krx_etf_daily WHERE ISU_CD='{cd}' ORDER BY BAS_DD", F._con())
    x = x.set_index(pd.to_datetime(x["BAS_DD"]))["TDD_CLSPRC"].astype(float)
    etf[nm] = x.pct_change().reindex(rk.index)
for nm, x, ex in [("한국 고배당 20종목", rk, btk), ("코스피", bi, None), ("시총500 동일가중", bew["ret"], bew)] + [(k_, v.dropna(), None) for k_, v in etf.items()]:
    m = A.metrics(x, KR["rf_d"], bi)
    m2 = E.metrics(x, KR["rf_d"], KR["bench"], None if ex is None else ex["turn"], None if ex is None else ex["trades"])
    m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
    if ex is not None:
        m["회전율"], m["거래 수"] = m2.get("연 회전율(편도)"), m2.get("거래 수")
    ROWS.append(dict(시장="한국", 전략=nm, **m))
    p(f"  {nm:16s} " + A.fmt_row(m))
sec, nmK = M.GB.kr_sector()
last = recK[recK.n > 0].iloc[-1]
p(f"  첫 종목 보유 {recK[recK.n > 0]['t'].min().date()}, 통과 평균 {recK.loc[recK.n > 0, 'n_pass'].mean():.0f}(최소 {recK.loc[recK.n > 0, 'n_pass'].min()}), 최근({last['t'].date()}) 선택 " + ", ".join(nmK.get(c, c) for c in last["picks"].split(",")))
gl = G[G.t == last["t"]].set_index("code")
p("  최근 선택 배당수익률: " + ", ".join(f"{nmK.get(c, c)} {gl.loc[c, 'dy']:.1%}" for c in last["picks"].split(",")[:10]))
hv = pd.Series([sec.get(c, "분류 없음") for w in Wn.values() for c in w.index]).value_counts(normalize=True)
p("  업종 비중(현재 분류): " + ", ".join(f"{a} {b:.0%}" for a, b in hv.head(8).items()))

p("\n[데이터 검사]")
for nm, x, bb in [("미국", r, sp_), ("한국", rk, bi)]:
    p(f"  {nm} 일간 상위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in x.nlargest(5).items()))
    p(f"  {nm} 일간 하위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in x.nsmallest(5).items()))
    p(f"  {nm} 변동성/지수 배수 {x.std() / bb.reindex(x.index).std():.2f}")
held = sorted(set().union(*[set(w.index) for w in Wn.values()]))
rr = KR["r"].loc[rk.index, held]
lim = np.where(rr.index < pd.Timestamp("2015-06-15"), 0.15, 0.30)
p(f"  한국 보유 {len(held)}종목 가격제한폭 초과 {int((rr.abs().values > lim[:, None] + 0.005).sum())}건")
big = []
for t in sorted(set(pk.index)):
    a = A.adj(t)
    if a is None:
        continue
    q = a.pct_change()[r.index[0]:]
    big += [(t, d.date(), v) for d, v in q[q.abs() >= 0.4].items()]
p(f"  미국 선택 {pk.index.nunique()}종목 일간 ±40% 이상 {len(big)}건 " + ", ".join(f"{t} {d} {v:+.0%}" for t, d, v in big[:10]))
pd.DataFrame(ROWS).to_csv(M.RES / "0_base_summary.csv", index=False, encoding="utf-8-sig")
Y = A.yearly({"미국 고배당": r, "SPY": sp_, "SCHD": bench["SCHD"], "VIG": bench["VIG"], "NOBL": bench["NOBL"]})
YK = A.yearly({"한국 고배당": rk, "코스피": bi, "시총500 동일가중": bew["ret"]})
p("\n연도별 미국:\n" + Y.apply(lambda c: c.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")).to_string())
p("\n연도별 한국:\n" + YK.apply(lambda c: c.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")).to_string())
pd.to_pickle(CUR, M.WORK / "ret0.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("0_base_console.txt")
M.touch_queue("0단계(기본)까지")
M.log("0단계 완료 → results/0_base_console.txt")
