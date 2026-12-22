# -*- coding: utf-8 -*-
"""0단계: 기준값 점검(규칙 9) → 재무 점검 → 기본 실행(N=3 매출·영업이익 연속 증가 + 60일 변동성 하위 50%) → 데이터 검사"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sg_lib as S  # noqa: E402

L, L2, E, D = S.L, S.L2, S.E, S.D
t0 = time.time()
OUT, ROWS = [], []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


S.touch_queue("0단계 시작")
MK = {"KR": L.ctx("KR"), "US": L.ctx("US")}
# ---------------- 기준값 점검
p("[기준값 점검]")
KR = MK["KR"]
p(f"- 국내 수정주가 단절 보정 {len(KR['breaks']):,}건 (이전 항목 4,088건)")
rb = [t for t in KR["rebal"] if t >= pd.Timestamp("2001-01-01")]
bt, _ = L.run(KR, L.ew_universe(KR, rb))
ew = bt["ret"]
k = KR["bench"].reindex(ew.index)
ya = (1 + ew).groupby(ew.index.year).prod() - (1 + k).groupby(k.index.year).prod()
p(f"- 시총 상위 500 동일가중 vs 코스피(2001~): 일수익 상관 {ew.corr(k):.3f}, 연수익 차이 평균 {ya.mean():+.1%}p (2-14 기록 0.852, −4.9%p)")
spy = D.load_spy()
spy = spy[spy.index >= "2000-01-01"]
R1 = pd.DataFrame({"SPY": spy.pct_change().fillna(0.0)})
b1 = E.backtest(R1, pd.Series(0.0, index=R1.index), {R1.index[0]: pd.Series({"SPY": 1.0})}, cost=0.0)
direct = (spy.iloc[-1] / spy.iloc[0]) ** (252 / (len(R1) - 1)) - 1
eng = (1 + b1["ret"]).prod() ** (252 / len(b1["ret"])) - 1
p(f"- SPY 매수 후 보유 CAGR 직접 {direct:.4%} / 엔진 {eng:.4%} → {'일치' if abs(direct - eng) < 5e-5 else '불일치'} (2-14 기록 7.9954%)")
R2 = pd.DataFrame({"X": np.zeros(30)}, index=pd.bdate_range("2020-01-01", periods=30))
b2 = E.backtest(R2, pd.Series(0.0, index=R2.index), {R2.index[0]: pd.Series({"X": 1.0})}, cost=0.0025)
p(f"- 비용 1,000만 원 × 0.25% = 25,000원 / 엔진 {-b2['ret'].iloc[0] * 1e7:,.0f}원")

# ---------------- 재무 점검
p("\n[재무 점검]")
A = S.kr_annual()
p(f"- 한국 dart_fs 연간: {len(A):,}행 {A['code'].nunique():,}종목, 사업연도 {A['fy'].min()}~{A['fy'].max()}, 매출 결측 {A['sales'].isna().mean():.1%}·영업이익 결측 {A['op'].isna().mean():.1%}")
s = A[A["code"] == "005930"].sort_values("fy").tail(4)
p("  표본 삼성전자 매출·영업이익(조 원, dart_fs 단위는 억 원): " + ", ".join(f"{int(r.fy)} {r.sales / 1e4:.1f}·{r.op / 1e4:.1f}" for r in s.itertuples()))
U = S.us_annual()
p(f"- 미국 us_fs 10-K 연간: {len(U):,}행 {U['code'].nunique():,}종목, 회계연도말 {U['pend'].min().date()}~{U['pend'].max().date()}, 매출 결측 {U['sales'].isna().mean():.1%}·영업이익 결측 {U['op'].isna().mean():.1%}, 사용 가능일 − 회계연도말 중앙 {(U['avail'] - U['pend']).dt.days.median():.0f}일")
s = U[U["code"] == "AAPL"].sort_values("pend").tail(4)
p("  표본 AAPL 매출·영업이익(십억 달러): " + ", ".join(f"{r.pend.date()} {r.sales / 1e9:.1f}·{r.op / 1e9:.1f}(사용 {r.avail.date()})" for r in s.itertuples()))

# ---------------- 기본 실행
p("\n[기본: 매출·영업이익 3년 연속 증가(4개 연도) + 60일 변동성 유니버스 하위 50%, 동일가중 월말]")
RET = {}
for mkt in ("KR", "US"):
    c = MK[mkt]
    rb = [t for t in c["rebal"] if t >= pd.Timestamp(S.START[mkt])]
    G = S.fund(c, mkt)
    lv = S.lowvol_pct(c, rb)
    grow = (G["s_run"].reindex(rb) >= 3) & (G["o_run"].reindex(rb) >= 3)
    low = lv <= 0.5
    cov = np.mean([G["n_years"].loc[t].reindex(c["uni"][t]).notna().mean() for t in rb])
    rate = np.mean([grow.loc[t].reindex(c["uni"][t]).fillna(False).mean() for t in rb])
    W, npk = S.pick(c, rb, grow & low)
    bt, m = L.run(c, W, name="기본")
    m.update(구분=mkt, 실험="기본")
    ROWS.append(m)
    RET[mkt] = bt["ret"]
    bew, mew = L.run(c, L.ew_universe(c, rb))
    mew.update(구분=mkt, 실험="유니버스 동일가중")
    ROWS.append(mew)
    bi = c["bench"].reindex(bt["ret"].index)
    mi = E.metrics(bi, c["rf_d"], c["bench"])
    mi.update(구분=mkt, 실험=c["bench_name"])
    ROWS.append(mi)
    p(f"\n{mkt} {rb[0].date()}~{c['end'].date()} | 재무 있는 비율 {cov:.0%}, 3년 연속 성장 통과 {rate:.1%}, 성장 + 저변동 평균 {npk.mean():.0f}종목(최소 {npk.min()})")
    p("  전략   " + L.fmt(m))
    p("  동일가중 " + L.fmt(mew))
    p("  지수   " + L.fmt(mi))
    r = bt["ret"]
    p("  포트 일간 상위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in r.nlargest(5).items()))
    p("  포트 일간 하위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in r.nsmallest(5).items()))
    p(f"  변동성/지수 배수 {r.std() / bi.std():.2f}")
    held = sorted(set().union(*[set(w.index) for w in W.values()]))
    rr = c["r"].loc[r.index, held]
    if mkt == "KR":
        lim = np.where(rr.index < pd.Timestamp("2015-06-15"), 0.15, 0.30)
        p(f"  보유 종목({len(held)}개) 가격제한폭 초과 {int((rr.abs().values > lim[:, None] + 0.005).sum())}건")
    else:
        p(f"  보유 종목({len(held)}개) 일간 ±50% 이상 {int((rr.abs() >= 0.5).sum().sum())}건")
pd.DataFrame(ROWS).to_csv(S.RES / "0_base_summary.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(RET).to_pickle(S.WORK / "ret0.pkl")
Y = E.yearly(RET)
p("\n연도별: " + Y.applymap(lambda x: f"{x:+.1%}" if pd.notna(x) else "").to_string())
p(f"\n소요 {time.time() - t0:.0f}s")
(S.RES / "0_base_console.txt").write_text("\n".join(OUT), encoding="utf-8")
S.touch_queue("0단계(기본)까지")
S.log("0단계 완료 → results/0_base_console.txt")
