# -*- coding: utf-8 -*-
"""공용 코드 기준값 점검 + 데이터 검사(요약하지 않고 출력)."""
import numpy as np, pandas as pd
from lib import load_data, build_panel, run, NAME, CODES, HERE
data = load_data()
# 1) 국내: load() 동일가중 vs 코스피
ew = data["ew_mkt"]["2010":"2025"]
ks = data["macro"].query("티커=='^KS11'").set_index("날짜")["종가"].astype(float).sort_index()["2009-12-30":"2025-12-31"]
ks_cagr = (ks.iloc[-1] / ks.iloc[0]) ** (1 / 16) - 1
ew_cagr = (1 + ew).prod() ** (1 / 16) - 1
print(f"[점검1 국내] 2010-2025 동일가중(load) 연 {ew_cagr:.2%} vs 코스피 연 {ks_cagr:.2%} (동일가중이 소형주 효과로 더 높거나 비슷하면 상식 범위)")
print(f"[점검1 국내] 수정주가 보정 건수 {len(data['breaks'])} (이전 기록 4,088과 비교)")
# 2) 미국 SPY: 엔진식(일간 곱) vs 직접(가격 비율)
spy = data["us_px"]["SPY"].dropna()["2010":"2025"]
r = spy.pct_change().dropna()
yrs = (spy.index[-1] - spy.index[0]).days / 365.25
eng = (1 + r).prod() ** (1 / yrs) - 1; direct = (spy.iloc[-1] / spy.iloc[0]) ** (1 / yrs) - 1
print(f"[점검2 미국] SPY 2010-2025 엔진 {eng:.4%} vs 직접 {direct:.4%} → {'일치' if round(eng,4)==round(direct,4) else '불일치'}")
# 3) 비용: 1,000만 원 거래
p = build_panel(data)
d, g, t = run(p, {"q": 80})
row = t.iloc[0]
print(f"[점검3 비용] 첫 매매 {row.date.date()} {NAME[row.code]} 비용률 {row.cost:.5f} → 1,000만 원 x 비용률 = {1e7*row.cost:,.0f}원, 엔진 차감(gross-net)x1,000만 = {1e7*(row.gross-row.net):,.0f}원")
# 호가 단위 추정 확인
for c in CODES:
    pc = p[p.code == c]
    print(f"[호가] {NAME[c]} 추정 호가/가격 비용 평균(연도별): " + ", ".join(f"{y}:{v:.3%}" for y, v in pc.groupby(pc.date.dt.year)["f_cost"].mean().items()))
# 데이터 검사
print("\n[데이터 검사]")
for c in CODES:
    pc = p[p.code == c]
    lim = np.where(pc.date < "2015-06-15", 0.15, 0.30)
    print(f"  {NAME[c]} 선물 장중수익 |r|>가격제한폭 {int((pc.f_intra.abs() > lim).sum())}건, 갭 |r|>제한폭 {int((pc.f_gap.abs() > lim).sum())}건, "
          f"현물 장중 결측 {int(pc.s_intra.isna().sum())}일, 선물-현물 장중수익 상관 {pc[['f_intra','s_intra']].corr().iloc[0,1]:.3f}")
    print(f"  {NAME[c]} 선물 장중 상위5일: " + ", ".join(f"{a.date()} {b:+.2%}" for a, b in pc.set_index('date').f_intra.nlargest(5).items()))
    print(f"  {NAME[c]} 선물 장중 하위5일: " + ", ".join(f"{a.date()} {b:+.2%}" for a, b in pc.set_index('date').f_intra.nsmallest(5).items()))
print(f"  포트폴리오(기본) 일간 상위5일: " + ", ".join(f"{a.date()} {b:+.2%}" for a, b in d.nlargest(5).items()))
print(f"  포트폴리오(기본) 일간 하위5일: " + ", ".join(f"{a.date()} {b:+.2%}" for a, b in d.nsmallest(5).items()))
kint = p.drop_duplicates("date").set_index("date").k200_intra
dd = d[d != 0]
print(f"  변동성 배수: 전략(거래일만) 일간 표준편차 {dd.std():.4f} / 코스피200 선물 장중 {kint.std():.4f} = {dd.std()/kint.std():.2f}배 (1.5배 넘으면 원인 확인: 두 종목 반도체 집중이라 자연스러움)")
print(f"  표본: {p.date.min().date()}~{p.date.max().date()}, 종목·일 {len(p)}행")
p.to_pickle(HERE / "results" / "panel.pkl")
