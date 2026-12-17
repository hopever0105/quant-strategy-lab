# -*- coding: utf-8 -*-
"""공용 기준값 점검 + 추가3-3 재현(로지스틱 상위20%, KODEX 782회·t 4.12, 비용 0.05%) + 데이터 검사. 전부 출력."""
import numpy as np, pandas as pd
from lib import HERE, load_panel, run, metrics, NAME
p = load_panel()
# 1) 국내: 1-19 에서 이미 점검한 load() 동일가중 vs 코스피 (같은 자료)
data = pd.read_pickle(HERE.parent / "semi_reversal_futures" / "results" / "data.pkl")
ew = data["ew_mkt"]["2010":"2025"]
ks = data["macro"].query("티커=='^KS11'").set_index("날짜")["종가"].astype(float).sort_index()["2009-12-30":"2025-12-31"]
print(f"[점검1 국내] 2010-2025 동일가중(load) 연 {(1+ew).prod()**(1/16)-1:.2%} vs 코스피 연 {(ks.iloc[-1]/ks.iloc[0])**(1/16)-1:.2%}; 수정주가 보정 건수 {len(data['breaks'])} (이전 기록 4,088)")
# 2) 미국 SPY
spy = data["us_px"]["SPY"].dropna()["2010":"2025"]; r = spy.pct_change().dropna(); yrs = (spy.index[-1]-spy.index[0]).days/365.25
e = (1+r).prod()**(1/yrs)-1; dr = (spy.iloc[-1]/spy.iloc[0])**(1/yrs)-1
print(f"[점검2 미국] SPY 엔진 {e:.4%} vs 직접 {dr:.4%} → {'일치' if round(e,4)==round(dr,4) else '불일치'}")
# 3) 비용: 1,000만 원 거래
d, t = run(p, {}, cost=0.0010); row = t.iloc[0]
print(f"[점검3 비용] 첫 매매 {row.date.date()} 비용률 0.10% → 1,000만 원 x 0.10% = {1e7*0.001:,.0f}원, 엔진 차감 (gross-net)x1,000만 = {1e7*(row.gross-row.net):,.0f}원")
# 4) 추가3-3 재현(2014-01~2026-10까지의 값과 비교: 3-3 은 자료가 더 짧아 건수가 조금 다를 수 있음)
for code in ["091160", "091230"]:
    d, t = run(p, {}, code=code, cost=0.0005)
    d2 = d[:"2026-10-31"]; t2 = t[t.date <= "2026-10-31"]
    m = metrics(d2, t2, "")
    print(f"[재현] {NAME[code]} 로지스틱 상위20% 비용 0.05%, ~2026-10: 매매 {m['매매수']}회, 1회 비용 전 {m['1회평균_비용전']:.3%}, t(비용 전) {m['t_비용전']:.2f}, 샤프 {m['샤프']:.2f}, CAGR {m['연수익']:.2%}")
print("  (3-3 기록: KODEX 782회, 1회 0.273%, t 4.12, 샤프 0.94, CAGR 13.65% / TIGER 773회, 0.28%, t 4.16, 샤프 0.97, CAGR 14.22%)")
# 데이터 검사
print("\n[데이터 검사]")
for code in ["091160", "091230"]:
    pc = p[p.code == code]
    print(f"  {NAME[code]} 패널 {pc.date.min().date()}~{pc.date.max().date()} {len(pc)}일, 장중 |r|>10% {(pc.intra.abs()>0.10).sum()}건, 결측(변동성20) {int(pc.vol20.isna().sum())}일, 확장창 분위 결측 {int(pc.hi20_3rd.isna().sum())}일")
    print("   상위5일: " + ", ".join(f"{a.date()} {b:+.2%}" for a, b in pc.set_index('date').intra.nlargest(5).items()))
    print("   하위5일: " + ", ".join(f"{a.date()} {b:+.2%}" for a, b in pc.set_index('date').intra.nsmallest(5).items()))
    for nm in ("quarter", "3rd", "half"):
        col = pc[f"hi20_{nm}"]; print(f"   변동성 {nm} 이상인 날 비율: {col.mean():.1%} (확장 창 250일 뒤부터 계산 가능)")
d, t = run(p, {}, cost=0.0010)
print(f"  기본 규칙 포트폴리오 일간 상위5일: " + ", ".join(f"{a.date()} {b:+.2%}" for a, b in d.nlargest(5).items()))
print(f"  기본 규칙 포트폴리오 일간 하위5일: " + ", ".join(f"{a.date()} {b:+.2%}" for a, b in d.nsmallest(5).items()))
mk = p[p.code=="091160"].set_index("date").mkt_intra
dd = d[d != 0]
print(f"  변동성 배수: 전략(거래일만) 일간 표준편차 {dd.std():.4f} / 코스피200 ETF 장중 {mk.std():.4f} = {dd.std()/mk.std():.2f}배")
# 확률 백분위가 학습 구간 분포 안 위치인지 → 상위 20% 날 비율
print(f"  pct>0.8 인 날 비율 KODEX {(p[p.code=='091160'].pct>0.8).mean():.1%} (기대 20% 안팎, 해마다 분포가 달라 조금 다를 수 있음)")
