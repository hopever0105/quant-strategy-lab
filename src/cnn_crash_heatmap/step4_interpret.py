# -*- coding: utf-8 -*-
"""
성과 해석용 수익 원천 분해 (보완 3 최종 일수익을 그대로 읽음, 새 학습 없음)
 1) 시장(SPY 초과수익) 회귀: 알파·베타, Newey-West 5일 t
 2) 타이밍 능력: Treynor-Mazuy(제곱항), Henriksson-Merton(하락일 항)
 3) 빠진 날 분해: 시장 밖에 있던 날 SPY가 낸 수익 합(피한 손실 vs 놓친 이익), 현금 이자 기여
 4) 전략 일간 수익 상위 5% 날 제거 후 성과, SPY 최고·최악 10일 제외 영향
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hm_lib as H

HERE = os.path.dirname(os.path.abspath(__file__))
R = pd.read_csv(os.path.join(HERE, "results", "3_최종_일수익.csv"), index_col=0, parse_dates=True)
cash = pd.Series(H.cash_daily(R.index), index=R.index).fillna(0.0)
spy = R["SPY 보유"]
mkt = spy - cash
out = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


def ols(y, X):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})


names = [c for c in R.columns if c != "SPY 보유"]
P("[1·2] 시장 회귀와 타이밍 (일간 초과수익, 알파는 연율 = 일 알파 × 252, NW 5일 t)")
P("| 전략 | 베타 | 연 알파 | 알파 t | TM 제곱항 | TM t | TM 알파 | HM 하락항 | HM t | HM 알파 |")
P("|---|---|---|---|---|---|---|---|---|---|")
rows = []
for c in names:
    y = R[c] - cash
    m1 = ols(y, mkt.to_frame("m"))
    X2 = pd.DataFrame({"m": mkt, "m2": mkt ** 2})
    m2 = ols(y, X2)
    X3 = pd.DataFrame({"m": mkt, "dn": np.minimum(mkt, 0)})
    m3 = ols(y, X3)
    P(f"| {c} | {m1.params['m']:.3f} | {m1.params['const']*252:.2%} | {m1.tvalues['const']:.2f} | "
      f"{m2.params['m2']:.3f} | {m2.tvalues['m2']:.2f} | {m2.params['const']*252:.2%} | "
      f"{m3.params['dn']:.3f} | {m3.tvalues['dn']:.2f} | {m3.params['const']*252:.2%} |")
    rows.append(dict(전략=c, 베타=m1.params['m'], 연알파=m1.params['const'] * 252, 알파t=m1.tvalues['const'],
                     TM=m2.params['m2'], TM_t=m2.tvalues['m2'], HM=m3.params['dn'], HM_t=m3.tvalues['dn']))
pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "4_시장회귀_타이밍.csv"), index=False, encoding="utf-8-sig")

P("")
P("[3] 시장 밖(비중 0.5 미만으로 본 날) 분해 — 그날 SPY 수익 합(단순 합, 연평균)")
P("| 전략 | 밖에 있던 날 | 그날 SPY 하락일 수익 합 | 그날 SPY 상승일 수익 합 | 순(피한 손실 + 놓친 이익) 연평균 | 현금 이자 연평균 |")
P("|---|---|---|---|---|---|")
yrs = len(R) / 252
rows = []
for c in names:
    # 비중 추정: 전략 수익이 SPY 수익과 같으면 보유, 현금과 같으면 빠짐 (변동성 맞춤은 비율 회귀가 불안정해 제외)
    if "맞춤" in c:
        continue
    d = R[c]
    out_day = (np.abs(d - cash) < np.abs(d - spy) * 0.5) & (spy.abs() > 1e-6)
    s_out = spy[out_day]
    dn = s_out[s_out < 0].sum()
    up = s_out[s_out > 0].sum()
    P(f"| {c} | {out_day.sum()} | {dn:.1%} | {up:.1%} | {-(dn + up) / yrs:.2%} | {cash[out_day].sum() / yrs:.2%} |")
    rows.append(dict(전략=c, 밖일수=int(out_day.sum()), 하락합=dn, 상승합=up, 순연평균=-(dn + up) / yrs, 이자연평균=cash[out_day].sum() / yrs))
pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "4_빠진날_분해.csv"), index=False, encoding="utf-8-sig")

P("")
P("[4] 쏠림 점검: 전략 일간 수익 상위 5% 날 제거 / SPY 최고 10일·최악 10일 날짜에 전략 수익 0 처리")
P("| 전략 | 원래 샤프 | 원래 CAGR | 상위 5% 제거 CAGR | SPY 최고 10일 0 CAGR | SPY 최악 10일 0 CAGR |")
P("|---|---|---|---|---|---|")
best10 = spy.nlargest(10).index
worst10 = spy.nsmallest(10).index
rows = []
for c in R.columns:
    r = R[c]
    p0 = H.perf(r)
    cut = r.quantile(0.95)
    r1 = r.where(r <= cut, 0.0)
    r2 = r.copy(); r2[best10] = 0.0
    r3 = r.copy(); r3[worst10] = 0.0
    g = lambda x: (1 + x).prod() ** (252 / len(x)) - 1
    P(f"| {c} | {p0['샤프']:.3f} | {g(r):.2%} | {g(r1):.2%} | {g(r2):.2%} | {g(r3):.2%} |")
    rows.append(dict(전략=c, 샤프=p0['샤프'], CAGR=g(r), 상위5제거=g(r1), SPY최고10제거=g(r2), SPY최악10제거=g(r3)))
pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "4_쏠림점검.csv"), index=False, encoding="utf-8-sig")
P("SPY 최고 10일:", ", ".join(d.strftime("%Y-%m-%d") for d in best10))
P("SPY 최악 10일:", ", ".join(d.strftime("%Y-%m-%d") for d in worst10))

P("")
P("[5] (나) 변동성 규칙과 SPY 연도별 차이 (상위 기여·손실 해)")
yr = R.groupby(R.index.year).apply(lambda x: (1 + x).prod() - 1)
dd = (yr["(나) 모델 없는 최종: 20일 변동성 낮을 때만"] - yr["SPY 보유"]).sort_values()
P(" ".join(f"{y}:{v:+.1%}" for y, v in dd.items()))

open(os.path.join(HERE, "results", "4_interpret_console.txt"), "w", encoding="utf-8").write("\n".join(out))
