# -*- coding: utf-8 -*-
"""
0단계(기본): 데이터 검사 + 공용 코드 기준값 점검 + 1-3 결과 재현(같은 예측으로 21개 조합) + 주 후보 기본 성과
- 예측: 06_퀀트공부/딥러닝/결과/추가1-3_앙상블_2005년부터/점수패널.csv (원본 셀이 2006~ 매년 재학습한 MLP 4종 예측, 시드 3개 평균)
- 실행: ta_env 파이썬으로 python step0_base.py
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ma_lib as L

out_lines = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out_lines.append(s)


px = L.load_px()
pm = L.month_index(px)
P(f"[데이터] sample_etf {px.index.min().date()} ~ {px.index.max().date()}, {len(px)}거래일, 월말 {len(pm)}개 ({pm.index[0].date()}~{pm.index[-1].date()})")
P("자산별 첫 가격일: " + ", ".join(f"{a} {px[a].first_valid_index().date()}" for a in L.ASSETS))
P("자산별 결측(첫 가격 이후): " + ", ".join(f"{a} {int(px[a].loc[px[a].first_valid_index():].isna().sum())}" for a in L.ASSETS))

# ---------------- 데이터 검사: 일간 수익률 극단값
rd = px.pct_change(fill_method=None)
P("\n[데이터 검사] 자산별 일간 수익률 |r|>15% 건수 / 최대 / 최소 (ETF라 가격제한폭 없음, 15%는 이상치 확인용 기준)")
for a in L.ASSETS:
    r = rd[a].dropna()
    P(f"  {a}: {int((r.abs() > 0.15).sum())}건, 최대 {r.max() * 100:.2f}% ({r.idxmax().date()}), 최소 {r.min() * 100:.2f}% ({r.idxmin().date()})")
P("  일간 |r|>15% 전체 목록:")
big = rd.stack()
big = big[big.abs() > 0.15]
for (d, a), v in big.items():
    P(f"    {d.date()} {a} {v * 100:.2f}%")
# 0 이하 가격
P(f"  0 이하 가격: {int((px <= 0).sum().sum())}건")
# 수정주가 단절: 하루 -45% 이하 또는 +80% 이상 (분할 미반영 의심)
P(f"  분할 미반영 의심(하루 -45% 이하 또는 +80% 이상): {int(((rd < -0.45) | (rd > 0.8)).sum().sum())}건 -> 수정주가 보정 0건")

# ---------------- 기준값 점검 (규칙 9)
fwd0 = L.fwd_returns(px, 0)
nxt = pd.Series(pm.index[1:], index=pm.index[:-1])
w_spy = pd.DataFrame(0.0, index=pm.index[:-1], columns=L.ASSETS)
w_spy["SPY"] = 1.0
w_spy = w_spy[w_spy.index >= "2005-12-31"]
r_spy_eng, _, _ = L.port(w_spy, fwd0, cost=0.0, next_idx=nxt)
st = L.perf(r_spy_eng)
p0 = pm["SPY"].loc[w_spy.index[0]]   # 월말 = 그 달 마지막 거래일 종가
p1 = pm["SPY"].loc[r_spy_eng.index[-1]]
yrs = len(r_spy_eng) / 12
cagr_direct = (p1 / p0) ** (1 / yrs) - 1
P(f"\n[기준값 점검] SPY 매수 후 보유 {w_spy.index[0].date()}~{r_spy_eng.index[-1].date()}: 엔진 CAGR {st['CAGR'] * 100:.2f}% vs 직접 계산 {cagr_direct * 100:.2f}% -> {'일치' if abs(st['CAGR'] - cagr_direct) < 5e-5 else '불일치'}")
# 비용: 첫 달 회전율 1.0(전액 매수) x 0.10% -> 1,000만 원이면 1만 원
r_c, _, to_c = L.port(w_spy, fwd0, cost=0.001, next_idx=nxt)
cost_eng = (r_spy_eng.iloc[0] - r_c.iloc[0]) * 10_000_000
P(f"[기준값 점검] 비용: 1,000만 원 전액 매수 x 0.10% = {10_000_000 * 0.001:,.0f}원 vs 엔진 첫 달 차감 {cost_eng:,.0f}원 -> {'일치' if abs(cost_eng - 10000) < 0.5 else '불일치'}")
# 현금 이자 확인: 비중 0이면 현금 수익률만
dg = L.load_macro_daily(["DGS3MO"])["DGS3MO"].ffill()
cash_m = (L.month_end(dg).reindex(pm.index).ffill() / 100 / 12)
w_cash = w_spy * 0.0
r_cash, _, _ = L.port(w_cash, fwd0, cost=0.001, cash_m=cash_m, next_idx=nxt)
P(f"[기준값 점검] 전액 현금이면 월수익 = 3개월 국채 금리/12: 엔진 평균 {r_cash.mean() * 1200:.3f}%/년 vs 금리 평균 {cash_m.reindex(w_cash.index).mean() * 1200:.3f}%/년")

# ---------------- 1-3 결과 재현: 같은 예측(점수패널) -> 21개 조합
sp = pd.read_csv(os.path.join(L.OLD13, "점수패널.csv"), parse_dates=["date"], float_precision="round_trip").set_index(["date", "asset"]).sort_index()  # 동점 순위가 1비트 차이로 바뀌지 않게
old_perf = pd.read_csv(os.path.join(L.OLD13, "성과.csv"), index_col=0)
SC = [c[2:] for c in sp.columns if c.startswith("r_")]
rets, tos, wts = {}, {}, {}
for s in SC:
    w1 = L.w_topk(sp["r_" + s], 3)
    wts[f"{s} · 매달"] = w1
    wts[f"{s} · 3개월평균점수"] = L.w_topk(sp["s3_" + s], 3)
    wts[f"{s} · 3개월보유"] = L.w_hold(w1, 3)
avail = sp["ret1"].notna().unstack() if "ret1" in sp.columns else sp["r_모멘텀"].notna().unstack()
wts["10개 같은 비중"] = L.w_ew(wts[f"{SC[0]} · 매달"].index, avail)
for k, w in wts.items():
    rets[k], tos[k], _ = L.port(w, fwd0, cost=0.001, next_idx=nxt)
spy = fwd0["SPY"].reindex(wts["10개 같은 비중"].index).dropna()
spy.index = pd.DatetimeIndex(nxt.reindex(spy.index).values)
rets["SPY 보유"], tos["SPY 보유"] = spy, 0.0
cmp = []
for k in rets:
    if k in old_perf.index:
        cmp.append((k, L.perf(rets[k])["샤프"], float(old_perf.loc[k, "샤프"]), L.perf(rets[k])["CAGR"], float(old_perf.loc[k, "CAGR"])))
cmp = pd.DataFrame(cmp, columns=["조합", "새 샤프", "1-3 샤프", "새 CAGR", "1-3 CAGR"]).set_index("조합")
mx = (cmp["새 샤프"] - cmp["1-3 샤프"]).abs().max()
P(f"\n[기준값 점검] 1-3 결과 재현(23개): 샤프 최대 차이 {mx:.4f}, CAGR 최대 차이 {(cmp['새 CAGR'] - cmp['1-3 CAGR']).abs().max() * 100:.3f}%p -> {'재현' if mx < 0.005 else '차이 있음'}")
cmp.to_csv(os.path.join(L.RES, "0_재현점검.csv"), encoding="utf-8-sig")

# ---------------- 기본 성과 표 (21개 + 같은 비중 + SPY), 벤치마크 대비
ff = L.ff_monthly()
iefx = L.month_end(px["IEF"]).pct_change()
dbcx = L.month_end(px["DBC"]).pct_change()
gldx = L.month_end(px["GLD"]).pct_change()
X = pd.DataFrame({"주식(Mkt-RF)": ff["Mkt-RF"], "규모(SMB)": ff["SMB"], "가치(HML)": ff["HML"], "모멘텀(MOM)": ff["Mom"],
                  "채권(IEF-RF)": iefx - ff["RF"], "원자재(DBC-RF)": dbcx - ff["RF"], "금(GLD-RF)": gldx - ff["RF"]})
rows = {}
for k, r in rets.items():
    s_ = L.perf(r)
    s_["월평균 회전율"] = tos[k]
    w = wts.get(k)
    s_["거래 수"] = int(((w.diff().abs() > 1e-9).sum().sum()) + (w.iloc[0] > 0).sum()) if w is not None else 0
    s_["같은비중 대비 연초과"], s_["같은비중 대비 t"] = L.diff_t(r, rets["10개 같은 비중"])
    s_["모멘텀 대비 연초과"], s_["모멘텀 대비 t"] = L.diff_t(r, rets["모멘텀 · 매달"])
    a, t, *_ = L.reg_alpha(r - ff["RF"].reindex(r.index), X)
    s_["7요인 알파"], s_["7요인 알파 t"] = a, t
    rows[k] = s_
tab = pd.DataFrame(rows).T.sort_values("샤프", ascending=False)
tab.index.name = "점수 · 규칙"
tab.to_csv(os.path.join(L.RES, "0_기본_성과.csv"), encoding="utf-8-sig")
pd.DataFrame(rets).to_csv(os.path.join(L.RES, "0_기본_월수익.csv"), encoding="utf-8-sig")
P("\n[기본 성과] 비용 0.10%, 월말 종가 체결(원본과 같음), 2006-01~" + str(rets["SPY 보유"].index[-1].date()))
P(L.md_table(tab[["CAGR", "변동성", "샤프", "MDD", "월평균 회전율", "거래 수", "같은비중 대비 연초과", "같은비중 대비 t", "모멘텀 대비 연초과", "모멘텀 대비 t", "7요인 알파", "7요인 알파 t"]],
             pct_cols=("CAGR", "변동성", "MDD", "월평균 회전율", "같은비중 대비 연초과", "모멘텀 대비 연초과", "7요인 알파"), digits=2))

MAIN = "앙상블(MLP기본+모멘텀) · 3개월보유"
P(f"\n[주 후보] {MAIN}: 샤프 {tab.loc[MAIN, '샤프']:.3f}, CAGR {tab.loc[MAIN, 'CAGR'] * 100:.2f}%, MDD {tab.loc[MAIN, 'MDD'] * 100:.2f}%, 회전율 {tab.loc[MAIN, '월평균 회전율'] * 100:.1f}%")

# ---------------- 데이터 검사: 주 후보 일간 수익률 (월말 비중을 그 달 동안 고정한 근사)
w_main = wts[MAIN]
wd = w_main.reindex(px.index, method="ffill").shift(1)
pd_ret = (wd * rd.fillna(0.0)).sum(axis=1)
pd_ret = pd_ret[pd_ret.index > w_main.index[0]]
P("\n[데이터 검사] 주 후보 일간 수익률(근사) 상위 5일: " + ", ".join(f"{d.date()} {v * 100:+.2f}%" for d, v in pd_ret.nlargest(5).items()))
P("[데이터 검사] 주 후보 일간 수익률(근사) 하위 5일: " + ", ".join(f"{d.date()} {v * 100:+.2f}%" for d, v in pd_ret.nsmallest(5).items()))
vol_ratio = pd_ret.std() / rd["SPY"].loc[pd_ret.index].std()
P(f"[데이터 검사] 주 후보 일간 변동성 / SPY 일간 변동성 = {vol_ratio:.2f}배 (1.5배 넘으면 원인 조사)")

# 연도별
yt = L.yearly({k: rets[k] for k in [MAIN, "앙상블(MLP기본+모멘텀) · 매달", "MLP 기본 · 매달", "모멘텀 · 매달", "10개 같은 비중", "SPY 보유"]})
yt.to_csv(os.path.join(L.RES, "0_기본_연도별.csv"), encoding="utf-8-sig")
P("\n[연도별] " + "\n" + L.md_table(yt, pct_cols="all"))

with open(os.path.join(L.RES, "0_base_console.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out_lines))
json.dump({"MAIN": MAIN, "재현_샤프최대차이": float(mx)}, open(os.path.join(L.RES, "0_meta.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("[완료] results/0_base_console.txt")
