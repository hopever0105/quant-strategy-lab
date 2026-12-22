# -*- coding: utf-8 -*-
"""2-19 캐시 우드 보완 2. 실제 매매 없음. KRX 요청 없음.
보완점(보완 1 결과를 보고):
 1) 기간 분할(2011-10~2018 / 2019~2026), 2020 제외, 2025 제외, 비용 2배 — 기본과 '업종 + R&D만'(보완 1에서 가장 안정).
 2) 표본 밖 파라미터 선택: 성장·R&D 백분위 기준 {50,70,85}×{없음,50,70,85} 격자를 2011-10~2018에서 6요인 알파로 고르고 2019~ 성과 확인.
 3) 비싼 종목 빼기가 5종목이라 우연인지: 주가/매출 백분위 상한 60·70·80·90 주변값.
 4) 금리 국면 조건부 운용(그날까지 아는 값): 10년 금리 1년 변화 ≤ 0 이면 바스켓, > 0 이면 SPY. 금리 수준(3% 미만/이상)별 성과도.
 5) 한국: 기간 분할과 한국 장기금리 국면별 동일가중 대비.
"""
import numpy as np
import pandas as pd

import cw_lib as W
A = W.A

out = W.Out()
W.touch_queue("3단계 보완2 실행 중")
ff = A.ff6()
S = W.us_panel()
START = pd.Timestamp("2011-10-01")


def run_us(P, cost=A.COST, extra=None):
    nm = P.get("name", "x")
    bk = W.us_books(S, P, extra=extra)
    r, rec = A.follow(bk, nm, cost=cost)
    return r[r.index > START], bk


r0, bk0 = run_us({"name": "기본"})
rf = A.rf_daily(r0.index)
B = W.bench_us(r0.index)
spy = B["SPY"]


def stat(r, a=None, b=None):
    x = r[a:b] if a is not None or b is not None else r
    m = A.metrics(x, rf, spy)
    al = A.ff_alpha(x, ff)
    return m, al


out("[1) 기간 분할·비용 2배]")
rows = []
rr = run_us({"name": "R&D만", "rev": None})[0]
for nm, r in [("기본", r0), ("업종 + R&D만", rr)]:
    for seg, (a, b) in {"전체": (None, None), "2011-10~2018": (None, "2018-12-31"), "2019~2026": ("2019-01-01", None)}.items():
        m, al = stat(r, a, b)
        rows.append(dict(묶음=nm, 구간=seg, CAGR=m["CAGR"], SPY대비=m["초과CAGR"], MDD=m["MDD"], 샤프=m["샤프"], 알파=al["FF6알파"], t=al["FF6t"]))
        out(f"  {nm} {seg}: CAGR {m['CAGR']:+.1%} SPY 대비 {m['초과CAGR']:+.1%} MDD {m['MDD']:+.1%} 샤프 {m['샤프']:.2f} 6요인 {al['FF6알파']:+.1%}(t {al['FF6t']:+.2f})")
    for seg, yr in [("2020 제외", 2020), ("2025 제외", 2025)]:
        x = r[r.index.year != yr]
        m, al = stat(x)
        rows.append(dict(묶음=nm, 구간=seg, CAGR=m["CAGR"], SPY대비=m["초과CAGR"], MDD=m["MDD"], 샤프=m["샤프"], 알파=al["FF6알파"], t=al["FF6t"]))
        out(f"  {nm} {seg}: CAGR {m['CAGR']:+.1%} SPY 대비 {m['초과CAGR']:+.1%} 6요인 {al['FF6알파']:+.1%}(t {al['FF6t']:+.2f})")
r2c = run_us({"name": "기본"}, cost=A.COST * 2)[0]
m, al = stat(r2c)
out(f"  기본 비용 2배: CAGR {m['CAGR']:+.1%} SPY 대비 {m['초과CAGR']:+.1%} 6요인 {al['FF6알파']:+.1%}(t {al['FF6t']:+.2f})")
rows.append(dict(묶음="기본", 구간="비용 2배", CAGR=m["CAGR"], SPY대비=m["초과CAGR"], MDD=m["MDD"], 샤프=m["샤프"], 알파=al["FF6알파"], t=al["FF6t"]))
pd.DataFrame(rows).to_csv(W.RES / "2_us_split.csv", index=False, encoding="utf-8-sig")
W.touch_queue("3단계 보완2 기간분할 끝")

out("[2) 표본 밖 파라미터 선택] 2011-10~2018 6요인 알파로 고르고 2019~ 확인")
grid = []
for rv in (50, 70, 85):
    for rd in (None, 50, 70, 85):
        nm = f"성장{rv}·R&D{rd if rd else '없음'}"
        r = run_us({"name": nm, "rev": rv, "rnd": rd})[0]
        m1, a1 = stat(r, None, "2018-12-31")
        m2, a2 = stat(r, "2019-01-01", None)
        grid.append(dict(설정=nm, 앞CAGR=m1["CAGR"], 앞알파=a1["FF6알파"], 앞t=a1["FF6t"], 뒤CAGR=m2["CAGR"], 뒤SPY대비=m2["초과CAGR"],
                         뒤알파=a2["FF6알파"], 뒤t=a2["FF6t"]))
G = pd.DataFrame(grid).sort_values("앞알파", ascending=False)
G.to_csv(W.RES / "2_us_grid_oos.csv", index=False, encoding="utf-8-sig")
out(G.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
out(f"  앞 구간 1위 {G.iloc[0]['설정']} → 뒤 6요인 {G.iloc[0]['뒤알파']:+.1%}(t {G.iloc[0]['뒤t']:+.2f}), 뒤 구간 12개 중 순위 "
    f"{int((G['뒤알파'] > G.iloc[0]['뒤알파']).sum()) + 1}, 앞·뒤 알파 순위 상관 {G['앞알파'].rank().corr(G['뒤알파'].rank()):.2f}")
W.touch_queue("3단계 보완2 격자 끝")

out("[3) 주가/매출 상한 주변값]")
for cap in (60, 70, 80, 90):
    nm = f"PS상한{cap}"
    r, bk = run_us({"name": nm, "ps_max": cap})
    m, al = stat(r)
    n = np.mean([len(v[1][nm]) for v in bk.values()])
    e = sum(len(v[1][nm]) == 0 for v in bk.values())
    out(f"  주가/매출 백분위 ≤ {cap}: CAGR {m['CAGR']:+.1%} MDD {m['MDD']:+.1%} 6요인 {al['FF6알파']:+.1%}(t {al['FF6t']:+.2f}) 평균 {n:.1f}종목 빈 분기 {e}")

out("[4) 금리 국면]")
reg, lvl, ch = W.rate_regime_us(r0.index)
ex = r0 - spy
for nm, mm in [("금리 1년 하락·수준 < 3%", (reg == 0) & (lvl < 3)), ("하락·≥ 3%", (reg == 0) & (lvl >= 3)),
               ("상승·< 3%", (reg == 1) & (lvl < 3)), ("상승·≥ 3%", (reg == 1) & (lvl >= 3))]:
    x = ex[mm]
    if len(x) > 20:
        out(f"  {nm}: 날 {mm.mean():.0%}, SPY 대비 연 {x.mean() * 252:+.1%}(t {x.mean() / x.std() * np.sqrt(len(x)):+.2f})")
sw = pd.Series(np.where(reg == 0, r0, spy), index=r0.index)
sw_cost = sw.copy()
flip = reg.diff().abs().fillna(0) > 0
sw_cost[flip] -= 2 * A.COST
m, al = stat(sw_cost)
out(f"  국면 조건부(하락기 바스켓·상승기 SPY, 전환일 왕복 비용): CAGR {m['CAGR']:+.1%} SPY 대비 {m['초과CAGR']:+.1%} MDD {m['MDD']:+.1%} 샤프 {m['샤프']:.2f} "
    f"6요인 {al['FF6알파']:+.1%}(t {al['FF6t']:+.2f}), 전환 {int(flip.sum())}번")
for lb in (126, 504):
    rg2, _, _ = W.rate_regime_us(r0.index, lb=lb)
    sw2 = pd.Series(np.where(rg2 == 0, r0, spy), index=r0.index)
    m2, a2 = stat(sw2)
    out(f"  (주변값) 금리 변화 {lb}일: CAGR {m2['CAGR']:+.1%} SPY 대비 {m2['초과CAGR']:+.1%} 6요인 {a2['FF6알파']:+.1%}(t {a2['FF6t']:+.2f})")
pd.DataFrame({"base": r0, "switch": sw_cost, "spy": spy, "reg": reg, "lvl": lvl}).to_csv(W.RES / "2_us_regime_daily.csv", encoding="utf-8-sig")
W.log("3단계 보완2 미국 끝")
W.touch_queue("3단계 보완2 미국 끝, 한국 중")

# 5) 한국
L, c = W.kr_ctx()
fin = W.kr_growth(A.kr_fin())
Wt, _ = W.kr_weights(c, fin, {"prof": True})
bt, mk = L.run(c, Wt, name="흑자 고성장")
bte, _ = L.run(c, L.ew_universe(c, list(Wt.keys())), name="EW")
ek = bt["ret"] - bte["ret"]
kr = pd.read_csv(W.QUANT / "cache" / "druck13f" / "fred" / "IRLTLT01KRM156N.csv", index_col=0, parse_dates=True).iloc[:, 0]
kr = pd.to_numeric(kr, errors="coerce").dropna()
krch = (kr - kr.shift(12)).shift(1).reindex(ek.index, method="ffill")
for nm, mm in [("2015-04~2020", ek.index < "2021-01-01"), ("2021~2026", ek.index >= "2021-01-01"),
               ("한국 장기금리 1년 하락기", krch <= 0), ("상승기", krch > 0)]:
    x = ek[mm]
    out(f"  한국 흑자 고성장 − 시총500 동일가중 {nm}: 날 {mm.mean():.0%}, 연 {x.mean() * 252:+.1%}(t {x.mean() / x.std() * np.sqrt(len(x)):+.2f})")
out.save("2_rev2_console.txt")
W.log("3단계 보완2 끝 (results/2_rev2_console.txt)")
W.touch_queue("3단계 보완2 끝")
