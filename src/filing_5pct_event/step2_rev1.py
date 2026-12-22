# -*- coding: utf-8 -*-
"""2-18 글렌 웰링 보완 1. 실제 매매 없음. KRX 요청 없음.

보완점(기본 결과를 보고):
 1) 무작위 진입 대조: 같은 날짜·같은 규모 분위의 무작위 종목으로 가짜 사건 → 초과가 0 근처면 엔진은 맞고 음(−)의 초과는 진짜.
 2) 시장 요인을 코스피 대신 유니버스 동일가중으로(2025~26 대형 반도체 쏠림이 알파를 왜곡) + 소형 동일가중 대비 알파.
 3) 공시일 반응: 접수일 당일·전날 수익(우리가 못 사는 구간)을 따로 재서 '이미 반영'인지 확인.
 4) 같은 종목에 30일 안 여러 신규 5% 보고(제3자배정 유상증자·블록딜 의심) 분리.
 5) 공시 전 60일 상승 3분위별 이후 성과(급등 뒤 공시는 되돌림?).
 6) 미국: 13D 보고자 중 알려진 행동주의 운용사(사후 목록) 분리, 2026년 −51.7% 원인 점검.
"""
import numpy as np
import pandas as pd

import gw_lib as G
import data as DM

out = G.Out()
G.touch_queue("2단계 보완1 실행 중")
HS = (1, 5, 20, 60, 120, 250)
rng = np.random.default_rng(20261124)
cols = ["그룹", "건수", "공시전60일", "+5일", "t5", "+20일", "t20", "+60일", "t60", "+120일", "t120", "+250일", "t250", "중앙120", "플러스120"]
ff = lambda v: f"{v:+.3f}"  # noqa: E731

mk = G.kr_market()
C, O, R = mk["C"], mk["O"], mk["R"]
D10 = G.kr_deciles(mk)
fac = G.kr_factors(mk, D10)
coh = G.kr_cohorts(mk, D10)
E = pd.read_csv(G.RES / "kr_events_bhar_base.csv", dtype={"code": str}, parse_dates=["date", "entry"])
idx = C.index

# ---------- 1) 무작위 대조
dec = D10["dec"]
me = dec.index
fake = []
for k, e in E.iterrows():
    i = int(e["i"])
    a = me[me < idx[i - 1]][-1]
    q = dec.loc[a]
    pool = q.index[(q == e["dec"]).values]
    pool = [c for c in pool if np.isfinite(C.iat[i, C.columns.get_loc(c)])]
    if not pool:
        continue
    fake.append({"code": pool[rng.integers(len(pool))], "i": i, "date": e["date"]})
F = pd.DataFrame(fake)
FB = G.bhar_cohort(F, mk, D10, coh, hs=HS)
T = G.car_table(FB, {"무작위(같은 날·같은 분위)": FB.index == FB.index}, HS)
out("[1) 무작위 진입 대조 — 엔진 점검]")
out(T[[c for c in cols if c in T]].to_string(index=False, float_format=ff))
FB.to_csv(G.RES / "kr_placebo_rev1.csv", index=False, encoding="utf-8-sig")

# ---------- 3) 공시일 반응
Rv = R.values
cj = {c: j for j, c in enumerate(C.columns)}
E["ann0"] = [Rv[int(i) - 1, cj[c]] for i, c in zip(E["i"], E["code"])]
E["ann1"] = [Rv[int(i) - 2, cj[c]] for i, c in zip(E["i"], E["code"])]
E["gap"] = [O.iat[int(i), cj[c]] / C.iat[int(i) - 1, cj[c]] - 1 for i, c in zip(E["i"], E["code"])]

# ---------- 4) 30일 안 여러 신규 보고
E = E.sort_values("date")
E["multi"] = False
for c, g in E.groupby("code"):
    d = g["date"].values
    for k, t in zip(g.index, d):
        n = ((np.abs((d - t).astype("timedelta64[D]").astype(int))) <= 30).sum()
        E.at[k, "multi"] = n >= 2
E = E.sort_index()
# ---------- 5) 공시 전 상승 3분위
E["preq"] = pd.qcut(E["pre"].rank(method="first"), 3, labels=["하", "중", "상"])

ACT = ["사모·벤처", "기타법인", "알려진행동주의"]
clean = (~E["self"]) & (~E["ipo"])
base = (E["form"] == "일반") & E["ftype"].isin(ACT) & clean & (E["dec"] <= 5)
groups = {
    "전체": E.index == E.index,
    "전체·단독 보고": ~E["multi"], "전체·30일 안 여러 보고": E["multi"],
    "전체·공시전 상승 하위1/3": E["preq"] == "하", "전체·공시전 상승 중": E["preq"] == "중", "전체·공시전 상승 상위1/3": E["preq"] == "상",
    "기본대상": base, "기본대상·단독": base & ~E["multi"], "기본대상·공시전 하위1/3": base & (E["preq"] == "하"),
    "기본대상·단독·공시전 하위1/3": base & ~E["multi"] & (E["preq"] == "하"),
    "알려진행동주의": E["ftype"] == "알려진행동주의", "알려진행동주의·일반": (E["ftype"] == "알려진행동주의") & (E["form"] == "일반"),
}
T = G.car_table(E, groups, HS)
out("[4)·5) 한국 사건 연구 나눠 보기] (규모 분위 코호트 대비)")
out(T[[c for c in cols if c in T]].to_string(index=False, float_format=ff))
T.to_csv(G.RES / "kr_car_rev1.csv", index=False, encoding="utf-8-sig")
out("[3) 공시일 반응(우리가 못 사는 구간), 평균]")
A = []
for nm, m in groups.items():
    x = E[m]
    A.append({"그룹": nm, "건수": len(x), "전날": x["ann1"].mean(), "접수일": x["ann0"].mean(), "다음날 시가 갭": x["gap"].mean(),
              "접수일 t": x["ann0"].mean() / (x["ann0"].std() / np.sqrt(len(x)))})
A = pd.DataFrame(A)
out(A.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
A.to_csv(G.RES / "kr_announce_rev1.csv", index=False, encoding="utf-8-sig")
E.to_csv(G.RES / "kr_events_bhar_rev1.csv", index=False, encoding="utf-8-sig")

# ---------- 2) 요인 회귀 바꿈 + 포트 변형
START = "2015-02-01"
ew = D10["ew"][START:].fillna(0)
sm5 = D10["bench_dec"][[1, 2, 3, 4, 5]].mean(axis=1)[START:].fillna(0)
fac2 = fac.copy()
fac2["Mkt-RF"] = D10["ew"] - fac["RF"]
fac3 = fac.copy()
fac3["Mkt-RF"] = D10["bench_dec"][[1, 2, 3, 4, 5]].mean(axis=1) - fac["RF"]
out("[요인 평균(연)] " + ", ".join(f"{c} {fac[c].mean() * 252:+.1%}" for c in ["Mkt-RF", "SMB", "MOM", "STR"])
    + f" | 동일가중시장−무위험 {fac2['Mkt-RF'].mean() * 252:+.1%}")


def dedupe(x, hold):
    x = x.sort_values("i")
    keep, last = [], {}
    for k, e in x.iterrows():
        if e["code"] in last and e["i"] - last[e["code"]] < hold:
            continue
        last[e["code"]] = e["i"]
        keep.append(k)
    return x.loc[keep]


variants = {"기본(일반·행동주의형·소형)": base, "기본·단독 보고": base & ~E["multi"],
            "기본·단독·공시전 하위1/3": base & ~E["multi"] & (E["preq"] == "하"),
            "알려진행동주의 전체": E["ftype"] == "알려진행동주의", "약식 전체(대조)": E["form"] == "약식"}
rows = {}
daily = {}
for nm, m in variants.items():
    sel = dedupe(E[m], 120)
    p, cnt, ntr, turn = G.follow_port(sel, C, O, mk["rf"], hold=120, cost=G.COST_KR, start=START)
    r = G.metrics(p, mk["rf"], sm5)
    a1 = G.alpha(p, fac, ["Mkt-RF", "SMB", "MOM", "STR"])
    a2 = G.alpha(p, fac2, ["Mkt-RF", "SMB", "MOM", "STR"])
    a3 = G.alpha(p, fac3, ["Mkt-RF"])
    r.update({"회전율": turn, "거래 수": ntr, "평균보유": cnt[cnt > 0].mean(), "자리없는날": (cnt == 0).mean(),
              "4요인(코스피)알파": a1["요인알파"], "t(코스피)": a1["요인t"], "4요인(동일가중)알파": a2["요인알파"],
              "t(동일가중)": a2["요인t"], "소형EW알파": a3["CAPM알파"], "t(소형EW)": a3["CAPMt"], "β소형EW": a3["CAPM알파"] * 0 + 0})
    rows[nm] = r
    daily[nm] = p
    out(f"  {nm}: " + G.fmt(r) + f" | 자리없는날 {r['자리없는날']:.0%} | 4요인(동일가중시장) 알파 {a2['요인알파']:+.1%}(t {a2['요인t']:+.2f})"
        f" | 소형EW 대비 알파 {a3['CAPM알파']:+.1%}(t {a3['CAPMt']:+.2f})")
pd.DataFrame(rows).T.to_csv(G.RES / "kr_port_rev1.csv", encoding="utf-8-sig")
pd.DataFrame(daily).to_csv(G.RES / "kr_daily_rev1.csv", encoding="utf-8-sig")
for nm, r in [("유니버스 동일가중", ew), ("소형 동일가중", sm5)]:
    a2 = G.alpha(r, fac2, ["Mkt-RF", "SMB", "MOM", "STR"])
    out(f"  (점검) {nm} 4요인(동일가중시장) 알파 {a2['요인알파']:+.1%}(t {a2['요인t']:+.2f})")
G.log("2단계 보완1 한국 끝")
G.touch_queue("2단계 보완1 한국 끝, 미국 중")

# ---------- 6) 미국
us = DM.load_us()
spy = DM.load_spy()
P = (1 + us["r"]).cumprod().where(us["adj"].notna()).loc["2014-06-01":]
spy_r = spy.reindex(P.index).ffill().pct_change().fillna(0)
rf_us = DM.load_rf_us(P.index)
ff6 = pd.read_pickle(G.QUANT / "cache" / "druck13f" / "ff6_daily.pkl")
UE = pd.read_csv(G.RES / "us_events_bhar_base.csv", parse_dates=["date", "entry"])
US_ACT = ["ENGAGED CAPITAL", "STARBOARD", "ELLIOTT", "ICAHN", "TRIAN", "VALUEACT", "THIRD POINT", "JANA PARTNERS", "PERSHING SQUARE",
          "LAND & BUILDINGS", "LEGION PARTNERS", "ANCORA", "BARINGTON", "SACHEM HEAD", "CORVEX", "MANTLE RIDGE", "D. E. SHAW", "SANDELL",
          "SPRINGOWL", "STARBOARD VALUE", "BLUE HARBOUR", "JANA", "CEVIAN", "GAMCO", "GABELLI", "LUXOR", "FRANKLIN MUTUAL",
          "SACHEM", "SARISSA", "VOCE CAPITAL", "SCOPIA", "IRENIC", "INCLUSIVE CAPITAL", "ENGINE CAPITAL", "LEGION", "MOAB", "LONE STAR VALUE",
          "AMBINA", "HAYMAN", "SOROBAN", "DIAMETER", "CAS INVESTMENT", "PALOMINO", "CROSS RIVER", "RUSSELL? NO"]
US_ACT = [a for a in US_ACT if "?" not in a]
UE["act"] = UE["filer"].fillna("").str.upper().apply(lambda s: any(a in s for a in US_ACT))
UE["eng"] = UE["filer"].fillna("").str.upper().str.contains("ENGAGED CAPITAL")
small = UE["dvpct"] <= 0.5
ug = {"13D 전체": UE["kind"] == "13D", "13D 알려진 행동주의": (UE["kind"] == "13D") & UE["act"],
      "13D 알려진 행동주의·소형": (UE["kind"] == "13D") & UE["act"] & small, "13D 그 밖": (UE["kind"] == "13D") & ~UE["act"],
      "13D Engaged Capital": (UE["kind"] == "13D") & UE["eng"], "13G 전체": UE["kind"] == "13G"}
UT = G.car_table(UE, ug, HS)
out("[6) 미국 사건 연구] (SPY 대비)")
out(UT[[c for c in cols if c in UT]].to_string(index=False, float_format=ff))
UT.to_csv(G.RES / "us_car_rev1.csv", index=False, encoding="utf-8-sig")
out("  Engaged Capital 13D 목록:", ", ".join(f"{d.date()} {c}" for d, c in UE[(UE['kind'] == '13D') & UE['eng']][["date", "code"]].values))

# 2026 원인
usel = UE[(UE["kind"] == "13D") & small].sort_values("i")
keep, last = [], {}
for k, e in usel.iterrows():
    if e["code"] in last and e["i"] - last[e["code"]] < 120:
        continue
    last[e["code"]] = e["i"]
    keep.append(k)
usel = usel.loc[keep]
n26 = P.loc["2026-01-01":].notna().sum(axis=1)
out(f"[2026 점검] 미국 시세 마지막 날 {P.index[-1].date()}, 2026년 날짜별 시세 있는 종목 수 최소 {n26.min()} 최대 {n26.max()}")
y26 = usel[(usel["entry"] >= "2025-07-01")]
y26 = y26.assign(r120=y26["r120"])
out("  2025-07 이후 진입 사건 수:", len(y26), "| 120일 수익 평균", f"{y26['r120'].mean():+.1%}", "중앙", f"{y26['r120'].median():+.1%}",
    "| 결측(120일 안 됨) 제외")
w = y26.dropna(subset=["r120"]).sort_values("r120").head(8)
out("  최악 8건:", "; ".join(f"{c} {d.date()} {v:+.0%}" for c, d, v in w[["code", "entry", "r120"]].values))
# 13D 대형·알려진 행동주의 포트
for nm, m in [("13D 알려진 행동주의(전 규모)", (UE["kind"] == "13D") & UE["act"]), ("13D 전체(전 규모)", UE["kind"] == "13D")]:
    sel = UE[m].sort_values("i")
    keep, last = [], {}
    for k, e in sel.iterrows():
        if e["code"] in last and e["i"] - last[e["code"]] < 120:
            continue
        last[e["code"]] = e["i"]
        keep.append(k)
    sel = sel.loc[keep]
    p, cnt, ntr, turn = G.follow_port(sel, P, P, rf_us, hold=120, cost=G.COST_US, entry_open=False, start="2015-02-01")
    p = p.loc[:spy.index[-1]]
    r = G.metrics(p, rf_us, spy_r)
    r.update(G.alpha(p, ff6, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
    r.update({"회전율": turn, "거래 수": ntr, "평균보유": cnt[cnt > 0].mean()})
    out(f"  {nm}: " + G.fmt(r) + f" | 자리없는날 {(cnt.loc[p.index] == 0).mean():.0%}")
    p.to_csv(G.RES / f"us_daily_rev1_{'act' if '알려진' in nm else 'all'}.csv", encoding="utf-8-sig")
out.save("step2_rev1.txt")
G.log("2단계 보완1 끝 (results/step2_rev1.txt)")
G.touch_queue("2단계 보완1 끝")
