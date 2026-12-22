# -*- coding: utf-8 -*-
"""2-18 글렌 웰링 기본 실행. 실제 매매 없음. KRX 요청 없음.

한국: 신규 5% 대량보유 사건(DART) → 사건 연구(규모 분위 코호트 대비 보유 후 초과수익) + 따라 사기 포트폴리오.
  기본 전략 = 일반 보고 + 보고자가 사모·벤처/기타법인/알려진 행동주의(기관·개인·투자조합 제외) + 자기 회사 이름 아님
             + 상장 1년 지남 + 직전 월말 시총 하위 절반(1~5분위) → 접수 다음 거래일 시가 매수, 120거래일 보유, 편도 0.25%.
미국: SEC 13D(행동주의 의도) vs 13G(단순 보유) → 접수 다음 거래일 종가 매수, 120거래일, 편도 0.10%, 벤치 SPY.
"""
import numpy as np
import pandas as pd

import gw_lib as G
import data as DM

out = G.Out()
G.touch_queue("1단계 기본 실행 중")
HS = (1, 5, 20, 60, 120, 250)

# ================================================================ 한국
mk = G.kr_market()
C, O, R = mk["C"], mk["O"], mk["R"]
D10 = G.kr_deciles(mk)
fac = G.kr_factors(mk, D10)
coh = G.kr_cohorts(mk, D10)
ev, _ = G.kr_events()
ev = G.attach_entry(ev, C, lag=1, first=mk["first"])
ev = ev[~ev["code"].isin(mk["exclude"])]
E = G.bhar_cohort(ev, mk, D10, coh, hs=HS)
E.to_csv(G.RES / "kr_events_bhar_base.csv", index=False, encoding="utf-8-sig")
out(f"[한국] 사건 {len(ev):,} → 진입·분위 확인된 사건 {len(E):,} (우선주·스팩 제외)")

ACT = ["사모·벤처", "기타법인", "알려진행동주의"]
clean = (~E["self"]) & (~E["ipo"])
small = E["dec"] <= 5
groups = {
    "전체": E.index == E.index,
    "약식(단순투자 기관)": E["form"] == "약식",
    "일반": E["form"] == "일반",
    "일반·개인": (E["form"] == "일반") & (E["ftype"] == "개인"),
    "일반·기관": (E["form"] == "일반") & (E["ftype"] == "기관"),
    "일반·사모벤처": (E["form"] == "일반") & (E["ftype"] == "사모·벤처"),
    "일반·기타법인": (E["form"] == "일반") & (E["ftype"] == "기타법인"),
    "일반·투자조합": (E["form"] == "일반") & (E["ftype"] == "투자조합"),
    "알려진행동주의(전체)": E["ftype"] == "알려진행동주의",
    "상장1년안": E["ipo"],
    "자기회사이름": E["self"],
    "기본전략 대상(일반·행동주의형·소형)": (E["form"] == "일반") & E["ftype"].isin(ACT) & clean & small,
    "같은 조건 대형(6~10분위)": (E["form"] == "일반") & E["ftype"].isin(ACT) & clean & ~small,
}
T = G.car_table(E, groups, HS)
T.to_csv(G.RES / "kr_car_base.csv", index=False, encoding="utf-8-sig")
out("[한국 사건 연구] 초과 = 종목 − 같은 규모 분위 코호트(직전 월말 구성, 그대로 보유). 공시전60일은 원수익(벤치 미차감)")
cols = ["그룹", "건수", "공시전60일", "+5일", "t5", "+20일", "t20", "+60일", "t60", "+120일", "t120", "+250일", "t250", "중앙120", "플러스120"]
out(T[[c for c in cols if c in T]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))


def dedupe(x, hold):
    """같은 종목은 이미 보유 중(앞 사건 진입 뒤 hold 거래일 안)이면 새 사건을 건너뜀"""
    x = x.sort_values("i")
    keep, last = [], {}
    for k, e in x.iterrows():
        if e["code"] in last and e["i"] - last[e["code"]] < hold:
            continue
        last[e["code"]] = e["i"]
        keep.append(k)
    return x.loc[keep]


HOLD = 120
sel = dedupe(E[groups["기본전략 대상(일반·행동주의형·소형)"]], HOLD)
START = "2015-02-01"
port, cnt, ntr, turn = G.follow_port(sel, C, O, mk["rf"], hold=HOLD, cost=G.COST_KR, start=START)
port_nc, _, _, _ = G.follow_port(sel, C, O, mk["rf"], hold=HOLD, cost=0.0, start=START)
ew = D10["ew"][START:].fillna(0)
sm5 = D10["bench_dec"][[1, 2, 3, 4, 5]].mean(axis=1)[START:].fillna(0)
kospi = mk["bench"][START:]
rf = mk["rf"]
end = port.index[-1]
res = {}
for nm, r, b in [("기본전략(비용 뒤)", port, ew), ("기본전략(비용 전)", port_nc, ew), ("유니버스 동일가중", ew, kospi),
                 ("소형(1~5분위) 동일가중", sm5, kospi), ("코스피", kospi, kospi)]:
    m = G.metrics(r, rf, b)
    m.update(G.alpha(r, fac, ["Mkt-RF", "SMB", "MOM", "STR"]))
    if nm.startswith("기본"):
        m["회전율"], m["거래 수"], m["평균보유"] = turn, ntr, cnt[cnt > 0].mean()
    res[nm] = m
    out(f"  {nm}: " + G.fmt(m))
m = res["기본전략(비용 뒤)"]
out("  요인 노출(기본, 비용 뒤): " + ", ".join(f"{c} {m['β' + c]:+.2f}(t {m['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "MOM", "STR"]))
pd.DataFrame(res).T.to_csv(G.RES / "kr_port_base.csv", encoding="utf-8-sig")
out("  자리 없는 날 비율:", f"{(cnt == 0).mean():.1%}", "| 동시 보유 평균", f"{cnt[cnt > 0].mean():.1f}", "최대", int(cnt.max()))

# 데이터 검사(규칙 3: 요약하지 말고 출력)
lim_bad = 0
for _, e in sel.iterrows():
    i = int(e["i"])
    rr = R[e["code"]].iloc[i:i + HOLD]
    lt = np.where(rr.index < pd.Timestamp("2015-06-15"), 0.15, 0.30)
    lim_bad += int((rr.abs() > lt + 0.005).sum())
out("[데이터 검사] 보유 구간 가격제한폭 초과 일간수익 건수:", lim_bad)
p = port.sort_values()
out("  포트 일간 하위 5일:", ", ".join(f"{d.date()} {v:+.2%}" for d, v in p.head(5).items()))
out("  포트 일간 상위 5일:", ", ".join(f"{d.date()} {v:+.2%}" for d, v in p.tail(5)[::-1].items()))
out(f"  변동성 / 코스피 = {port.std() / kospi.std():.2f}배")

Y = G.yearly({"기본전략": port, "유니버스EW": ew, "소형EW": sm5, "코스피": kospi})
Y.to_csv(G.RES / "kr_yearly_base.csv", encoding="utf-8-sig")
out("[한국 연도별]")
out(Y.to_string(float_format=lambda v: f"{v:+.1%}"))
pd.DataFrame({"port": port, "port_nc": port_nc, "ew": ew, "small": sm5, "kospi": kospi, "cnt": cnt}).to_csv(
    G.RES / "kr_daily_base.csv", encoding="utf-8-sig")
G.log("1단계 기본 한국 끝")
G.touch_queue("1단계 한국 끝, 미국 중")

# ================================================================ 미국
us = DM.load_us()
spy = DM.load_spy()
P = (1 + us["r"]).cumprod().where(us["adj"].notna())      # ±80% 오류 0 처리한 수익으로 다시 만든 가격
dv = (us["raw"] * us["vol"]).loc["2014-06-01":].rolling(60, min_periods=20).mean()
P = P.loc["2014-06-01":]
spy_r = spy.reindex(P.index).ffill().pct_change().fillna(0)
rf_us = DM.load_rf_us(P.index)
ff = pd.read_pickle(G.QUANT / "cache" / "druck13f" / "ff6_daily.pkl")
out("[미국] ff6 열:", list(ff.columns))
ue, _ = G.us_events(set(P.columns))
ue = ue.rename(columns={"tic": "code"})
ue = G.attach_entry(ue, P, lag=1)
pr = dv.rank(axis=1, pct=True)
ue["dvpct"] = [pr.iat[int(i) - 1, pr.columns.get_loc(c)] if i >= 1 else np.nan for i, c in zip(ue["i"], ue["code"])]
ue = ue.dropna(subset=["dvpct"])
UE = G.bhar(ue, P, P, spy_r, hs=HS, entry_open=False)
UE.to_csv(G.RES / "us_events_bhar_base.csv", index=False, encoding="utf-8-sig")
us_small = UE["dvpct"] <= 0.5
ug = {"13D 전체": UE["kind"] == "13D", "13G 전체": UE["kind"] == "13G",
      "13D 소형(거래대금 하위 절반)": (UE["kind"] == "13D") & us_small, "13D 대형": (UE["kind"] == "13D") & ~us_small,
      "13G 소형": (UE["kind"] == "13G") & us_small}
UT = G.car_table(UE, ug, HS)
UT.to_csv(G.RES / "us_car_base.csv", index=False, encoding="utf-8-sig")
out("[미국 사건 연구] 초과 = 종목 − SPY, 진입 = 접수 다음 거래일 종가(생존편향: 현재 살아 있는 종목 위주)")
out(UT[[c for c in cols if c in UT]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

usel = dedupe(UE[(UE["kind"] == "13D") & us_small], HOLD)
ustart = "2015-02-01"
uport, ucnt, untr, uturn = G.follow_port(usel, P, P, rf_us, hold=HOLD, cost=G.COST_US, entry_open=False, start=ustart)
uport = uport.loc[:spy.index[-1]]
ub = spy_r[ustart:]
ures = {}
for nm, r in [("미국 13D 소형 따라 사기", uport), ("SPY", ub)]:
    m = G.metrics(r, rf_us, ub)
    m.update(G.alpha(r, ff, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
    if nm.startswith("미국"):
        m["회전율"], m["거래 수"], m["평균보유"] = uturn, untr, ucnt[ucnt > 0].mean()
    ures[nm] = m
    out(f"  {nm}: " + G.fmt(m))
m = ures["미국 13D 소형 따라 사기"]
out("  6요인 노출: " + ", ".join(f"{c} {m['β' + c]:+.2f}(t {m['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
pd.DataFrame(ures).T.to_csv(G.RES / "us_port_base.csv", encoding="utf-8-sig")
p = uport.sort_values()
out("[데이터 검사 미국] 하위 5일:", ", ".join(f"{d.date()} {v:+.2%}" for d, v in p.head(5).items()))
out("  상위 5일:", ", ".join(f"{d.date()} {v:+.2%}" for d, v in p.tail(5)[::-1].items()))
out(f"  변동성 / SPY = {uport.std() / ub.std():.2f}배")
UY = G.yearly({"미국13D소형": uport, "SPY": ub})
UY.to_csv(G.RES / "us_yearly_base.csv", encoding="utf-8-sig")
out(UY.to_string(float_format=lambda v: f"{v:+.1%}"))
pd.DataFrame({"port": uport, "spy": ub, "cnt": ucnt.loc[uport.index]}).to_csv(G.RES / "us_daily_base.csv", encoding="utf-8-sig")

out.save("step1_base.txt")
G.log("1단계 기본 실행 끝 (results/step1_base.txt)")
G.touch_queue("1단계 기본 끝")
