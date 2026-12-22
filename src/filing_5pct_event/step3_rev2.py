# -*- coding: utf-8 -*-
"""2-18 글렌 웰링 보완 2. 실제 매매 없음. KRX 요청 없음.

보완점(보완 1 결과를 보고):
 a) 음(−)의 신호를 쓰는 방법: 소형주 동일가중에서 '최근 6개월 안 나쁜 신규 5% 사건'(30일 안 여러 보고 또는 공시 전 60일 +30% 이상)
    종목을 빼면 나아지는가(공매도 없이 쓰는 회피 필터). 기준을 표본 전체 분위가 아닌 고정값(+30%)으로 바꿔 미래정보 제거.
 b) 기간 분할: 2015~2020 / 2021~2026-10, 2025 이후 제외.
 c) 보유 기간 20·60·250일, 비용 2배 (한국 알려진 행동주의·미국 알려진 행동주의).
 d) 진입 지연 5거래일(공시 직후 반응을 피해서도 남는가).
 e) 미국 13D 그 밖: 거래대금 하위 20%(초소형) 제외하고도 음(−)인가.
 (지분 추가 보고 뒤 진입은 목록만으로 증가·감소를 가릴 수 없어(보고서 이름이 같음) 하지 않음 → ⑦)
"""
import numpy as np
import pandas as pd

import gw_lib as G
import data as DM

out = G.Out()
G.touch_queue("3단계 보완2 실행 중")
HS = (1, 5, 20, 60, 120, 250)
cols = ["그룹", "건수", "공시전60일", "+20일", "t20", "+60일", "t60", "+120일", "t120", "+250일", "t250", "중앙120", "플러스120"]
ff = lambda v: f"{v:+.3f}"  # noqa: E731

mk = G.kr_market()
C, O, R = mk["C"], mk["O"], mk["R"]
D10 = G.kr_deciles(mk)
fac = G.kr_factors(mk, D10)
fac2 = fac.copy()
fac2["Mkt-RF"] = D10["ew"] - fac["RF"]
E = pd.read_csv(G.RES / "kr_events_bhar_rev1.csv", dtype={"code": str}, parse_dates=["date", "entry"])
# 보완 1의 multi 는 앞뒤 30일(뒤 보고 포함 → 매매 규칙엔 미래정보). 매매용은 같은 날 포함 이전 30일만 센 multi_p.
E = E.sort_values(["date", "rcept_no"]).reset_index(drop=True)
E["multi_p"] = False
for c, g in E.groupby("code"):
    d = g["date"].values
    for k, t in zip(g.index, d):
        dd = (t - d).astype("timedelta64[D]").astype(int)
        E.at[k, "multi_p"] = ((dd >= 0) & (dd <= 30)).sum() >= 2
out(f"[미래정보 점검] 앞뒤 30일 여러 보고 {int(E['multi'].sum())}건 → 이전 30일(같은 날 포함)만 세면 {int(E['multi_p'].sum())}건")
E["multi"] = E["multi_p"]
E["bad"] = E["multi"] | (E["pre"] >= 0.30)
idx = C.index

# ---------- a) 회피 필터
dec = D10["dec"]
me = list(dec.index)
START = "2015-02-01"
keep_r = pd.Series(np.nan, index=idx)
bad_r = pd.Series(np.nan, index=idx)
nbad = {}
Eb = E[E["bad"]]
for a, b in zip(me, me[1:] + [idx[-1] + pd.Timedelta(days=1)]):
    q = dec.loc[a].dropna()
    sm = q.index[q <= 5]
    ia = idx.get_loc(a)
    recent = Eb[(Eb["i"] <= ia) & (Eb["date"] > a - pd.Timedelta(days=180))]["code"].unique()
    bset = [c for c in sm if c in set(recent)]
    kset = [c for c in sm if c not in set(recent)]
    days = R.index[(R.index > a) & (R.index <= b)]
    rr = R.loc[days].clip(-0.95, 3.0)
    keep_r.loc[days] = G.bh_ew(rr[kset])
    if bset:
        bad_r.loc[days] = G.bh_ew(rr[bset])
    nbad[a] = len(bset)
sm5 = D10["bench_dec"][[1, 2, 3, 4, 5]].mean(axis=1)
S = pd.DataFrame({"소형EW": sm5, "소형EW−나쁜사건제외": keep_r, "나쁜사건 종목": bad_r})[START:].dropna(how="all")
S = S.fillna(0)
nb = pd.Series(nbad)
out(f"[a) 회피 필터] 월말 소형(1~5분위) 중 나쁜 사건 종목 수 평균 {nb[START:].mean():.0f}, 최소 {nb[START:].min()}, 최대 {nb[START:].max()}")
for c in S.columns:
    m = G.metrics(S[c], mk["rf"], S["소형EW"])
    m.update(G.alpha(S[c], fac2, ["Mkt-RF", "SMB", "MOM", "STR"]))
    out(f"  {c}: " + G.fmt(m))
spread = S["소형EW−나쁜사건제외"] - S["소형EW"]
ls = S["소형EW−나쁜사건제외"] - S["나쁜사건 종목"]
for nm, x in [("필터 효과(제외 − 소형EW)", spread), ("제외 − 나쁜사건(가상 롱숏)", ls)]:
    t = x.mean() / x.std() * np.sqrt(len(x))
    yr = x.groupby(x.index.year).sum()
    out(f"  {nm}: 연 {x.mean() * 252:+.2%} (t {t:+.2f}), 플러스 해 {(yr > 0).sum()}/{len(yr)} | 연도별 " + ", ".join(f"{y} {v:+.1%}" for y, v in yr.items()))
S.to_csv(G.RES / "kr_filter_rev2.csv", encoding="utf-8-sig")
Y = G.yearly({c: S[c] for c in S.columns})
out(Y.to_string(float_format=lambda v: f"{v:+.1%}"))
Y.to_csv(G.RES / "kr_filter_yearly_rev2.csv", encoding="utf-8-sig")

# ---------- b) 기간 분할(사건 연구)
groups = {"전체": E.index == E.index, "단독": ~E["multi"], "나쁜 사건": E["bad"], "나쁘지 않은 사건": ~E["bad"],
          "알려진행동주의": E["ftype"] == "알려진행동주의", "약식": E["form"] == "약식"}
out("[b) 기간 분할 — 한국 사건 연구]")
P1 = (E["date"] < "2021-01-01")
P2 = (E["date"] >= "2021-01-01")
P3 = (E["date"] < "2025-01-01")
TT = []
for pn, pm in [("2015~2020", P1), ("2021~2026", P2), ("2025 이후 제외", P3)]:
    T = G.car_table(E, {f"{pn} {k}": v & pm for k, v in groups.items()}, HS)
    TT.append(T)
    out(T[[c for c in cols if c in T]].to_string(index=False, float_format=ff))
pd.concat(TT).to_csv(G.RES / "kr_car_split_rev2.csv", index=False, encoding="utf-8-sig")
G.touch_queue("3단계 보완2 기간분할 끝")


# ---------- c) d) 보유 기간·비용·지연
def dedupe(x, hold):
    x = x.sort_values("i")
    keep, last = [], {}
    for k, e in x.iterrows():
        if e["code"] in last and e["i"] - last[e["code"]] < hold:
            continue
        last[e["code"]] = e["i"]
        keep.append(k)
    return x.loc[keep]


out("[c)·d) 한국 알려진 행동주의·기본(단독) 포트 — 보유 기간·비용 2배·진입 지연]")
rows = []
base_single = (E["form"] == "일반") & E["ftype"].isin(["사모·벤처", "기타법인", "알려진행동주의"]) & ~E["self"] & ~E["ipo"] & (E["dec"] <= 5) & ~E["multi"]
for gname, gm in [("알려진행동주의", E["ftype"] == "알려진행동주의"), ("기본·단독", base_single), ("나쁘지 않은 일반", (E["form"] == "일반") & ~E["bad"] & ~E["self"] & ~E["ipo"])]:
    for hold, cost, lag in [(20, 1, 0), (60, 1, 0), (120, 1, 0), (250, 1, 0), (120, 2, 0), (120, 1, 5)]:
        x = E[gm].copy()
        x["i"] = x["i"] + lag
        x = x[x["i"] < len(idx)]
        sel = dedupe(x, hold)
        p, cnt, ntr, turn = G.follow_port(sel, C, O, mk["rf"], hold=hold, cost=G.COST_KR * cost, start=START)
        m = G.metrics(p, mk["rf"], sm5[START:].fillna(0))
        a = G.alpha(p, fac2, ["Mkt-RF", "SMB", "MOM", "STR"])
        rows.append({"묶음": gname, "보유": hold, "비용배수": cost, "지연": lag, "CAGR": m["CAGR"], "MDD": m["MDD"], "샤프": m["샤프"],
                     "소형EW대비": m["초과CAGR"], "알파": a["요인알파"], "t": a["요인t"], "거래 수": ntr, "평균보유": cnt[cnt > 0].mean()})
        out(f"  {gname} 보유 {hold} 비용×{cost} 지연 {lag}: CAGR {m['CAGR']:+.1%} MDD {m['MDD']:+.1%} 샤프 {m['샤프']:+.2f} "
            f"소형EW 대비 {m['초과CAGR']:+.1%} 알파 {a['요인알파']:+.1%}(t {a['요인t']:+.2f}) 거래 {ntr} 평균 {cnt[cnt > 0].mean():.0f}종목")
pd.DataFrame(rows).to_csv(G.RES / "kr_port_grid_rev2.csv", index=False, encoding="utf-8-sig")
G.log("3단계 보완2 한국 끝")
G.touch_queue("3단계 보완2 한국 끝, 미국 중")

# ---------- 미국
us = DM.load_us()
spy = DM.load_spy()
P = (1 + us["r"]).cumprod().where(us["adj"].notna()).loc["2014-06-01":]
spy_r = spy.reindex(P.index).ffill().pct_change().fillna(0)
rf_us = DM.load_rf_us(P.index)
ff6 = pd.read_pickle(G.QUANT / "cache" / "druck13f" / "ff6_daily.pkl")
UE = pd.read_csv(G.RES / "us_events_bhar_base.csv", parse_dates=["date", "entry"])
US_ACT = ["ENGAGED CAPITAL", "STARBOARD", "ELLIOTT", "ICAHN", "TRIAN", "VALUEACT", "THIRD POINT", "JANA PARTNERS", "PERSHING SQUARE",
          "LAND & BUILDINGS", "LEGION PARTNERS", "ANCORA", "BARINGTON", "SACHEM HEAD", "CORVEX", "MANTLE RIDGE", "D. E. SHAW", "SANDELL",
          "SPRINGOWL", "BLUE HARBOUR", "JANA", "CEVIAN", "GAMCO", "GABELLI", "LUXOR", "FRANKLIN MUTUAL", "SACHEM", "SARISSA",
          "VOCE CAPITAL", "SCOPIA", "IRENIC", "INCLUSIVE CAPITAL", "ENGINE CAPITAL", "LEGION", "MOAB", "LONE STAR VALUE", "AMBINA",
          "HAYMAN", "SOROBAN", "DIAMETER", "CAS INVESTMENT", "PALOMINO", "CROSS RIVER"]
UE["act"] = UE["filer"].fillna("").str.upper().apply(lambda s: any(a in s for a in US_ACT))
ug = {"13D 그 밖 전체": (UE["kind"] == "13D") & ~UE["act"],
      "13D 그 밖·초소형 제외(거래대금 상위 80%)": (UE["kind"] == "13D") & ~UE["act"] & (UE["dvpct"] > 0.2),
      "13D 그 밖·대형(상위 절반)": (UE["kind"] == "13D") & ~UE["act"] & (UE["dvpct"] > 0.5),
      "13G·대형(상위 절반)": (UE["kind"] == "13G") & (UE["dvpct"] > 0.5)}
for pn, pm in [("2015~2020", UE["date"] < "2021-01-01"), ("2021~2026", UE["date"] >= "2021-01-01")]:
    ug[f"{pn} 13D 알려진 행동주의"] = (UE["kind"] == "13D") & UE["act"] & pm
    ug[f"{pn} 13D 그 밖"] = (UE["kind"] == "13D") & ~UE["act"] & pm
UT = G.car_table(UE, ug, HS)
out("[e)·b) 미국 사건 연구] (SPY 대비)")
out(UT[[c for c in cols if c in UT]].to_string(index=False, float_format=ff))
UT.to_csv(G.RES / "us_car_rev2.csv", index=False, encoding="utf-8-sig")
urows = []
out("[c)·d) 미국 13D 알려진 행동주의 포트]")
for hold, cost, lag in [(20, 1, 0), (60, 1, 0), (120, 1, 0), (250, 1, 0), (120, 2, 0), (120, 1, 5)]:
    x = UE[(UE["kind"] == "13D") & UE["act"]].copy()
    x["i"] = x["i"] + lag
    x = x[x["i"] < len(P.index)]
    sel = dedupe(x, hold)
    p, cnt, ntr, turn = G.follow_port(sel, P, P, rf_us, hold=hold, cost=G.COST_US * cost, entry_open=False, start="2015-02-01")
    p = p.loc[:spy.index[-1]]
    m = G.metrics(p, rf_us, spy_r)
    a = G.alpha(p, ff6, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"])
    urows.append({"보유": hold, "비용배수": cost, "지연": lag, "CAGR": m["CAGR"], "MDD": m["MDD"], "샤프": m["샤프"],
                  "SPY대비": m["초과CAGR"], "알파": a["요인알파"], "t": a["요인t"], "거래 수": ntr, "자리없는날": (cnt.loc[p.index] == 0).mean()})
    out(f"  보유 {hold} 비용×{cost} 지연 {lag}: CAGR {m['CAGR']:+.1%} MDD {m['MDD']:+.1%} 샤프 {m['샤프']:+.2f} SPY 대비 {m['초과CAGR']:+.1%} "
        f"6요인 알파 {a['요인알파']:+.1%}(t {a['요인t']:+.2f}) 거래 {ntr} 자리없는날 {(cnt.loc[p.index] == 0).mean():.0%}")
pd.DataFrame(urows).to_csv(G.RES / "us_port_grid_rev2.csv", index=False, encoding="utf-8-sig")
out.save("step3_rev2.txt")
G.log("3단계 보완2 끝 (results/step3_rev2.txt)")
G.touch_queue("3단계 보완2 끝")
