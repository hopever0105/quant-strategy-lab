# -*- coding: utf-8 -*-
"""2-18 글렌 웰링 보완 3(최종). 실제 매매 없음. KRX 요청 없음.

보완점(보완 2 결과를 보고):
 1) 필터 효과 분해: 공시 정보 몫인가, 단순 급등 되돌림 몫인가
    A 나쁜 사건(기본) / B 여러 보고만 / C 공시 전 +30% 이상 + 신규 5% / D 모든 신규 5% 사건 /
    E 공시 없이 가격만(최근 180일 안 60일 수익 +30% 이상 찍은 종목) / F E 중 신규 5% 사건 없는 종목만.
    → 같은 소형 유니버스에서 각각 빼고 효과·바구니 알파 비교.
 2) 파라미터 주변값: 공시 전 기준 +20/+30/+50%, 제외 기간 90/180/365일, 여러 보고 창 10/30/60일.
 3) 바구니가 소수 종목(상장폐지)에 쏠렸나: 나쁜 사건 vs 그 밖의 250일 안 상장폐지(가격 끊김) 비율, 상장폐지 사건 빼고 +120일 초과.
 4) 국면: 월말 코스피 200일선 위/아래별 필터 효과.
 5) 미국 판: 거래대금 하위 절반에서 최근 180일 13D(알려진 행동주의 제외) 대상 종목 빼기(생존편향 주의).
 6) 최종 설정 연도별·차트.
"""
import numpy as np
import pandas as pd

import gw_lib as G
import data as DM

out = G.Out()
G.touch_queue("4단계 보완3 실행 중")
ff = lambda v: f"{v:+.3f}"  # noqa: E731
plt = G.plt

mk = G.kr_market()
C, O, R = mk["C"], mk["O"], mk["R"]
D10 = G.kr_deciles(mk)
fac = G.kr_factors(mk, D10)
fac2 = fac.copy()
fac2["Mkt-RF"] = D10["ew"] - fac["RF"]
E = pd.read_csv(G.RES / "kr_events_bhar_rev1.csv", dtype={"code": str}, parse_dates=["date", "entry"])
E = E.sort_values(["date", "rcept_no"]).reset_index(drop=True)
idx = C.index
dec = D10["dec"]
me = list(dec.index)
START = "2015-02-01"
sm5 = D10["bench_dec"][[1, 2, 3, 4, 5]].mean(axis=1)


def multi_past(win):
    m = pd.Series(False, index=E.index)
    for c, g in E.groupby("code"):
        d = g["date"].values
        for k, t in zip(g.index, d):
            dd = (t - d).astype("timedelta64[D]").astype(int)
            m.at[k] = ((dd >= 0) & (dd <= win)).sum() >= 2
    return m


MP = {w: multi_past(w) for w in (10, 30, 60)}
E["multi"] = MP[30]

# 가격만 기준(공시 없이): 일별 60일 수익 +30% 이상 표시
Cf = C.ffill()
run60 = (Cf / Cf.shift(60) - 1)
hot = (run60 >= 0.30)
hot_i = {}  # 월말별 최근 180일 안 hot 이었던 종목
ev_codes_recent = {}


def filt(exclude_fn, label):
    """월말 소형(1~5분위)에서 exclude_fn(a, ia, sm) 종목을 뺀 동일가중 / 뺀 바구니 일간수익"""
    keep_r = pd.Series(np.nan, index=idx)
    bad_r = pd.Series(np.nan, index=idx)
    nb = []
    for a, b in zip(me, me[1:] + [idx[-1] + pd.Timedelta(days=1)]):
        q = dec.loc[a].dropna()
        sm = list(q.index[q <= 5])
        ia = idx.get_loc(a)
        ex = exclude_fn(a, ia, sm)
        bset = [c for c in sm if c in ex]
        kset = [c for c in sm if c not in ex]
        days = R.index[(R.index > a) & (R.index <= b)]
        rr = R.loc[days].clip(-0.95, 3.0)
        keep_r.loc[days] = G.bh_ew(rr[kset])
        if bset:
            bad_r.loc[days] = G.bh_ew(rr[bset])
        nb.append(len(bset) / max(len(sm), 1))
    k = keep_r[START:].fillna(0)
    bd = bad_r[START:].fillna(0)
    s = sm5[START:].fillna(0)
    sp = k - s
    t = sp.mean() / sp.std() * np.sqrt(len(sp))
    yr = sp.groupby(sp.index.year).sum()
    ab = G.alpha(bd, fac2, ["Mkt-RF", "SMB", "MOM", "STR"])
    mb = G.metrics(bd, mk["rf"], s)
    res = {"묶음": label, "제외 비율": np.mean(nb), "필터 효과(연)": sp.mean() * 252, "t": t, "플러스 해": f"{(yr > 0).sum()}/{len(yr)}",
           "바구니 CAGR": mb["CAGR"], "바구니 알파": ab["요인알파"], "바구니 t": ab["요인t"]}
    out(f"  {label}: 제외 {res['제외 비율']:.1%} | 필터 효과 연 {res['필터 효과(연)']:+.2%}(t {t:+.2f}) 플러스 해 {res['플러스 해']} | "
        f"바구니 CAGR {mb['CAGR']:+.1%} 알파 {ab['요인알파']:+.1%}(t {ab['요인t']:+.2f})")
    return res, k, bd, sp


def ev_rule(mask, days=180):
    Ex = E[mask]

    def fn(a, ia, sm):
        return set(Ex[(Ex["i"] <= ia) & (Ex["date"] > a - pd.Timedelta(days=days))]["code"])
    return fn


def price_rule(no_filing=False, days=180):
    def fn(a, ia, sm):
        lo = idx.searchsorted(a - pd.Timedelta(days=days))
        h = hot.iloc[lo:ia + 1][sm].any()
        s = set(h.index[h.values])
        if no_filing:
            s -= set(E[(E["i"] <= ia) & (E["date"] > a - pd.Timedelta(days=days))]["code"])
        return s
    return fn


bad = E["multi"] | (E["pre"] >= 0.30)
out("[1) 필터 효과 분해] (소형 1~5분위 동일가중에서 빼기, 4요인 시장=유니버스 동일가중)")
rows = []
keep = {}
for lab, fn in [("A 나쁜 사건(기본)", ev_rule(bad)), ("B 여러 보고만", ev_rule(E["multi"])),
                ("C 공시전 +30%·신규 5%", ev_rule(E["pre"] >= 0.30)), ("D 모든 신규 5% 사건", ev_rule(E.index == E.index)),
                ("D2 나쁘지 않은 신규 5% 사건", ev_rule(~bad)),
                ("E 가격만(60일 +30%)", price_rule()), ("F 가격만·신규 5% 사건 없음", price_rule(no_filing=True))]:
    r, k, bd, sp = filt(fn, lab)
    rows.append(r)
    keep[lab] = (k, bd, sp)
G.touch_queue("4단계 보완3 분해 끝")

out("[2) 파라미터 주변값]")
for pre_th in (0.20, 0.50):
    r, *_ = filt(ev_rule(E["multi"] | (E["pre"] >= pre_th)), f"공시전 +{pre_th:.0%}")
    rows.append(r)
for days in (90, 365):
    r, *_ = filt(ev_rule(bad, days), f"제외 기간 {days}일")
    rows.append(r)
for w in (10, 60):
    r, *_ = filt(ev_rule(MP[w] | (E["pre"] >= 0.30)), f"여러 보고 창 {w}일")
    rows.append(r)
pd.DataFrame(rows).to_csv(G.RES / "kr_filter_decomp_rev3.csv", index=False, encoding="utf-8-sig")
G.touch_queue("4단계 보완3 주변값 끝")

# 3) 상장폐지 쏠림
Cv = C.values
cj = {c: j for j, c in enumerate(C.columns)}
lastv = C.apply(lambda s: s.last_valid_index())
E["delist250"] = [(lastv[c] < idx[min(int(i) + 250, len(idx) - 1)]) and (lastv[c] < idx[-1] - pd.Timedelta(days=30))
                  for c, i in zip(E["code"], E["i"])]
out("[3) 250일 안 가격 끊김(상장폐지 등) 비율] 나쁜 사건 "
    f"{E.loc[bad, 'delist250'].mean():.1%} / 그 밖 {E.loc[~bad, 'delist250'].mean():.1%} / 전체 {E['delist250'].mean():.1%}")
T = G.car_table(E, {"나쁜 사건·끊김 제외": bad & ~E["delist250"], "그 밖·끊김 제외": ~bad & ~E["delist250"]}, (20, 60, 120, 250))
out(T.to_string(index=False, float_format=ff))
xb = E.loc[bad, "ab120"].dropna().sort_values()
cut = int(len(xb) * 0.05)
out(f"  나쁜 사건 +120일 평균 {xb.mean():+.2%} → 가장 나쁜 5% 빼면 {xb.iloc[cut:].mean():+.2%}, 가장 좋은 5% 빼면 {xb.iloc[:-cut].mean():+.2%}, 중앙 {xb.median():+.2%}")

# 4) 국면
k, bd, sp = keep["A 나쁜 사건(기본)"]
ma = mk["idx"].rolling(200).mean()
reg = (mk["idx"] > ma).reindex(me).shift(0)
regd = pd.Series(np.nan, index=sp.index)
for a, b in zip(me, me[1:] + [idx[-1] + pd.Timedelta(days=1)]):
    regd.loc[(regd.index > a) & (regd.index <= b)] = reg.loc[a]
for nm, m in [("코스피 200일선 위", regd == 1), ("아래", regd == 0)]:
    x = sp[m]
    out(f"[4) 국면] {nm}: 날 {m.mean():.0%}, 필터 효과 연 {x.mean() * 252:+.2%}(t {x.mean() / x.std() * np.sqrt(len(x)):+.2f})")
# 앞/뒤 절반
for nm, x in [("2015-02~2020-12", sp[:"2020-12-31"]), ("2021-01~2026-10", sp["2021-01-01":]), ("2025 이후 제외", sp[:"2024-12-31"])]:
    out(f"  기간 {nm}: 필터 효과 연 {x.mean() * 252:+.2%}(t {x.mean() / x.std() * np.sqrt(len(x)):+.2f})")
s5 = sm5[START:].fillna(0)
fin = {"소형EW": s5, "소형EW−나쁜사건제외": k, "나쁜사건 종목": bd}
out("[최종 설정 지표]")
fr = {}
for nm, r in fin.items():
    m = G.metrics(r, mk["rf"], s5)
    m.update(G.alpha(r, fac2, ["Mkt-RF", "SMB", "MOM", "STR"]))
    fr[nm] = m
    out(f"  {nm}: " + G.fmt(m))
mb = fr["나쁜사건 종목"]
out("  나쁜 사건 바구니 요인 노출: " + ", ".join(f"{c} {mb['β' + c]:+.2f}(t {mb['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "MOM", "STR"]))
pd.DataFrame(fr).T.to_csv(G.RES / "kr_final_rev3.csv", encoding="utf-8-sig")
Y = G.yearly(fin)
Y["필터 효과"] = Y["소형EW−나쁜사건제외"] - Y["소형EW"]
out(Y.to_string(float_format=lambda v: f"{v:+.1%}"))
Y.to_csv(G.RES / "kr_final_yearly_rev3.csv", encoding="utf-8-sig")
pd.DataFrame(fin).to_csv(G.RES / "kr_final_daily_rev3.csv", encoding="utf-8-sig")
G.log("4단계 보완3 한국 끝")
G.touch_queue("4단계 보완3 한국 끝, 미국 중")

# 5) 미국 판
us = DM.load_us()
spy = DM.load_spy()
P = (1 + us["r"]).cumprod().where(us["adj"].notna()).loc["2014-06-01":]
UR = us["r"].loc[P.index].where(P.notna())
dv = (us["raw"] * us["vol"]).loc["2014-06-01":].rolling(60, min_periods=20).mean()
rf_us = DM.load_rf_us(P.index)
ff6 = pd.read_pickle(G.QUANT / "cache" / "druck13f" / "ff6_daily.pkl")
UE = pd.read_csv(G.RES / "us_events_bhar_base.csv", parse_dates=["date", "entry"])
US_ACT = ["ENGAGED CAPITAL", "STARBOARD", "ELLIOTT", "ICAHN", "TRIAN", "VALUEACT", "THIRD POINT", "JANA PARTNERS", "PERSHING SQUARE",
          "LAND & BUILDINGS", "LEGION PARTNERS", "ANCORA", "BARINGTON", "SACHEM HEAD", "CORVEX", "MANTLE RIDGE", "D. E. SHAW", "SANDELL",
          "SPRINGOWL", "BLUE HARBOUR", "JANA", "CEVIAN", "GAMCO", "GABELLI", "LUXOR", "FRANKLIN MUTUAL", "SACHEM", "SARISSA",
          "VOCE CAPITAL", "SCOPIA", "IRENIC", "INCLUSIVE CAPITAL", "ENGINE CAPITAL", "LEGION", "MOAB", "LONE STAR VALUE", "AMBINA",
          "HAYMAN", "SOROBAN", "DIAMETER", "CAS INVESTMENT", "PALOMINO", "CROSS RIVER"]
UE["act"] = UE["filer"].fillna("").str.upper().apply(lambda s: any(a in s for a in US_ACT))
UX = UE[(UE["kind"] == "13D") & ~UE["act"]]
uidx = P.index
ume = DM.month_ends(uidx, "2015-01-01")
uk = pd.Series(np.nan, index=uidx)
ub = pd.Series(np.nan, index=uidx)
us_all = pd.Series(np.nan, index=uidx)
nbs = []
for a, b in zip(ume, list(ume[1:]) + [uidx[-1] + pd.Timedelta(days=1)]):
    ia = uidx.get_loc(a)
    d = dv.loc[a]
    live = P.loc[a].notna() & d.notna() & (d > 0)
    d = d[live]
    sm = list(d.index[d.rank(pct=True) <= 0.5])
    ex = set(UX[(UX["i"] <= ia) & (UX["date"] > a - pd.Timedelta(days=180))]["code"])
    bset = [c for c in sm if c in ex]
    kset = [c for c in sm if c not in ex]
    days = uidx[(uidx > a) & (uidx <= b)]
    rr = UR.loc[days].clip(-0.95, 3.0)
    us_all.loc[days] = G.bh_ew(rr[sm])
    uk.loc[days] = G.bh_ew(rr[kset])
    if bset:
        ub.loc[days] = G.bh_ew(rr[bset])
    nbs.append(len(bset))
U = pd.DataFrame({"미국 소형EW": us_all, "소형EW−13D제외": uk, "13D(행동주의 외) 바구니": ub})["2015-02-01":].fillna(0)
U = U.loc[:"2026-10-30"]
out(f"[5) 미국 판] 월말 소형 중 최근 180일 13D(행동주의 외) 대상 평균 {np.mean(nbs):.0f}종목 (생존편향: 현재 살아 있는 종목 위주)")
for c in U.columns:
    m = G.metrics(U[c], rf_us, U["미국 소형EW"])
    m.update(G.alpha(U[c], ff6, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
    out(f"  {c}: " + G.fmt(m))
usp = U["소형EW−13D제외"] - U["미국 소형EW"]
yr = usp.groupby(usp.index.year).sum()
out(f"  필터 효과 연 {usp.mean() * 252:+.2%}(t {usp.mean() / usp.std() * np.sqrt(len(usp)):+.2f}), 플러스 해 {(yr > 0).sum()}/{len(yr)} | "
    + ", ".join(f"{y} {v:+.1%}" for y, v in yr.items()))
U.to_csv(G.RES / "us_filter_rev3.csv", encoding="utf-8-sig")

# 6) 차트
HS = [1, 5, 20, 60, 120, 250]
Eb = E.copy()
Eb["bad"] = bad
FB = pd.read_csv(G.RES / "kr_placebo_rev1.csv")
fig, ax = plt.subplots(figsize=(9, 5))
for nm, x in [("나쁜 사건(여러 보고·공시 전 급등)", Eb[Eb["bad"]]), ("그 밖의 신규 5% 사건", Eb[~Eb["bad"]]),
              ("알려진 행동주의", Eb[Eb["ftype"] == "알려진행동주의"]), ("무작위 대조", FB)]:
    ax.plot([0] + HS, [0] + [x[f"ab{h}"].clip(-1, 5).mean() * 100 for h in HS], marker="o", label=f"{nm} ({len(x):,}건)")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("진입 후 거래일")
ax.set_ylabel("같은 규모 분위 대비 평균 초과수익(%)")
ax.set_title("한국 신규 5% 대량보유 보고 이후 초과수익 (2015~2026)")
ax.legend()
fig.tight_layout()
fig.savefig(G.CH / "kr_car_groups.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
for c in fin:
    ax.plot((1 + fin[c]).cumprod(), label=c)
ax.set_ylabel("누적 가치(시작 = 1)")
ax.set_title("한국 소형주 동일가중에서 나쁜 신규 5% 사건 종목 빼기 (2015-02~2026-10)")
ax.legend()
fig.tight_layout()
fig.savefig(G.CH / "kr_filter_nav.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(Y.index.astype(str), Y["필터 효과"] * 100, color="tab:blue")
ax.axhline(0, color="gray", lw=0.8)
ax.set_ylabel("%p")
ax.set_title("연도별 필터 효과(빼기 - 소형 동일가중)")
fig.tight_layout()
fig.savefig(G.CH / "kr_filter_yearly.png", dpi=150)
plt.close(fig)

D = pd.DataFrame(rows[:7])
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(D["묶음"], D["바구니 알파"] * 100, color=["tab:red" if v < 0 else "tab:green" for v in D["바구니 알파"]])
ax.set_xlabel("뺀 종목 바구니의 4요인 알파(연 %)")
ax.set_title("무엇을 빼야 효과가 있나: 공시 정보 vs 가격 급등만")
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(G.CH / "kr_filter_decomp.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
for nm, m in [("13D 알려진 행동주의", (UE["kind"] == "13D") & UE["act"]), ("13D 그 밖", (UE["kind"] == "13D") & ~UE["act"]),
              ("13G", UE["kind"] == "13G")]:
    x = UE[m]
    ax.plot([0] + HS, [0] + [x[f"ab{h}"].clip(-1, 5).mean() * 100 for h in HS], marker="o", label=f"{nm} ({len(x):,}건)")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("진입 후 거래일")
ax.set_ylabel("SPY 대비 평균 초과수익(%)")
ax.set_title("미국 13D·13G 신고 이후 초과수익 (2015~2026, 생존편향 있음)")
ax.legend()
fig.tight_layout()
fig.savefig(G.CH / "us_car_groups.png", dpi=150)
plt.close(fig)

out.save("step4_rev3.txt")
G.log("4단계 보완3 끝 (results/step4_rev3.txt, charts 5개)")
G.touch_queue("4단계 보완3 끝, 결과기록 작성 중")
