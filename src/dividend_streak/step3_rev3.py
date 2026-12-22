# -*- coding: utf-8 -*-
"""보완 3 + 최종.

최종 후보: 미국 = 3년 연속 유지·증가 + (이익 필터 없음) + 업종 안 배당수익률 순위 20종목, 3월 연 1회(버퍼 40)
                  (참고: 같은 조건 전체 배당수익률 순위 = '필터 없음', 처음 기본 = 함정 필터)
           한국 = 기본(3년 연속 + 이익 > 0·증가·배당성향 ≤ 100%, 시총 상위 200, 20종목, 4월)
보완 3:
  3-1 주변값: 미국 연속 2·4·5년, 15·30종목, 버퍼 없음, 비용 2배 / 한국 연속 2·4년, 15·25종목
  3-2 생존편향 점검: 미국 시세 없는 종목 비율이 20% 아래로 내려간 2017-04 이후만 다시(전략·무작위 대조·SPY·SCHD)
  3-3 상위 5% 종목·연 제거(소수 대박 의존)
  3-4 하락 구간(미국 2018-10~12·2020-02~03·2022·2025-02~04 / 한국 2018·2020-01~03·2022·2024-07~08)
  3-5 요인 분해(미국 6요인 / 한국 시장·규모·가치·모멘텀), 36개월 이동 초과, 연도별, 차트 1~6
  3-6 시험한 변형 수
결과: results/3_rev3_console.txt, 3_rev3_summary.csv, 3_yearly_*.csv, 3_us_final_picks.csv, charts/1~6
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dv_lib as M  # noqa: E402

A = M.A
KEY = M.KEY
plt = M.plt
t0_ = time.time()
p = M.Out()
M.touch_queue("보완 3 실행 중")
L, KR = A.kr_ctx()
import cs_lib2 as L2  # noqa: E402
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()
S = M.us_panel()
S = S[S["t0"] >= pd.Timestamp("2013-01-01")].copy()
S["p_dy_sec"] = S.groupby(["t0", "sector"])["dy"].rank(pct=True) * 100
sec, nmK = M.GB.kr_sector()
rbk = [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")]
G = M.kr_G(KR, rbk)
G = G[G["t"] >= pd.Timestamp("2017-04-01")]
bi = KR["bench"]
SCHD = M.us_bench("SCHD", spr.index)
rng = np.random.default_rng(20261126)
ROWS = []
PF = dict(trap=None, score="p_dy_sec")
PN = dict(trap=None)


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1


def urun(P, start="2013-04-02"):
    bk = M.us_books(S, P)
    r, rec = A.follow(bk, KEY, "filed")
    return r[r.index >= pd.Timestamp(start)], bk, rec


def umet(nm, r, rec=None):
    m = A.metrics(r, rf, spr.reindex(r.index))
    m.update(A.ff_alpha(r, ff))
    ex = (r - SCHD.reindex(r.index)).dropna()
    m["SCHD초과"], m["SCHDt"] = ex.mean() * 252, ex.mean() / ex.std() * np.sqrt(len(ex))
    if rec is not None:
        m["회전율"] = rec["turnover"].sum() / (len(r) / 252) / 2
        m["거래 수"] = rec["trades"].sum()
    ROWS.append(dict(시장="미국", 전략=nm, **m))
    p(f"  {nm:30s} " + A.fmt_row(m) + f" | SCHD 대비 {m['SCHD초과']:+.1%}(t {m['SCHDt']:+.2f})")
    return m


def kmet(nm, r, m0=None):
    m = A.metrics(r, KR["rf_d"], bi)
    m2 = L.E.metrics(r, KR["rf_d"], bi)
    m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
    if m0 is not None:
        m["회전율"], m["거래 수"] = m0.get("연 회전율(편도)"), m0.get("거래 수")
    ROWS.append(dict(시장="한국", 전략=nm, **m))
    p(f"  {nm:30s} " + A.fmt_row(m))


def krun(P):
    W, rec = M.kr_pick(G, sec, P)
    W = {t: w for t, w in W.items() if len(w)}
    bt, m0 = L.run(KR, W)
    return bt["ret"], W, m0


# ======================= 미국
p("[미국 최종 후보]")
rF, bkF, recF = urun(PF)
rN, bkN, recN = urun(PN)
rB, bkB, recB = urun({})
umet("최종: 필터 없음 + 업종 안 순위", rF, recF)
umet("참고: 필터 없음(전체 순위)", rN, recN)
umet("처음 기본(함정 필터)", rB, recB)
p("\n  주변값(최종 기준)")
for nm, P in [("연속 2년", dict(streak=2)), ("연속 4년", dict(streak=4)), ("연속 5년", dict(streak=5)),
              ("15종목", dict(n=15, hold_keep=30)), ("30종목", dict(n=30, hold_keep=60)), ("버퍼 없음", dict(hold_keep=0))]:
    r, _, rec = urun({**PF, **P})
    umet(nm, r, rec)
rC, _ = A.follow(bkF, KEY, "filed", cost=0.002)
umet("비용 2배", rC[rC.index >= pd.Timestamp("2013-04-02")])
p("\n  생존편향 점검: 2017-04 이후만(시세 없는 종목 비율 20% 아래)")
for nm, r in [("최종", rF), ("필터 없음", rN), ("처음 기본", rB)]:
    x = r[r.index >= pd.Timestamp("2017-04-01")]
    m = A.metrics(x, rf, spr.reindex(x.index))
    m.update(A.ff_alpha(x, ff))
    p(f"  {nm:10s} {stat(x):.1%} (SPY {stat(spr.reindex(x.index)):.1%}, SCHD {stat(SCHD.reindex(x.index).dropna()):.1%}), 6요인 알파 {m['FF6알파']:+.1%}(t {m['FF6t']:+.2f})")
pool = {t: g.set_index("yf").index[M.us_mask(g.set_index("yf"), {**M.UDEF, **PN})].tolist() for t, g in S.groupby("t0") if t.month == 3}
sims = []
for k in range(300):
    bkr = {t0: (f, {KEY: pd.Series(1.0, index=list(rng.choice(pool[t0], size=min(20, len(pool[t0])), replace=False)))}, None)
           for t0, (f, b, h) in bkF.items() if len(pool[t0])}
    rr, _ = A.follow(bkr, KEY, "filed")
    sims.append((stat(rr[rr.index >= pd.Timestamp("2013-04-02")]), stat(rr[rr.index >= pd.Timestamp("2017-04-01")])))
c = np.array([s_[0] for s_ in sims])
c2 = np.array([s_[1] for s_ in sims])
pd.DataFrame(dict(전체=c, 뒤2017=c2)).to_csv(M.RES / "3_random_us_final.csv", index=False, encoding="utf-8-sig")
p(f"  무작위 20종목(같은 풀, 300번): 최종 전체 {stat(rF):.1%} vs 중앙 {np.median(c):.1%}(백분위 {(c < stat(rF)).mean():.0%}), 2017-04 이후 {stat(rF[rF.index >= pd.Timestamp('2017-04-01')]):.1%} vs {np.median(c2):.1%}(백분위 {(c2 < stat(rF[rF.index >= pd.Timestamp('2017-04-01')])).mean():.0%})")
# 상위 5% 종목·연
keys = sorted(bkF)
pairs = []
for i, k in enumerate(keys):
    f = pd.Timestamp(bkF[k][0])
    t1 = pd.Timestamp(bkF[keys[i + 1]][0]) if i + 1 < len(keys) else spy.index[-1]
    for t in bkF[k][1][KEY].index:
        s = A.adj(t)
        if s is None or len(s[:f]) == 0:
            continue
        pairs.append((k, t, s[:t1].iloc[-1] / s[:f].iloc[-1] - 1))
PP = pd.DataFrame(pairs, columns=["k", "t", "r"])
top = PP.nlargest(max(1, int(len(PP) * 0.05)), "r")
bkx = {k: (f, {KEY: b[KEY].drop([t for t in b[KEY].index if t in set(top.loc[top.k == k, "t"])])}, None) for k, (f, b, h) in bkF.items()}
rx, _ = A.follow(bkx, KEY, "filed")
rx = rx[rx.index >= pd.Timestamp("2013-04-02")]
mx = A.metrics(rx, rf, spr.reindex(rx.index))
mx.update(A.ff_alpha(rx, ff))
p(f"  최종 상위 5% 종목·연({len(top)}건, 연 {top['r'].min():+.0%} 이상: " + ", ".join(f"{a.year} {b} {c_:+.0%}" for a, b, c_ in top.sort_values('r', ascending=False).values[:14]) + ") 제거: " + A.fmt_row(mx))
p(f"  최종 종목·연 수익 중앙 {PP['r'].median():+.1%}, 평균 {PP['r'].mean():+.1%}, 플러스 비율 {(PP['r'] > 0).mean():.0%}")
for nm, a, b in [("2018-10~12", "2018-10-01", "2018-12-24"), ("2020 코로나", "2020-02-19", "2020-03-23"), ("2022", "2022-01-03", "2022-10-12"), ("2025-02~04", "2025-02-19", "2025-04-08")]:
    f = lambda x: (1 + x[a:b]).prod() - 1  # noqa: E731
    p(f"  하락 구간 {nm}: 최종 {f(rF):+.1%}, 필터 없음 {f(rN):+.1%}, 처음 기본 {f(rB):+.1%}, SPY {f(spr):+.1%}, SCHD {f(SCHD.dropna()):+.1%}")
for nm, bb in [("SPY", spr), ("SCHD", SCHD)]:
    bb = bb.reindex(rF.index).fillna(0)
    roll = ((1 + rF).rolling(756).apply(np.prod, raw=True) - (1 + bb).rolling(756).apply(np.prod, raw=True)).dropna()
    p(f"  최종 36개월 이동 누적 − {nm} > 0 인 날 {(roll > 0).mean():.0%}")
m6 = A.ff_alpha(rF, ff)
p("  최종 6요인 노출: " + ", ".join(f"{c_} {m6['β' + c_]:+.2f}(t {m6['t' + c_]:+.1f})" for c_ in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]) + f", 알파 {m6['FF6알파']:+.1%}(t {m6['FF6t']:+.2f})")
pk = pd.concat([v[2].assign(t0=k) for k, v in bkF.items() if v[2] is not None])
pk.to_csv(M.RES / "3_us_final_picks.csv", encoding="utf-8-sig")
p("  최종 업종 비중: " + ", ".join(f"{a} {b:.0%}" for a, b in pk["sector"].value_counts(normalize=True).head(9).items()))
p(f"  최종 선택 중 이익 감소(최근 4분기 전년 대비 < 0) 비율 {(pk['ni_g_ttm'] < 0).mean():.0%}, 적자 {(pk['ni_ttm'] <= 0).mean():.0%}, 배당성향 > 100% {(pk['payout'] > 1).mean():.0%}")
p("  최근 선택(2026-03): " + ", ".join(f"{t}({r_.sector} {r_.dy:.1%})" for t, r_ in pk[pk.t0 == pk.t0.max()].iterrows()))

# ======================= 한국
p("\n[한국 최종: 기본]")
rK, WK, mK = krun({})
kmet("최종: 기본", rK, mK)
for nm, P in [("연속 2년", dict(streak=2)), ("연속 4년", dict(streak=4)), ("15종목", dict(n=15, hold_keep=30)), ("25종목", dict(n=25, hold_keep=50))]:
    r, _, m0 = krun(P)
    kmet(nm, r, m0)
fac = L2.kr_factors(KR)
p("  한국 요인 분해: " + L2.fstr(L2.freg(rK, fac, L2.KR_COLS), L2.KR_COLS))
pairs = []
ts = sorted(WK)
for i, t in enumerate(ts):
    t1 = ts[i + 1] if i + 1 < len(ts) else KR["end"]
    for c_ in WK[t].index:
        s = KR["cf"][c_]
        pairs.append((t, c_, s[:t1].iloc[-1] / s[:t].iloc[-1] - 1))
PK_ = pd.DataFrame(pairs, columns=["t", "code", "r"])
topk = PK_.nlargest(max(1, int(len(PK_) * 0.05)), "r")
Wx = {}
for t, w in WK.items():
    w2 = w.drop([c_ for c_ in w.index if c_ in set(topk.loc[topk.t == t, "code"])])
    Wx[t] = w2 / w2.sum() if len(w2) else w2
rKx = L.run(KR, Wx)[0]["ret"]
p(f"  상위 5% 종목·연({len(topk)}건: " + ", ".join(f"{a.year} {nmK.get(b, b)} {c_:+.0%}" for a, b, c_ in topk.sort_values('r', ascending=False).values) + ") 제거: " + A.fmt_row(A.metrics(rKx, KR["rf_d"], bi)))
for nm, a, b in [("2018", "2018-01-02", "2018-12-28"), ("2020 코로나", "2020-01-20", "2020-03-19"), ("2022", "2022-01-03", "2022-09-30"), ("2024-07~08", "2024-07-11", "2024-08-05")]:
    f = lambda x: (1 + x[a:b]).prod() - 1  # noqa: E731
    p(f"  하락 구간 {nm}: 고배당 {f(rK):+.1%}, 코스피 {f(bi):+.1%}")
roll = ((1 + rK).rolling(756).apply(np.prod, raw=True) - (1 + bi.reindex(rK.index).fillna(0)).rolling(756).apply(np.prod, raw=True)).dropna()
p(f"  36개월 이동 누적 − 코스피 > 0 인 날 {(roll > 0).mean():.0%}")
S1 = pd.read_csv(M.RES / "1_rev1_summary.csv")
S2 = pd.read_csv(M.RES / "2_rev2_summary.csv")
for mk in ["미국", "한국"]:
    x = pd.concat([S1[(S1.시장 == mk) & (S1.구간 == "전체")], S2[S2.시장 == mk]])["CAGR"]
    p(f"  {mk} 보완 1·2 시험 변형 {len(x)}개 CAGR: 최소 {x.min():.1%}, 중앙 {x.median():.1%}, 최대 {x.max():.1%}")

# ======================= 연도별·차트
YU = A.yearly({"최종(업종 안)": rF, "필터 없음": rN, "처음 기본": rB, "SPY": spr.reindex(rF.index), "SCHD": SCHD.reindex(rF.index), "VIG": M.us_bench("VIG", rF.index)})
YK = A.yearly({"한국 고배당": rK, "코스피": bi.reindex(rK.index)})
YU.to_csv(M.RES / "3_yearly_us.csv", encoding="utf-8-sig")
YK.to_csv(M.RES / "3_yearly_kr.csv", encoding="utf-8-sig")
p("\n연도별 미국:\n" + YU.apply(lambda c_: c_.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")).to_string())
p("\n연도별 한국:\n" + YK.apply(lambda c_: c_.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")).to_string())


def cum(ax, d, title):
    for k, v in d.items():
        ax.plot((1 + v.fillna(0)).cumprod(), label=k, color="k" if k in ("SPY", "코스피") else None, lw=1.2)
    ax.set_yscale("log"); ax.legend(fontsize=8); ax.set_title(title); ax.grid(alpha=0.3)


fig, ax = plt.subplots(figsize=(11, 5))
cum(ax, {"최종: 3년 유지·증가 + 업종 안 배당수익률 20": rF, "필터 없음(전체 순위)": rN, "처음 기본(이익 감소 필터)": rB,
         "SCHD": SCHD.reindex(rF.index), "SPY": spr.reindex(rF.index)}, "미국 장기 고배당주 누적 수익(로그, 비용 뒤)")
plt.tight_layout(); plt.savefig(M.CH / "1_us_cum.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(11, 5))
cum(ax, {"한국 고배당 20(3년 유지·증가 + 이익 필터)": rK, "코스피": bi.reindex(rK.index)}, "한국 장기 고배당주 누적 수익(로그, 비용 뒤)")
plt.tight_layout(); plt.savefig(M.CH / "2_kr_cum.png", dpi=150); plt.close()
ls = pd.read_csv(M.RES / "1_ls_us.csv", index_col=0, parse_dates=True)
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, (a, b, t_) in zip(axs, [("hi", "lo", "배당수익률 상위 30% vs 하위 30%(배당 주는 S&P500)"), ("pass", "fail", "고배당 상위 30% 안: 이익 필터 통과 vs 탈락")]):
    ax.plot((1 + ls[a].fillna(0)).cumprod(), label=a)
    ax.plot((1 + ls[b].fillna(0)).cumprod(), label=b)
    ax.set_title(t_, fontsize=9); ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(M.CH / "3_us_factor_and_trap.png", dpi=150); plt.close()
mon = pd.read_csv(M.RES / "2_month_luck.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, mk in zip(axs, ["미국", "한국"]):
    x = mon[mon.시장 == mk].pivot(index="달", columns="설정", values="CAGR") * 100
    x.plot.bar(ax=ax)
    ax.axhline((stat(spr["2014-01-01":]) if mk == "미국" else stat(bi["2018-01-01":KR["end"]])) * 100, color="k", lw=1, ls="--")
    ax.set_title(f"{mk}: 연 1회 교체 달별 CAGR(%) — 점선은 지수", fontsize=9); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(M.CH / "4_month_luck.png", dpi=150); plt.close()
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, d, real, t_ in [(axs[0], pd.read_csv(M.RES / "3_random_us_final.csv")["전체"], stat(rF), "미국 최종 vs 같은 풀 무작위 20"),
                        (axs[1], pd.read_csv(M.RES / "1_random_kr_통과종목.csv")["CAGR"], stat(rK), "한국 기본 vs 같은 통과 종목 무작위 20")]:
    ax.hist(d * 100, bins=30, color="#aaa"); ax.axvline(real * 100, color="r", lw=2); ax.set_title(t_, fontsize=9); ax.set_xlabel("CAGR %")
plt.tight_layout(); plt.savefig(M.CH / "5_random_hist.png", dpi=150); plt.close()
fig, axs = plt.subplots(2, 1, figsize=(11, 7))
(YU[["최종(업종 안)", "SPY", "SCHD"]] * 100).plot.bar(ax=axs[0]); axs[0].set_title("미국 최종 vs SPY·SCHD 연도별(%)"); axs[0].grid(alpha=0.3, axis="y")
(YK * 100).plot.bar(ax=axs[1]); axs[1].set_title("한국 고배당 vs 코스피 연도별(%)"); axs[1].grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(M.CH / "6_yearly.png", dpi=150); plt.close()

pd.DataFrame(ROWS).to_csv(M.RES / "3_rev3_summary.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(rF=rF, rN=rN, rB=rB, rK=rK), M.WORK / "ret3.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("3_rev3_console.txt")
M.touch_queue("보완 3까지")
M.log("보완 3·최종 완료 → results/3_rev3_console.txt, charts/1~6")
