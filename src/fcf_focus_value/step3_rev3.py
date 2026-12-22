# -*- coding: utf-8 -*-
"""보완 3 + 최종.

보완 2에서 나온 최종 후보:
  미국 = 기본 조건(시총 상위 절반·금융 제외·FCF > 0·ROE 백분위 ≥ 50·부채 백분위 ≤ 50) FCF 수익률 순 30종목, 3월 연 1회, 버퍼 60
         (그린버그식 15종목 집중판: 같은 조건 + ROE ≥ 70, 15종목)
  한국 = 기본(FCF 수익률 순 15종목) + FCF 수익률 상한 20%('너무 싼' 가치 함정 제외), 4월 연 1회 / 참고 FCF·ROE 반반 15종목
보완 3:
  3-1 최종 후보 주변값: 미국 종목 수 25·35·40, ROE 백분위 60·70·80 / 한국 상한 15·25·30%, 상한 20% + 20종목
  3-2 한국 상한 20%의 교체 달 운(4·5·6·7·10월)·무작위 대조 백분위(보완 1 분포)·상한에 걸린 종목 수
  3-3 상위 5% 종목·연 제거(소수 대박 의존)
  3-4 하락 구간(미국 2018-10~12·2020-02~03·2022·2025-02~04 / 한국 2018·2020-01~03·2022·2024-07~08)
  3-5 요인 분해(미국 6요인 / 한국 시장·규모·가치·모멘텀 cs_lib2)
  3-6 36개월 이동 초과가 플러스인 비율, 연도별 표, 차트 1~6
  3-7 여러 번 시험한 것에 대한 보정 감각: 미국·한국 각각 시험한 변형 수와 그 CAGR 분포
결과: results/3_rev3_console.txt, 3_yearly_us.csv, 3_yearly_kr.csv, 3_us_final_picks.csv, 3_kr_final_picks.csv, charts/1~6
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gb_lib as M  # noqa: E402

A = M.A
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
S = M.us_panel(True)
sec, nmK = M.kr_sector()
rbk = [t for t in KR["rebal"] if t >= pd.Timestamp("2015-04-30")]
G = M.kr_G(KR, rbk)
bi = KR["bench"]
KEY = "그린버그"
ROWS = []
PU = dict(n=30, hold_keep=60)
PU15 = dict(roe=70)
PK = dict(fy_cap=0.20)
PKC = dict(score="combo")


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1


def urun(P):
    bk = M.us_books(S, P)
    r, rec = A.follow(bk, KEY, "filed")
    return r, bk, rec


def umet(nm, r, rec=None):
    m = A.metrics(r, rf, spr[r.index[0]:])
    m.update(A.ff_alpha(r, ff))
    if rec is not None:
        m["회전율"] = rec["turnover"].sum() / (len(r) / 252) / 2
        m["거래 수"] = rec["trades"].sum()
    ROWS.append(dict(시장="미국", 전략=nm, **m))
    p(f"  {nm:30s} " + A.fmt_row(m))
    return m


def krun(P):
    W, rec = M.kr_pick(G, sec, P)
    bt, m0 = L.run(KR, W)
    return bt["ret"], W, rec, m0


def kmet(nm, r, m0=None):
    m = A.metrics(r, KR["rf_d"], bi)
    m2 = L.E.metrics(r, KR["rf_d"], bi)
    m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
    if m0 is not None:
        m["회전율"], m["거래 수"] = m0.get("연 회전율(편도)"), m0.get("거래 수")
    ROWS.append(dict(시장="한국", 전략=nm, **m))
    p(f"  {nm:30s} " + A.fmt_row(m))
    return m


def us_top5(bk, r):
    keys = sorted(bk)
    pairs = []
    for i, k in enumerate(keys):
        f = pd.Timestamp(bk[k][0])
        t1 = pd.Timestamp(bk[keys[i + 1]][0]) if i + 1 < len(keys) else spy.index[-1]
        for t in bk[k][1][KEY].index:
            s = A.adj(t)
            if s is None or len(s[:f]) == 0:
                continue
            pairs.append((k, t, s[:t1].iloc[-1] / s[:f].iloc[-1] - 1))
    PP = pd.DataFrame(pairs, columns=["k", "t", "r"])
    top = PP.nlargest(max(1, int(len(PP) * 0.05)), "r")
    bkx = {k: (f, {KEY: b[KEY].drop([t for t in b[KEY].index if t in set(top.loc[top.k == k, "t"])])}, None) for k, (f, b, h) in bk.items()}
    rx, _ = A.follow(bkx, KEY, "filed")
    return top, rx


def kr_top5(W):
    pairs = []
    ts = sorted(W)
    for i, t in enumerate(ts):
        t1 = ts[i + 1] if i + 1 < len(ts) else KR["end"]
        for c in W[t].index:
            s = KR["cf"][c]
            pairs.append((t, c, s[:t1].iloc[-1] / s[:t].iloc[-1] - 1))
    PK_ = pd.DataFrame(pairs, columns=["t", "code", "r"])
    topk = PK_.nlargest(max(1, int(len(PK_) * 0.05)), "r")
    Wx = {}
    for t, w in W.items():
        w2 = w.drop([c for c in w.index if c in set(topk.loc[topk.t == t, "code"])])
        Wx[t] = w2 / w2.sum() if len(w2) else w2
    return topk, L.run(KR, Wx)[0]["ret"]


# ======================= 미국
p("[미국 최종 후보]")
rF, bkF, recF = urun(PU)
r15, bk15, rec15 = urun(PU15)
rB, bkB, recB = urun({})
sp_ = spr[rF.index[0]:]
umet("최종: 기본 조건 30종목", rF, recF)
umet("집중판: ROE ≥ 70 15종목", r15, rec15)
umet("기본 15종목", rB, recB)
p("\n  주변값")
for nm, P in [("25종목", dict(n=25, hold_keep=50)), ("35종목", dict(n=35, hold_keep=70)), ("40종목", dict(n=40, hold_keep=80)),
              ("30종목 버퍼 없음", dict(n=30, hold_keep=0)), ("30종목 ROE ≥ 60", dict(n=30, hold_keep=60, roe=60)),
              ("15종목 ROE ≥ 60", dict(roe=60)), ("15종목 ROE ≥ 80", dict(roe=80)), ("15종목 ROE ≥ 70 부채 조건 없음", dict(roe=70, de=100))]:
    r, _, rec = urun(P)
    umet(nm, r, rec)
for nm, r in [("최종 30종목", rF), ("집중판 15종목", r15), ("기본 15종목", rB)]:
    m6 = A.ff_alpha(r, ff)
    p(f"  {nm} 6요인 노출: " + ", ".join(f"{c} {m6['β' + c]:+.2f}(t {m6['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]) + f", 알파 {m6['FF6알파']:+.1%}(t {m6['FF6t']:+.2f})")
for nm, bk, r in [("최종 30종목", bkF, rF), ("집중판 15종목", bk15, r15)]:
    top, rx = us_top5(bk, r)
    mx = A.metrics(rx, rf, sp_)
    mx.update(A.ff_alpha(rx, ff))
    p(f"  {nm} 상위 5% 종목·연({len(top)}건, 연 {top['r'].min():+.0%} 이상: " + ", ".join(f"{a.year} {b} {c:+.0%}" for a, b, c in top.sort_values('r', ascending=False).values[:12]) + ") 제거: " + A.fmt_row(mx))
EPU = [("2018-10~12", "2018-10-01", "2018-12-24"), ("2020 코로나", "2020-02-19", "2020-03-23"), ("2022", "2022-01-03", "2022-10-12"), ("2025-02~04", "2025-02-19", "2025-04-08")]
for nm, a, b in EPU:
    f = lambda x: (1 + x[a:b]).prod() - 1  # noqa: E731
    p(f"  하락 구간 {nm}: 최종 30 {f(rF):+.1%}, 집중판 15 {f(r15):+.1%}, 기본 15 {f(rB):+.1%}, SPY {f(sp_):+.1%}")
for nm, r in [("최종 30종목", rF), ("집중판 15종목", r15)]:
    roll = ((1 + r).rolling(756).apply(np.prod, raw=True) - (1 + sp_.reindex(r.index).fillna(0)).rolling(756).apply(np.prod, raw=True)).dropna()
    p(f"  {nm} 36개월 이동 누적 수익 − SPY > 0 인 날 비율 {(roll > 0).mean():.0%}")
pk = pd.concat([v[2].assign(t0=k) for k, v in bkF.items() if v[2] is not None])
pk.to_csv(M.RES / "3_us_final_picks.csv", encoding="utf-8-sig")
p("  최종 30종목 업종 비중: " + ", ".join(f"{a} {b:.0%}" for a, b in pk["sector"].value_counts(normalize=True).head(8).items()))
p("  최종 30종목 최근 선택(2026-03): " + ", ".join(pk[pk.t0 == pk.t0.max()].index))
pk15 = pd.concat([v[2].assign(t0=k) for k, v in bk15.items() if v[2] is not None])
p("  집중판 15종목 최근 선택(2026-03): " + ", ".join(f"{t}(FCF {v.fcf_yield:.1%}, ROE {v.roe:.0%})" for t, v in pk15[pk15.t0 == pk15.t0.max()].iterrows()))
p("  집중판 15종목 업종 비중: " + ", ".join(f"{a} {b:.0%}" for a, b in pk15["sector"].value_counts(normalize=True).head(8).items()))

# ======================= 한국
p("\n[한국 최종 후보]")
rK, WK, recK, mK = krun(PK)
rKC, WKC, recKC, mKC = krun(PKC)
rKB, WKB, recKB, mKB = krun({})
kmet("최종: 기본 + FCF 수익률 상한 20%", rK, mK)
kmet("참고: FCF·ROE 반반", rKC, mKC)
kmet("기본", rKB, mKB)
# 상한에 걸린 종목 수
cnt = []
for t, g in G.groupby("t"):
    if t.month != 4:
        continue
    g = g.set_index("code")
    g = g[g["mcap"].rank(ascending=False) <= 200]
    g = g[~g.index.map(lambda c_: sec.get(c_, "분류 없음")).isin(["금융"])]
    cnt.append((t.year, int((g["fy"] > 0.20).sum()), int((g["fy"] > 0).sum())))
p("  FCF 수익률 20% 초과(시총 상위 200·금융 제외) / FCF > 0 종목 수: " + ", ".join(f"{a} {b}/{c}" for a, b, c in cnt))
hit = []
for t, w in WKB.items():
    g = G[(G.t == t)].set_index("code")
    hit += [(t.year, c, nmK.get(c, c), g.loc[c, "fy"]) for c in w.index if c in g.index and g.loc[c, "fy"] > 0.20]
p(f"  기본 선택 중 상한에 걸리는 종목·연 {len(hit)}건(예): " + ", ".join(f"{a} {n} {f_:.0%}" for a, c, n, f_ in hit[:14]))
p("\n  주변값")
for nm, P in [("상한 15%", dict(fy_cap=0.15)), ("상한 25%", dict(fy_cap=0.25)), ("상한 30%", dict(fy_cap=0.30)),
              ("상한 20% + 20종목", dict(fy_cap=0.20, n=20, hold_keep=40)), ("상한 20% + ROE ≥ 70", dict(fy_cap=0.20, roe=70)),
              ("상한 20% + 시총 상위 100", dict(fy_cap=0.20, top=100)), ("상한 20% + 비용 2배", dict(fy_cap=0.20))]:
    W_, _ = M.kr_pick(G, sec, P)
    bt, m0 = L.run(KR, W_, cost=0.005 if "비용" in nm else None)
    kmet(nm, bt["ret"], m0)
p("\n  교체 달 운(2016-01 이후)")
o = []
for mth in (4, 5, 6, 7, 10):
    W_, _ = M.kr_pick(G, sec, {**PK, "months": (mth,)})
    r = L.run(KR, W_)[0]["ret"]
    o.append(f"{mth}월 {stat(r[r.index >= pd.Timestamp('2016-01-01')]):.1%}")
p(f"  상한 20%: " + ", ".join(o) + f" (코스피 {stat(bi['2016-01-01':KR['end']]):.1%})")
R1 = pd.read_csv(M.RES / "1_random_kr.csv")
c0 = stat(rK)
s0 = rK.mean() / rK.std() * np.sqrt(252)
p(f"  무작위 15종목 대조(보완 1 분포): 상한 20% {c0:.1%} vs 중앙 {R1['CAGR'].median():.1%} → CAGR 백분위 {(R1['CAGR'] < c0).mean():.0%}, 샤프 백분위 {(R1['샤프'] < s0).mean():.0%}")
fac = L2.kr_factors(KR)
for nm, r in [("상한 20%", rK), ("반반", rKC), ("기본", rKB)]:
    p(f"  {nm} 한국 요인 분해: " + L2.fstr(L2.freg(r, fac, L2.KR_COLS), L2.KR_COLS))
for nm, W in [("상한 20%", WK), ("반반", WKC)]:
    topk, rx = kr_top5(W)
    p(f"  {nm} 상위 5% 종목·연({len(topk)}건: " + ", ".join(f"{a.year} {nmK.get(b, b)} {c:+.0%}" for a, b, c in topk.sort_values('r', ascending=False).values) + ") 제거: " + A.fmt_row(A.metrics(rx, KR["rf_d"], bi)))
for nm, a, b in [("2018", "2018-01-02", "2018-12-28"), ("2020 코로나", "2020-01-20", "2020-03-19"), ("2022", "2022-01-03", "2022-09-30"), ("2024-07~08", "2024-07-11", "2024-08-05")]:
    f = lambda x: (1 + x[a:b]).prod() - 1  # noqa: E731
    p(f"  하락 구간 {nm}: 상한 20% {f(rK):+.1%}, 반반 {f(rKC):+.1%}, 기본 {f(rKB):+.1%}, 코스피 {f(bi):+.1%}")
roll = ((1 + rK).rolling(756).apply(np.prod, raw=True) - (1 + bi.reindex(rK.index).fillna(0)).rolling(756).apply(np.prod, raw=True)).dropna()
p(f"  상한 20% 36개월 이동 누적 수익 − 코스피 > 0 인 날 비율 {(roll > 0).mean():.0%}")
for nm, W in [("상한 20%", WK)]:
    v = pd.Series([sec.get(c, "분류 없음") for w in W.values() for c in w.index]).value_counts(normalize=True)
    p(f"  {nm} 선택 업종 비중(현재 분류): " + ", ".join(f"{a} {b:.0%}" for a, b in v.head(8).items()))
p("  상한 20% 최근(2026-04) 선택: " + ", ".join(nmK.get(c, c) for c in WK[max(WK)].index))
recK.to_csv(M.RES / "3_kr_final_picks.csv", index=False, encoding="utf-8-sig")

# 시험한 변형 수
S1 = pd.read_csv(M.RES / "1_rev1_summary.csv")
S2 = pd.read_csv(M.RES / "2_rev2_summary.csv")
for mk in ["미국", "한국"]:
    x = pd.concat([S1[(S1.시장 == mk) & (S1.구간 == "전체")], S2[(S2.시장 == mk)]])["CAGR"]
    p(f"  {mk} 보완 1·2에서 시험한 변형 {len(x)}개 CAGR: 최소 {x.min():.1%}, 중앙 {x.median():.1%}, 최대 {x.max():.1%}")

# ======================= 연도별·차트
rsp = A.adj("RSP").pct_change().dropna()[rF.index[0]:]
YU = A.yearly({"최종 30종목": rF, "집중판 ROE≥70 15": r15, "기본 15": rB, "SPY": sp_, "RSP": rsp})
YK = A.yearly({"최종 상한 20%": rK, "반반": rKC, "기본": rKB, "코스피": bi[rK.index[0]:]})
YU.to_csv(M.RES / "3_yearly_us.csv", encoding="utf-8-sig")
YK.to_csv(M.RES / "3_yearly_kr.csv", encoding="utf-8-sig")
p("\n연도별 미국:\n" + YU.apply(lambda c: c.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")).to_string())
p("\n연도별 한국:\n" + YK.apply(lambda c: c.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")).to_string())


def cum(ax, d, title):
    for k, v in d.items():
        ax.plot((1 + v.fillna(0)).cumprod(), label=k, color="k" if k in ("SPY", "코스피") else None, lw=1.2)
    ax.set_yscale("log"); ax.legend(fontsize=8); ax.set_title(title); ax.grid(alpha=0.3)


fig, ax = plt.subplots(figsize=(11, 5))
cum(ax, {"FCF 수익률 30종목(최종)": rF, "ROE ≥ 70 15종목(집중판)": r15, "FCF 수익률 15종목(기본)": rB, "RSP 동일가중": rsp, "SPY": sp_},
    "미국 그린버그식 FCF 가치주 누적 수익(로그, 비용 뒤, 시총 고친 패널)")
plt.tight_layout(); plt.savefig(M.CH / "1_us_cum.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(11, 5))
cum(ax, {"FCF 수익률 상한 20%(최종)": rK, "FCF·ROE 반반": rKC, "FCF 수익률 15종목(기본)": rKB, "코스피": bi[rK.index[0]:]},
    "한국 그린버그식 FCF 가치주 15종목 누적 수익(로그, 비용 뒤)")
plt.tight_layout(); plt.savefig(M.CH / "2_kr_cum.png", dpi=150); plt.close()
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, mk, fn in zip(axs, ["미국", "한국"], ["1_ls_us_p_fcf_yield.csv", "1_ls_kr_fy.csv"]):
    ls = pd.read_csv(M.RES / fn, index_col=0, parse_dates=True)
    ax.plot((1 + ls["hi"].fillna(0)).cumprod(), label="FCF 수익률 상위 30%")
    ax.plot((1 + ls["lo"].fillna(0)).cumprod(), label="FCF 수익률 하위 30%")
    ax.set_title(("미국 S&P500 시총 상위 절반" if mk == "미국" else "한국 시총 상위 200") + "(금융 제외) — FCF 수익률 상·하위(비용 전)", fontsize=9)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(M.CH / "3_fcf_long_short.png", dpi=150); plt.close()
mon = pd.read_csv(M.RES / "2_month_luck.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, mk, col in zip(axs, ["미국", "한국"], ["CAGR_2013부터", "CAGR_2016부터"]):
    x = mon[mon.시장 == mk].pivot(index="달", columns="설정", values=col) * 100
    x.plot.bar(ax=ax)
    ax.axhline((stat(spr["2013-01-01":]) if mk == "미국" else stat(bi["2016-01-01":KR["end"]])) * 100, color="k", lw=1, ls="--")
    ax.set_title(f"{mk}: 연 1회 교체 달별 CAGR(%) — 점선은 지수", fontsize=9); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(M.CH / "4_month_luck.png", dpi=150); plt.close()
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, fn, real, t_ in [(axs[0], "2_random_us_n30.csv", stat(rF), "미국 최종 30종목 vs 무작위 30종목"),
                         (axs[1], "1_random_us.csv", stat(rB), "미국 기본 15종목 vs 무작위 15종목"),
                         (axs[2], "1_random_kr.csv", stat(rK), "한국 상한 20% vs 무작위 15종목")]:
    d = pd.read_csv(M.RES / fn)["CAGR"] * 100
    ax.hist(d, bins=30, color="#aaa"); ax.axvline(real * 100, color="r", lw=2); ax.set_title(t_, fontsize=9); ax.set_xlabel("CAGR %")
plt.tight_layout(); plt.savefig(M.CH / "5_random_hist.png", dpi=150); plt.close()
fig, axs = plt.subplots(2, 1, figsize=(11, 7))
(YU[["최종 30종목", "SPY"]] * 100).plot.bar(ax=axs[0]); axs[0].set_title("미국 최종 30종목 vs SPY 연도별(%)"); axs[0].grid(alpha=0.3, axis="y")
(YK[["최종 상한 20%", "코스피"]] * 100).plot.bar(ax=axs[1]); axs[1].set_title("한국 상한 20% vs 코스피 연도별(%)"); axs[1].grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(M.CH / "6_yearly.png", dpi=150); plt.close()

pd.DataFrame(ROWS).to_csv(M.RES / "3_rev3_summary.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(rF=rF, r15=r15, rB=rB, rK=rK, rKC=rKC, rKB=rKB), M.WORK / "ret3.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("3_rev3_console.txt")
M.touch_queue("보완 3까지")
M.log("보완 3·최종 완료 → results/3_rev3_console.txt, charts/1~6")
