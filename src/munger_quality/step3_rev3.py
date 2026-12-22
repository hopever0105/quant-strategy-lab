# -*- coding: utf-8 -*-
"""보완 3 + 최종.

최종 설정: 미국 = 결합 점수(3년 평균 ROIC + 이익수익률) 15종목 3월 말 연 1회(장기 보유 버퍼 30), 한국 = 기본(3년 평균 ROIC, 조건, 15종목, 4월 말).
  3-1 상위 5% 종목·연 제거(소수 대박 의존)
  3-2 하락 구간 성과(2018-10~12, 2020-02-19~03-23, 2022 전체, 한국 2018·2022·2024-07~08)
  3-3 한국 요인 분해(시장·규모·가치·모멘텀), 한국 1년 ROIC 버전도
  3-4 한국 결합 점수 선택의 업종 구성(보완 2 해석 확인)
  3-5 36개월 이동 초과수익(지수 대비)이 플러스인 비율
  3-6 연도별 표·차트
결과: results/3_rev3_console.txt, 3_rev3_summary.csv, 3_yearly_*.csv, charts/1~6
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_lib as M  # noqa: E402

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
S = M.us_panel().copy()
S["combo"] = ((S["p_roic3"] + S["p_ey"]) / 2).where(S["roic3"] > 0)
S["p_combo"] = S.groupby("t0")["combo"].rank(pct=True) * 100
G = pd.read_pickle(M.WORK / "kr_G.pkl").copy()
for q in ("roic3", "roic", "ey"):
    G["r_" + q] = G.groupby("t")[q].rank(pct=True)
G["combo"] = ((G["r_roic3"] + G["r_ey"]) / 2).where(G["roic3"] > 0)
bi = KR["bench"]
ROWS = []


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1


# ======================= 미국 최종
p("[미국 최종: 결합 점수 15종목]")
bkC = M.us_books(S, dict(q="p_combo", ey=0))
rC, recC = A.follow(bkC, "멍거", "filed")
bkB = M.us_books(S)
rB, _ = A.follow(bkB, "멍거", "filed")
sp_ = spr[rC.index[0]:]
m = A.metrics(rC, rf, sp_)
m.update(A.ff_alpha(rC, ff))
p("  " + A.fmt_row(m))
# 상위 5% 종목·연 제거
keys = sorted(bkC)
pairs = []
for i, k in enumerate(keys):
    f = pd.Timestamp(bkC[k][0])
    t1 = pd.Timestamp(bkC[keys[i + 1]][0]) if i + 1 < len(keys) else spy.index[-1]
    for t in bkC[k][1]["멍거"].index:
        s = A.adj(t)
        if s is None or len(s[:f]) == 0:
            continue
        pairs.append((k, t, s[:t1].iloc[-1] / s[:f].iloc[-1] - 1))
PP = pd.DataFrame(pairs, columns=["k", "t", "r"])
top = PP.nlargest(max(1, int(len(PP) * 0.05)), "r")
bkx = {k: (f, {"멍거": b["멍거"].drop([t for t in b["멍거"].index if t in set(top.loc[top.k == k, "t"])])}, None) for k, (f, b, h) in bkC.items()}
rx, _ = A.follow(bkx, "멍거", "filed")
mx = A.metrics(rx, rf, sp_)
mx.update(A.ff_alpha(rx, ff))
p(f"  상위 5% 종목·연({len(top)}건, 연 수익 {top['r'].min():+.0%} 이상: " + ", ".join(f"{a.year} {b} {c:+.0%}" for a, b, c in top.values[:12]) + ") 제거: " + A.fmt_row(mx))
# 하락 구간
EP = [("2018-10~12", "2018-10-01", "2018-12-24"), ("2020 코로나", "2020-02-19", "2020-03-23"), ("2022", "2022-01-03", "2022-10-12"), ("2025-02~04", "2025-02-19", "2025-04-08")]
for nm, a, b in EP:
    f = lambda x: (1 + x[a:b]).prod() - 1  # noqa: E731
    p(f"  하락 구간 {nm}: 결합 {f(rC):+.1%}, 기본 {f(rB):+.1%}, SPY {f(sp_):+.1%}")
roll = ((1 + rC).rolling(756).apply(np.prod, raw=True) - (1 + sp_.reindex(rC.index).fillna(0)).rolling(756).apply(np.prod, raw=True)).dropna()
p(f"  36개월 이동 누적 수익 − SPY > 0 인 날 비율 {(roll > 0).mean():.0%}")
pk = pd.concat([v[2].assign(t0=k) for k, v in bkC.items() if v[2] is not None])
pk.to_csv(M.RES / "3_us_combo_picks.csv", encoding="utf-8-sig")
p("  최근 선택: " + ", ".join(pk[pk.t0 == pk.t0.max()].index))
p("  업종 비중: " + ", ".join(f"{a} {b:.0%}" for a, b in pk["sector"].value_counts(normalize=True).head(7).items()))

# ======================= 한국 최종
p("\n[한국 최종: 기본(3년 평균 ROIC 15종목, 4월 말)]")
WK, recK = M.kr_pick(G)
btK, m0 = L.run(KR, WK)
rK = btK["ret"]
W1, _ = M.kr_pick(G, dict(q="roic"))
r1 = L.run(KR, W1)[0]["ret"]
WKC, _ = M.kr_pick(G, dict(q="combo", ey=0))
rKC = L.run(KR, WKC)[0]["ret"]
fac = L2.kr_factors(KR)
for nm, r in [("기본", rK), ("1년 ROIC", r1), ("결합 점수", rKC)]:
    p(f"  {nm} 한국 요인 분해: " + L2.fstr(L2.freg(r, fac, L2.KR_COLS), L2.KR_COLS))
pairs = []
ts = sorted(WK)
for i, t in enumerate(ts):
    t1 = ts[i + 1] if i + 1 < len(ts) else KR["end"]
    for c in WK[t].index:
        s = KR["cf"][c]
        pairs.append((t, c, s[:t1].iloc[-1] / s[:t].iloc[-1] - 1))
PK = pd.DataFrame(pairs, columns=["t", "code", "r"])
topk = PK.nlargest(max(1, int(len(PK) * 0.05)), "r")
Wx = {}
for t, w in WK.items():
    w2 = w.drop([c for c in w.index if c in set(topk.loc[topk.t == t, "code"])])
    Wx[t] = w2 / w2.sum() if len(w2) else w2
rKx = L.run(KR, Wx)[0]["ret"]
p(f"  기본 상위 5% 종목·연({len(topk)}건: " + ", ".join(f"{a.year} {b} {c:+.0%}" for a, b, c in topk.values) + ") 제거: " + A.fmt_row(A.metrics(rKx, KR["rf_d"], bi)))
for nm, a, b in [("2018", "2018-01-02", "2018-12-28"), ("2020 코로나", "2020-01-20", "2020-03-19"), ("2022", "2022-01-03", "2022-09-30"), ("2024-07~08", "2024-07-11", "2024-08-05")]:
    f = lambda x: (1 + x[a:b]).prod() - 1  # noqa: E731
    p(f"  하락 구간 {nm}: 기본 {f(rK):+.1%}, 코스피 {f(bi):+.1%}")
sys.path.insert(0, str(A.STRAT / "oneil_canslim"))
import cs_data as F  # noqa: E402
sec = pd.read_sql("SELECT CMP_CD, SEC_NM_KOR, 기준일 FROM kor_sector", F._con()).sort_values("기준일").drop_duplicates("CMP_CD", keep="last").set_index("CMP_CD")["SEC_NM_KOR"]
for nm, W in [("기본", WK), ("결합 점수", WKC)]:
    v = pd.Series([sec.get(c, "분류 없음") for w in W.values() for c in w.index]).value_counts(normalize=True)
    p(f"  {nm} 선택 업종 비중: " + ", ".join(f"{a} {b:.0%}" for a, b in v.items()))
nmK = pd.read_sql("SELECT DISTINCT CMP_CD, CMP_KOR FROM kor_sector", F._con()).drop_duplicates("CMP_CD").set_index("CMP_CD")["CMP_KOR"]
p("  결합 점수 2025-04 선택: " + ", ".join(f"{c} {nmK.get(c, '')}" for c in WKC[max(WKC)].index))
p("  기본 2026-04 선택: " + ", ".join(f"{c} {nmK.get(c, '')}" for c in WK[max(WK)].index))

# ======================= 연도별·차트
rsp = A.adj("RSP").pct_change().dropna()[rC.index[0]:]
YU = A.yearly({"미국 기본": rB, "미국 결합 점수(최종)": rC, "SPY": sp_, "RSP": rsp})
YK = A.yearly({"한국 기본(최종)": rK, "한국 1년 ROIC": r1, "한국 결합 점수": rKC, "코스피": bi[rK.index[0]:]})
YU.to_csv(M.RES / "3_yearly_us.csv", encoding="utf-8-sig")
YK.to_csv(M.RES / "3_yearly_kr.csv", encoding="utf-8-sig")
p("\n연도별 미국:\n" + YU.apply(lambda c: c.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")).to_string())
p("\n연도별 한국:\n" + YK.apply(lambda c: c.map(lambda v: f"{v:+.1%}" if pd.notna(v) else "")).to_string())


def cum(ax, d, title):
    for k, v in d.items():
        ax.plot((1 + v.fillna(0)).cumprod(), label=k, color="k" if k in ("SPY", "코스피") else None, lw=1.2)
    ax.set_yscale("log"); ax.legend(fontsize=8); ax.set_title(title); ax.grid(alpha=0.3)


fig, ax = plt.subplots(figsize=(11, 5))
cum(ax, {"기본(ROIC 3년 + 조건)": rB, "결합 점수(ROIC + 이익수익률)": rC, "RSP 동일가중": rsp, "SPY": sp_}, "미국 멍거식 우량주 15종목 누적 수익(로그, 비용 뒤)")
plt.tight_layout(); plt.savefig(M.CH / "1_us_cum.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(11, 5))
cum(ax, {"기본(ROIC 3년)": rK, "1년 ROIC": r1, "결합 점수": rKC, "코스피": bi[rK.index[0]:]}, "한국 멍거식 우량주 15종목 누적 수익(로그, 비용 뒤)")
plt.tight_layout(); plt.savefig(M.CH / "2_kr_cum.png", dpi=150); plt.close()
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, mk in zip(axs, ["us", "kr"]):
    ls = pd.read_csv(M.RES / f"1_ls_{mk}_{'p_roic3' if mk == 'us' else 'roic3'}.csv", index_col=0, parse_dates=True)
    ax.plot((1 + ls["hi"].fillna(0)).cumprod(), label="ROIC 상위 30%")
    ax.plot((1 + ls["lo"].fillna(0)).cumprod(), label="ROIC 하위 30%")
    ax.set_title(("미국 S&P500 시총 상위 절반" if mk == "us" else "한국 시총 상위 200") + " — 3년 평균 ROIC 상·하위(비용 전)", fontsize=9)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(M.CH / "3_roic_long_short.png", dpi=150); plt.close()
mon = pd.read_csv(M.RES / "2_month_luck.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, mk in zip(axs, ["미국", "한국"]):
    x = mon[mon.시장 == mk].pivot(index="달", columns="규칙", values="CAGR") * 100
    x.plot.bar(ax=ax)
    ax.axhline((stat(sp_) if mk == "미국" else stat(bi[rK.index[0]:])) * 100, color="k", lw=1, ls="--", label="지수")
    ax.set_title(f"{mk}: 연 1회 교체 달별 CAGR(%)", fontsize=9); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(M.CH / "4_month_luck.png", dpi=150); plt.close()
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, fn, real, t_ in [(axs[0], "2_random_us.csv", stat(rC), "미국 결합 점수 vs 무작위 15종목"), (axs[1], "1_random_kr.csv", stat(rK), "한국 기본 vs 무작위 15종목")]:
    d = pd.read_csv(M.RES / fn)["CAGR"] * 100
    ax.hist(d, bins=30, color="#aaa"); ax.axvline(real * 100, color="r", lw=2); ax.set_title(t_, fontsize=9); ax.set_xlabel("CAGR %")
plt.tight_layout(); plt.savefig(M.CH / "5_random_hist.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(11, 4))
(YU[["미국 결합 점수(최종)", "SPY"]] * 100).plot.bar(ax=ax)
ax.set_title("미국 결합 점수 vs SPY 연도별(%)"); ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(M.CH / "6_us_yearly.png", dpi=150); plt.close()

pd.DataFrame(ROWS).to_csv(M.RES / "3_rev3_summary.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(dict(rC=rC, rB=rB, rK=rK, r1=r1, rKC=rKC), M.WORK / "ret3.pkl")
p(f"\n소요 {time.time() - t0_:.0f}s")
p.save("3_rev3_console.txt")
M.touch_queue("보완 3까지")
M.log("보완 3·최종 완료 → results/3_rev3_console.txt, charts/1~6")
