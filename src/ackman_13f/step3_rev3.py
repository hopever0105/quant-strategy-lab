# -*- coding: utf-8 -*-
"""보완 3 + 최종 — 보완 2에서 좋아 보인 '업종 제외'가 결과를 보고 고른 것이라 그 의심부터 확인.

(나) B3 미국 업종 제외 프로필
  3-1 업종 하나씩만 빼기 / 하나씩만 다시 넣기 → 어느 업종 제외가 성과를 만들었나
  3-2 공정한 무작위 대조: 같은 업종 제외 + 시총 상위 절반에서 무작위 10종목(300번)
  3-3 조건 주변값(FCF 이익률·ROE 50/70), 비용 2배, 2025 제외, 6요인 분해, 연도별, 상위 5% 종목·분기 제거
(다) C 한국 연 1회 + 업종 제외
  3-4 업종 하나씩 다시 넣기, 공정한 무작위 대조(같은 업종 제외 + 시총 상위 200), 시총 상위 150·250, 15종목, 비용 2배,
      한국 요인(시장·규모·가치·모멘텀) 분해, 연도별, 상위 5% 종목·연 제거
(가) 13F 최종: A1(기본)·A3·A5 연도별, 6요인 노출
차트: charts/1~7
결과: results/3_rev3_console.txt, 3_rev3_summary.csv, 3_yearly_*.csv, 3_random_*.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ack_lib as A  # noqa: E402
plt = A.plt

t_start = time.time()
p = A.Out()
A.touch_queue("보완 3 실행 중")
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()
spr = spy.pct_change().dropna()
S = A.sp_panel()
rng = np.random.default_rng(20261125)
ROWS = []
EXS = {"에너지", "소재", "금융", "유틸리티", "부동산"}
SEGB = (("전체", None, None), ("앞 ~2018", None, "2018-12-31"), ("뒤 2019~", "2019-01-01", None), ("2025 제외", "x", None))


def stat(x):
    return (1 + x).prod() ** (252 / len(x)) - 1, x.mean() / x.std() * np.sqrt(252)


def rowm(group, name, r, rec=None, show=True):
    out = []
    for sg, a, b in SEGB:
        x = r[r.index.year != 2025] if a == "x" else r[a:b]
        m = A.metrics(x, rf, spr)
        if not m:
            continue
        m.update(A.ff_alpha(x, ff))
        if rec is not None and sg == "전체":
            m["회전율"] = rec["turnover"].sum() / (len(r) / 252) / 2
            m["거래 수"] = rec["trades"].sum()
        ROWS.append(dict(묶음=group, 전략=name, 구간=sg, **m))
        out.append((sg, m))
    if show:
        p(f"  {name}")
        for sg, m in out:
            p(f"    {sg:10s} " + A.fmt_row(m))
    return out


def B3(ex=EXS, P=None):
    bk = A.prof_us_books(S, P, extra_mask=lambda g: ~g["sector"].isin(ex))
    r, rec = A.follow(bk, "프로필", "filed")
    return r, rec, bk


# ======================= (나) 미국
p("[(나) B3 미국 업종 제외 프로필 — 보완 3]")
rB3, recB3, bkB3 = B3()
rowm("미국", "B3 최종(업종 5개 제외, 10종목)", rB3, recB3)
rB, recB = A.follow(A.prof_us_books(S), "프로필", "filed")
p("\n  업종 하나씩만 빼기(나머지는 그대로 둠) / 하나씩만 다시 넣기(나머지 4개는 제외):")
LO = []
for s in sorted(EXS):
    r1, _, _ = B3({s})
    r2, _, _ = B3(EXS - {s})
    a1, a2 = stat(r1)[0], stat(r2)[0]
    LO.append(dict(업종=s, 이것만빼기=a1, 이것만다시넣기=a2))
    p(f"    {s:6s}: 이것만 빼기 {a1:.1%} (기본 {stat(rB)[0]:.1%}) / 이것만 다시 넣기 {a2:.1%} (최종 {stat(rB3)[0]:.1%})")
pd.DataFrame(LO).to_csv(A.RES / "3_sector_leave_us.csv", index=False, encoding="utf-8-sig")
# 기본 프로필 선택에서 업종별 기여
pk = pd.concat([v[2].assign(t0=k) for k, v in A.prof_us_books(S).items() if v[2] is not None])
p("  기본 프로필 선택의 업종 비중: " + ", ".join(f"{k} {v:.0%}" for k, v in pk["sector"].value_counts(normalize=True).items()))

p("\n  공정한 무작위 대조: 같은 업종 제외 + 시총 상위 절반, 무작위 10종목, 분기 교체, 300번")
poolx = {t: g.loc[(g["pr_mcap"] >= 50) & ~g["sector"].isin(EXS), "yf"].dropna().tolist() for t, g in S.groupby("t0")}
sims = []
for k in range(300):
    bkr = {t0: (f, {"R": pd.Series(1.0, index=list(rng.choice(poolx[t0], size=10, replace=False)))}, None) for t0, (f, b, h) in bkB3.items()}
    rr, _ = A.follow(bkr, "R", "filed")
    sims.append(stat(rr))
c = np.array([s[0] for s in sims])
sh = np.array([s[1] for s in sims])
pd.DataFrame(dict(CAGR=c, 샤프=sh)).to_csv(A.RES / "3_random_us_sector.csv", index=False, encoding="utf-8-sig")
real = stat(rB3)
p(f"    B3 CAGR {real[0]:.1%} vs 무작위 중앙 {np.median(c):.1%} (백분위 {(c < real[0]).mean():.0%}), 샤프 {real[1]:.2f} vs {np.median(sh):.2f} (백분위 {(sh < real[1]).mean():.0%})")
RND_US = c

p("\n  주변값·비용:")
for nm, P in [("FCF 이익률·ROE 50", dict(fcfm=50, roe=40)), ("FCF 이익률·ROE 70", dict(fcfm=70, roe=60)),
              ("FCF 수익률 조건 없음", dict(fy=0)), ("부채 조건 없음", dict(de=100)), ("20종목", dict(n=20)), ("버퍼 20", dict(buffer=20))]:
    r, rec, _ = B3(EXS, P)
    rowm("미국", "B3 " + nm, r, rec, show=False)
    m = A.metrics(r, rf, spr)
    m.update(A.ff_alpha(r, ff))
    p(f"    B3 {nm:14s} " + A.fmt_row(m))
r, rec = A.follow(bkB3, "프로필", "filed", cost=0.002)
m = A.metrics(r, rf, spr)
m.update(A.ff_alpha(r, ff))
p(f"    B3 비용 2배       " + A.fmt_row(m))
m6 = A.ff_alpha(rB3, ff)
p("  B3 6요인 노출: " + ", ".join(f"{c_} {m6['β' + c_]:+.2f}(t {m6['t' + c_]:+.1f})" for c_ in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))

# 상위 5% 종목·분기 제거
def top_pairs(bk, frac=0.05):
    keys = sorted(bk)
    pairs = []
    for i, k in enumerate(keys):
        f = pd.Timestamp(bk[k][0])
        t1 = pd.Timestamp(bk[keys[i + 1]][0]) if i + 1 < len(keys) else spy.index[-1]
        for t in bk[k][1]["프로필"].index:
            s = A.adj(t)
            if s is None or len(s[:f]) == 0:
                continue
            pairs.append((k, t, s[:t1].iloc[-1] / s[:f].iloc[-1] - 1))
    P_ = pd.DataFrame(pairs, columns=["k", "t", "r"])
    return P_.nlargest(max(1, int(len(P_) * frac)), "r"), P_


topP, allP = top_pairs(bkB3)
bkx = {}
for k, (f, b, h) in bkB3.items():
    drop = set(topP.loc[topP.k == k, "t"])
    bkx[k] = (f, {"프로필": b["프로필"].drop([t for t in b["프로필"].index if t in drop])}, None)
r, rec = A.follow(bkx, "프로필", "filed")
m = A.metrics(r, rf, spr)
m.update(A.ff_alpha(r, ff))
p(f"  B3 상위 5% 종목·분기({len(topP)}건, 분기 수익 {topP['r'].min():+.0%} 이상) 제거: " + A.fmt_row(m))

# ======================= (다) 한국
p("\n[(다) C 한국 연 1회 + 업종 제외 — 보완 3]")
L, KR = A.kr_ctx()
import cs_lib2 as L2  # noqa: E402
sys.path.insert(0, str(A.STRAT / "oneil_canslim"))
import cs_data as F  # noqa: E402
sec = pd.read_sql("SELECT CMP_CD, SEC_NM_KOR, 기준일 FROM kor_sector", F._con())
sec = sec.sort_values("기준일").drop_duplicates("CMP_CD", keep="last").set_index("CMP_CD")["SEC_NM_KOR"]
G = pd.read_pickle(A.WORK / "kr_G.pkl")
G["sec"] = G["code"].map(sec)
EXK = {"금융", "에너지", "소재", "유틸리티"}
bi = KR["bench"]
SEGK = (("전체", None, None), ("앞 ~2020", None, "2020-12-31"), ("뒤 2021~", "2021-01-01", None), ("2025 제외", "x", None))
fac = L2.kr_factors(KR)


def krun(GG, P=None, cost=None, name=None, show=True, Wover=None):
    P = {**dict(months=(4,)), **(P or {})}
    if Wover is None:
        W, rec = A.kr_pick(GG, P)
    else:
        W, rec = Wover, None
    bt, m0 = L.run(KR, W, cost=cost)
    r = bt["ret"]
    if name:
        for sg, a, b in SEGK:
            x = r[r.index.year != 2025] if a == "x" else r[a:b]
            m = A.metrics(x, KR["rf_d"], bi)
            m2 = L.E.metrics(x, KR["rf_d"], bi)
            m["CAPM알파"], m["CAPMt"] = m2.get("알파(연)"), m2.get("알파 t")
            if sg == "전체":
                m["회전율"], m["거래 수"] = m0.get("연 회전율(편도)"), m0.get("거래 수")
            ROWS.append(dict(묶음="한국", 전략=name, 구간=sg, **m))
            if show:
                p(f"    {name} {sg:8s} " + A.fmt_row(m))
    return r, W, rec


GX = G[~G["sec"].isin(EXK)]
rC, WC, recC = krun(GX, name="C 최종(연 1회 + 업종 제외)")
rC0, WC0, _ = krun(G, name="C 연 1회(업종 제외 없음)", show=False)
p("  업종 하나씩만 다시 넣기:")
for s in sorted(EXK):
    r, _, _ = krun(G[~G["sec"].isin(EXK - {s})])
    p(f"    {s:5s} 다시 넣기 {stat(r)[0]:.1%} (최종 {stat(rC)[0]:.1%}, 제외 없음 {stat(rC0)[0]:.1%})")
    r, _, _ = krun(G[G["sec"] != s])
    p(f"    {s:5s} 이것만 빼기 {stat(r)[0]:.1%}")
p("  제외 없음 선택의 업종 비중: " + ", ".join(f"{k} {v:.0%}" for k, v in pd.Series([sec.get(c_, '분류 없음') for w in WC0.values() for c_ in w.index]).value_counts(normalize=True).items()))
p("  공정한 무작위 대조: 같은 업종 제외 + 시총 상위 200 중 10종목, 4월 교체, 300번")
tops = {t: g.set_index("code")["mcap"].nlargest(200) for t, g in G.groupby("t") if t.month == 4}
sims = []
for k in range(300):
    W = {}
    for t, v in tops.items():
        cand = [c_ for c_ in v.index if sec.get(c_) not in EXK]
        W[t] = pd.Series(0.1, index=list(rng.choice(cand, size=10, replace=False)))
    bt = L.E.backtest(KR["r"], KR["rf_d"], W, cost=KR["cost"], end=KR["end"])
    sims.append(stat(bt["ret"]))
ck = np.array([s[0] for s in sims])
shk = np.array([s[1] for s in sims])
pd.DataFrame(dict(CAGR=ck, 샤프=shk)).to_csv(A.RES / "3_random_kr_sector.csv", index=False, encoding="utf-8-sig")
real = stat(rC)
p(f"    C 최종 CAGR {real[0]:.1%} vs 무작위 중앙 {np.median(ck):.1%} (백분위 {(ck < real[0]).mean():.0%}), 샤프 백분위 {(shk < real[1]).mean():.0%}")
p("  주변값·비용:")
for nm, P, cost in [("시총 상위 150", dict(top=150), None), ("시총 상위 250", dict(top=250), None), ("15종목", dict(n=15), None),
                    ("FCF 이익률·ROE 50", dict(fcfm=50, roe=40), None), ("FCF 이익률·ROE 70", dict(fcfm=70, roe=60), None),
                    ("비용 2배", {}, 0.005), ("분기 교체", dict(months=(1, 4, 7, 10)), None), ("5월 말 교체", dict(months=(5,)), None)]:
    r, _, _ = krun(GX, P, cost, name="C " + nm, show=False)
    m = A.metrics(r, KR["rf_d"], bi)
    p(f"    C {nm:14s} " + A.fmt_row(m))
fr = L2.freg(rC, fac, L2.KR_COLS)
p("  C 최종 한국 요인 분해: " + L2.fstr(fr, L2.KR_COLS))
fr0 = L2.freg(rC0, fac, L2.KR_COLS)
p("  C 업종 제외 없음 요인 분해: " + L2.fstr(fr0, L2.KR_COLS))
# 상위 5% 종목·연 제거
pairs = []
ts = sorted(WC)
for i, t in enumerate(ts):
    t1 = ts[i + 1] if i + 1 < len(ts) else KR["end"]
    for c_ in WC[t].index:
        s = KR["cf"][c_]
        pairs.append((t, c_, s[:t1].iloc[-1] / s[:t].iloc[-1] - 1))
PP = pd.DataFrame(pairs, columns=["t", "code", "r"])
topk = PP.nlargest(max(1, int(len(PP) * 0.05)), "r")
Wx = {t: (lambda w: w / w.sum() * min(1.0, w.sum()) if len(w) else w)(WC[t].drop([c_ for c_ in WC[t].index if c_ in set(topk.loc[topk.t == t, "code"])])) for t in WC}
Wx = {t: (w / w.sum() if len(w) else w) for t, w in Wx.items()}
r, _, _ = krun(None, Wover=Wx)
p(f"  C 상위 5% 종목·연({len(topk)}건, 연 수익 {topk['r'].min():+.0%} 이상: " + ", ".join(f"{a.year} {b} {c_:+.0%}" for a, b, c_ in topk.values) + ") 제거: "
  + A.fmt_row(A.metrics(r, KR["rf_d"], bi)))
p("  최종 최근 선택(2026-04 말): " + ", ".join(WC[max(WC)].index))

# ======================= (가) 13F 최종
p("\n[(가) 13F 최종 — A1 기본 6요인 노출]")
T = A.holdings()
bk = A.books(T)
r1, _ = A.follow(bk, "A1 전체 복제(평가액 비중)", "filed")
r3, _ = A.follow(bk, "A3 상위 3", "filed")
r5, _ = A.follow(A.new_buy_books(T, 4), "신규", "filed")
for nm, r, a in [("A1 전체", r1, None), ("A1 주 구간", r1, "2015-08-14")]:
    m6 = A.ff_alpha(r[a:] if a else r, ff)
    p(f"  {nm}: 알파 {m6['FF6알파']:+.1%}(t {m6['FF6t']:+.2f}) / " + ", ".join(f"{c_} {m6['β' + c_]:+.2f}(t {m6['t' + c_]:+.1f})" for c_ in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))

# ======================= 연도별·차트
YU = A.yearly({"A1 13F 전체 복제": r1, "A3 13F 상위 3": r3, "A5 13F 신규 4분기": r5, "B 미국 프로필": rB, "B3 업종 제외 프로필": rB3, "SPY": spr[r1.index[0]:]})
YK = A.yearly({"C 연 1회": rC0, "C 최종(업종 제외)": rC, "코스피": bi[rC.index[0]:]})
YU.to_csv(A.RES / "3_yearly_us.csv", encoding="utf-8-sig")
YK.to_csv(A.RES / "3_yearly_kr.csv", encoding="utf-8-sig")
p("\n연도별 미국:\n" + YU.apply(lambda c_: c_.map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")).to_string())
p("\n연도별 한국:\n" + YK.apply(lambda c_: c_.map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")).to_string())
pd.DataFrame(ROWS).to_csv(A.RES / "3_rev3_summary.csv", index=False, encoding="utf-8-sig")


def cum(ax, d, title, log=True):
    for k, v in d.items():
        ax.plot((1 + v.fillna(0)).cumprod(), label=k, lw=1.2 if k not in ("SPY", "코스피") else 1.0,
                color="k" if k in ("SPY", "코스피") else None)
    if log:
        ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.set_title(title)
    ax.grid(alpha=0.3)


fig, ax = plt.subplots(figsize=(11, 5))
cum(ax, {"A1 전체 복제": r1, "A3 상위 3": r3, "A5 신규 편입 4분기": r5, "SPY": spr[r1.index[0]:]}, "Pershing Square 13F 공시일 따라 사기 누적 수익(로그, 비용 뒤)")
ax.axvspan(r1.index[0], pd.Timestamp("2015-08-14"), color="grey", alpha=0.12)
ax.text(r1.index[20], ax.get_ylim()[1] * 0.8, "시세 없는 종목을 SPY로 대신한 구간", fontsize=8)
plt.tight_layout(); plt.savefig(A.CH / "1_13f_cum.png", dpi=150); plt.close()

rec = pd.read_csv(A.RES / "0_book_records.csv")
x = rec[(rec.start == "공시일") & rec.book.str.startswith("A1")].copy()
x["year"] = pd.to_datetime(x["t0"]).dt.year
fig, ax = plt.subplots(figsize=(9, 3.5))
y_ = x.groupby("year")["spy_sub"].mean()
ax.bar(y_.index, y_.values * 100, color="#888")
ax.set_ylabel("%"); ax.set_title("시세 없는 종목(상장폐지·피인수) 비중 — SPY로 대체")
plt.tight_layout(); plt.savefig(A.CH / "2_missing_weight.png", dpi=150); plt.close()

TR = pd.read_csv(A.RES / "1_traits.csv")
lab = {"pr_mcap": "시총", "pr_fcf_margin": "FCF 이익률", "pr_roe": "ROE", "pr_debt_equity": "부채/자본", "pr_fcf_yield": "FCF 수익률",
       "pr_op_margin": "영업이익률", "pr_rev_g_ttm": "매출 성장", "pr_vol60": "60일 변동성", "pr_r12m": "12개월 수익",
       "pr_bm": "장부가/시총", "pr_gross_margin": "매출총이익률"}
med = TR[list(lab)].median().rename(lab)
fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(med.index, med.values - 50, left=50, color=["#c44" if v < 50 else "#47a" for v in med.values])
ax.axvline(50, color="k", lw=1); ax.set_xlim(0, 100)
ax.set_title("애크먼 13F 보유 종목의 특징 백분위 중앙값(그 분기 S&P500 안, 50 = 보통)")
plt.tight_layout(); plt.savefig(A.CH / "3_traits.png", dpi=150); plt.close()

rsp = A.adj("RSP").pct_change().dropna()
r2 = pd.read_pickle(A.WORK / "ret2.pkl")["lk"]
fig, ax = plt.subplots(figsize=(11, 5))
cum(ax, {"B 공개 철학 프로필": rB, "B3 업종 제외 프로필": rB3, "B2 닮은꼴": r2, "RSP 동일가중": rsp[rB.index[0]:], "SPY": spr[rB.index[0]:]}, "미국 '그 사람 없이' 프로필 누적 수익(로그, 비용 뒤)")
plt.tight_layout(); plt.savefig(A.CH / "4_us_profile_cum.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(11, 5))
cum(ax, {"C 연 1회": rC0, "C 최종(업종 제외)": rC, "코스피": bi[rC.index[0]:]}, "한국 프로필 누적 수익(로그, 비용 뒤)")
plt.tight_layout(); plt.savefig(A.CH / "5_kr_profile_cum.png", dpi=150); plt.close()

r13 = pd.read_csv(A.RES / "1_random_prof.csv")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, data, real_, t_ in [(axs[0], r13["CAGR"], stat(rB)[0], "미국 프로필 vs 무작위 10종목"),
                            (axs[1], RND_US, stat(rB3)[0], "업종 제외 프로필 vs 같은 업종 무작위"),
                            (axs[2], ck, stat(rC)[0], "한국 최종 vs 같은 업종 무작위")]:
    ax.hist(np.array(data) * 100, bins=30, color="#aaa")
    ax.axvline(real_ * 100, color="r", lw=2)
    ax.set_title(t_, fontsize=9); ax.set_xlabel("CAGR %")
plt.tight_layout(); plt.savefig(A.CH / "6_random_hist.png", dpi=150); plt.close()

C = pd.read_csv(A.RES / "1_contrib_13f.csv", index_col=0).iloc[:, 0].sort_values()
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(C.index, C.values * 100, color=["#c44" if v < 0 else "#47a" for v in C.values])
ax.set_title("13F 전체 복제 주 구간(2015-08~) 종목별 기여(%p, 근사)")
plt.tight_layout(); plt.savefig(A.CH / "7_contrib.png", dpi=150); plt.close()

pd.to_pickle(dict(rB3=rB3, rC=rC, rC0=rC0, rB=rB), A.WORK / "ret3.pkl")
p(f"\n소요 {time.time() - t_start:.0f}s")
p.save("3_rev3_console.txt")
A.touch_queue("보완 3까지")
A.log("보완 3·최종 완료 → results/3_rev3_console.txt, charts/1~7")
