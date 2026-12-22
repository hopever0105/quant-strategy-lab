# -*- coding: utf-8 -*-
"""
보완 3 + 최종 (보완 2 결과를 보고 고친 것 전부)
최종 칸은 결과를 보기 전에(2026-11-25 03:36) 이렇게 정함 — 원본 '처음 설정'에 보완 1·2에서 고친 것만 반영:
  (가) 오토인코더 시드 5개 거리 평균 · 업종(KRX, 상장폐지 포함)+공적분 · 형성 252 · 진입 2 · 손절 4
  (나) 오토인코더 시드 5개 거리 평균 · 기본 · 형성 252 · 진입 2 · 손절 없음 (가장 단순한 형태)
  비교: 같은 규칙의 PCA·상관계수, 같은 규칙의 무작위 짝 200번
  공통: 상장폐지 포함 패널, 2006-01 ~ 2026-10 (42개 기간), 다음 날 체결, 마지막 날 청산 비용, 비용 0.2%
 1) 전체·구간 3개(2006~2012 / 2013~2019 / 2020~2026)·비용 0.4%·공매도 금지 기간 0
 2) 무작위 짝 분포 안 위치(전체·2013 전·2013 후)
 3) 요인 회귀: 코스피 초과, 유니버스 안 단기 반전(지난 1개월 수익 하위 30% − 상위 30%), 모멘텀(12-1개월), Newey-West 5일
 4) 다중 검정: 이 항목에서 본 칸 수로 수축 샤프
 5) 차트
"""
import os
import sys
import pickle
from math import erf, sqrt

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_lib as A
import data as DM

plt = A.setup_plot()
OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


SEEDS = [42, 43, 44, 45, 46]
KW = dict(forms=(252,), delay=1, fix_last=True)
D5 = A.load_data("panel", "2005-01-01")
CO = A.Coint(D5).preload(D5, A.WORK / "coint_panel_F252.pkl", 252)
p5 = A.WORK / "coint_panel2005_F252.pkl"
if p5.exists():
    CO.preload(D5, p5, 252)
lat = {}
for sd in SEEDS:
    lt = {s: x for s, x in A.load_lat("panel2005", 252, sd, "ae")["lat"].items() if s < pd.Timestamp("2013-01-01")}
    lt.update(A.load_lat("panel", 252, sd, "ae")["lat"])
    lat[sd] = lt


def avg_dist(univ, x, s, F):
    return np.mean([A.euclid(lt[s]) for lt in lat.values()], axis=0)


FINAL = {"(가) 오토인코더 5개 평균 · 업종+공적분 · 손절4": ("업종+공적분", (2.0, 4.0)),
         "(나) 오토인코더 5개 평균 · 기본 · 손절없음": ("기본", (2.0, None))}
res, trs = {}, {}
for cost in (0.002, 0.004):
    for nm, (rule, g) in FINAL.items():
        r_, t_, _ = A.run(D5, {}, CO=CO, methods=["AE5평균", "PCA", "상관계수"], rules=[rule], grid=[g], sector=D5["sec_krx"], cost=cost,
                          extra_dist={"AE5평균": avg_dist}, keep_pairs=False, **KW)
        for k, v in r_.items():
            meth = {"AE5평균": "오토인코더 5개 평균"}.get(k[1], k[1])
            lab = nm if k[1] == "AE5평균" else f"{meth} · {rule} · 손절{'없음' if g[1] is None else 4}"
            res[(lab, cost)] = v
            trs[(lab, cost)] = t_.get(k, [])

ksr = DM.load_kospi().pct_change()
rf = DM.load_rf_kr(D5["days"])

# ---------------------------------------------------------------- 1) 성과·구간
P("== 1) 최종 성과 (2006-01~2026-10, 다음 날 체결, 비용 0.2%) ==")
rows = []
cuts = [("2006~2012", "2006-01-01", "2012-12-31"), ("2013~2019", "2013-01-01", "2019-12-31"), ("2020~2026", "2020-01-01", "2026-12-31")]
ban = (pd.Timestamp("2023-11-06"), pd.Timestamp("2025-03-30"))
for (lab, cost), r in res.items():
    if cost != 0.002:
        continue
    st = A.perf(r)
    m, t = A.nw_t(r)
    ts = A.trade_stats(trs[(lab, cost)])
    d = dict(칸=lab, CAGR=st["CAGR"], 변동성=st["변동성"], 샤프=st["샤프"], MDD=st["MDD"], 연평균=m, t=t, 매매=ts["매매수"], 승률=ts["승률"],
             회평균=ts["회평균"], 코스피상관=float(r.corr(ksr.reindex(r.index))), 변동성배수=float(r.std() / ksr.reindex(r.index).std()))
    for nm, a, b in cuts:
        d[f"{nm} 샤프"] = A.perf(r.loc[a:b])["샤프"]
    d["비용0.4% 샤프"] = A.perf(res[(lab, 0.004)])["샤프"]
    r2 = r.copy()
    r2[(r2.index >= ban[0]) & (r2.index <= ban[1])] = 0.0
    d["공매도금지0 샤프"] = A.perf(r2)["샤프"]
    rows.append(d)
fin = pd.DataFrame(rows).set_index("칸")
fin.to_csv(A.RES / "3_최종_성과.csv", encoding="utf-8-sig")
P(A.md(fin[["CAGR", "변동성", "샤프", "MDD", "연평균", "t", "매매", "승률", "회평균", "코스피상관", "변동성배수"]],
       pct=("CAGR", "변동성", "MDD", "연평균", "승률", "회평균")))
P(A.md(fin[[c for c in fin.columns if "샤프" in c and c != "샤프"]]))
yr = A.yearly({k[0]: v for k, v in res.items() if k[1] == 0.002})
yr.index.name = "연도"
yr.to_csv(A.RES / "3_최종_연도별.csv", encoding="utf-8-sig")
P("\n[연도별]")
P(A.md(yr, pct="all"))
pd.DataFrame({k[0]: v for k, v in res.items() if k[1] == 0.002}).to_csv(A.RES / "3_최종_일수익.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- 2) 무작위 짝 위치
P("\n== 2) 무작위 짝 분포 안 위치 (같은 규칙·KRX 업종, 200번, 2006~2026) ==")
rp = A.RES / "1_D_무작위짝_panel2005_F252_krx.csv"
rowsR = []
if rp.exists():
    rnd = pd.read_csv(rp)
    rnd["손절"] = rnd["손절"].astype(str).replace({"4.0": "4"})
    for (lab, cost), r in res.items():
        if cost != 0.002:
            continue
        rule = "업종+공적분" if "업종+공적분" in lab else "기본"
        sk = "4" if "손절4" in lab else "없음"
        dd = rnd[(rnd["규칙"] == rule) & (rnd["손절"] == sk)]
        d = dict(칸=lab)
        for col, rr in (("샤프", r), ("샤프_2013전", r[r.index < "2013-01-01"]), ("샤프_2013후", r[r.index >= "2013-01-01"])):
            sh = A.perf(rr)["샤프"]
            dist = dd[col].dropna().values
            d[f"{col} 실제"] = sh
            d[f"{col} 무작위평균"] = dist.mean()
            d[f"{col} 백분위"] = float((dist < sh).mean())
        rowsR.append(d)
    gR = pd.DataFrame(rowsR).set_index("칸")
    gR.to_csv(A.RES / "3_무작위위치.csv", encoding="utf-8-sig")
    P(A.md(gR, pct=[c for c in gR.columns if "백분위" in c]))
else:
    P("무작위 결과 파일 없음")

# ---------------------------------------------------------------- 3) 요인 회귀
P("\n== 3) 요인 회귀 (일간, 코스피 초과·유니버스 안 단기 반전·모멘텀, NW 5일) ==")
R = D5["ret"]
mends = R.resample("ME").last().index
str_f, mom_f = [], []
for i in range(13, len(mends) - 1):
    m0, m1 = mends[i], mends[i + 1]
    univ = [c for c in D5["top"].get(m0.year - 1, []) if c in R.columns]
    past1 = (1 + R.loc[mends[i - 1] + pd.Timedelta(days=1): m0, univ]).prod() - 1
    past12 = (1 + R.loc[mends[i - 12] + pd.Timedelta(days=1): mends[i - 1], univ]).prod() - 1
    nxt = R.loc[m0 + pd.Timedelta(days=1): m1, univ]
    for sig, lst, sign in ((past1, str_f, -1), (past12, mom_f, 1)):
        s = sig.dropna()
        if len(s) < 30:
            continue
        q = s.rank(pct=True)
        lo, hi = q[q <= 0.3].index, q[q >= 0.7].index
        lst.append(sign * (nxt[hi].mean(axis=1) - nxt[lo].mean(axis=1)))
FAC = pd.DataFrame({"코스피-금리": ksr - rf, "단기반전": pd.concat(str_f), "모멘텀": pd.concat(mom_f)}).dropna()
import statsmodels.api as sm
rowsF = []
for (lab, cost), r in res.items():
    if cost != 0.002:
        continue
    y = r.reindex(FAC.index).dropna()          # 롱숏 자체 수익(현금 이자 안 넣었으므로 금리 빼지 않음)
    X = sm.add_constant(FAC.loc[y.index])
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    rowsF.append(dict(칸=lab, 연알파=m.params["const"] * 252, 알파t=m.tvalues["const"], 코스피=m.params["코스피-금리"], 코스피t=m.tvalues["코스피-금리"],
                      단기반전=m.params["단기반전"], 단기반전t=m.tvalues["단기반전"], 모멘텀=m.params["모멘텀"], 모멘텀t=m.tvalues["모멘텀"], R2=m.rsquared))
gF = pd.DataFrame(rowsF).set_index("칸")
gF.to_csv(A.RES / "3_요인회귀.csv", encoding="utf-8-sig")
P(A.md(gF, pct=("연알파",)))
P(f"요인 자체: 단기반전 연 {FAC['단기반전'].mean() * 252:+.1%}(샤프 {A.perf(FAC['단기반전'])['샤프']:.2f}), 모멘텀 연 {FAC['모멘텀'].mean() * 252:+.1%}(샤프 {A.perf(FAC['모멘텀'])['샤프']:.2f})")

# ---------------------------------------------------------------- 4) 다중 검정
P("\n== 4) 다중 검정 ==")
g1 = pd.read_csv(A.RES / "1_A_다음날체결_격자.csv", index_col=0)
sd_sr = g1["샤프"].std() / np.sqrt(252)            # 일간 샤프 단위
N = 96 + 40 + 48 + 64 + 36 + 24                     # 기본 96칸 + 보완 1 시드·비용·업종·검정 + 보완 2 표본밖·재무 + 이 회차 (대략)
gam = 0.5772
emax = sd_sr * ((1 - gam) * norm.ppf(1 - 1 / N) + gam * norm.ppf(1 - 1 / (N * np.e)))
P(f"본 칸 약 {N}개, 칸 사이 샤프 표준편차 {g1['샤프'].std():.3f}(연) → 최고를 우연히 고를 때 기대 샤프 {emax * np.sqrt(252):.3f}(연)")
for (lab, cost), r in res.items():
    if cost != 0.002:
        continue
    x = r.dropna()
    sr = x.mean() / x.std()
    sk, ku = x.skew(), x.kurt() + 3
    z = (sr - emax) * np.sqrt(len(x) - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    P(f"  {lab}: 샤프 {sr * np.sqrt(252):.3f} → 수축 샤프 확률 {norm.cdf(z):.1%}")

# ---------------------------------------------------------------- 5) 차트
fig, ax = plt.subplots(figsize=(11, 5))
for (lab, cost), r in res.items():
    if cost != 0.002:
        continue
    ax.plot((1 + r).cumprod(), label=lab, linewidth=2 if lab.startswith("(") else 1.1)
ax.axvspan(pd.Timestamp("2006-01-01"), pd.Timestamp("2012-12-31"), color="grey", alpha=0.12, label="표본 밖 기간(2006~2012)")
ax.axvspan(*ban, color="red", alpha=0.08, label="공매도 금지(2023-11~2025-03)")
ax.set_title("오토인코더·PCA·상관으로 고른 짝 매매 누적 (다음 날 체결, 비용 0.2%)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(A.CH / "1_누적수익_최종.png", dpi=130)
if rp.exists():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (rule, sk, lab) in zip(axes, (("업종+공적분", "4", "(가) 오토인코더 5개 평균 · 업종+공적분 · 손절4"), ("기본", "없음", "(나) 오토인코더 5개 평균 · 기본 · 손절없음"))):
        dd = rnd[(rnd["규칙"] == rule) & (rnd["손절"] == sk)]["샤프"]
        ax.hist(dd, bins=30, color="#999999")
        for (l2, c2), r in res.items():
            if c2 == 0.002 and (l2 == lab or (rule in l2 and ("손절4" in l2) == (sk == "4") and not l2.startswith("("))):
                ax.axvline(A.perf(r)["샤프"], linewidth=2, label=l2.split(" · ")[0])
        ax.set_title(f"무작위 짝 200번 샤프 분포 — {rule} · 손절 {sk}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(A.CH / "2_무작위짝_분포.png", dpi=130)
gB = pd.read_csv(A.RES / "2_B_표본밖기간.csv", index_col=0)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
gA1 = pd.read_csv(A.RES / "2_A_무작위백분위.csv", index_col=0)
for ax, (nm, src) in zip(axes, (("2013~2026 (표본 안)", "A"), ("2006~2012 (표본 밖)", "B"))):
    if src == "A":
        mat = gA1.reset_index().assign(행=lambda d: d["규칙"] + " · " + d["손절"].astype(str)).set_index("행")[["오토인코더 5개 평균", "오토인코더 시드42", "PCA", "상관계수"]]
    else:
        sub = gB[gB["구간"] == "2006~2012 (표본 밖)"].copy()
        sub["행"] = sub["규칙"] + " · " + sub["손절"].astype(str)
        mat = sub.pivot_table(index="행", columns="방법", values="샤프").rename(columns={"AE5평균": "오토인코더 5개 평균", "오토인코더": "오토인코더 시드42"})
        mat = mat.reindex(index=[i for i in ["기본 · 4", "기본 · 없음", "업종 · 4", "업종 · 없음", "공적분 · 4", "공적분 · 없음", "업종+공적분 · 4", "업종+공적분 · 없음"] if i in mat.index])
        mat = mat[["오토인코더 5개 평균", "오토인코더 시드42", "PCA", "상관계수"]]
    im = ax.imshow(mat.values.astype(float), cmap="RdBu", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, fontsize=8, rotation=15)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{float(mat.values[i, j]):.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"샤프 — {nm}")
fig.colorbar(im, ax=axes, shrink=0.8)
fig.savefig(A.CH / "3_표본안밖_샤프.png", dpi=130, bbox_inches="tight")
gBs = pd.read_csv(A.RES / "1_B_시드.csv", index_col=0)
gBs["손절"] = gBs["손절"].fillna("없음").astype(str)
fig, ax = plt.subplots(figsize=(9, 4))
labs = []
for i, rule in enumerate(A.RULES):
    for j, stp in enumerate(["4.0", "없음"]):
        s = gBs[(gBs["규칙"] == rule) & (gBs["손절"] == stp)]
        x = i * 2 + j
        ax.scatter([x] * (s["시드"] != "평균").sum(), s[s["시드"] != "평균"]["샤프"], color="#555555")
        ax.scatter([x], s[s["시드"] == "평균"]["샤프"], color="red", marker="D")
        labs.append(f"{rule}\n손절{stp.replace('.0', '')}")
ax.set_xticks(range(len(labs)))
ax.set_xticklabels(labs, fontsize=7)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("오토인코더 시드 5개(회색)와 5개 거리 평균(빨강) 샤프 — 2013~2026")
fig.tight_layout()
fig.savefig(A.CH / "4_시드별_샤프.png", dpi=130)
gD = pd.read_csv(A.RES / "2_D_수익원천.csv", index_col=0)
fig, ax = plt.subplots(figsize=(10, 4))
cols = ["수렴 합", "손절 합", "기간끝 합"]
xx = np.arange(len(gD))
for i, c in enumerate(cols):
    ax.bar(xx + i * 0.25 - 0.25, gD[c] * 100, width=0.25, label=c)
ax.set_xticks(xx)
ax.set_xticklabels(gD.index, fontsize=7)
ax.set_ylabel("매매 수익 합(%)")
ax.legend()
ax.set_title("청산 사유별 매매 수익 합 (2013~2026, 비용 뒤)")
fig.tight_layout()
fig.savefig(A.CH / "5_청산사유별_수익.png", dpi=130)
P("\n[차트] charts/1_누적수익_최종.png, 2_무작위짝_분포.png, 3_표본안밖_샤프.png, 4_시드별_샤프.png, 5_청산사유별_수익.png")
# 데이터 검사
for (lab, cost), r in res.items():
    if cost == 0.002 and lab.startswith("("):
        P(f"[데이터 검사] {lab} 일간 상위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in r.nlargest(5).items()))
        P(f"[데이터 검사] {lab} 일간 하위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in r.nsmallest(5).items()))
pickle.dump(dict(res=res, trs=trs), open(A.WORK / "step3.pkl", "wb"))
open(A.RES / "3_rev3_console.txt", "w", encoding="utf-8").write("\n".join(OUT))
