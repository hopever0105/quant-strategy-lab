# -*- coding: utf-8 -*-
"""보고서 그림 8장 (charts/v2_*.png). results/ 와 work/chk_daily_*.pkl 의 저장된 값만 쓴다."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9, "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
RED, GR, BL, LG, OR = "#C00000", "#7F7F7F", "#2F5597", "#BFBFBF", "#ED7D31"
rd = lambda f: pd.read_csv(H / "results" / f, encoding="utf-8-sig")
FT = {"ivol": "고유변동성", "mcap": "시가총액", "mom12_1": "12개월 상승률", "mom6_1": "6개월 상승률", "liq20": "거래대금", "amihud": "비유동성", "hi52": "52주 고점 근접", "beta": "베타", "r21": "한 달 수익", "r5": "1주 수익", "vol20": "20일 변동성",
      "vol60": "60일 변동성", "z20": "20일 평균 이격", "ma200": "200일선 이격", "max21": "한 달 최대 상승", "min21": "한 달 최대 하락", "amtr": "거래대금 변화", "skew60": "왜도"}
NM = {"KR": "한국", "US": "미국"}


def save(f):
    plt.tight_layout(); plt.savefig(H / "charts" / f, dpi=170); plt.close()


fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.4))
for a, n, b in zip(ax, ("KR", "US"), ("코스피", "S&P 500 ETF")):
    d = pd.read_pickle(H / "work" / f"chk_daily_{n}.pkl").fillna(0)
    for c, l, co, w in (("LightGBM", "LightGBM", RED, 1.5), ("선형", "선형", BL, 1.3), ("동일가중", "후보 전체 동일가중", GR, 1.1), ("지수", b, "k", .8)): a.plot((1 + d[c]).cumprod(), color=co, lw=w, label=l)
    a.set_yscale("log"); a.set_yticks([.5, 1, 2, 5, 10, 20, 50], [".5", "1", "2", "5", "10", "20", "50"]); a.minorticks_off(); a.set_title(NM[n] + " (2005년 = 1)"); a.legend(fontsize=7.5)
save("v2_1_nav.png")

fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), sharey=True, sharex=True)
LB = [("선형", "선형"), ("선형 + 고유변동성 꼬리", "선형 + 고유변동성 상위 10% 표시"), ("선형 × 국면 (선형 최종)", "선형 × 시장 상태 (선형 최종)"), ("선형 + 특징끼리 곱, 국면", "+ 자료끼리 곱한 값 전부"), ("10분위 더미 × 국면", "+ 자료마다 열 칸으로 나눔"), ("트리, 교차 없음", "나무, 자료 하나씩만 봄"), ("트리 (국면 정보 없음)", "나무, 시장 상태 없음"), ("LightGBM 최종", "LightGBM 최종")]
for a, n in zip(ax, ("KR", "US")):
    t = rd(f"8_A_단계별_{n}.csv").set_index("모델"); v = [t.loc[k, "초과 연"] * 100 for k, _ in LB][::-1]; u = [t.loc[k, "초과 t"] for k, _ in LB][::-1]
    a.barh(range(8), v, color=[RED, OR, OR, BL, BL, BL, BL, BL], height=.62); a.axvline(0, color="k", lw=.7); a.set_title(NM[n])
    for i, (x, y) in enumerate(zip(v, u)): a.text(max(x, 0) + .25, i, f"{x:+.1f}% (t {y:.1f})", va="center", fontsize=8)
    a.set_yticks(range(8), [l for _, l in LB][::-1]); a.set_xlabel("동일가중 대비 연 초과 (%)")
ax[0].set_xlim(-4, 19); save("v2_2_ladder.png")

D = rd("7_SHAP의존도.csv"); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3), sharey=True)
for a, f in zip(ax, ("ivol", "liq20", "mom12_1")):
    for n, c in (("KR", RED), ("US", BL)):
        k = D[(D["시장"] == n) & (D["특징"] == f)]
        if len(k): a.plot(k["분위"], k["평균SHAP"] * 1000, "o-", color=c, ms=4, label=NM[n])
    a.axhline(0, color="k", lw=.7); a.set_title(FT[f]); a.set_xticks([1, 5, 10], ["낮음", "중간", "높음"])
ax[0].legend(fontsize=8); ax[0].set_ylabel("예측 순위에 준 영향 (0.1%p)"); save("v2_3_shape.png")

I = rd("1_중요도.csv"); fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.4))
for a, n in zip(ax, ("KR", "US")):
    k = I[I["시장"] == n].copy(); k["s"] = k["SHAP 평균|값|"] / k["SHAP 평균|값|"].max(); k["o"] = k["OLS |계수×표준편차|"] / k["OLS |계수×표준편차|"].max(); k = k.sort_values("s", ascending=False).head(8)[::-1]; y = np.arange(len(k))
    a.barh(y + .19, k["s"], .38, color=RED, label="LightGBM"); a.barh(y - .19, k["o"], .38, color=BL, label="선형"); a.set_yticks(y, [FT[i] for i in k["특징"]]); a.set_title(NM[n]); a.set_xlabel("가장 중요한 자료 = 1")
ax[1].legend(fontsize=8, loc="lower right"); save("v2_4_imp.png")

fig, ax = plt.subplots(1, 2, figsize=(9.8, 3), sharey=True); K = ["2005~2010", "2011~2015", "2016~2020", "2021~2026"]; x = np.arange(4)
for a, n in zip(ax, ("KR", "US")):
    b = rd(f"8_B_짝비교_{n}.csv").set_index("구간")
    for j, (c, co) in enumerate((("선형", BL), ("LightGBM", RED))):
        v, u = b.loc[K, f"{c} 초과 연"] * 100, b.loc[K, f"{c} 초과 t"]; a.bar(x + (j - .5) * .38, v, .38, color=co, label=c)
        for i, (p, q) in enumerate(zip(v, u)): a.text(i + (j - .5) * .38, p + (.4 if p > 0 else -.4), f"{p:+.1f}\n(t {q:.1f})", ha="center", va="bottom" if p > 0 else "top", fontsize=7.5)
    a.axhline(0, color="k", lw=.7); a.set_xticks(x, K); a.set_title(NM[n]); a.set_ylim(-6, 24)
ax[0].set_ylabel("동일가중 대비 연 초과 (%)"); ax[1].legend(fontsize=8); save("v2_5_period.png")

fig, ax = plt.subplots(1, 2, figsize=(9.8, 2.9))
for a, n in zip(ax, ("KR", "US")):
    c = rd(f"8_C_무작위_{n}.csv"); t = rd(f"8_A_단계별_{n}.csv").set_index("모델"); a.hist(c["t"], 18, color=LG, label="아무렇게나 매긴 순위 100번")
    a.axvline(t.loc["선형 × 국면 (선형 최종)", "알파 t"], color=BL, lw=2, label="선형"); a.axvline(t.loc["LightGBM 최종", "알파 t"], color=RED, lw=2, label="LightGBM"); a.set_title(NM[n]); a.set_xlabel("알파의 t값")
ax[0].legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(.93, 1)); ax[0].set_ylabel("횟수"); save("v2_6_random.png")

F = rd("8_F_크기별.csv"); K = list(dict.fromkeys(F["구간"])); x = np.arange(4); fig, a = plt.subplots(figsize=(9.8, 2.8))
for j, (c, co) in enumerate((("선형", BL), ("LightGBM", RED))):
    k = F[F["모델"] == c].set_index("구간").loc[K]; a.bar(x + (j - .5) * .34, k["초과 연"] * 100, .34, color=co, label=c)
    for i, (p, q) in enumerate(zip(k["초과 연"] * 100, k["초과 t"])): a.text(i + (j - .5) * .34, p + .3, f"{p:+.1f}% (t {q:.1f})", ha="center", fontsize=8)
a.set_xticks(x, K); a.set_ylim(0, 18.5); a.set_ylabel("그 구간 동일가중 대비 연 초과 (%)"); a.legend(fontsize=8); save("v2_7_size.png")

Y = rd("4_연도별.csv"); Y = Y[~Y["설정"].str.contains("반반")]; Y["m"] = np.where(Y["설정"].str.contains("선형"), "선형", "LightGBM"); fig, ax = plt.subplots(2, 1, figsize=(9.8, 4.3), sharex=True)
for a, n in zip(ax, ("KR", "US")):
    y = Y[Y["시장"] == n]
    for j, (c, co) in enumerate((("선형", BL), ("LightGBM", RED))):
        k = y[y["m"] == c]; a.bar(k["연도"] + (j - .5) * .4, (k["수익"] - k["동일가중"]) * 100, .4, color=co, label=c)
    a.axhline(0, color="k", lw=.7); a.set_title(NM[n]); a.set_ylabel("초과 (%p)")
ax[1].set_xticks(range(2005, 2027), [str(i)[2:] for i in range(2005, 2027)]); ax[0].legend(fontsize=8); save("v2_8_years.png")
