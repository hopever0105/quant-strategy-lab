# -*- coding: utf-8 -*-
"""보고서 그림 (2-24) - results/ 의 숫자만 씀"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda f, **k: pd.read_csv(os.path.join(HERE, "results", f), **k)
RED, BLUE, GREY, GREEN, ORANGE = "#C00000", "#2F5597", "#999999", "#548235", "#ED7D31"


def save(fig, f):
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "charts", f), dpi=150)
    plt.close(fig)


# 1 누적
D = rd("3_최종_일수익.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(10, 4))
for k, n, c, w in [(D.columns[0], "최종 가: 오토인코더, 같은 업종 + 공적분", RED, 1.8), (D.columns[3], "최종 나: 오토인코더, 거르지 않음", ORANGE, 1.8), (D.columns[4], "PCA, 거르지 않음", GREY, 1), (D.columns[5], "상관계수, 거르지 않음", BLUE, 1)]:
    v = (1 + D[k].fillna(0)).cumprod()
    ax.plot(v, color=c, lw=w, label=f"{n} ({v.iloc[-1]:.2f}배)")
ax.axhline(1, color="k", lw=.7)
ax.axvspan(pd.Timestamp("2023-11-06"), pd.Timestamp("2025-03-30"), color="#DDDDDD", alpha=.6, label="공매도 금지 기간")
ax.grid(alpha=.3)
ax.set_ylabel("누적 가치 (1로 시작)")
ax.legend(fontsize=9)
save(fig, "v2_1_nav.png")

# 2 이어지나
N, C = rd("4_닮음지속.csv", index_col=0).iloc[:, 0], rd("4_공적분지속.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5), width_ratios=[1.5, 1])
i = np.arange(4)
for j, (s, c, n) in enumerate([("형성", GREY, "짝을 고른 1년"), ("다음", GREEN, "그다음 6개월")]):
    v = [N[k + s] for k in ("전체", "PCA", "오토인코더", "상관계수")]
    a.bar(i + (j - .5) * .38, v, .36, color=c, label=n)
    for x, y in zip(i, v):
        a.text(x + (j - .5) * .38, y + .015, f"{y:.2f}", ha="center", fontsize=9)
a.set_xticks(i, ["모든 짝 평균", "PCA", "오토인코더", "상관계수"])
a.set_ylim(0, .95)
a.set_ylabel("두 종목 수익률의 상관")
a.set_title("닮은 정도는 이어진다", fontsize=11)
a.legend(fontsize=9)
v = [C["다음해전체"].mean() * 100, C["통과짝다음해건"].sum() / C["통과짝수"].sum() * 100]
b.bar([0, 1], v, .5, color=[GREY, RED])
for x, y in enumerate(v):
    b.text(x, y + .3, f"{y:.1f}%", ha="center")
b.axhline(5, color="k", ls="--", lw=1, label="우연히 통과할 비율 5%")
b.set_xticks([0, 1], ["모든 짝", "올해 통과한 짝"])
b.set_ylim(0, 14)
b.set_ylabel("다음 해 공적분 통과율 (%)")
b.set_title("공적분은 이어지지 않는다", fontsize=11)
b.legend(fontsize=9)
save(fig, "v2_2_persist.png")

# 3 재현
R = rd("0_재현_DB_격자.csv")
fig, ax = plt.subplots(1, 3, figsize=(10, 3.5), sharex=True, sharey=True)
for q, k, c in zip(ax, ("PCA", "상관계수", "오토인코더"), (GREY, BLUE, RED)):
    g = R[R["방법"] == k]
    q.plot([-.65, .75], [-.65, .75], color="k", lw=.8, ls="--")
    q.scatter(g["원본샤프"], g["샤프"], s=22, color=c)
    q.set_title(f"{k} (상관 {g['원본샤프'].corr(g['샤프']):.2f})", fontsize=11)
    q.set_xlabel("앞선 실험의 샤프")
    q.grid(alpha=.3)
ax[0].set_ylabel("다시 돌린 샤프")
save(fig, "v2_3_repro.png")

# 4 시드
Z = rd("1_B_시드.csv")
fig, ax = plt.subplots(figsize=(10, 3.4))
lab, k = [], 0
for r in ("기본", "업종", "공적분", "업종+공적분"):
    for s in (4.0, np.nan):
        g = Z[(Z["규칙"] == r) & (Z["손절"].isna() if s != s else Z["손절"] == s)]
        ax.scatter([k] * 5, g[g["시드"] != "평균"]["샤프"], color=GREY, s=30, label="시드 하나" if k == 0 else None)
        ax.scatter(k, g[g["시드"] == "평균"]["샤프"], color=RED, marker="D", s=45, label="시드 5개의 거리 평균" if k == 0 else None)
        lab.append({"기본": "거르지 않음"}.get(r, r) + "\n" + ("손절 없음" if s != s else "손절 4"))
        k += 1
ax.axhline(0, color="k", lw=.8)
ax.set_xticks(range(8), lab, fontsize=9)
ax.set_ylabel("샤프 (2013~2026)")
ax.legend(fontsize=9, loc="upper left")
ax.grid(axis="y", alpha=.3)
save(fig, "v2_4_seed.png")

# 5 두 기간
B, A5 = rd("2_B_표본밖기간.csv"), rd("2_A_무작위백분위.csv")
B = B[B["구간"].str.startswith("2006~2012") & (B["방법"] == "AE5평균")]
fig, ax = plt.subplots(figsize=(10, 3.4))
i = np.arange(8)
o = [B[(B["규칙"] == r) & (B["손절"].astype(str).str[0] == s[0])]["샤프"].iloc[0] for r in ("기본", "업종", "공적분", "업종+공적분") for s in ("4", "없음")]
n = [A5[(A5["규칙"] == r) & (A5["손절"].astype(str).str[0] == s[0])]["오토인코더 5개 평균"].iloc[0] for r in ("기본", "업종", "공적분", "업종+공적분") for s in ("4", "없음")]
for j, (v, c, l) in enumerate([(o, GREY, "2006~2012 (앞선 실험이 안 본 기간)"), (n, RED, "2013~2026")]):
    ax.bar(i + (j - .5) * .38, v, .36, color=c, label=l)
    for x, y in zip(i, v):
        ax.text(x + (j - .5) * .38, y + (.02 if y >= 0 else -.09), f"{y:.2f}", ha="center", fontsize=8.5)
ax.axhline(0, color="k", lw=.8)
ax.set_xticks(i, lab, fontsize=9)
ax.set_ylim(-.75, .9)
ax.set_ylabel("샤프")
ax.legend(fontsize=9, ncol=2, loc="lower left")
save(fig, "v2_5_periods.png")

# 6 비용
K = rd("4_비용.csv")
fig, ax = plt.subplots(figsize=(9, 3.2))
for k, c, l in (("(나)", ORANGE, "최종 나: 거르지 않음"), ("(가)", RED, "최종 가: 업종+공적분")):
    g = K[K["칸"] == k]
    ax.plot(g["비용"] * 100, g["연평균"] * 100, color=c, marker="o", label=l)
    for x, y in zip(g["비용"] * 100, g["연평균"] * 100):
        ax.text(x, y + .1, f"{y:.1f}", ha="center", fontsize=9, color=c)
ax.axhline(0, color="k", lw=.8)
ax.axvline(.2, color=GREY, ls="--", lw=1)
ax.set_ylim(-.1, 2.7)
ax.set_xlabel("한 종목을 한 번 사거나 팔 때의 비용 (%), 점선이 기준")
ax.set_ylabel("연평균 수익 (%)")
ax.legend(fontsize=9)
save(fig, "v2_6_cost.png")

# 7 무작위
W, P = rd("1_D_무작위짝_panel2005_F252_krx.csv"), rd("3_무작위위치.csv", index_col=0)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for q, r, s, k, t in ((ax[0], "업종+공적분", "4", 0, "최종 가: 업종 + 공적분, 손절 4"), (ax[1], "기본", "없음", 3, "최종 나: 거르지 않음, 손절 없음")):
    g = W[(W["규칙"] == r) & (W["손절"].astype(str).str[0] == s[0])]["샤프"]
    q.hist(g, bins=22, color=GREY, label=f"무작위 짝 {len(g)}번 (평균 {g.mean():.2f})")
    for m, c, d in ((0, RED, "오토인코더"), (1, "k", "PCA"), (2, BLUE, "상관계수")):
        q.axvline(P["샤프 실제"].iloc[k + m], color=c, lw=2, label=f"{d} {P['샤프 실제'].iloc[k + m]:.2f}")
    q.set_title(t, fontsize=11)
    q.set_xlabel("샤프 (2006~2026)")
    q.legend(fontsize=8.5, loc="upper left")
    q.set_ylim(0, 36)
ax[0].set_ylabel("횟수")
save(fig, "v2_7_random.png")
