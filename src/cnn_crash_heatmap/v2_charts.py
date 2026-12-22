# -*- coding: utf-8 -*-
"""보고서 그림 (2-23) - results/ 의 숫자만 씀"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda f, **k: pd.read_csv(os.path.join(HERE, "results", f), index_col=0, **k)
RED, BLUE, GREY, GREEN, ORANGE = "#C00000", "#2F5597", "#999999", "#548235", "#ED7D31"


def save(fig, f):
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "charts", f), dpi=150)
    plt.close(fig)


# 1 AUC
C, A = rd("1_rev1_분류.csv")["AUC"], rd("5_AUC구간.csv")
fig, ax = plt.subplots(figsize=(9, 3.6))
items = [("CNN (시드 5개 평균)", A.loc["CNN"], RED), ("CNN, 자산 5개만", C["CNN 고른 자산(시드5 평균)"], RED), ("로지스틱 회귀 (같은 그림)", C["로지스틱(그림)"], ORANGE),
         ("SPY 20일 변동성", A.loc["20일 변동성"], BLUE), ("VIX", A.loc["VIX"], BLUE)]
for i, (n, v, c) in enumerate(items[::-1]):
    has = isinstance(v, pd.Series)
    x = v["AUC"] if has else v
    ax.barh(i, x - 0.4, left=0.4, color=c, alpha=.85, height=.6)
    if has:
        ax.plot([v["2.5%"], v["97.5%"]], [i, i], color="k", lw=1.5, marker="|", ms=9)
    ax.text((v["97.5%"] if has else x) + .006, i, f"{x:.2f}", va="center")
ax.set_yticks(range(5), [n for n, _, _ in items[::-1]])
ax.axvline(.5, color="k", ls="--", lw=1)
ax.set_xlim(.4, .85)
ax.set_xlabel("AUC (점선 0.5 = 동전 던지기, 검은 선 = 95% 구간)")
save(fig, "v2_1_auc.png")

# 2 누적·낙폭
D = rd("3_최종_일수익.csv", parse_dates=True)
ks = [("SPY 보유", "SPY", BLUE), ("200일선 위에서만", "200일선", ORANGE), ("(가) CNN 최종: 200일선 + CNN 위험 낮을 때만", "200일선 + CNN", RED), ("변동성 맞춤(목표 12%)", "변동성 맞춤", GREEN)]
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 5.8), height_ratios=[1.6, 1], sharex=True)
for k, n, c in ks:
    x = D[k].dropna()
    w = (1 + x).cumprod()
    a.plot(w, color=c, lw=1.5, label=f"{n} ({w.iloc[-1]:.1f}배)")
    b.plot((w / w.cummax() - 1) * 100, color=c, lw=1.1)
a.set_yscale("log")
a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
a.yaxis.set_minor_formatter(NullFormatter())
a.set_yticks([1, 2, 4, 8])
a.set_ylabel("누적 가치 (로그)")
b.set_ylabel("낙폭 (%)")
a.legend(fontsize=9)
[q.grid(alpha=.3) for q in (a, b)]
save(fig, "v2_2_nav.png")

# 3 변동성 구간별
B = rd("2_rev2_A_구간별AUC.csv")
fig, ax = plt.subplots(figsize=(9, 3.3))
for j, (k, n, c) in enumerate([("CNN AUC", "CNN", RED), ("20일 변동성 AUC", "20일 변동성", GREY), ("VIX AUC", "VIX", BLUE)]):
    ax.bar(np.arange(3) + (j - 1) * .26, B[k] - .3, .24, bottom=.3, color=c, label=n)
    for i, v in enumerate(B[k]):
        ax.text(i + (j - 1) * .26, v + .008, f"{v:.2f}", ha="center", fontsize=9)
ax.axhline(.5, color="k", ls="--", lw=1)
ax.set_xticks(range(3), ["변동성 낮은 날", "중간", "변동성 높은 날"])
ax.set_ylim(.3, .8)
ax.set_ylabel("AUC")
ax.legend(ncol=3, fontsize=9)
save(fig, "v2_3_bucket.png")

# 4 빠져 있던 날
X = rd("4_빠진날_분해.csv")
nm = ["200일선", "200일선 + CNN", "CNN만", "20일 변동성", "VIX"]
fig, ax = plt.subplots(figsize=(9, 3.4))
i = np.arange(5)
ax.bar(i - .19, -X["하락합"] * 100, .36, color=GREEN, label="피한 하락의 합")
ax.bar(i + .19, X["상승합"] * 100, .36, color=RED, label="놓친 상승의 합")
for j in i:
    ax.text(j - .19, -X["하락합"].iloc[j] * 100 + 6, f"{-X['하락합'].iloc[j] * 100:.0f}", ha="center", fontsize=9)
    ax.text(j + .19, X["상승합"].iloc[j] * 100 + 6, f"{X['상승합'].iloc[j] * 100:.0f}", ha="center", fontsize=9)
ax.set_xticks(i, nm)
ax.set_ylim(0, 560)
ax.set_ylabel("하루 수익의 합 (%)")
ax.legend(fontsize=9)
save(fig, "v2_4_missed.png")

# 5 두 기간
P = pd.read_csv(os.path.join(HERE, "results", "5_무위험뺀샤프.csv")).set_index(["기간", "규칙"])["샤프무위험뺌"]
fig, ax = plt.subplots(figsize=(9, 3.4))
R = [("보유", "SPY 보유"), ("이평200", "200일선"), ("변동성넣고빼기", "변동성 높으면\n현금"), ("이평과변동성", "200일선 +\n변동성"), ("변동성맞춤", "변동성 맞춤")]
for j, (p, c) in enumerate([("1994~2011", GREY), ("2012~2026", BLUE)]):
    v = [P[p, k] for k, _ in R]
    ax.bar(i + (j - .5) * .38, v, .36, color=c, label=p)
    for a_, y in zip(i, v):
        ax.text(a_ + (j - .5) * .38, y + .015, f"{y:.2f}", ha="center", fontsize=9)
ax.set_xticks(i, [n for _, n in R])
ax.set_ylim(0, 1.08)
ax.set_ylabel("샤프 (무위험 금리를 뺀 값)")
ax.legend(fontsize=9, ncol=2)
save(fig, "v2_5_periods.png")

# 6 다른 시장
M = pd.read_csv(os.path.join(HERE, "results", "5_다른시장.csv")).set_index(["대상", "기간", "규칙"])["샤프무위험뺌"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
T = [("SPY", "미국"), ("IEV", "유럽"), ("EWJ", "일본"), ("EEM", "신흥국")]
for q, p, t in zip(ax, ("상장~2011", "2012~2026"), ("상장 ~ 2011년", "2012 ~ 2026년")):
    for j, (k, c, n) in enumerate([("보유", GREY, "그냥 보유"), ("변동성맞춤", GREEN, "변동성 맞춤")]):
        v = [M[a_, p, k] for a_, _ in T]
        q.bar(np.arange(4) + (j - .5) * .38, v, .36, color=c, label=n)
        for z, y in enumerate(v):
            q.text(z + (j - .5) * .38, max(y, 0) + .015, f"{y:.2f}", ha="center", fontsize=9)
    q.set_xticks(range(4), [n for _, n in T])
    q.set_title(t, fontsize=11)
    q.set_ylim(-.05, 1.05)
    q.legend(fontsize=9)
ax[0].set_ylabel("샤프 (무위험 금리를 뺀 값)")
save(fig, "v2_6_markets.png")
