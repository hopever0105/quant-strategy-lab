# -*- coding: utf-8 -*-
"""MLP 자산배분 보고서 그림(v2_). 값은 results/ 파일 그대로. 실행: python v2_charts.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
RES, CH = HERE / "results", HERE / "charts"
BLUE, ORANGE, GREEN, GREY, RED, PURPLE = "#2F5597", "#ED7D31", "#548235", "#999999", "#C00000", "#7030A0"
rd = lambda f, **k: pd.read_csv(RES / f, encoding="utf-8-sig", **k)


def save(fig, n):
    fig.tight_layout()
    fig.savefig(CH / n, dpi=150)
    plt.close(fig)


R = rd("4_월수익.csv", index_col=0, parse_dates=True)
fig, axs = plt.subplots(2, 1, figsize=(11, 6.6), gridspec_kw={"height_ratios": [3, 2]}, sharex=True)
for c, l, col in (("앙상블 3개월보유 + 덧씌움", "최종 (신경망+모멘텀, 위험 관리)", RED), ("모멘텀 3개월보유 + 덧씌움", "모멘텀, 위험 관리", ORANGE), ("10개 같은 비중", "10개 같은 비중", GREY), ("60/40", "60/40", GREEN), ("SPY", "SPY", BLUE)):
    v = (1 + R[c]).cumprod()
    axs[0].plot(v, color=col, lw=1.6, label=f"{l} ({v.iloc[-1]:.1f}배)")
    if c not in ("모멘텀 3개월보유 + 덧씌움", "60/40"):
        axs[1].plot((v / v.cummax() - 1) * 100, color=col, lw=1.3, label=l)
axs[0].set_yscale("log")
axs[0].set_yticks([.5, 1, 2, 4, 8])
axs[0].set_yticklabels(["0.5", "1", "2", "4", "8"])
axs[0].minorticks_off()
axs[0].set_ylabel("누적 가치 (로그)")
axs[1].set_ylabel("낙폭 (%)")
for a in axs:
    a.grid(alpha=.3)
    a.legend(fontsize=9)
save(fig, "v2_1_nav.png")

D = rd("4_지연.csv", index_col=0)
fig, ax = plt.subplots(figsize=(11, 3.9))
x = range(len(D))
for c, col in (("MLP", RED), ("모멘텀", BLUE), ("앙상블", GREY)):
    ax.plot(x, D[c], "o-", color=col, label={"MLP": "신경망", "앙상블": "신경망+모멘텀"}.get(c, c), lw=1.8)
    if c != "앙상블":
        for i, v in zip(x, D[c]):
            ax.text(i, v + (.018 if c == "모멘텀" or i == 0 else -.045), f"{v:.2f}", ha="center", fontsize=8, color=col)
ax.set_xticks(list(x))
ax.set_xticklabels(["월말 종가\n(신호와 같은 때)"] + [f"{i}거래일 뒤" for i in D.index[1:]])
ax.set_ylabel("샤프 (매달 상위 3개)")
ax.set_ylim(.25, .78)
ax.grid(alpha=.3)
ax.legend()
save(fig, "v2_2_delay.png")

s = rd("1_rev1_시드별샤프.csv", index_col=0)
fs = rd("3_시드별_최종샤프.csv", index_col=0).iloc[:, 0]
cols = [("MLP 기본 · 매달", "신경망\n매달"), ("MLP 기본 · 3개월보유", "신경망\n3개월 보유"), ("앙상블(MLP기본 1시드+모멘텀) · 매달", "신경망+모멘텀\n매달"), ("앙상블(MLP기본 1시드+모멘텀) · 3개월보유", "신경망+모멘텀\n3개월 보유")]
fig, ax = plt.subplots(figsize=(11, 3.9))
for i, v in enumerate([s[c] for c, _ in cols] + [fs]):
    ax.scatter(np.full(len(v), i) + np.linspace(-.15, .15, len(v)), v, color=RED if i < 2 else GREY if i < 4 else GREEN, s=34)
    ax.hlines(v.mean(), i - .28, i + .28, color="k", lw=1.6)
    ax.text(i + .31, v.mean(), f"평균 {v.mean():.2f}", va="center", fontsize=9)
ax.axhline(.604, color=BLUE, ls="--", lw=1.2, label="모멘텀 매달 0.60")
ax.set_xticks(range(5))
ax.set_xticklabels([l for _, l in cols] + ["최종\n(위험 관리 추가)"])
ax.set_xlim(-.5, 4.8)
ax.set_ylabel("샤프")
ax.legend(loc="lower right")
ax.grid(alpha=.3, axis="y")
save(fig, "v2_3_seed.png")



T = rd("4_무위험뺀샤프.csv", index_col=0)
ps = [("앙상블 3개월보유", "신경망+모멘텀"), ("모멘텀 3개월보유", "모멘텀"), ("MLP 3개월보유", "신경망"), ("10개 같은 비중", "같은 비중")]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, c, t in ((axs[0], "샤프(무위험 뺌)", "전체 기간"), (axs[1], "2008 빼고 샤프(무위험 뺌)", "2008년을 빼면")):
    a, b = [T.loc[k, c] for k, _ in ps], [T.loc[k + " + 덧씌움", c] for k, _ in ps]
    for off, v, col, l in ((-.19, a, GREY, "위험 관리 없음"), (.19, b, GREEN, "위험 관리 있음")):
        for r, q in zip(ax.bar(np.arange(4) + off, v, .36, color=col, label=l), v):
            ax.text(r.get_x() + r.get_width() / 2, q + .01, f"{q:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels([l for _, l in ps])
    ax.set_title(t)
    ax.set_ylim(0, .75)
    ax.legend(loc="upper right", fontsize=9)
axs[0].set_ylabel("샤프 (무위험 금리를 뺀 값)")
save(fig, "v2_4_overlay.png")

E = rd("3_표본밖_섹터_월수익.csv", index_col=0, parse_dates=True)
f = lambda *w: [c for c in E.columns if all(i in c for i in w)][0]
fig, ax = plt.subplots(figsize=(11, 3.9))
for c, l, col in ((f("모멘텀", "추세"), "모멘텀, 위험 관리", BLUE), (f("앙상블", "추세"), "신경망+모멘텀, 위험 관리 (최종과 같은 규칙)", RED), (f("MLP", "추세"), "신경망, 위험 관리", ORANGE), (f("9개 같은 비중"), "9개 같은 비중", GREY)):
    v = (1 + E[c].dropna()).cumprod()
    ax.plot(v, color=col, lw=1.5, label=f"{l} ({v.iloc[-1]:.1f}배)")
ax.set_yscale("log")
ax.set_yticks([1, 2, 4, 8])
ax.set_yticklabels(["1", "2", "4", "8"])
ax.minorticks_off()
ax.grid(alpha=.3)
ax.legend(fontsize=9)
ax.set_ylabel("누적 가치 (로그)")
save(fig, "v2_5_sector.png")

fig, ax = plt.subplots(figsize=(11, 3.3))
d = R["앙상블 3개월보유 + 덧씌움"] - R["모멘텀 3개월보유 + 덧씌움"]
m = d.rolling(36).mean() * 1200
ax.plot(m, color=RED, lw=1.5)
ax.axhline(0, color="k", lw=.8)
ax.fill_between(m.index, 0, m, color=RED, alpha=.15)
ax.set_ylabel("최근 36개월 초과 (연 %p)")
ax.grid(alpha=.3)
save(fig, "v2_6_roll.png")
