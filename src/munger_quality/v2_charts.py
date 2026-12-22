# -*- coding: utf-8 -*-
"""B-17 찰리 멍거 보고서용 새 그림 (v2_)
값은 시가총액을 고친 자료로 돌린 work/v2_mcapfix/ret*.pkl 과 results/v2_mcapfix/*.csv 그대로(전략 수익률 새 계산 없음).
미국은 실제로 종목을 산 2013-04 이후만 그린다.
실행: python v2_charts.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ackman_13f"))
import ack_lib as A  # noqa: E402  (시세 캐시 읽기만)

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
RES, CH, WORK = HERE / "results" / "v2_mcapfix", HERE / "charts", HERE / "work" / "v2_mcapfix"
BLUE, ORANGE, GREEN, GREY = "#2F5597", "#ED7D31", "#548235", "#999999"
R = pd.read_pickle(WORK / "ret3.pkl")
A0 = "2013-04-02"
SPY = A.adj("SPY").pct_change().dropna()[A0:]
RSP = A.adj("RSP").pct_change().dropna()[A0:]
KOSPI = A.kr_ctx()[1]["bench"][R["rK"].index[0]:R["rK"].index[-1]]


def rd(f, **k):
    return pd.read_csv(RES / f, encoding="utf-8-sig", **k)


def cum(ax, series, title, ticks):
    for name, v, col, lw in series:
        c = (1 + v.fillna(0)).cumprod()
        ax.plot(c, label=f"{name} ({c.iloc[-1]:.1f}배)", color=col, lw=lw)
    ax.set_yscale("log")
    ax.set_yticks(ticks)
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}배"))
    ax.get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CH / name, dpi=150)
    plt.close(fig)
    print("저장", name)


fig, ax = plt.subplots(figsize=(11, 4.8))
cum(ax, [("기본(ROIC 순위 + 조건)", R["rB"][A0:], BLUE, 1.4), ("결합 점수(ROIC + 이익수익률)", R["rC"][A0:], ORANGE, 1.4),
         ("RSP 동일가중 S&P500", RSP, GREY, 1.1), ("SPY", SPY, "black", 1.2)], "미국 15종목 — 누적 (2013-04~, 로그, 비용 뒤)", [1, 2, 3, 5, 7])
save(fig, "v2_1_us_cum.png")

fig, ax = plt.subplots(figsize=(11, 4.8))
cum(ax, [("기본(3년 평균 ROIC)", R["rK"], BLUE, 1.4), ("1년 ROIC", R["r1"], GREEN, 1.1), ("결합 점수", R["rKC"], ORANGE, 1.1),
         ("코스피", KOSPI, "black", 1.2)], "한국 15종목 — 누적 (2015-05~, 로그, 비용 뒤)", [0.7, 1, 1.5, 2, 3])
save(fig, "v2_2_kr_cum.png")

fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for ax, f, t in [(axs[0], "1_ls_us_p_roic3.csv", "미국 S&P500 시총 상위 절반"), (axs[1], "1_ls_kr_roic3.csv", "한국 시총 상위 200")]:
    d = rd(f, index_col=0, parse_dates=True).fillna(0)
    for c, n, col in [("hi", "ROIC 상위 30%", BLUE), ("lo", "ROIC 하위 30%", ORANGE)]:
        x = (1 + d[c]).cumprod()
        ax.plot(x, label=f"{n} ({x.iloc[-1]:.1f}배)", color=col, lw=1.2)
    ax.set_title(t + " (분기 교체, 비용 전)", fontsize=10)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
save(fig, "v2_3_roic_long_short.png")

G = rd("4_grid.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, mk, b, bn in [(axs[0], "미국", 14.2, "SPY"), (axs[1], "한국", 8.9, "코스피")]:
    M = G[G["시장"] == mk].pivot(index="ROIC", columns="가격", values="CAGR").values * 100
    N = G[G["시장"] == mk].pivot(index="ROIC", columns="가격", values="종목").values
    ax.imshow(M - b, cmap="RdBu", vmin=-12, vmax=12, aspect="auto")
    for i in range(3):
        for j in range(3):
            dark = abs(M[i, j] - b) > 8
            ax.text(j, i, f"{M[i, j]:.1f}%\n(평균 {N[i, j]:.0f}종목)", ha="center", va="center", fontsize=11, color="white" if dark else "black")
    ax.set_xticks(range(3), ["비쌈", "중간", "쌈"])
    ax.set_yticks(range(3), ["ROIC 낮음", "ROIC 중간", "ROIC 높음"])
    ax.set_title(f"{mk} (파랑: {bn} {b}%보다 높음)", fontsize=11)
save(fig, "v2_4_grid.png")

mu, mk_ = rd("4_us_month_common.csv"), rd("2_month_luck.csv")
fig, axs = plt.subplots(1, 2, figsize=(13, 3.9))
w = 0.38
for ax, d, b, bn, t in [(axs[0], mu, 14.2, "SPY", "미국 (네 달 모두 2013-07 이후)"),
                        (axs[1], mk_[mk_["시장"] == "한국"], 8.9, "코스피(4월 교체 기간)", "한국 (교체 달부터 2026-10까지)")]:
    x = d.pivot(index="달", columns="규칙", values="CAGR") * 100
    i = np.arange(len(x))
    for k, (c, n, col) in enumerate([("기본", "기본", BLUE), ("결합", "결합 점수", ORANGE)]):
        bb = ax.bar(i + (k - 0.5) * w, x[c], w, color=col, label=n)
        ax.bar_label(bb, fmt="%.1f", fontsize=9)
    ax.axhline(b, color="k", ls="--", lw=1, label=f"{bn} {b}%")
    ax.set_xticks(i, [f"{m}월 말" for m in x.index])
    ax.set_ylim(0, max(b, x.max().max()) * 1.35)
    ax.set_title(t + " 연수익(%)", fontsize=10)
    ax.legend(fontsize=9, ncol=3, loc="upper right")
save(fig, "v2_5_month.png")

SM = rd("4_random_summary.csv")
ru, rk = rd("4_random_us_pool.csv"), rd("4_random_kr_pool.csv")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, d, i, t in [(axs[0], ru, 0, "미국 기본"), (axs[1], ru, 1, "미국 결합 점수"), (axs[2], rk, 2, "한국 기본")]:
    s = SM.iloc[i]
    ax.hist(d["CAGR"] * 100, bins=30, color="#BFBFBF")
    ax.axvline(s["CAGR"] * 100, color="#C00000", lw=2)
    ax.axvline(s["무작위중앙"] * 100, color="k", ls="--", lw=1)
    ax.set_title(f"{t} vs 무작위 15종목", fontsize=10)
    ax.set_xlabel(f"연수익 % (빨강 실제 {s['CAGR']:.1%}, 점선 무작위 중앙 {s['무작위중앙']:.1%}, 백분위 {s['백분위']:.0%})", fontsize=8.5)
save(fig, "v2_6_random_hist.png")

YU, YK = rd("3_yearly_us.csv", index_col=0).loc[2014:], rd("3_yearly_kr.csv", index_col=0)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
i = np.arange(len(YU))
axs[0].bar(i - w / 2, (YU["미국 기본"] - YU["SPY"]) * 100, w, color=BLUE, label="기본")
axs[0].bar(i + w / 2, (YU["미국 결합 점수(최종)"] - YU["SPY"]) * 100, w, color=ORANGE, label="결합 점수")
axs[0].set_xticks(i, YU.index, fontsize=8)
axs[0].set_title("미국: SPY 대비 초과 수익 (%p)")
i = np.arange(len(YK))
axs[1].bar(i, (YK["한국 기본(최종)"] - YK["코스피"]) * 100, 0.6, color=BLUE, label="기본")
axs[1].set_xticks(i, YK.index, fontsize=8)
axs[1].set_title("한국: 코스피 대비 초과 수익 (%p)")
for ax in axs:
    ax.axhline(0, color="k", lw=0.8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
save(fig, "v2_7_yearly_excess.png")
