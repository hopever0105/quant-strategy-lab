# -*- coding: utf-8 -*-
"""장기 고배당주 보고서 그림(v2_). 값은 results/ 파일 그대로. 실행: python v2_charts.py"""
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
BLUE, ORANGE, GREEN, GREY, RED = "#2F5597", "#ED7D31", "#548235", "#999999", "#C00000"


def rd(f, **k):
    return pd.read_csv(RES / f, encoding="utf-8-sig", **k)


def save(fig, n):
    fig.tight_layout()
    fig.savefig(CH / n, dpi=150)
    plt.close(fig)


def nav(items, n, h=4.8):
    fig, ax = plt.subplots(figsize=(11, h))
    for lab, r, c in items:
        v = (1 + r.dropna()).cumprod()
        ax.plot(v, color=c, lw=1.7, label=f"{lab} ({v.iloc[-1]:.1f}배)")
    ax.set_yscale("log")
    ax.set_yticks([.5, 1, 2, 4, 8])
    ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_ylabel("1로 시작한 누적 가치 (로그)")
    ax.grid(alpha=.3)
    ax.legend()
    save(fig, n)


D = rd("4_us_daily.csv", index_col=0, parse_dates=True)
K = rd("4_kr_daily.csv", index_col=0, parse_dates=True)
nav([("최종: 이익 필터 없음, 업종 안 순위", D["최종"], RED), ("처음 규칙: 이익 감소 회사 제외", D["처음 기본"], ORANGE), ("SPY", D["SPY"], BLUE), ("SCHD", D["SCHD"], GREY)], "v2_1_us_nav.png")
nav([("고배당 20종목 (이익 필터 있음)", K["최종(이익 필터)"], RED), ("이익 필터 없음", K["이익 필터 없음"], ORANGE), ("코스피", K["코스피"], BLUE)], "v2_4_kr_nav.png", 4.2)

# 2 이익 필터: 미국·한국
A1 = rd("1_rev1_summary.csv")
A1 = A1[A1["구간"] == "전체"].drop_duplicates(["시장", "전략"]).set_index(["시장", "전략"])["CAGR"] * 100
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, mk, idx, nm in ((axs[0], "미국", 14.2, "SPY"), (axs[1], "한국", 10.5, "코스피")):
    x = A1[mk]
    f = lambda s: x[[i for i in x.index if s in i][0]]
    v = [f("함정 필터 없음"), f("순이익 > 0만"), f("기본")]
    b = ax.bar(["이익 조건 없음", "흑자만", "흑자이고\n이익 증가"], v, color=[GREEN, ORANGE, RED], width=.55)
    for r, q in zip(b, v):
        ax.text(r.get_x() + r.get_width() / 2, q + .3, f"{q:.1f}%", ha="center", fontsize=9)
    ax.axhline(idx, color="k", ls="--", lw=1, label=f"{nm} {idx}%")
    ax.set_title(mk)
    ax.set_ylim(0, 21)
    ax.legend(loc="upper right")
axs[0].set_ylabel("연수익률 (%)")
save(fig, "v2_2_filter.png")

# 3 통과 vs 탈락, 상위 vs 하위
L = rd("1_ls_us.csv", index_col=0, parse_dates=True)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, (a, la, b, lb, t) in zip(axs, [("hi", "배당수익률 상위 30%", "lo", "하위 30%", "배당을 주는 S&P500 전체"), ("fail", "이익 감소·적자·과다 배당", "pass", "이익이 늘어난 회사", "그중 배당수익률 상위 30% 안에서")]):
    for c, l, col in ((a, la, RED), (b, lb, GREY)):
        v = (1 + L[c].dropna()).cumprod()
        ax.plot(v, color=col, lw=1.6, label=f"{l} ({v.iloc[-1]:.1f}배)")
    ax.set_title(t)
    ax.grid(alpha=.3)
    ax.legend()
axs[0].set_ylabel("1로 시작한 누적 가치 (비용 전)")
save(fig, "v2_3_ls.png")

# 5 무작위
U, KD = rd("4_us_random_dist.csv"), rd("4_kr_random_dist.csv")
UR, KR = rd("4_us_random.csv").set_index("전략").loc["최종"], rd("4_kr_random.csv").set_index(["비교 대상", "전략"]).loc[("통과 종목", "최종(이익 필터)")]
fig, axs = plt.subplots(2, 2, figsize=(11, 6))
for ax, x, v, q, t in ((axs[0, 0], U["그대로"], UR["그대로 실제"], UR["그대로 백분위"], "미국 최종: 그대로"), (axs[0, 1], U["제거"], UR["5% 제거 실제"], UR["5% 제거 백분위"], "미국 최종: 최고 5%를 양쪽에서 뺌"),
                       (axs[1, 0], KD["통과 종목"], KR["실제"], KR["백분위"], "한국: 그대로"), (axs[1, 1], KD["통과 종목|제거"], KR["실제 제거 뒤"], KR["제거 뒤 백분위"], "한국: 최고 5%를 양쪽에서 뺌")):
    ax.hist(x * 100, bins=30, color="#BFBFBF")
    ax.axvline(v * 100, color=RED, lw=2, label=f"규칙 {v * 100:.1f}% (무작위의 {q * 100:.0f}%보다 위)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.set_title(t, fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
for a in axs[1]:
    a.set_xlabel("연수익률 (%)")
save(fig, "v2_5_random.png")

# 6 신호 해별
V = rd("4_us_vintage.csv")
fig, ax = plt.subplots(figsize=(11, 3.9))
x = np.arange(len(V))
for k, (c, l, col) in enumerate((("최종", "최종 20종목", RED), ("후보 전체", "후보 전체 (배당 3년 유지)", GREY), ("SPY", "SPY", BLUE))):
    ax.bar(x + (k - 1) * .27, V[c] * 100, .27, color=col, label=l)
ax.axhline(0, color="k", lw=.8)
ax.set_xticks(x)
ax.set_xticklabels([f"{str(h)[2:]}년" for h in V["해"]])
ax.set_xlabel("3월 말에 산 해 (다음 해 3월 말까지 보유, 26년은 11월까지)")
ax.set_ylabel("보유 수익률 (%)")
ax.legend()
save(fig, "v2_6_vintage.png")

# 7 교체 달
M4, MK = rd("4_us_month.csv"), rd("2_month_luck.csv")
MK = MK[(MK["시장"] == "한국") & (MK["설정"] == "기본")]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
x = np.arange(4)
for k, (c, col) in enumerate((("최종", RED), ("처음 기본", ORANGE), ("후보 전체", GREY))):
    b = axs[0].bar(x + (k - 1) * .27, M4[c] * 100, .27, color=col, label=c)
    if k == 0:
        for r in b:
            axs[0].text(r.get_x() + r.get_width() / 2, r.get_height() + .2, f"{r.get_height():.1f}", ha="center", fontsize=8)
axs[0].axhline(M4["SPY"][0] * 100, color="k", ls="--", lw=1, label=f"SPY {M4['SPY'][0] * 100:.1f}%")
axs[0].set_xticks(x)
axs[0].set_xticklabels([f"{q}월" for q in M4["달"]])
axs[0].set_title("미국 (2014년부터)")
axs[0].set_ylabel("연수익률 (%)")
b = axs[1].bar([f"{q}월" for q in MK["달"]], MK["CAGR"] * 100, color=RED, width=.5, label="이익 필터 있는 20종목")
for r in b:
    axs[1].text(r.get_x() + r.get_width() / 2, r.get_height() + .2, f"{r.get_height():.1f}", ha="center", fontsize=8)
axs[1].axhline(9.9, color="k", ls="--", lw=1, label="코스피 9.9%")
axs[1].set_title("한국 (2018년부터)")
for a in axs:
    a.set_ylim(0, 23)
    a.legend(fontsize=8, loc="upper right")
save(fig, "v2_7_month.png")

# 8 연도별 초과
YU, YK = rd("3_yearly_us.csv", index_col=0), rd("3_yearly_kr.csv", index_col=0)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
for ax, d, t in ((axs[0], YU["최종(업종 안)"] - YU["SPY"], "미국 최종 - SPY"), (axs[1], YK["한국 고배당"] - YK["코스피"], "한국 - 코스피")):
    d = d.dropna() * 100
    ax.bar([str(i)[2:4] for i in d.index], d, color=[GREEN if q > 0 else RED for q in d])
    ax.axhline(0, color="k", lw=.8)
    ax.set_title(t, fontsize=10)
    ax.set_xlabel("연도")
axs[0].set_ylabel("초과수익 (%p)")
save(fig, "v2_8_yearly.png")
