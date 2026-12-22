# -*- coding: utf-8 -*-
"""그린버그 보고서 그림(v2_). 값은 results/ 파일과 work/ret3.pkl(최종 일별 수익) 그대로. 실행: python v2_charts.py"""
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
nav([("현금흐름 가치 30종목", D["원래|30종목"], RED), ("15종목 기본", D["원래|기본 15종목"], ORANGE), ("SPY", D["SPY"], BLUE), ("RSP", D["RSP"], GREY)], "v2_1_us_nav.png")
R = pd.read_pickle(HERE / "work" / "ret3.pkl")
KY = rd("3_yearly_kr.csv", index_col=0)

# 2 조건 세기: 미국·한국
A1 = rd("1_rev1_summary.csv")
A1 = A1[A1["구간"] == "전체"].set_index(["시장", "전략"])["CAGR"] * 100
fig, axs = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
for ax, mk, b0, bm, bl in ((axs[0], "미국", "기본(고친 패널)", 14.1, "SPY 14.1%"), (axs[1], "한국", "기본(FCF 수익률, 15, 연 1회)", 8.9, "코스피 8.9%")):
    v = [A1[mk, "ROE 조건 없음"], A1[mk, b0], A1[mk, "ROE 강화(백분위 ≥ 70)"], A1[mk, "FCF·ROE 반반 점수"]]
    bb = ax.bar(["ROE 조건\n없음", "ROE 상위\n50% (기본)", "ROE 상위\n30%", "현금흐름과\nROE 반반"], v, color=[GREY, RED, GREEN, BLUE], width=.6)
    for r, x in zip(bb, v):
        ax.text(r.get_x() + .3, x + .25, f"{x:.1f}%", ha="center")
    ax.axhline(bm, color="black", ls="--", lw=1, label=bl)
    ax.set_title(mk)
    ax.set_ylim(0, 18)
    ax.legend(loc="upper right")
axs[0].set_ylabel("연수익률 (%)")
save(fig, "v2_2_roe.png")

# 3 롱숏
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, t, f in ((axs[0], "미국 (시총 상위 절반)", "1_ls_us_p_fcf_yield.csv"), (axs[1], "한국 (시총 상위 200)", "1_ls_kr_fy.csv")):
    x = rd(f, index_col=0, parse_dates=True).fillna(0)
    for c, l, col in (("hi", "현금흐름 대비 싼 30%", RED), ("lo", "비싼 30%", GREY)):
        v = (1 + x[c]).cumprod()
        ax.plot(v, color=col, label=f"{l} ({v.iloc[-1]:.1f}배)")
    ax.set_title(t)
    ax.legend()
    ax.grid(alpha=.3)
axs[0].set_ylabel("1로 시작한 누적 가치 (비용 전)")
save(fig, "v2_3_ls.png")

# 4 교체 달
Mo = rd("2_month_luck.csv")
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
u = Mo[Mo["시장"] == "미국"].pivot(index="달", columns="설정", values="CAGR_2013부터") * 100
i = np.arange(len(u))
for d, c, col, l in ((-.2, "기본", ORANGE, "15종목 기본"), (.2, "30종목", RED, "30종목")):
    axs[0].bar(i + d, u[c], .38, color=col, label=l)
axs[0].axhline(14.7, color="black", ls="--", lw=1, label="SPY 14.7%")
axs[0].set_xticks(i)
axs[0].set_xticklabels([f"{m}월" for m in u.index])
axs[0].set_title("미국 (2013년부터)")
v = [12.3, 9.3, 7.4, 6.9, 3.2]
axs[1].bar(["4월", "5월", "6월", "7월", "10월"], v, color=RED, width=.55, label="너무 싼 종목 뺀 15종목")
for k, x in enumerate(v):
    axs[1].text(k, x + .2, f"{x:.1f}%", ha="center")
axs[1].axhline(10.4, color="black", ls="--", lw=1, label="코스피 10.4%")
axs[1].set_title("한국 (2016년부터)")
axs[0].set_ylabel("연수익률 (%)")
axs[0].set_ylim(0, 22)
for ax in axs:
    ax.legend(loc="upper right", fontsize=9)
save(fig, "v2_4_month.png")

# 5 무작위
UD, KD = rd("4_us_random_dist.csv"), rd("4_kr_random_dist.csv")
ur, kr = rd("4_us_random.csv").set_index("전략"), rd("4_kr_random.csv").set_index("전략")
fig, axs = plt.subplots(2, 2, figsize=(11, 6.2))
for ax, z, x, t in ((axs[0, 0], UD["30종목"], ur.loc["30종목", ["실제", "백분위"]], "미국 30종목: 그대로"), (axs[0, 1], UD["30종목|제거"], ur.loc["30종목", ["실제 제거 뒤", "제거 뒤 백분위"]], "미국 30종목: 최고 5%를 양쪽에서 뺌"),
                    (axs[1, 0], KD["그대로"], kr.loc["상한 20%", ["실제", "백분위"]], "한국 15종목: 그대로"), (axs[1, 1], KD["제거"], kr.loc["상한 20%", ["실제 제거 뒤", "제거 뒤 백분위"]], "한국 15종목: 최고 5%를 양쪽에서 뺌")):
    ax.hist(z * 100, bins=32, color="#BFBFBF")
    ax.axvline(x.iloc[0] * 100, color=RED, lw=2, label=f"규칙 {x.iloc[0] * 100:.1f}% (무작위의 {x.iloc[1] * 100:.0f}%보다 위)")
    ax.set_title(t, fontsize=10.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(fontsize=8.5, loc="upper left")
axs[1, 0].set_xlabel("연수익률 (%)")
axs[1, 1].set_xlabel("연수익률 (%)")
save(fig, "v2_5_random.png")

# 6 한국 누적
k = pd.read_csv(RES / "3_yearly_kr.csv", index_col=0)
import gb_lib as M  # noqa: E402
_, KR = M.A.kr_ctx()
nav([("너무 싼 종목 뺀 15종목", R["rK"], RED), ("15종목 기본", R["rKB"], ORANGE), ("코스피", KR["bench"][R["rK"].index[0]:R["rK"].index[-1]], BLUE)], "v2_6_kr_nav.png", 4.4)

# 7 연도별 초과
Y = rd("3_yearly_us.csv", index_col=0)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8))
for ax, e, t in ((axs[0], (Y["최종 30종목"] - Y["SPY"]) * 100, "미국 30종목 - SPY"), (axs[1], (KY["최종 상한 20%"] - KY["코스피"]) * 100, "한국 15종목(너무 싼 것 제외) - 코스피")):
    ax.bar([str(y)[2:] for y in e.index], e, color=[GREEN if x > 0 else RED for x in e])
    ax.axhline(0, color="black", lw=.7)
    ax.set_title(t, fontsize=10.5)
    ax.set_xlabel("연도")
axs[0].set_ylabel("초과수익 (%p)")
save(fig, "v2_7_yearly.png")
