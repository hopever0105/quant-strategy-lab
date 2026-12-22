# -*- coding: utf-8 -*-
"""캐시 우드 보고서 그림(v2_). 값은 results/v2_mcapfix/ 파일 그대로. 실행: python v2_charts.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
RES, CH = HERE / "results" / "v2_mcapfix", HERE / "charts" / "v2_mcapfix"
BLUE, ORANGE, GREEN, GREY, RED = "#2F5597", "#ED7D31", "#548235", "#999999", "#C00000"


def rd(f, **k):
    return pd.read_csv(RES / f, encoding="utf-8-sig", **k)


def save(fig, n):
    fig.tight_layout()
    fig.savefig(CH / n, dpi=150)
    plt.close(fig)


D = rd("4_daily.csv", index_col=0, parse_dates=True)
F = rd("6_daily.csv", index_col=0, parse_dates=True)
FX = "페이스북 채움 + 넷플릭스 바로잡음|"

# 1 누적
fig, ax = plt.subplots(figsize=(11, 5))
for lab, r, c, lw in (("혁신 성장 규칙", F[FX + "기본"], RED, 2), ("업종 + 연구개발만", F[FX + "업종 + R&D"], ORANGE, 1.6), ("QQQ", D["QQQ"], BLUE, 1.6), ("SPY", D["SPY"], GREY, 1.6)):
    v = (1 + r).cumprod()
    ax.plot(v, color=c, lw=lw, label=f"{lab} ({v.iloc[-1]:.1f}배)")
ax.set_yscale("log")
ax.set_yticks([1, 2, 5, 10, 20])
ax.set_yticklabels(["1", "2", "5", "10", "20"])
ax.set_ylabel("1로 시작한 누적 가치 (로그)")
ax.grid(alpha=.3)
ax.legend()
save(fig, "v2_1_nav.png")

# 2 조건 분해
U = rd("1_us_rows.csv", index_col=0)
T = rd("4_core.csv")
q = T[(T["전략"] == "QQQ") & (T["구간"] == "전체")]["CAGR"].iloc[0]
s = T[(T["전략"] == "SPY") & (T["구간"] == "전체")]["CAGR"].iloc[0]
print(list(U.index))
nm = [("혁신 업종 전체", "혁신 업종 전체\n(110종목)"), ("업종 + 매출 성장만", "업종 + 성장\n(36종목)"), ("업종 + R&D만", "업종 + 연구개발\n(43종목)"), ("기본", "셋 다: 기본\n(20종목)")]
fig, ax = plt.subplots(figsize=(10, 4.4))
v = [U.loc[a, "CAGR"] * 100 for a, _ in nm]
b = ax.bar([x for _, x in nm], v, color=[GREY, ORANGE, GREEN, RED], width=.55)
for r, x in zip(b, v):
    ax.text(r.get_x() + r.get_width() / 2, x - 1.6, f"{x:.1f}%", ha="center", color="white", fontweight="bold")
ax.axhline(q * 100, color=BLUE, ls="--", label=f"QQQ {q * 100:.1f}%")
ax.axhline(s * 100, color="black", ls=":", label=f"SPY {s * 100:.1f}%")
ax.set_ylim(0, 26)
ax.set_ylabel("연수익률 (%)")
ax.legend(loc="upper left", ncol=2)
save(fig, "v2_2_parts.png")

# 3 무작위
Z, R = rd("4_random_dist.csv"), rd("4_random.csv")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
x = R[(R["전략"] == "기본") & (R["무작위"] == "한번 뽑으면 이어 갖기")].iloc[0]
for ax, k, a, p, t in ((axs[0], "", "실제", "백분위", "그대로 비교"), (axs[1], "|제거", "실제 제거 뒤", "제거 뒤 백분위", "양쪽 모두 최고 공헌 5% 종목을 뺀 뒤")):
    ax.hist(Z["기본|한번 뽑으면 이어 갖기" + k] * 100, bins=30, color="#BFBFBF")
    ax.axvline(x[a] * 100, color=RED, lw=2, label=f"규칙 {x[a] * 100:.1f}% (무작위의 {x[p] * 100:.0f}%보다 위)")
    ax.set_title(t)
    ax.set_xlabel("연수익률 (%)")
    ax.set_xlim(9, 26)
    ax.set_ylim(0, 70)
    ax.legend(fontsize=9, loc="upper right")
axs[0].set_ylabel("무작위 포트폴리오 수 (500개 중)")
save(fig, "v2_3_random.png")

# 4 금리
G = rd("4_regime.csv")
G = G[G["전략"] == "기본"]
fig, ax = plt.subplots(figsize=(10, 4.2))
i = np.arange(3)
for d, c, k in ((-.18, GREEN, "하락기"), (.18, RED, "상승기")):
    bb = ax.bar(i + d, G[k] * 100, .34, color=c, label=f"금리 {k}")
    for r, y in zip(bb, G[k] * 100):
        ax.text(r.get_x() + .17, y + .15, f"{y:+.1f}%p", ha="center", fontsize=9)
ax.set_xticks(i)
ax.set_xticklabels(["SPY 대비", "QQQ 대비", "혁신 업종 전체 대비"])
ax.set_ylabel("연 초과수익 (%p)")
ax.axhline(0, color="black", lw=.7)
ax.set_ylim(-1, 11.5)
ax.legend()
save(fig, "v2_4_regime.png")

# 5 ARKK
K = rd("4_arkk_daily.csv", index_col=0, parse_dates=True).iloc[:, 0]
fig, ax = plt.subplots(figsize=(11, 4.6))
for lab, r, c in (("ARKK 실제 펀드", K, "#7030A0"), ("혁신 성장 규칙", F[FX + "기본"].reindex(K.index), RED), ("QQQ", D["QQQ"].reindex(K.index), BLUE)):
    v = (1 + r).cumprod()
    ax.plot(v, color=c, lw=1.7, label=f"{lab} ({v.iloc[-1]:.1f}배)")
ax.set_ylabel("2014-11을 1로 둔 누적 가치")
ax.grid(alpha=.3)
ax.legend()
save(fig, "v2_5_arkk.png")

# 6 연도별 초과
A = pd.DataFrame({"r": F[FX + "기본"], "q": D["QQQ"]})
Y = (1 + A).groupby(A.index.year).prod() - 1
e = (Y["r"] - Y["q"]) * 100
fig, ax = plt.subplots(figsize=(11, 3.9))
ax.bar(e.index.astype(str), e, color=[GREEN if x > 0 else RED for x in e])
for k, x in enumerate(e):
    ax.text(k, x + (.4 if x > 0 else -1.5), f"{x:+.1f}", ha="center", fontsize=8.5)
ax.axhline(0, color="black", lw=.7)
ax.set_ylim(min(e) - 3, max(e) + 3)
ax.set_ylabel("QQQ 대비 (%p)")
save(fig, "v2_6_yearly.png")

# 7 기여
C = rd("1_us_contrib.csv", index_col=0).iloc[:, 0].head(12)[::-1]
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.barh(C.index, C, color=[RED if t in ("NVDA", "NFLX", "AMD", "CRM") else GREY for t in C.index])
ax.set_xlabel("15년 동안 보탠 몫 (분기 수익 × 비중의 합)")
save(fig, "v2_7_contrib.png")

# 8 격자
g = rd("2_us_grid_oos.csv")
fig, ax = plt.subplots(figsize=(8.5, 4.3))
ax.scatter(g["앞알파"] * 100, g["뒤알파"] * 100, color=BLUE, s=45)
b = g.sort_values("앞알파").iloc[-1]
ax.annotate("앞 구간 1등 → 뒤 구간 9등", (b["앞알파"] * 100, b["뒤알파"] * 100), xytext=(-170, -66), textcoords="offset points", arrowprops=dict(arrowstyle="->"))
ax.set_xlabel("2011~2018년 6요인 알파 (연 %)")
ax.set_ylabel("2019~2026년 6요인 알파 (연 %)")
ax.axhline(0, color="black", lw=.7)
ax.set_xlim(0, 5.6)
ax.set_ylim(0, 12)
ax.grid(alpha=.3)
save(fig, "v2_8_grid.png")
Y2 = (1 + pd.DataFrame({"규칙": F[FX + "기본"], "업종+R&D": F[FX + "업종 + R&D"], "혁신 업종 전체": F[FX + "혁신 업종 전체"], "QQQ": D["QQQ"], "SPY": D["SPY"]})).groupby(D.index.year).prod() - 1
Y2.to_csv(RES / "6_yearly.csv", encoding="utf-8-sig")
print(Y2.round(3), (Y2["규칙"] > Y2["QQQ"]).sum(), (Y2["규칙"] > Y2["SPY"]).sum())
