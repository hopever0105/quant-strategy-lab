# -*- coding: utf-8 -*-
"""B-16 빌 애크먼 보고서용 새 그림 (v2_)
원래 charts/v2_mcapfix/*.png 는 범례에 내부 약칭(A1·B3·C 등)이 찍혀 있어 풀어 쓴 이름으로 다시 그린다.
값은 그대로: 시가총액을 고친 패널로 돌린 work/v2_mcapfix/ret*.pkl 과 results/v2_mcapfix/*.csv (전략 수익률 새 계산 없음).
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
sys.path.insert(0, str(HERE))
import ack_lib as A  # noqa: E402  (시세 캐시 읽기만)

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
RES, CH, WORK = HERE / "results" / "v2_mcapfix", HERE / "charts", HERE / "work" / "v2_mcapfix"
r0 = pd.read_pickle(WORK / "ret0.pkl")
r1 = pd.read_pickle(WORK / "ret1.pkl")
r2 = pd.read_pickle(WORK / "ret2.pkl")
r3 = pd.read_pickle(WORK / "ret3.pkl")
SPY = r0["SPY"].dropna()
BLUE, ORANGE, GREEN, GREY = "#2F5597", "#ED7D31", "#548235", "#999999"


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


# 1. 13F 따라 사기 누적
c13 = r1["c13"]
s0 = c13["A1 기본"].index[0]
fig, ax = plt.subplots(figsize=(11, 5))
ax.axvspan(s0, pd.Timestamp("2015-08-14"), color="grey", alpha=0.13)
cum(ax, [("전체 복제", c13["A1 기본"], BLUE, 1.4), ("비중 상위 3종목", c13["A3 상위 3"], ORANGE, 1.2),
         ("신규 편입만 4분기 보유", c13["A5 신규 4분기 보유"], GREEN, 1.2), ("SPY", SPY[s0:], "black", 1.2)],
    "Pershing Square 13F 공시일 따라 사기 — 누적 (로그, 비용 뒤)", [1, 2, 3, 5, 10])
ax.text(pd.Timestamp("2012-02-01"), 0.83, "회색: 시세 없는 종목을 SPY로 대신한 구간", fontsize=9)
ax.set_ylim(0.78, 14)
save(fig, "v2_1_13f_cum.png")

# 2. SPY 대체 비중
rec = pd.read_csv(RES / "0_book_records.csv", encoding="utf-8-sig")
x = rec[(rec["start"] == "공시일") & rec["book"].str.startswith("A1")].copy()
y = x.groupby(pd.to_datetime(x["t0"]).dt.year)["spy_sub"].mean() * 100
fig, ax = plt.subplots(figsize=(9, 3.2))
b = ax.bar(y.index, y.values, color=GREY)
for xi, v in y.items():
    if v > 0.05:
        ax.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
ax.set_xticks(list(y.index))
ax.set_ylim(0, 72)
ax.set_ylabel("비중 (%)")
ax.set_title("시세가 없어 SPY로 대신한 비중 (연도별 분기 평균)")
save(fig, "v2_2_missing_weight.png")

# 3. 실제 보유 특징
TR = pd.read_csv(RES / "1_traits.csv", encoding="utf-8-sig")
lab = {"pr_mcap": "시가총액", "pr_roe": "자기자본이익률", "pr_r12m": "12개월 수익률", "pr_rev_g_ttm": "매출 성장률", "pr_vol60": "60일 변동성",
       "pr_fcf_margin": "잉여현금흐름 이익률", "pr_op_margin": "영업이익률", "pr_debt_equity": "부채/자본", "pr_gross_margin": "매출총이익률",
       "pr_fcf_yield": "잉여현금흐름 수익률(높을수록 쌈)", "pr_bm": "장부가/시가총액(높을수록 쌈)"}
med = TR[list(lab)].median().rename(lab)[::-1]
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.barh(med.index, med.values - 50, left=50, color=["#C00000" if v < 50 else BLUE for v in med.values])
for i, v in enumerate(med.values):
    ax.text(v + (1 if v >= 50 else -1), i, f"{v:.0f}", va="center", ha="left" if v >= 50 else "right", fontsize=9)
ax.axvline(50, color="k", lw=1)
ax.set_xlim(0, 100)
ax.set_xlabel("그 분기 S&P500 안 백분위 (50 = 보통)")
ax.set_title("실제 보유 종목의 특징 백분위 중앙값 (13F 보유 210건)")
save(fig, "v2_3_traits.png")

# 4. 미국 프로필 누적
rB = r3["rB"]
rsp = A.adj("RSP").pct_change().dropna()[rB.index[0]:]
fig, ax = plt.subplots(figsize=(11, 5))
cum(ax, [("공개 철학 프로필", rB, BLUE, 1.4), ("공개 철학 프로필 + 업종 제외", r3["rB3"], ORANGE, 1.1),
         ("실제 보유 닮은꼴(2012-04~)", r2["lk"], GREEN, 1.2), ("RSP 동일가중 S&P500", rsp, GREY, 1.1), ("SPY", SPY[rB.index[0]:], "black", 1.2)],
    "미국 '그 사람 없이' 프로필 — 누적 (로그, 비용 뒤)", [1, 2, 3, 5, 10])
save(fig, "v2_4_us_profile_cum.png")

# 5. 한국 프로필 누적
bi = A.kr_ctx()[1]["bench"]
rC = r3["rC"]
fig, ax = plt.subplots(figsize=(11, 4.8))
cum(ax, [("공개 철학 프로필(분기 교체)", r1["k"]["C 기본"], GREY, 1.1), ("연 1회 교체", r3["rC0"], BLUE, 1.2),
         ("연 1회 교체 + 업종 제외", rC, ORANGE, 1.4), ("코스피", bi[rC.index[0]:rC.index[-1]], "black", 1.2)],
    "한국 '그 사람 없이' 프로필 — 누적 (로그, 비용 뒤)", [0.7, 1, 1.5, 2, 3, 4])
save(fig, "v2_5_kr_profile_cum.png")

# 6. 무작위 대조
S0 = pd.read_csv(RES / "0b_summary.csv", encoding="utf-8-sig")
S3 = pd.read_csv(RES / "3_rev3_summary.csv", encoding="utf-8-sig")


def cagr3(name):
    return S3[(S3["전략"] == name) & (S3["구간"] == "전체")]["CAGR"].iloc[0]


items = [("1_random_prof.csv", S0[S0["전략"] == "B 미국 프로필"]["CAGR"].iloc[0], "미국 프로필\nvs S&P500 시총 상위 절반 무작위 10종목"),
         ("3_random_us_sector.csv", cagr3("B3 최종(업종 5개 제외, 10종목)"), "미국 프로필 + 업종 제외\nvs 같은 업종 제외 무작위 10종목"),
         ("3_random_kr_sector.csv", cagr3("C 최종(연 1회 + 업종 제외)"), "한국 연 1회 + 업종 제외\nvs 같은 업종 제외 무작위 10종목")]
fig, axs = plt.subplots(1, 3, figsize=(13, 4))
for ax, (f, real, t) in zip(axs, items):
    d = pd.read_csv(RES / f, encoding="utf-8-sig")["CAGR"].dropna()
    pct = (d < real).mean() * 100
    ax.hist(d * 100, bins=30, color="#BFBFBF")
    ax.axvline(real * 100, color="#C00000", lw=2)
    ax.axvline(d.median() * 100, color="k", lw=1, ls="--")
    ax.set_title(t, fontsize=10)
    ax.set_xlabel(f"연수익 % (빨강 실제 {real:.1%}, 점선 무작위 중앙 {d.median():.1%}, 백분위 {pct:.0f}%)", fontsize=9)
    print(f, f"실제 {real:.4f} 중앙 {d.median():.4f} 백분위 {pct:.1f}")
save(fig, "v2_6_random_hist.png")

# 7. 종목 기여
C = pd.read_csv(RES / "1_contrib_13f.csv", index_col=0, encoding="utf-8-sig").iloc[:, 0].sort_values()
C = C[C.abs() >= 0.01] * 100
fig, ax = plt.subplots(figsize=(9, 5.6))
ax.barh(C.index, C.values, color=["#C00000" if v < 0 else BLUE for v in C.values], height=0.7)
for i, v in enumerate(C.values):
    ax.text(v + (0.5 if v >= 0 else -0.5), i, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
ax.set_xlim(-34, 40)
ax.tick_params(axis="y", labelsize=8)
ax.set_xlabel("기여 (%p, 공시일 비중 × 그 분기 수익의 합, 근사 · 절댓값 1%p 이상만)")
ax.set_title("13F 전체 복제 종목별 기여 (2015-08~)")
save(fig, "v2_7_contrib.png")

# 8. 연도별 초과
YU = pd.read_csv(RES / "3_yearly_us.csv", index_col=0, encoding="utf-8-sig")
YK = pd.read_csv(RES / "3_yearly_kr.csv", index_col=0, encoding="utf-8-sig")
fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
w = 0.38
ix = np.arange(len(YU))
axs[0].bar(ix - w / 2, (YU["A1 13F 전체 복제"] - YU["SPY"]) * 100, w, color=GREY, label="13F 전체 복제")
d = (YU["B 미국 프로필"] - YU["SPY"]) * 100
d.loc[2011] = np.nan   # 2011 은 프로필(10월~)과 SPY 열(11월~) 기간이 달라 뺌
axs[0].bar(ix + w / 2, d, w, color=BLUE, label="공개 철학 프로필(2011 제외)")
axs[0].set_xticks(ix, YU.index, fontsize=8)
axs[0].set_title("미국: SPY 대비 초과 수익 (%p)")
ik = np.arange(len(YK))
axs[1].bar(ik, (YK["C 최종(업종 제외)"] - YK["코스피"]) * 100, 0.6, color=ORANGE, label="연 1회 교체 + 업종 제외")
axs[1].set_xticks(ik, YK.index, fontsize=8)
axs[1].set_title("한국: 코스피 대비 초과 수익 (%p)")
for ax in axs:
    ax.axhline(0, color="k", lw=0.8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
save(fig, "v2_8_yearly_excess.png")
