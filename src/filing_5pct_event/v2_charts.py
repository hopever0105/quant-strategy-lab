# -*- coding: utf-8 -*-
"""글렌 웰링 보고서 그림(v2_). 값은 results_fix/ 파일 그대로. 실행: python v2_charts.py"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
RES, CH = HERE / "results_fix", HERE / "charts_fix"
BLUE, ORANGE, GREEN, GREY, RED = "#2F5597", "#ED7D31", "#548235", "#999999", "#C00000"
HS = [1, 5, 20, 60, 120, 250]


def rd(f, **k):
    return pd.read_csv(RES / f, encoding="utf-8-sig", **k)


def save(fig, n):
    fig.tight_layout()
    fig.savefig(CH / n, dpi=150)
    plt.close(fig)
    print("저장", n)


E = rd("kr_events_bhar_rev1.csv", dtype={"code": str}, parse_dates=["date"]).sort_values(["date", "rcept_no"]).reset_index(drop=True)
E["multi"] = False
for c, g in E.groupby("code"):
    d = g["date"].values
    for k, t in zip(g.index, d):
        dd = (t - d).astype("timedelta64[D]").astype(int)
        E.at[k, "multi"] = ((dd >= 0) & (dd <= 30)).sum() >= 2
bad = E["multi"] | (E["pre"] >= 0.30)
assert bad.sum() == 5576


def curve(ax, items, yl, title):
    for nm, x, col, ls in items:
        y = [0] + [x[f"ab{h}"].clip(-1, 5).mean() * 100 for h in HS]
        ax.plot([0] + HS, y, marker="o", ms=4, color=col, ls=ls, label=f"{nm} ({len(x):,}건)")
        ax.annotate(f"{y[-1]:+.1f}%", (250, y[-1]), xytext=(6, -3), textcoords="offset points", color=col, fontsize=9)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xlim(-5, 272)
    ax.set_xlabel("매수 후 거래일")
    ax.set_ylabel(yl)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")


fig, ax = plt.subplots(figsize=(11, 4.9))
curve(ax, [("나쁜 신규 보고", E[bad], RED, "-"), ("그 밖의 신규 보고", E[~bad], ORANGE, "-"), ("알려진 행동주의 운용사", E[E["ftype"] == "알려진행동주의"], BLUE, "-"),
           ("무작위 종목(같은 날·같은 규모)", rd("kr_placebo_rev1.csv"), GREY, "--")], "같은 규모 종목 대비 평균 초과수익(%)", "한국 신규 5% 보고 이후 초과수익 (2015~2026)")
save(fig, "v2_1_event_curve.png")

T = rd("kr_car_base.csv").set_index("그룹")
it = [("알려진행동주의(전체)", "알려진 행동주의"), ("일반·개인", "일반 · 개인"), ("일반·기관", "일반 · 기관"), ("일반·사모벤처", "일반 · 사모/벤처"), ("일반", "일반 전체"), ("약식(단순투자 기관)", "약식 전체"),
      ("일반·기타법인", "일반 · 기타 법인"), ("기본전략 대상(일반·행동주의형·소형)", "처음 가설 대상(소형)"), ("일반·투자조합", "일반 · 투자조합")]
fig, ax = plt.subplots(figsize=(11, 4.7))
v = [T.loc[a, "+120일"] * 100 for a, _ in it]
ax.barh([f"{b} ({int(T.loc[a, '건수']):,}건)" for a, b in it], v, color=[BLUE if i == 0 else ORANGE for i in range(len(it))])
for i, x in enumerate(v):
    ax.text(x - 0.15, i, f"{x:+.1f}%", ha="right", va="center", fontsize=9)
ax.set_xlim(-13, 0.5)
ax.axvline(0, color="black", lw=0.7)
ax.invert_yaxis()
ax.set_xlabel("120거래일 뒤 같은 규모 종목 대비 평균 초과수익(%)")
ax.set_title("누가 보고했나 — 보고자 유형별")
ax.grid(alpha=0.3, axis="x")
save(fig, "v2_2_filer_type.png")

D = rd("5_daily.csv", index_col=0, parse_dates=True)
B = rd("kr_final_daily_rev3.csv", index_col=0, parse_dates=True)["나쁜사건 종목"]
fig, ax = plt.subplots(figsize=(11, 4.9))
for nm, s, col, lw in [("나쁜 신규 보고 종목을 뺀 소형주 (비용 뒤)", D["빼기"], BLUE, 1.7), ("소형주 전체 동일가중 (비용 뒤)", D["소형"], GREY, 1.4), ("빠진 종목만 모은 바구니 (비용 전)", B, RED, 1.2)]:
    c = (1 + s).cumprod()
    ax.plot(c, color=col, lw=lw, label=f"{nm}: {c.iloc[-1]:.2f}배")
ax.set_yscale("log")
ax.set_yticks([0.3, 0.5, 1, 2, 3, 4])
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}배"))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_title("한국 소형주 바구니에서 나쁜 신규 보고 종목 빼기 (2015-02~2026-10, 로그)")
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="upper left")
save(fig, "v2_3_filter_cum.png")

Y = rd("5_yearly_net.csv", index_col=0)
fig, ax = plt.subplots(figsize=(11, 3.9))
v = Y["효과"] * 100
ax.bar(Y.index.astype(str), v, color=[BLUE if x >= 0 else RED for x in v])
for i, x in enumerate(v):
    ax.text(i, x + (0.08 if x >= 0 else -0.08), f"{x:+.1f}", ha="center", va="bottom" if x >= 0 else "top", fontsize=9)
ax.axhline(0, color="black", lw=0.7)
ax.set_ylim(-1.2, 4)
ax.set_ylabel("%p")
ax.set_title("연도별 필터 효과 (뺀 바구니 - 소형주 전체, 비용 뒤)")
ax.grid(alpha=0.3, axis="y")
save(fig, "v2_4_yearly.png")

K = rd("kr_filter_decomp_rev3.csv").set_index("묶음")
it = [("A 나쁜 사건(기본)", "나쁜 신규 보고 (최종)"), ("B 여러 보고만", "30일 안 여러 신규 보고"), ("C 공시전 +30%·신규 5%", "공시 전 +30% 급등 + 신규 보고"), ("D 모든 신규 5% 사건", "모든 신규 5% 보고"),
      ("D2 나쁘지 않은 신규 5% 사건", "나쁘지 않은 신규 보고"), ("E 가격만(60일 +30%)", "급등만 봄 (보고 유무 무관)"), ("F 가격만·신규 5% 사건 없음", "급등했지만 신규 보고 없음")]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
lab = [f"{b}\n제외 {K.loc[a, '제외 비율'] * 100:.1f}%" for a, b in it]
for ax, col, t, tt in [(axs[0], "필터 효과(연)", "t", "뺐을 때 좋아지는 정도 (연 %p)"), (axs[1], "바구니 알파", "바구니 t", "빠진 종목의 4요인 알파 (연 %)")]:
    v = [K.loc[a, col] * 100 for a, _ in it]
    ax.barh(lab, v, color=[BLUE] * 5 + [GREY] * 2)
    for i, (a, _) in enumerate(it):
        x = v[i]
        ax.text(x + (0.02 if x >= 0 else -0.02) * max(map(abs, v)), i, f"{x:+.1f} (t {K.loc[a, t]:.1f})", ha="left" if x >= 0 else "right", va="center", fontsize=8.5)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_title(tt, fontsize=11)
    ax.grid(alpha=0.3, axis="x")
axs[0].set_xlim(-1.3, 2.7)
axs[1].set_xlim(-29, 1)
axs[0].invert_yaxis()
save(fig, "v2_5_decompose.png")

X, S = rd("5_random_dist.csv"), rd("5_random_exclude.csv").set_index("대신 뺀 것")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, c, t in [(axs[0], "같은 규모에서 무작위", "같은 규모에서 무작위로 뺄 때"), (axs[1], "규모·과거 급등 정도가 비슷하고 신규 보고 없는 종목", "비슷하게 급등했지만 보고가 없는 종목을 뺄 때")]:
    ax.hist(X[c] * 100, bins=np.arange(-0.6, 0.65, 0.05), color=GREY)
    r = S.loc[c, "실제 효과(연)"] * 100
    ax.axvline(r, color=RED, lw=2)
    ax.text(r - 0.03, ax.get_ylim()[1] * 0.85, f"실제 +{r:.2f}%p", color=RED, ha="right")
    ax.set_xlim(-0.7, 1.4)
    ax.set_xlabel("연 필터 효과(%p, 비용 전)")
    ax.set_title(t, fontsize=11)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("500번 중 횟수")
save(fig, "v2_6_random.png")

U = rd("us_events_bhar_base.csv", parse_dates=["date"])
sys.path.insert(0, str(HERE))
import re  # noqa: E402
US_ACT = eval(re.search(r"US_ACT = (\[.*?\])", (HERE / "step4_rev3.py").read_text(encoding="utf-8"), re.S).group(1))
a = U["filer"].fillna("").str.upper().apply(lambda s: any(k in s for k in US_ACT))
d = U["kind"] == "13D"
fig, ax = plt.subplots(figsize=(11, 4.6))
curve(ax, [("13D · 알려진 행동주의", U[d & a], BLUE, "-"), ("13D · 그 밖", U[d & ~a], RED, "-"), ("13G · 단순 보유", U[~d], GREY, "--")], "SPY 대비 평균 초과수익(%)", "미국 13D·13G 신고 이후 (2015~2026, 지금 상장된 종목 위주)")
save(fig, "v2_7_us_curve.png")
