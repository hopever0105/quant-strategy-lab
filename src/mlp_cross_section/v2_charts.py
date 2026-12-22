# -*- coding: utf-8 -*-
"""보고서 그림 8장 (charts/v2_*.png). results/ 와 work/chk_daily_*.pkl 의 저장된 값만 쓴다."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CH, RES = HERE / "charts", HERE / "results"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9, "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
RED, GR, BL, LG, OR, GN = "#C00000", "#7F7F7F", "#2F5597", "#BFBFBF", "#ED7D31", "#548235"
rd = lambda f: pd.read_csv(RES / f, encoding="utf-8-sig")


def save(f):
    plt.tight_layout(); plt.savefig(CH / f, dpi=170); plt.close()


def lab(a, x, v, fm="{:+.1f}%", dy=.02, **k):
    s = a.get_ylim(); h = (s[1] - s[0]) * dy
    for i, y in zip(x, v):
        a.text(i, y + (h if y >= 0 else -h), fm.format(y), ha="center", va="bottom" if y >= 0 else "top", fontsize=8, **k)


# 1 누적
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
for a, n, t, b in zip(ax, ("KR", "US"), ("한국", "미국"), ("코스피", "S&P 500 ETF")):
    D = pd.read_pickle(HERE / "work" / f"chk_daily_{n}.pkl").fillna(0)
    for c, l, co, w in (("MLP", "신경망(MLP)", RED, 1.5), ("LightGBM + 국면", "LightGBM", BL, 1), ("조건부 오토인코더", "조건부 오토인코더", GN, 1), ("동일가중", "후보 전체 동일가중", GR, 1.2), ("지수", b, "k", .8)):
        a.plot((1 + D[c]).cumprod(), label=l, color=co, lw=w)
    a.set_yscale("log"); a.set_yticks([.5, 1, 2, 5, 10, 20, 50], [".5", "1", "2", "5", "10", "20", "50"]); a.minorticks_off(); a.set_title(t + " (2005년 = 1)"); a.legend(fontsize=7.5)
save("v2_1_nav.png")

# 2 네 조합
R2 = rd("2_전략.csv"); R2 = R2[(R2["시장"] == "KR") & (R2["설정"].str.startswith("MLP"))].set_index("설정")
fig, ax = plt.subplots(figsize=(9.6, 3))
k = [("base", "종목 자료만"), ("yd", "그달 평균을 뺀\n목표"), ("mkt", "시장 상태\n세 숫자 추가"), ("mkt_yd", "둘 다")]
idx = {s: "MLP " + s for s, _ in k}
v = [R2.loc[idx[s], "동일가중 대비 알파"] * 100 for s, _ in k]
ax.bar(range(4), v, color=[LG, LG, OR, RED], width=.5); ax.set_ylim(0, 15)
for i, (s, _) in enumerate(k):
    ax.text(i, v[i] + .3, f"+{v[i]:.1f}% (t {R2.loc[idx[s], '동일가중 대비 t']:.1f})", ha="center", fontsize=8.5)
ax.set_xticks(range(4), [b for _, b in k]); ax.set_ylabel("연 알파 (%)")
save("v2_2_parts.png")

# 3 위약
P = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in sorted((HERE / "work").glob("chk_placebo?.csv"))])
R3 = rd("3_전략.csv"); R3 = R3[R3["시장"] == "KR"].set_index("설정")
p0, r0 = "mkt_yd_placebo", "mkt_yd"
pl = [R3.loc[p0, "동일가중 대비 t"]] + P["알파 t"].tolist(); al = [R3.loc[p0, "동일가중 대비 알파"]] + P["알파"].tolist()
pd.DataFrame({"위약": range(len(pl)), "알파": al, "t": pl, "연수익": [R3.loc[p0, "연수익(CAGR)"]] + P["연수익"].tolist()}).to_csv(RES / "5_P_위약.csv", index=False, encoding="utf-8-sig")
C = rd("5_C_무작위_KR.csv")["t"]
fig, ax = plt.subplots(figsize=(9.6, 2.9))
ax.hist(C, bins=18, color=LG, label="아무렇게나 매긴 순위 100번")
ax.plot(pl, [4] * len(pl), "o", color=OR, ms=8, label=f"시장 상태의 달 순서를 섞은 신경망 {len(pl)}번")
ax.axvline(R3.loc[r0, "동일가중 대비 t"], color=RED, lw=2, label="시장 상태를 제대로 넣은 신경망")
ax.set_xlabel("알파의 t값"); ax.set_ylabel("횟수"); ax.legend(fontsize=8, loc="center", bbox_to_anchor=(.66, .72))
save("v2_3_placebo.png")

# 4 국면별 고른 종목
F = rd("3_국면별_고른종목특징.csv"); F = F[F["시장"] == "KR"].set_index(["설정", "국면"])
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.1), sharey=True)
c4 = [("beta", "시장보다\n크게 움직임"), ("vol60", "변동성"), ("hi52", "52주 고점에\n가까움"), ("mom12_1", "1년 상승률"), ("r21", "최근 한 달\n상승률")]
for a, s, t in zip(ax, ("기본", "mkt_yd 시드6"), ("시장 상태 없이 배운 신경망", "시장 상태를 넣은 신경망 (최종)")):
    for j, (g, co) in enumerate((("200일선 위", RED), ("200일선 아래", BL))):
        a.bar(np.arange(5) + (j - .5) * .38, F.loc[(s, g), [x for x, _ in c4]].values, width=.38, color=co, label="코스피가 " + g)
    a.axhline(.5, color="k", lw=.7, ls="--"); a.set_xticks(range(5), [x for _, x in c4], fontsize=8); a.set_title(t); a.set_ylim(0, .9)
ax[0].set_ylabel("평균 순위 (1 = 가장 높음)"); ax[1].legend(fontsize=8)
save("v2_4_switch.png")

# 5 모델 비교
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True)
m5 = [("MLP, 국면 정보 없음", "신경망\n상태 없음"), ("MLP", "신경망\n(최종)"), ("LightGBM + 국면", "LightGBM"), ("조건부 오토인코더", "조건부\n오토인코더"), ("세 모델 묶음", "세 모델\n묶음")]
for a, n, t in zip(ax, ("KR", "US"), ("한국", "미국")):
    d = rd(f"5_A_짝비교_{n}.csv").set_index("규칙"); v = [d.loc[x, "초과 연"] * 100 for x, _ in m5]
    a.bar(range(5), v, color=[LG, RED, BL, GN, OR], width=.6); a.set_ylim(-3, 17); a.axhline(0, color="k", lw=.7); a.set_xticks(range(5), [x for _, x in m5], fontsize=8); a.set_title(t)
    for i, (x, _) in enumerate(m5):
        a.text(i, max(v[i], 0) + .3, f"{v[i]:+.1f}%\n(t {d.loc[x, '초과 t']:.1f})", ha="center", fontsize=8)
ax[0].set_ylabel("동일가중 대비 연 초과 (%)")
save("v2_5_models.png")

# 6 연도별 초과
Y = rd("4_최종_연도별.csv"); Y = Y[Y["시장"] == "KR"].pivot(index="연도", columns="설정", values="연도수익")
e = (Y["MLP 최종(mkt_yd 시드6)"] - Y["유니버스 동일가중"]) * 100
fig, ax = plt.subplots(figsize=(9.6, 2.9))
ax.bar(e.index, e, color=[RED if x > 0 else BL for x in e], width=.65); ax.axhline(0, color="k", lw=.7); ax.set_ylim(-9, 41); lab(ax, e.index, e, "{:+.0f}"); ax.set_xticks(e.index, [str(y)[2:] for y in e.index]); ax.set_ylabel("초과 (%p)")
save("v2_6_years.png")

# 7 사람 규칙
H = rd("5_D_사람규칙.csv").set_index("규칙"); A = rd("5_A_짝비교_KR.csv").set_index("규칙")
fig, ax = plt.subplots(figsize=(9.6, 3))
k7 = [("신경망", A.loc["MLP"]), ("사람이 쓴\n상태별 규칙", H.loc["사람이 쓴 국면 규칙"]), ("52주 고점에\n가까운 종목", H.loc["52주 고점"]), ("60일 저변동", H.loc["60일 저변동"]), ("늘 상승장\n규칙", H.loc["늘 상승장 규칙"]), ("늘 하락장\n규칙", H.loc["늘 하락장 규칙"]), ("상태를 거꾸로\n쓴 규칙", H.loc["국면 뒤집기"])]
v = [r["초과 연"] * 100 for _, r in k7]
ax.bar(range(7), v, color=[RED, OR] + [LG] * 5, width=.6); ax.axhline(0, color="k", lw=.7); ax.set_ylim(-15, 17); ax.set_xticks(range(7), [n for n, _ in k7], fontsize=8.5); ax.set_ylabel("동일가중 대비 연 초과 (%)")
for i, (_, r) in enumerate(k7):
    ax.text(i, v[i] + (.4 if v[i] >= 0 else -.4), f"{v[i]:+.1f}% (t {r['초과 t']:.1f})", ha="center", va="bottom" if v[i] >= 0 else "top", fontsize=8)
save("v2_7_hand.png")

# 8 크기·늦게
Z = rd("5_F_크기별.csv").set_index("구간"); L = rd("5_H_늦게매매_KR.csv")
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.1), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True)
v = Z["초과 연"] * 100; ax[0].bar(range(6), v, color=[BL, LG, BL] * 2, width=.6); ax[0].set_xticks(range(6), [x.replace(" ", "\n", 1) for x in Z.index], fontsize=8); ax[0].set_ylim(0, 17); ax[0].set_title("종목을 크기로 나눠 그 안에서 고를 때")
for i, x in enumerate(Z.index):
    ax[0].text(i, v.iloc[i] + .3, f"+{v.iloc[i]:.1f}%\n(t {Z.loc[x, '초과 t']:.1f})", ha="center", fontsize=8)
v = L["초과 연"] * 100; ax[1].bar(range(4), v, color=[RED] + [LG] * 3, width=.55); ax[1].set_xticks(range(4), ["다음 날", "1주 뒤", "2주 뒤", "3주 뒤"]); ax[1].set_title("예측보다 늦게 살 때")
for i in range(4):
    ax[1].text(i, v[i] + .3, f"+{v[i]:.1f}%\n(t {L['초과 t'][i]:.1f})", ha="center", fontsize=8)
ax[0].set_ylabel("비교 대상 대비 연 초과 (%)")
save("v2_8_size.png")
