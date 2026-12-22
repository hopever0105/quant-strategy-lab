# -*- coding: utf-8 -*-
"""보고서 그림 4장 (charts/v2_*.png). results/ 의 저장된 값만 쓴다."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9, "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
RED, GR, BL, LG, OR = "#C00000", "#7F7F7F", "#2F5597", "#BFBFBF", "#ED7D31"
rd = lambda f: pd.read_csv(H / "results" / f, encoding="utf-8-sig")
D = {n: rd(f"1_같은조건_{n}.csv") for n in ("KR", "US")}; NM = {"KR": "한국", "US": "미국"}


def save(f):
    plt.tight_layout(); plt.savefig(H / "charts" / f, dpi=170); plt.close()


co = lambda d: [RED if s else (LG if k == "간단한 규칙" else BL) for s, k in zip(d["시장 상태"], d["종류"])]
o = D["KR"].sort_values("초과 연")["모델"].tolist(); fig, ax = plt.subplots(1, 2, figsize=(9.8, 5.6), sharey=True, sharex=True)
for a, n in zip(ax, ("KR", "US")):
    d = D[n].set_index("모델").loc[o].reset_index(); v = d["초과 연"] * 100; a.barh(range(20), v, color=co(d), height=.68); a.axvline(0, color="k", lw=.7); a.set_title(NM[n]); a.set_yticks(range(20), o); a.set_xlabel("동일가중 대비 연 초과 (%)")
    for i, (x, t) in enumerate(zip(v, d["초과 t"])): a.text(max(x, 0) + .3, i, f"{x:+.1f} (t {t:.1f})", va="center", fontsize=7.5)
ax[0].set_xlim(-10, 18); ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (RED, BL, LG)], labels=["시장 상태를 쓴 것", "쓰지 않은 모델", "쓰지 않은 간단한 규칙"], fontsize=8, loc="lower right"); save("v2_1_all.png")

d = D["KR"]; fig, a = plt.subplots(figsize=(9.8, 4)); a.scatter(d["IC"], d["초과 연"] * 100, c=co(d), s=55, zorder=3); a.axhline(0, color="k", lw=.7)
LAB = {"그림을 읽는 CNN": (6, 5), "지표를 읽는 CNN": (-84, 3), "LSTM 순위": (5, -12), "LSTM 변동성": (-72, 3), "신경망(MLP)": (7, 0), "신경망(MLP) + 시장 상태": (-60, 8), "조건부 오토인코더 + 시장 상태": (-168, -3), "LightGBM": (7, 0), "LightGBM + 시장 상태": (-70, 8), "KNN": (6, 4), "KNN + 시장 상태": (7, -4), "선형회귀 × 시장 상태": (7, 0), "52주 고점 근접": (6, 5), "한 달 하락(반전)": (7, 0), "시장 상태별 간단한 규칙": (-60, 8), "60일 저변동": (-66, -12)}
for _, r in d.iterrows():
    if r["모델"] in LAB: a.annotate(r["모델"], (r["IC"], r["초과 연"] * 100), xytext=LAB[r["모델"]], textcoords="offset points", fontsize=8)
a.set_xlabel("예측 정확도 (예측 순위와 실제 수익 순위의 상관)"); a.set_ylabel("동일가중 대비 연 초과 (%)"); a.set_xlim(0, .125); a.set_ylim(-10, 15); save("v2_2_ic.png")

K = ["LSTM 변동성", "LSTM 순위", "60일 저변동", "선형회귀", "지표를 읽는 CNN", "KNN", "LightGBM", "신경망(MLP)", "KNN + 시장 상태", "조건부 오토인코더 + 시장 상태", "신경망(MLP) + 시장 상태", "LightGBM + 시장 상태"]
e = d.set_index("모델").loc[K]; x = np.arange(len(K)); fig, a = plt.subplots(figsize=(9.8, 3.7)); u, w = e["상위 10% 월"] * 100, e["하위 10% 월"] * 100
a.bar(x - .2, u, .4, color=RED, label="가장 좋다고 본 10%"); a.bar(x + .2, w, .4, color=GR, label="가장 나쁘다고 본 10%"); a.axhline(0, color="k", lw=.7)
for i, (p, q) in enumerate(zip(u, w)): a.text(i - .2, max(p, 0) + .04, f"{p:+.1f}", ha="center", fontsize=8); a.text(i + .2, q - .05, f"{q:+.1f}", ha="center", va="top", fontsize=8)
a.set_xticks(x, [k.replace(" + 시장 상태", "\n+ 시장 상태").replace("지표를 읽는 CNN", "지표를\n읽는 CNN").replace("조건부 오토인코더", "오토인코더") for k in K], fontsize=8); a.set_ylim(-3.1, 2.1); a.set_ylabel("후보 평균과의 차이 (월 %)"); a.legend(fontsize=8, loc="upper left"); save("v2_3_topbottom.png")

fig, ax = plt.subplots(1, 2, figsize=(9.8, 3), sharey=True); K4 = ["LightGBM + 시장 상태", "신경망(MLP) + 시장 상태", "조건부 오토인코더 + 시장 상태", "KNN + 시장 상태", "LightGBM", "신경망(MLP)"]; x = np.arange(6)
for a, n in zip(ax, ("KR", "US")):
    e = D[n].set_index("모델").loc[K4]
    for j, (c, cl) in enumerate((("2005~2015", BL), ("2016~", RED))):
        v, t = e[c + " 초과"] * 100, e[c + " t"]; a.bar(x + (j - .5) * .4, v, .4, color=cl, label=c.replace("2016~", "2016~2026"))
        for i, (p, q) in enumerate(zip(v, t)): a.text(i + (j - .5) * .4, max(p, 0) + .3, f"{p:.0f}\n({q:.1f})", ha="center", fontsize=7.5)
    a.axhline(0, color="k", lw=.7); a.set_title(NM[n]); a.set_xticks(x, ["LightGBM\n+상태", "신경망\n+상태", "오토인코더\n+상태", "KNN\n+상태", "LightGBM", "신경망"], fontsize=8); a.set_ylim(-3, 23)
ax[0].set_ylabel("연 초과 % (괄호 t값)"); ax[1].legend(fontsize=8); save("v2_4_half.png")
