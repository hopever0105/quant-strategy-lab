# -*- coding: utf-8 -*-
"""차트 6(C5 주변값 열지도) 다시 그림 — step3의 축 글자 겹침 고침. 입력 results/3_rev3_grid_oos.csv"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
g = pd.read_csv(HERE / "results" / "3_rev3_grid_oos.csv")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.45})
for ax, name in zip(axs, ("KR", "US")):
    x = g[(g["시장"] == name) & (g["보유"] == 20)].pivot(index="지지", columns="청산RSI", values="전체_날짜평균") * 100
    im = ax.imshow(x.values, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(x.columns)), [f"청산 RSI>{int(c)}" for c in x.columns])
    ax.set_yticks(range(len(x.index)), [f"RSI<{int(i)}" for i in x.index])
    ax.set_ylabel("진입: 상승 추세 중 RSI가 처음 내려간 선")
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            ax.text(j, i, f"{x.values[i, j]:+.2f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"{'한국' if name == 'KR' else '미국'} C5 진입일 단위 거래당(%, 비용 뒤, 최대 20일)", fontsize=10)
fig.colorbar(im, ax=axs, shrink=0.8)
fig.savefig(HERE / "charts" / "6_c5_grid.png", dpi=130, bbox_inches="tight")
print("ok")
