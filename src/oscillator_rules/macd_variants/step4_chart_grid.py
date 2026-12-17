# -*- coding: utf-8 -*-
"""차트 5(느린 MACD 주변값 열지도) 다시 그림: 가로축 글자 겹침 고침. results/3_rev3_grid_oos.csv 사용"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
g = pd.read_csv(HERE / "results" / "3_rev3_grid_oos.csv")
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
im = None
for ax, name in zip(axs, ("KR", "US")):
    x = g[(g["시장"] == name) & (g["신호선배수"] == 0.75)].pivot(index="빠른선", columns="느린선배수", values="전체_날짜평균") * 100
    im = ax.imshow(x.values, cmap="RdBu", vmin=-2, vmax=2)
    ax.set_xticks(range(len(x.columns)), [f"×{c}" for c in x.columns])
    ax.set_yticks(range(len(x.index)), [f"{int(i)}" for i in x.index])
    ax.set_xlabel("느린 선 길이 = 빠른 선 ×")
    ax.set_ylabel("빠른 선 길이(일)")
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            ax.text(j, i, f"{x.values[i, j]:+.2f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"{'한국' if name == 'KR' else '미국'} 진입일 단위 거래당(%, 신호선 = 빠른 선 ×0.75)", fontsize=10)
fig.colorbar(im, ax=axs, shrink=0.8)
fig.savefig(HERE / "charts" / "5_slow_macd_grid.png", dpi=130, bbox_inches="tight")
print("저장: charts/5_slow_macd_grid.png")
