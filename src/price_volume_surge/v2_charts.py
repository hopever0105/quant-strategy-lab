# -*- coding: utf-8 -*-
"""B-13 보고서용 새 누적 수익 그림(v2_1_cum_*.png).
원래 1_cum_*.png 는 로그 축 눈금(10^-1 등)의 위첨자 마이너스가 네모로 보여, 눈금을 '0.1배·1배·10배' 글자로 바꿔 다시 그린다.
수익률은 step3_rev3.py 가 저장한 results/3_final_ret20_*.pkl 그대로(새 계산 없음),
벤치 일수익은 한국 전 종목 = work/mk_KR_all.pkl, 한국 시총 500·미국 = bollinger_meanrev/work/mk_{KR,US}.pkl 의 bench(같은 공용 코드가 저장한 값).
실행: python v2_charts.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
ST = HERE.parent
RES, CH = HERE / "results", HERE / "charts"
BENCH = {
    "KRA": pd.read_pickle(HERE / "work" / "mk_KR_all.pkl")["bench"],
    "KR": pd.read_pickle(ST / "bollinger_meanrev" / "work" / "mk_KR.pkl")["bench"],
    "US": pd.read_pickle(ST / "bollinger_meanrev" / "work" / "mk_US.pkl")["bench"],
}
LAB = {"KRA": "한국 전 종목", "KR": "한국 시총 상위 500", "US": "미국 상위 1,000"}
COMB = {"KRA": ("결합 3일 10% 이하 국면 종가 60일", "결합(3일 수익 10% 이하·지수 200일선 위·종가 진입, 60일 보유)"),
        "KR": ("결합 3일 10% 이하 국면 종가 20일", "결합(3일 수익 10% 이하·지수 200일선 위·종가 진입, 20일 보유)"),
        "US": ("결합 3일 10% 이하 국면 종가 60일", "결합(3일 수익 10% 이하·지수 200일선 위·종가 진입, 60일 보유)")}


def key(s):
    return "".join(ch for ch in s.replace(" ", "_") if ch.isalnum() or ch == "_")


def fmt_axis(ax):
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ticks = [t for t in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100) if lo <= t <= hi]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}배"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


for name in ("KRA", "KR", "US"):
    lab = LAB[name]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    r = None
    for tag, label, st_ in (("기본 규칙", "원래 규칙(3일 연속 상승 + 거래량 3배, 다음 날 시가, 20일 보유)", dict(color="#c0392b", lw=1.4)),
                            (COMB[name][0], COMB[name][1], dict(color="black", lw=1.6, ls="--")),
                            ("대조 무작위 진입(같은 풀·보유)", "같은 풀 무작위 진입(거래량 조건만 뺌, 같은 보유)", dict(color="#95a5a6", lw=1.3))):
        r = pd.read_pickle(RES / f"3_final_ret20_{name}_{key(lab + ' ' + tag)}.pkl")
        ax.plot((1 + r).cumprod(), label=label, **st_)
    b = BENCH[name].reindex(r.index).fillna(0)
    ax.plot((1 + b).cumprod(), lw=1.8, color="#7f8c8d", alpha=0.6, label="SPY" if name == "US" else "코스피")
    fmt_axis(ax)
    ax.set_title(f"{lab} 주가·거래량 동시 상승 누적 수익(20자리, 비용 뒤, 로그 축) — 빈자리는 현금", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = CH / f"v2_1_cum_{name}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("저장:", out)

# 주변값 열지도(v2_4_grid.png): 원래 4_grid.png 는 아래 눈금 글자가 겹쳐 보여 '≤ 5%' 로 줄이고 한국 시총 500 도 넣음.
# 값은 results/3_rev3_grid_oos.csv 의 자리20CAGR 그대로.
g = pd.read_csv(RES / "3_rev3_grid_oos.csv", encoding="utf-8-sig")
fig, axs = plt.subplots(3, 2, figsize=(9.5, 11))
fig.subplots_adjust(hspace=0.45, wspace=0.3)
im = None
for i, name in enumerate(("KRA", "KR", "US")):
    for j, h in enumerate((20, 60)):
        ax = axs[i, j]
        x = g[(g["시장"] == name) & (g["보유"] == h)].pivot(index="거래량", columns="3일상한", values="자리20CAGR") * 100
        im = ax.imshow(x.values, cmap="RdBu", vmin=-12, vmax=12)
        ax.set_xticks(range(len(x.columns)), [f"≤ {int(round(c * 100))}%" for c in x.columns], fontsize=8)
        ax.set_yticks(range(len(x.index)), [f"거래량 {int(r)}배" for r in x.index], fontsize=8)
        ax.set_xlabel("3일 수익 상한", fontsize=8)
        for a in range(x.shape[0]):
            for c in range(x.shape[1]):
                ax.text(c, a, f"{x.values[a, c]:.1f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"{LAB[name]} · {h}일 보유", fontsize=9)
fig.colorbar(im, ax=axs, shrink=0.6, label="20자리 연수익(%, 비용 뒤) — 지수 국면 + 종가 진입")
out = CH / "v2_4_grid.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
plt.close(fig)
print("저장:", out)
