# -*- coding: utf-8 -*-
"""B-11 이동평균·VWAP 묶음 보고서용 새 그림(v2_). 원본 그림(charts/1_cum_*.png, 2_condition_ablation.png)은 그대로 두고,
범례·축에서 내부 코드 이름(V1·V2)을 뺀 그림을 charts/v2_*.png 로 저장한다.
계산 없음: 저장된 results/3_final_ret20_*.pkl·0/1/2 결과 CSV 만 읽고, 벤치 일수익만 기존 라이브러리(vw_lib.market)로 다시 불러온다.
실행: python v2_charts.py   (strategies/vwap_bands 에서)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vw_lib as M  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
B1 = "V1 달 앵커 하단 밴드 장악형"
COMBO = "결합 손절 없음 종목 200일선 위"


def plain(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def cum():
    for name in ("KR", "US"):
        lab = "한국" if name == "KR" else "미국"
        bench = M.market(name)["bench"]
        fig, ax = plt.subplots(figsize=(10, 5.2))
        r = None
        for file_lab, show, st_ in (
                (f"{lab} 영상 V1", "원래 규칙: 하단 밴드 반전", dict(color="#c0392b", lw=1.4)),
                (f"{lab} 영상 V2", "원래 규칙: 다이나믹 앵커 눌림", dict(color="#e67e22", lw=1.2)),
                (f"{lab} {COMBO}", "보완: 손절 없음 + 종목 200일선 위", dict(color="black", lw=1.6, ls="--")),
                (f"{lab} 대조 무작위 진입(같은 풀·청산)", "대조: 같은 풀 아무 날 진입", dict(color="#95a5a6", lw=1.3))):
            r = pd.read_pickle(M.RES / f"3_final_ret20_{name}_{M.key(file_lab)}.pkl")
            ax.plot((1 + r).cumprod(), label=show, **st_)
        b = bench.reindex(r.index).fillna(0)
        ax.plot((1 + b).cumprod(), lw=1.8, color="#7f8c8d", alpha=0.6, label="코스피" if name == "KR" else "SPY")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.set_title(f"{lab} VWAP 밴드 매매법 누적 수익 (20자리, 비용 뒤, 로그)")
        ax.legend(fontsize=8)
        plain(ax)
        fig.tight_layout()
        fig.savefig(M.CH / f"v2_cum_{name}.png", dpi=130)
        plt.close(fig)
        print("저장:", M.CH / f"v2_cum_{name}.png")


def ablation():
    allr = pd.concat([pd.read_csv(M.RES / f) for f in ("0_base.csv", "1_rev1_main.csv", "2_rev2_main.csv")])
    items = [(B1, "원래 규칙"), ("V1 캔들 조건 없음", "장악형 빼기"), ("대조 풀 무작위 기본 청산 씨앗", "같은 풀\n무작위"),
             ("V1 손절 없음", "손절 빼기"), ("대조 풀 무작위 손절 없음 씨앗", "손절 없음\n같은 풀 무작위"), (COMBO, "손절 없음 +\n200일선 위")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, name in zip(axs, ("KR", "US")):
        v, l = [], []
        for s, lb in items:
            x = allr[(allr["시장"] == name) & allr["설정"].str.startswith(s)]
            v.append(float(x["비용전"].mean()) * 100)
            l.append(lb)
        ax.bar(l, v, color=["#c0392b", "#e67e22", "#95a5a6", "#2c3e50", "#95a5a6", "black"])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'}: 조건 빼기·같은 풀 무작위 (거래당 비용 전 %)", fontsize=9)
        ax.tick_params(axis="x", labelsize=7.5)
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "v2_condition_ablation.png", dpi=130)
    plt.close(fig)
    print("저장:", M.CH / "v2_condition_ablation.png")


if __name__ == "__main__":
    ablation()
    cum()
