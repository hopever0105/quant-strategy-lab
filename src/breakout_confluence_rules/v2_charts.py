# -*- coding: utf-8 -*-
"""B-12 묶음 보고서용 새 누적 수익 그림(v2_1_cum_*.png) — 두 폴더(stage2_breakout·bb_macd_confluence) 모두.
원래 1_cum_*.png 는 로그 축 눈금(10^-1 등)의 위첨자 마이너스가 네모로 보여(결과기록 ⑦) 눈금을 '0.1배·1배·10배' 글자로 바꿔 다시 그린다.
수익률은 step3_rev3.py 가 저장한 results/3_final_ret20_*.pkl·3_monthly_*.pkl 그대로(새 계산 없음),
벤치 일수익은 bollinger_meanrev/work/mk_{KR,US}.pkl 의 bench(같은 공용 코드가 저장한 값).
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
MS, TC = HERE / "stage2_breakout", HERE / "bb_macd_confluence"
BENCH = {k: pd.read_pickle(ST / "bollinger_meanrev" / "work" / f"mk_{k}.pkl")["bench"] for k in ("KR", "US")}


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


def draw(folder, name, lines, title, out):
    lab = "한국" if name == "KR" else "미국"
    fig, ax = plt.subplots(figsize=(10, 5.5))
    r = None
    for f, label, st_ in lines:
        r = pd.read_pickle(folder / "results" / f)
        ax.plot((1 + r).cumprod(), label=label, **st_)
    b = BENCH[name].reindex(r.index).fillna(0)
    ax.plot((1 + b).cumprod(), lw=1.8, color="#7f8c8d", alpha=0.6, label="코스피" if name == "KR" else "SPY")
    fmt_axis(ax)
    ax.set_title(f"{lab} {title} 누적 수익(20자리, 비용 뒤, 로그 축) — 빈자리는 현금", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "charts" / out, dpi=130)
    plt.close(fig)
    print("저장:", folder / "charts" / out)


for name in ("KR", "US"):
    lab = "한국" if name == "KR" else "미국"
    # 2단계 돌파
    draw(MS, name, [
        (f"3_final_ret20_{name}_{key(lab + ' 영상 규칙')}.pkl", "원래 규칙", dict(color="#c0392b", lw=1.4)),
        (f"3_final_ret20_{name}_{key(lab + ' 결합 템플릿 국면 종가 RSI70')}.pkl", "결합(추세 템플릿·지수 국면·종가 진입·RSI 70)",
         dict(color="black", lw=1.6, ls="--")),
        (f"3_final_ret20_{name}_{key(lab + ' 대조 무작위 진입(같은 풀·청산)')}.pkl", "같은 풀 무작위 진입(같은 청산)",
         dict(color="#95a5a6", lw=1.3)),
        (f"3_monthly_{name}_{key('템플릿 월간 보유 RSI60')}.pkl", "추세 템플릿 월간 보유(RSI ≥ 60)", dict(color="#2980b9", lw=1.2)),
    ], "2단계 돌파 매매법", f"v2_1_cum_{name}.png")
    # 컨플루언스
    tagc = "결합 종가 국면 창5 손절 6%" if name == "KR" else "결합 종가 국면 창5 손절 없음"
    tagl = ("결합(최근 5일 하단 터치·지수 국면·종가 진입·손절 6%)" if name == "KR"
            else "결합(최근 5일 하단 터치·지수 국면·종가 진입·손절 없음)")
    draw(TC, name, [
        (f"3_final_ret20_{name}_{key(lab + ' 영상 규칙')}.pkl", "원래 규칙", dict(color="#c0392b", lw=1.4)),
        (f"3_final_ret20_{name}_{key(lab + ' ' + tagc)}.pkl", tagl, dict(color="black", lw=1.6, ls="--")),
        (f"3_final_ret20_{name}_{key(lab + ' 대조 무작위 진입(같은 풀·청산)')}.pkl", "같은 풀 무작위 진입(같은 청산)",
         dict(color="#95a5a6", lw=1.3)),
    ], "컨플루언스 평균 회귀 매매법", f"v2_1_cum_{name}.png")
