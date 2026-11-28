# -*- coding: utf-8 -*-
"""3단계: 첫 도달(25 위 → 처음 10 아래) 이벤트

- 재구성 지수 fg6(2단계 결과 results/02_fg_index.csv)
- 대상: S&P500, 나스닥100 (가격지수, 배당 없음), 3배 합성
- 신호일 종가 확정 → 다음 거래일 종가 진입
- 바닥 = 진입 후 6개월(126거래일) 안에 진입가보다 낮은 종가가 없음
- 비교: 2007~ 모든 거래일에 샀을 때(아무 날 매수) 분포
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import data  # noqa: E402

RES = HERE / "results"
CH = HERE / "charts"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def main():
    fg = pd.read_csv(RES / "02_fg_index.csv", index_col=0, parse_dates=True)["fg6"]
    us = data.load()["us"].loc["2006-01-01":]
    ev_dates = C.first_reach(fg, 10, 25)
    lines = [f"첫 도달 이벤트(25 위 → 처음 10 아래) {len(ev_dates)}번: " + ", ".join(str(d.date()) for d in ev_dates)]
    cols = ["3개월", "6개월", "12개월", "3개월_3배", "6개월_3배", "12개월_3배", "추가하락_1배", "추가하락_3배"]
    allsum = []
    for k, name in (("spx", "S&P500"), ("ndx", "나스닥100")):
        px = us[k].ffill()
        px3 = C.lev3(px, us["DFF"])
        ev = C.event_table(ev_dates, px, px3)
        base = C.any_day(px, px3)
        ev.insert(0, "지수", name)
        ev["신호일 fg6"] = [round(fg.loc[pd.Timestamp(d)], 1) for d in ev["신호일"]]
        ev.to_csv(RES / f"03_events_{k}.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
        sm = C.summarize(ev, base, cols)
        sm.insert(0, "지수", name)
        allsum.append(sm)
        full = ev[ev["완전한 6개월"]]
        lines.append(f"[{name}] 바닥 {int(full['바닥'].sum())}/{len(full)} (6개월 다 지난 이벤트 기준) "
                     f"바닥 날짜: {[str(x) for x in full.loc[full['바닥'] == True, '신호일']]}")
        lines.append(f"  6개월 추가하락 중간값 1배 {full['추가하락_1배'].median():.1%}, 3배 {full['추가하락_3배'].median():.1%} "
                     f"(아무 날 1배 {base['추가하락_1배'].median():.1%}, 3배 {base['추가하락_3배'].median():.1%})")
        y = ev["12개월"].dropna()
        lines.append(f"  12개월 뒤 상승 {int((y > 0).sum())}/{len(y)}, 중간값 {y.median():.1%} vs 아무 날 {base['12개월'].median():.1%} "
                     f"(상승비율 {(base['12개월'] > 0).mean():.0%}); 3개월 중간값 {ev['3개월'].median():.1%} vs {base['3개월'].median():.1%}; "
                     f"6개월 {ev['6개월'].median():.1%} vs {base['6개월'].median():.1%}")
        y3 = ev["12개월_3배"].dropna()
        lines.append(f"  3배 12개월 중간값 {y3.median():.1%} vs 아무 날 {base['12개월_3배'].median():.1%}")
    S = pd.concat(allsum)
    S.to_csv(RES / "03_summary_table.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # 차트: S&P500 위에 이벤트 표시
    px = us["spx"].loc["2007":]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(px.index, px, color="#1f3b5c", lw=1)
    ev = pd.read_csv(RES / "03_events_spx.csv", parse_dates=["신호일"])
    for _, r in ev.iterrows():
        c = "#2e7d32" if r["바닥"] == True else "#c0504d"
        ax.scatter(r["신호일"], px.asof(r["신호일"]), color=c, s=22, zorder=3)
    ax.set_yscale("log")
    ax.set_title("재구성 공포탐욕 첫 10 도달일 (초록=6개월 안 더 낮은 종가 없음, 빨강=추가 하락)")
    fig.tight_layout()
    fig.savefig(CH / "03_first10_events.png", dpi=130)
    plt.close(fig)

    (RES / "03_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    for s in lines:
        print(s)


if __name__ == "__main__":
    main()
