# -*- coding: utf-8 -*-
"""4단계: 조용한 10(신호일 VIX < 25) vs 시끄러운 10(VIX ≥ 25)

- 3단계 이벤트 표(results/03_events_*.csv)를 다시 쓰고 신호일 VIX 종가로 나눈다.
- 각 묶음의 3·6·12개월 수익, 12개월 뒤 상승 비율, 6개월 추가 하락을 아무 날 매수와 비교.
- 문턱값 20·30도 함께(강건성은 12단계에서 다시).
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
    us = data.load()["us"].loc["2006-01-01":]
    lines, rows = [], []
    for k, name in (("spx", "S&P500"), ("ndx", "나스닥100")):
        ev = pd.read_csv(RES / f"03_events_{k}.csv", parse_dates=["신호일"])
        ev["VIX"] = [us["vix"].asof(d) for d in ev["신호일"]]
        px = us[k].ffill()
        base = C.any_day(px, C.lev3(px, us["DFF"]))
        for th in (20, 25, 30):
            for grp, m in (("조용한", ev["VIX"] < th), ("시끄러운", ev["VIX"] >= th)):
                g = ev[m]
                y = g["12개월"].dropna()
                rows.append({"지수": name, "VIX 문턱": th, "묶음": grp, "이벤트 수": len(g),
                             "12개월 상승": f"{int((y > 0).sum())}/{len(y)}",
                             "12개월 상승 비율": (y > 0).mean() if len(y) else np.nan,
                             "3개월 중간값": g["3개월"].median(), "6개월 중간값": g["6개월"].median(),
                             "12개월 중간값": y.median(), "12개월 평균": y.mean(),
                             "12개월_3배 중간값": g["12개월_3배"].median(),
                             "6개월 추가하락 중간값": g["추가하락_1배"].median(),
                             "6개월 추가하락_3배 중간값": g["추가하락_3배"].median(),
                             "아무 날 12개월 중간값": base["12개월"].median(),
                             "아무 날 12개월 상승 비율": (base["12개월"] > 0).mean()})
        ev.to_csv(RES / f"04_events_vix_{k}.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    T = pd.DataFrame(rows)
    T.to_csv(RES / "04_quiet_loud.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for _, r in T[T["VIX 문턱"] == 25].iterrows():
        lines.append(f"[{r['지수']}] {r['묶음']} 10 (VIX 25 기준) {r['이벤트 수']}번: 12개월 상승 {r['12개월 상승']}, "
                     f"중간값 {r['12개월 중간값']:.1%} (3배 {r['12개월_3배 중간값']:.1%}), "
                     f"6개월 추가하락 중간값 {r['6개월 추가하락 중간값']:.1%} / 아무 날 {r['아무 날 12개월 중간값']:.1%}·"
                     f"{r['아무 날 12개월 상승 비율']:.0%}")
    for th in (20, 30):
        s = T[(T["VIX 문턱"] == th) & (T["지수"] == "S&P500")]
        lines.append(f"  S&P500 VIX {th} 기준: " + "; ".join(
            f"{r['묶음']} {r['이벤트 수']}번 상승 {r['12개월 상승']} 중간값 {r['12개월 중간값']:.1%}" for _, r in s.iterrows()))

    # 차트: 신호일 VIX vs 12개월 수익 (S&P500)
    ev = pd.read_csv(RES / "04_events_vix_spx.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(ev["VIX"], ev["12개월"] * 100, color="#1f3b5c", s=25)
    ax.axvline(25, color="gray", ls="--", lw=0.8)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("신호일 VIX")
    ax.set_ylabel("S&P500 12개월 수익률(%)")
    ax.set_title("첫 10 도달일의 VIX와 1년 뒤 수익")
    fig.tight_layout()
    fig.savefig(CH / "04_vix_vs_12m.png", dpi=130)
    plt.close(fig)

    (RES / "04_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    for s in lines:
        print(s)


if __name__ == "__main__":
    main()
