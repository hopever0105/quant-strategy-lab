# -*- coding: utf-8 -*-
"""5단계: VIX ÷ VIX3M (1개월 ÷ 3개월 변동성) 역전

이벤트
- 역전 시작일: 비율이 전날 1 이하 → 오늘 1 초과
- 역전 해소일: 비율이 전날 1 초과 → 오늘 1 이하
- 각각 '직전 20거래일 안에 같은 사건이 없던 첫 번째'만 쓰는 판(잡음 제거)도 함께
- 다음 거래일 종가 진입 → 5일·1·3·6·12개월 수익, 아무 날 매수와 비교
타이밍 전략
- 비율 < 1 이면 주식 100%, 비율 ≥ 1 이면 현금(DFF 이자). 그날 종가로 정하고 다음 날 적용, 편도 0.05%
- S&P500·나스닥100, 1배·3배 합성. 매수 후 보유와 비교
기간: VIX3M 이 있는 2007-01 ~ 2026-11-17 (매수 후 보유도 같은 기간)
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
HZ = {"5일": 5, "1개월": 21, "3개월": 63, "6개월": 126, "12개월": 252}


def cross_dates(ratio):
    up = (ratio > 1) & (ratio.shift(1) <= 1)
    dn = (ratio <= 1) & (ratio.shift(1) > 1)
    return ratio.index[up], ratio.index[dn]


def dedupe(dates, idx, gap=20):
    out, last = [], None
    pos = {d: i for i, d in enumerate(idx)}
    for d in dates:
        if last is None or pos[d] - pos[last] > gap:
            out.append(d)
        last = d
    return pd.DatetimeIndex(out)


def fwd(px, dates):
    idx = px.index
    rows = []
    for d in dates:
        i = idx.get_loc(d) + 1
        if i >= len(idx):
            continue
        r = {"신호일": d}
        for k, n in HZ.items():
            r[k] = px.iloc[i + n] / px.iloc[i] - 1 if i + n < len(idx) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    us = data.load()["us"].loc["2006-07-17":]
    ratio = (us["vix"] / us["vix3m"]).dropna()
    ratio = ratio.loc["2007-01-01":]
    lines, rows = [], []
    starts, ends = cross_dates(ratio)
    sets = {"역전 시작(전부)": starts, "역전 해소(전부)": ends,
            "역전 시작(20일 안 첫 번째)": dedupe(starts, ratio.index), "역전 해소(20일 안 첫 번째)": dedupe(ends, ratio.index)}
    lines.append(f"비율>1 인 날 비중 {(ratio > 1).mean():.1%}, 역전 시작 {len(starts)}번(정리 후 {len(sets['역전 시작(20일 안 첫 번째)'])}), "
                 f"해소 {len(ends)}번(정리 후 {len(sets['역전 해소(20일 안 첫 번째)'])})")
    for k, name in (("spx", "S&P500"), ("ndx", "나스닥100")):
        px = us[k].ffill().loc["2007-01-01":]
        allday = {h: (px.shift(-n) / px - 1).dropna() for h, n in HZ.items()}
        rows.append({"지수": name, "묶음": "아무 날", "수": len(px),
                     **{f"{h} 중간값": allday[h].median() for h in HZ},
                     **{f"{h} 상승비율": (allday[h] > 0).mean() for h in HZ}})
        for sname, ds in sets.items():
            f = fwd(px, ds)
            f.to_csv(RES / f"05_events_{k}_{sname.split('(')[0].replace(' ', '')}_{'all' if '전부' in sname else 'dedup'}.csv",
                     index=False, encoding="utf-8-sig", float_format="%.4f")
            rows.append({"지수": name, "묶음": sname, "수": len(f),
                         **{f"{h} 중간값": f[h].median() for h in HZ},
                         **{f"{h} 상승비율": (f[h].dropna() > 0).mean() for h in HZ}})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "05_event_table.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for _, r in T.iterrows():
        lines.append(f"[{r['지수']}] {r['묶음']} {r['수']}: 5일 상승 {r['5일 상승비율']:.0%} 중간값 {r['5일 중간값']:.2%}, "
                     f"1개월 {r['1개월 중간값']:.2%}, 3개월 {r['3개월 중간값']:.1%}, 12개월 {r['12개월 중간값']:.1%} (상승 {r['12개월 상승비율']:.0%})")

    # 타이밍 전략
    sig = (ratio < 1).astype(float)
    mrows, eqs, yr = [], {}, {}
    for k, name in (("spx", "S&P500"), ("ndx", "나스닥100")):
        px = us[k].ffill()
        px3 = C.lev3(px, us["DFF"])
        for lev, p in (("1배", px), ("3배", px3)):
            ar = p.pct_change().loc["2007-01-01":]
            s = sig.reindex(ar.index).ffill().fillna(0)
            r, pos = C.backtest(s, ar, us["DFF"].reindex(ar.index))
            # 첫날 진입 비용 동일하게: 매수 후 보유도 첫날 편도 비용
            bh = ar.copy()
            bh.iloc[0] = bh.iloc[0] - C.COST
            mrows.append({"지수": name, "배수": lev, "전략": "비율<1 보유", **C.metrics(r, ar, us["DFF"], pos)})
            mrows.append({"지수": name, "배수": lev, "전략": "매수 후 보유", **C.metrics(bh, ar, us["DFF"])})
            r2, _ = C.backtest(s, ar, us["DFF"].reindex(ar.index), cost=C.COST * 2)
            mrows.append({"지수": name, "배수": lev, "전략": "비율<1 보유(비용 2배)", **C.metrics(r2, ar, us["DFF"], pos)})
            eqs[f"{name} {lev} 비율<1"] = (1 + r).cumprod()
            eqs[f"{name} {lev} 보유"] = (1 + bh).cumprod()
            yr[f"{name} {lev} 비율<1"] = r
            yr[f"{name} {lev} 보유"] = bh
    M = pd.DataFrame(mrows)
    M.to_csv(RES / "05_timing_metrics.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    C.yearly(yr).to_csv(RES / "05_timing_yearly.csv", encoding="utf-8-sig", float_format="%.4f")
    for _, r in M.iterrows():
        extra = f", 비중 {r['주식 비중 평균']:.0%}, 거래 {int(r['거래 수'])}" if pd.notna(r.get("주식 비중 평균")) else ""
        lines.append(f"[{r['지수']} {r['배수']}] {r['전략']}: CAGR {r['CAGR']:.1%}, MDD {r['MDD']:.1%}, 샤프 {r['샤프']:.2f}, "
                     f"알파 {r['연 알파']:.1%} (t {r['알파 t값']:.2f}){extra}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for j, k in enumerate(("S&P500", "나스닥100")):
        for lev, ls in (("1배", "-"), ("3배", "--")):
            ax[j].plot(eqs[f"{k} {lev} 보유"], color="gray", ls=ls, lw=0.9, label=f"{lev} 보유")
            ax[j].plot(eqs[f"{k} {lev} 비율<1"], color="#c0504d", ls=ls, lw=0.9, label=f"{lev} 비율<1 보유")
        ax[j].set_yscale("log")
        ax[j].set_title(f"{k}: VIX÷VIX3M < 1 일 때만 보유")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "05_vix_term_timing.png", dpi=130)
    plt.close(fig)

    (RES / "05_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    for s in lines:
        print(s)


if __name__ == "__main__":
    main()
