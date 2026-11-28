# -*- coding: utf-8 -*-
"""7단계: 츠바이크 브레스 쓰러스트 (미국)

- 상승비율 = 상승 종목 수 ÷ (상승 + 하락 종목 수), 10일 지수이동평균(span=10)
- 신호: 이동평균이 0.40 미만이었던 날로부터 10거래일 안에 0.615 초과 → 0.615를 넘은 날이 신호일
  (한 번 신호가 나면 이동평균이 다시 0.40 미만으로 갈 때까지 새 신호 없음)
- 신호일 종가 확정 → 다음 거래일 종가 진입. 1·3·6·12개월 수익을 아무 날 매수와 비교
- 미국 종목은 us_price(현재 상장 종목 위주, 과거 상장폐지 없음, 전날 종가 5달러 이상) → 생존편향 있음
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
import data  # noqa: E402

RES = HERE / "results"
CH = HERE / "charts"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HZ = {"1개월": 21, "3개월": 63, "6개월": 126, "12개월": 252}


def zweig_signals(adv, dec, low=0.40, high=0.615, window=10):
    ratio = adv / (adv + dec)
    ema = ratio.ewm(span=10, adjust=False).mean()
    sig, last_low, fired = [], None, True
    for i, (d, v) in enumerate(ema.items()):
        if v < low:
            last_low, fired = i, False
        elif v > high and last_low is not None and not fired and i - last_low <= window:
            sig.append(d)
            fired = True
    return pd.DatetimeIndex(sig), ema


def fwd_table(px, dates):
    idx = px.index
    rows = []
    for d in dates:
        i = idx.searchsorted(d, side="right")   # 신호일 다음 거래일
        if i >= len(idx):
            continue
        r = {"신호일": d.date(), "진입일": idx[i].date()}
        for k, n in HZ.items():
            r[k] = px.iloc[i + n] / px.iloc[i] - 1 if i + n < len(idx) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def compare(px, ev, start):
    p = px.loc[start:]
    rows = []
    for k, n in HZ.items():
        b = (p.shift(-n) / p - 1).dropna()
        x = ev[k].dropna()
        rows.append({"기간": k, "신호 수": len(x), "신호 상승": f"{int((x > 0).sum())}/{len(x)}",
                     "신호 중간값": x.median(), "신호 평균": x.mean(),
                     "아무 날 중간값": b.median(), "아무 날 평균": b.mean(), "아무 날 상승 비율": (b > 0).mean()})
    return pd.DataFrame(rows)


def run(adv, dec, px_dict, tag, title, start="2007-01-01"):
    adv, dec = adv.loc["2006-06-01":], dec.loc["2006-06-01":]
    sig, ema = zweig_signals(adv, dec)
    sig = sig[sig >= start]
    lines = [f"[{title}] 신호 {len(sig)}번: " + ", ".join(str(d.date()) for d in sig)]
    tabs = []
    for name, px in px_dict.items():
        px = px.dropna()
        ev = fwd_table(px, sig)
        ev.insert(0, "지수", name)
        tabs.append(ev)
        cm = compare(px, ev, start)
        cm.insert(0, "지수", name)
        cm.to_csv(RES / f"{tag}_compare_{name}.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
        for _, r in cm.iterrows():
            lines.append(f"  {name} {r['기간']}: 상승 {r['신호 상승']}, 중간값 {r['신호 중간값']:.1%} vs 아무 날 {r['아무 날 중간값']:.1%} "
                         f"(평균 {r['신호 평균']:.1%} vs {r['아무 날 평균']:.1%})")
    pd.concat(tabs).to_csv(RES / f"{tag}_events.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    # 차트
    name0, px0 = next(iter(px_dict.items()))
    p = px0.loc[start:]
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
    ax[0].plot(p.index, p, color="#1f3b5c", lw=1)
    ax[0].set_yscale("log")
    for d in sig:
        ax[0].axvline(d, color="#2e7d32", lw=0.8, alpha=0.7)
    ax[0].set_title(f"{title}: 신호일(초록 세로선)과 {name0}")
    e = ema.loc[start:]
    ax[1].plot(e.index, e, color="#c0504d", lw=0.7)
    ax[1].axhline(0.40, color="gray", ls="--", lw=0.8)
    ax[1].axhline(0.615, color="gray", ls="--", lw=0.8)
    ax[1].set_ylabel("상승비율 10일 이동평균")
    fig.tight_layout()
    fig.savefig(CH / f"{tag}_zweig.png", dpi=130)
    plt.close(fig)
    (RES / f"{tag}_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    for s in lines:
        print(s)
    return sig, ema


def main():
    us = data.load()["us"]
    run(us["b_adv"], us["b_dec"], {"S&P500": us["spx"], "나스닥100": us["ndx"]}, "07", "미국 츠바이크 브레스 쓰러스트(생존편향 있음)")


if __name__ == "__main__":
    main()
