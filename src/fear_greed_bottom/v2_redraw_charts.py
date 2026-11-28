# -*- coding: utf-8 -*-
"""보고서용 차트 다시 그리기 (2026-11-26, 숫자 변화 없음)

- 05_vix_term_timing.png · 06_credit_filter.png 는 로그축 음수 지수(10^-1)의 '−' 글자가 맑은 고딕에서 네모로 깨졌다.
  → 같은 계산(step05·step06 과 같은 함수)으로 다시 그리되, 로그축 눈금을 0.1·1·10 같은 보통 숫자로 표시한다.
- 06 은 보고서 표(신용 금리차 1년 상위 10%면 현금)와 같은 규칙으로 그린다(원래 그림은 '확대폭 또는 상위 10%' 결합판).
- 원본 차트는 덮어쓰지 않고 v2_09_*, v2_10_* 새 파일로 저장한다.
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import data  # noqa: E402

CH = HERE / "charts"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def plain_log(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def curves(us, sig_by_date):
    """sig_by_date: 1=주식, 0=현금 (그날 종가로 정한 값, C.backtest 가 다음 날 적용)"""
    eqs = {}
    for k, name in (("spx", "S&P500"), ("ndx", "나스닥100")):
        px = us[k].ffill()
        px3 = C.lev3(px, us["DFF"])
        for lev, p in (("1배", px), ("3배", px3)):
            ar = p.pct_change().loc["2007-01-01":]
            s = sig_by_date.reindex(ar.index).ffill().fillna(1 if sig_by_date.name == "credit" else 0)
            r, _ = C.backtest(s, ar, us["DFF"].reindex(ar.index))
            bh = ar.copy()
            bh.iloc[0] = bh.iloc[0] - C.COST
            eqs[(name, lev, "전략")] = (1 + r).cumprod()
            eqs[(name, lev, "보유")] = (1 + bh).cumprod()
    return eqs


def draw(eqs, color, lab, title, fname):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for j, k in enumerate(("S&P500", "나스닥100")):
        for lev, ls in (("1배", "-"), ("3배", "--")):
            ax[j].plot(eqs[(k, lev, "보유")], color="gray", ls=ls, lw=0.9, label=f"{lev} 매수 후 보유")
            ax[j].plot(eqs[(k, lev, "전략")], color=color, ls=ls, lw=0.9, label=f"{lev} {lab}")
        plain_log(ax[j])
        ax[j].set_title(f"{k}: {title} (누적, 로그)")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / fname, dpi=130)
    plt.close(fig)
    print("저장:", CH / fname)


def main():
    d = data.load()
    us = d["us"]
    # 05: VIX÷VIX3M < 1 이면 주식 (step05 와 같음)
    ratio = (us["vix"] / us["vix3m"]).dropna().loc["2007-01-01":]
    sig = (ratio < 1).astype(float)
    sig.name = "vix"
    draw(curves(us, sig), "#c0504d", "VIX÷VIX3M < 1 일 때만 보유", "VIX 기간구조 타이밍", "v2_09_vix_term_timing.png")
    # 06: 신용 금리차가 직전 1년 상위 10% 이상이면 현금 (step06 '1년 상위10%' 와 같음)
    sp = d["fred_lagged"]["BAA10Y"]
    q90 = sp.rolling(252, min_periods=200).quantile(0.90)
    ok = (sp < q90).astype(float)
    ok.name = "credit"
    draw(curves(us, ok), "#1f6f8b", "신용 1년 상위 10%면 현금", "신용 금리차 단독 필터", "v2_10_credit_filter.png")


if __name__ == "__main__":
    main()
