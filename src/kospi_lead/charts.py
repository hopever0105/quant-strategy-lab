# -*- coding: utf-8 -*-
"""코스피 선행 지표 — 차트(matplotlib, 맑은 고딕, 이중축 없음). 결과: charts/*.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from signals import END, TEST, backtest, market, raw  # noqa: E402

RES, CH = HERE / "results", HERE / "charts"
CH.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.edgecolor": "#b8b7b0",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRAY = "#8a8984"


def lag_curves():
    T = pd.read_csv(RES / "part1_lagcorr.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    for w, c in zip([1, 3, 6, 12], [C3, C1, C4, C2]):
        s = T[f"수출_관세청_{w}개월"]
        ax.plot(s.index, s.values, color=c, lw=2, label=f"수출 최근 {w}개월 합계")
        b = s.idxmax()
        ax.plot([b], [s.max()], "o", color=c, ms=7, mec="white", mew=1.5)
        ax.annotate(f"{b}개월", (b, s.max()), textcoords="offset points", xytext={1: (-14, 6), 3: (0, 9), 6: (14, 6), 12: (0, 7)}[w], ha="center", fontsize=8, color="#333333")
    ax.axvline(0, color=GRAY, lw=0.8, ls="--")
    ax.axvline(12, color=GRAY, lw=0.8, ls=":")
    ax.text(12.3, -0.15, "1년", fontsize=8, color=GRAY)
    ax.set_xlabel("코스피가 몇 개월 먼저인가 (음수 = 수출이 먼저)")
    ax.set_ylabel("상관(코스피 1년 수익 vs 수출 증가율)")
    ax.set_title("수출을 길게 합칠수록 '가장 잘 맞는 간격'이 길어진다 (관세청 수출, 2001~2026)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(CH / "part1_lag_curves.png", dpi=170)
    plt.close(fig)


def overlay():
    M = raw()
    k = np.log(M["코스피"]).diff(12) * 100
    x = np.log(M["수출_관세청"].rolling(3).sum()).diff(12) * 100
    fig, ax = plt.subplots(2, 1, figsize=(8.2, 5.0), sharex=True)
    for a, sh, ttl in [(ax[0], 0, "같은 달로 맞춤"), (ax[1], -5, "수출을 5개월 당겨 맞춤 (= 코스피가 5개월 먼저)")]:
        a.plot(k.index, k.values, color=C2, lw=1.8, label="코스피 1년 수익(%)")
        a.plot(x.index, x.shift(sh).values, color=C1, lw=1.8, label="수출 증가율(최근 3개월, 전년 대비 %)")
        a.axhline(0, color=GRAY, lw=0.8)
        c = k.corr(x.shift(sh))
        a.set_title(f"{ttl}: 상관 {c:.2f}", loc="left", fontsize=10)
        a.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax[1].set_xlim(pd.Timestamp("2001-01-01"), pd.Timestamp(END))
    fig.tight_layout()
    fig.savefig(CH / "part1_overlay.png", dpi=170)
    plt.close(fig)


def rolling_lag():
    RO = pd.read_csv(RES / "part1_rolling.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8.2, 2.8))
    ax.bar(RO.index.astype(str), RO["최적간격"], color=C1, edgecolor="white", linewidth=2)
    for i, (v, c) in enumerate(zip(RO["최적간격"], RO["최고상관"])):
        ax.text(i, v + 0.15, f"{c:.2f}", ha="center", fontsize=7, color="#52514e")
    ax.set_ylabel("가장 잘 맞는 간격(개월)")
    ax.set_title("8년 이동 창마다 가장 잘 맞는 간격 (막대 위 숫자 = 그때 상관)", loc="left", fontsize=10)
    ax.set_xlabel("8년 창의 끝 해")
    fig.tight_layout()
    fig.savefig(CH / "part1_rolling.png", dpi=170)
    plt.close(fig)


def candidates():
    P = pd.read_csv(RES / "part2_candidates.csv", index_col=0)
    P = P.dropna(subset=["앞절반_t", "뒤절반_t"])
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.scatter(P["앞절반_t"], P["뒤절반_t"], s=36, color=C1, edgecolor="white", linewidth=1.2, zorder=3)
    for nm, r in P.iterrows():
        if abs(r["앞절반_t"]) > 1.0 or abs(r["뒤절반_t"]) > 2.0:
            ax.annotate(nm.replace("−", "-"), (r["앞절반_t"], r["뒤절반_t"]), textcoords="offset points", xytext=(4, 3), fontsize=7.5, color="#333333")
    ax.axvline(2, color=C2, lw=1.2, ls="--")
    ax.text(2.05, ax.get_ylim()[0] + 0.2, "고르는 기준 t = 2", color=C2, fontsize=8)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("앞 절반(2001~2013) t값 — 이것으로 고름")
    ax.set_ylabel("뒤 절반(2014~2026) t값")
    ax.set_title("후보 28개: 다음 달 코스피 초과수익 예측력 (보유 vs 현금 신호)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(CH / "part2_candidates.png", dpi=170)
    plt.close(fig)


def stage2():
    R = market()
    S = pd.read_pickle(RES / "part3_pick_series.pkl")
    sig = pd.read_pickle(RES / "part3_pick_signal.pkl")
    M = raw()
    cur = np.log(M["수출_관세청"].rolling(3).sum()).diff(12).shift(1)
    contra = (cur < cur.expanding(60).median()).astype(float).where(cur.expanding(60).median().notna())
    rc, _ = backtest(contra, R, S.index[0], END)
    rm, _ = backtest(R["ma10"], R, S.index[0], END)
    fig, ax = plt.subplots(2, 1, figsize=(8.2, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for r, lab, c, ls in [(S["전략"], "2단계(12개월 뒤 수출 예측 > 지금)", C1, "-"), (rc, "단순 역발상(수출 증가율 < 과거 중앙값)", C3, "-"),
                          (rm, "10개월 이동평균", C4, "-"), (S["보유"], "매수 후 보유", GRAY, "--")]:
        nav = (1 + r).cumprod()
        ax[0].plot(nav.index, nav.values, color=c, lw=2 if c != GRAY else 1.6, ls=ls, label=lab)
    ax[0].set_yscale("log")
    ax[0].axvline(pd.Timestamp(TEST[0]), color="#333333", lw=0.8, ls=":")
    ax[0].text(pd.Timestamp(TEST[0]), ax[0].get_ylim()[1] * 0.8, " 뒤 절반(검증) 시작", fontsize=8)
    ax[0].set_title("누적 수익(로그 눈금, 1 = 2006년 초)", loc="left", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    h = sig.reindex(S.index).shift(1).fillna(1)
    ax[1].fill_between(h.index, 0, h.values, step="pre", color=C1, alpha=0.35, lw=0)
    ax[1].set_yticks([0, 1], ["현금", "코스피"])
    ax[1].set_title("2단계 신호의 보유 여부", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(CH / "part3_stage2.png", dpi=170)
    plt.close(fig)


def forecast_plot():
    F = pd.read_pickle(RES / "part3_forecasts.pkl")
    M = raw()
    x3 = np.log(M["수출_관세청"].rolling(3).sum()).diff(12)
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    for a, h in [(ax[0], 6), (ax[1], 12)]:
        col = f"h{h}|코스피 제외"
        p = F[col].loc[TEST[0]:]
        act = x3.shift(-h).reindex(p.index)
        a.plot(p.index + pd.DateOffset(months=h), act.values * 100, color=GRAY, lw=1.6, label="실제")
        a.plot(p.index + pd.DateOffset(months=h), p.values * 100, color=C1, lw=2, label="예측(h개월 전에 만든 값)")
        a.axhline(0, color=GRAY, lw=0.8)
        a.set_title(f"{h}개월 뒤 수출 증가율 예측(%) — 뒤 절반", loc="left", fontsize=10)
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "part3_forecast.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    lag_curves()
    overlay()
    rolling_lag()
    candidates()
    stage2()
    forecast_plot()
    print(sorted(p.name for p in CH.glob("*.png")))
