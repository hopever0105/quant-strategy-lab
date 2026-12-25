# -*- coding: utf-8 -*-
"""B-10 오실레이터 묶음 보고서용 새 그림(v2_). 원본 그림은 그대로 두고, 제목·범례에서 내부 코드 이름(C1·M0 등)과
사람 이름을 뺀 그림을 rsi_trend_range/charts, macd_variants/charts 에 v2_*.png 로 저장한다.
계산 없음: 저장된 results/*.pkl·*.csv 만 읽고, 벤치 일수익과 예시 종목 지표만 기존 라이브러리로 다시 불러온다.
실행: python v2_charts.py   (strategies/rsi_trend_range 에서)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ST = HERE.parent
MEF = ST / "oscillator_rules/macd_variants"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(MEF))
import cr_lib as R  # noqa: E402
import me_lib as M  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
NAME = {"KR": "한국", "US": "미국"}
RCH, MCH = HERE / "charts", MEF / "charts"


def plain(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def logfmt(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


RSI_NAMES = {"C1 RSI 50 되돌림": "RSI 50 되돌림", "C2a 일반 다이버전스": "일반 상승 다이버전스", "C2b 히든 다이버전스": "히든 상승 다이버전스",
             "C3 RSI 신호선 20일선": "RSI 신호선(50) + 20일선", "C4 벡터 RSI": "칼만 필터 RSI"}
MACD_NAMES = {"M0 일반 MACD 교차": "일반 MACD 교차(12-26-9, 비교 기준)", "M1 히스토그램 골": "히스토그램 골 선행 매수",
              "M2 엘더 임펄스": "임펄스 시스템", "M3 제로 래그 MACD": "제로 래그 MACD"}


def cum(mks):
    for name in ("KR", "US"):
        bench = mks[name]["bench"]
        # RSI
        fig, ax = plt.subplots(figsize=(10, 5.2))
        for tag, lab in RSI_NAMES.items():
            r = pd.read_pickle(R.RES / f"0_ret20_{name}_{R.key(tag)}.pkl")
            ax.plot((1 + r).cumprod(), lw=1.1, label=lab)
        r = pd.read_pickle(R.RES / f"3_ret20_{name}_{R.key('C5 RSI 30 지지')}.pkl")
        ax.plot((1 + r).cumprod(), lw=1.6, color="black", ls="--", label="상승 추세 RSI 30 지지 매수(보완에서 찾음)")
        b = bench.reindex(r.index).fillna(0)
        ax.plot((1 + b).cumprod(), lw=1.8, color="gray", label="코스피" if name == "KR" else "SPY")
        logfmt(ax)
        ax.set_title(f"{NAME[name]} RSI 매매법 누적 수익(20자리 포트폴리오, 비용 뒤, 로그 눈금, 1 = 2000-02)")
        ax.legend(fontsize=8, ncol=2)
        plain(ax)
        fig.tight_layout()
        fig.savefig(RCH / f"v2_cum_{name}.png", dpi=125)
        plt.close(fig)
        # MACD
        fig, ax = plt.subplots(figsize=(10, 5.2))
        for tag, lab in MACD_NAMES.items():
            r = pd.read_pickle(M.RES / f"0_ret20_{name}_{M.key(tag)}.pkl")
            ax.plot((1 + r).cumprod(), lw=1.1, label=lab)
        r = pd.read_pickle(M.RES / f"2_ret20_{name}_{M.key('M0 MACD 48-104-36')}.pkl")
        ax.plot((1 + r).cumprod(), lw=1.6, color="black", ls="--", label="느린 MACD 48-104-36(보완)")
        r2 = pd.read_pickle(M.RES / f"2_ret20_{name}_{M.key('대조 200일선 돌파 보유')}.pkl")
        ax.plot((1 + r2).cumprod(), lw=1.2, color="#8e44ad", ls=":", label="대조: 200일선 위 보유")
        b = bench.reindex(r.index).fillna(0)
        ax.plot((1 + b).cumprod(), lw=1.8, color="gray", label="코스피" if name == "KR" else "SPY")
        logfmt(ax)
        ax.set_title(f"{NAME[name]} MACD 매매법 누적 수익(20자리 포트폴리오, 비용 뒤, 로그 눈금, 1 = 2000-02)")
        ax.legend(fontsize=8, ncol=2)
        plain(ax)
        fig.tight_layout()
        fig.savefig(MCH / f"v2_cum_{name}.png", dpi=125)
        plt.close(fig)


def rsi_vs_random():
    d = pd.read_csv(R.RES / "2_rev2_main.csv")
    b0 = pd.read_csv(R.RES / "0_base.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axs, ("KR", "US")):
        v = [float(b0[(b0["시장"] == name) & (b0["설정"] == "C1 RSI 50 되돌림")]["날짜평균"].iloc[0])]
        lab = ["RSI 50\n돌파 진입"]
        for sd in (0, 1, 2):
            v.append(float(d[(d["시장"] == name) & (d["설정"] == f"C1 대조 추세 안 무작위 진입 씨앗{sd}")]["날짜평균"].iloc[0]))
            lab.append(f"추세 안 무작위\n진입 {sd + 1}")
        ax.bar(lab, np.array(v) * 100, color=["#c0392b", "#95a5a6", "#95a5a6", "#95a5a6"])
        for i, x in enumerate(v):
            ax.text(i, x * 100, f"{x * 100:+.2f}", ha="center", va="bottom" if x >= 0 else "top", fontsize=8)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{NAME[name]}: 같은 청산, 진입만 다름")
        ax.set_ylabel("진입일 단위 거래당 수익(비용 뒤, %)")
        plain(ax)
    fig.tight_layout()
    fig.savefig(RCH / "v2_rsi_vs_random_entry.png", dpi=125)
    plt.close(fig)


def factor_alpha():
    f2 = pd.read_csv(R.RES / "2_rev2_factor.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, name in zip(axs, ("KR", "US")):
        x = f2[(f2["시장"] == name) & (f2["방식"] == "자리20") & (f2["설정"].isin(list(RSI_NAMES)))].drop_duplicates("설정")
        ax.barh([RSI_NAMES[s] for s in x["설정"]], x["알파(연)"] * 100, color="#7f8c8d")
        for i, (a, t) in enumerate(zip(x["알파(연)"], x["알파t"])):
            ax.text(a * 100, i, f" t {t:.1f}", va="center", fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{NAME[name]} RSI 규칙 요인 회귀 알파(20자리, 연 %)")
        plain(ax)
    fig.tight_layout()
    fig.savefig(RCH / "v2_factor_alpha.png", dpi=125)
    plt.close(fig)
    f2 = pd.read_csv(M.RES / "2_rev2_factor.csv")
    show = dict(MACD_NAMES, **{"M0 MACD 24-52-18": "느린 MACD 24-52-18", "M0 MACD 36-78-27": "느린 MACD 36-78-27",
                               "M0 MACD 48-104-36": "느린 MACD 48-104-36", "대조 200일선 돌파 보유": "대조: 200일선 위 보유"})
    show["M0 일반 MACD 교차"] = "일반 MACD 교차(12-26-9)"
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, name in zip(axs, ("KR", "US")):
        x = f2[(f2["시장"] == name) & (f2["방식"] == "자리20") & (f2["설정"].isin(list(show)))].drop_duplicates("설정")
        ax.barh([show[s] for s in x["설정"]], x["알파(연)"] * 100, color="#7f8c8d")
        for i, (a, t) in enumerate(zip(x["알파(연)"], x["알파t"])):
            ax.text(a * 100, i, f" t {t:.1f}", va="center", fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{NAME[name]} MACD 규칙 요인 회귀 알파(20자리, 연 %)")
        plain(ax)
    fig.tight_layout()
    fig.savefig(MCH / "v2_factor_alpha.png", dpi=125)
    plt.close(fig)


def pullback_grid():
    g = pd.read_csv(R.RES / "3_rev3_grid_oos.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.45})
    im = None
    for ax, name in zip(axs, ("KR", "US")):
        x = g[(g["시장"] == name) & (g["보유"] == 20)].pivot(index="지지", columns="청산RSI", values="전체_날짜평균") * 100
        im = ax.imshow(x.values, cmap="RdBu", vmin=-1, vmax=1)
        ax.set_xticks(range(len(x.columns)), [f"청산 RSI>{int(c)}" for c in x.columns])
        ax.set_yticks(range(len(x.index)), [f"RSI<{int(i)}" for i in x.index])
        ax.set_ylabel("진입: 상승 추세 중 RSI가 처음 내려간 선")
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                ax.text(j, i, f"{x.values[i, j]:+.2f}", ha="center", va="center", fontsize=9)
        ax.set_title(f"{NAME[name]}: 진입일 단위 거래당(%, 비용 뒤)", fontsize=10)
    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.savefig(RCH / "v2_pullback_grid.png", dpi=125, bbox_inches="tight")
    plt.close(fig)


def macd_length():
    allr = pd.concat([pd.read_csv(M.RES / f) for f in ("0_base.csv", "1_rev1_main.csv", "2_rev2_main.csv")])
    labs = [("M0 MACD 8-17-9", "8-17-9"), ("M0 일반 MACD 교차", "12-26-9"), ("M0 MACD 19-39-9", "19-39-9"), ("M0 MACD 24-52-18", "24-52-18"),
            ("M0 MACD 36-78-27", "36-78-27"), ("M0 MACD 48-104-36", "48-104-36")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, tt in zip(axs, ("날짜평균", "자리20CAGR"), ("진입일 단위 거래당(비용 뒤, %)", "20자리 포트폴리오 연수익(%)")):
        for name, c in (("KR", "#c0392b"), ("US", "#2c3e50")):
            v = [float(allr[(allr["시장"] == name) & (allr["설정"] == s)][col].iloc[0]) * 100 for s, _ in labs]
            ax.plot([lb for _, lb in labs], v, marker="o", color=c, label=NAME[name])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(tt)
        ax.tick_params(axis="x", rotation=30)
        ax.legend(fontsize=8)
        plain(ax)
    fig.suptitle("MACD 길이(빠른 선-느린 선-신호선): 빠를수록 나쁘고 느릴수록 좋아짐")
    fig.tight_layout()
    fig.savefig(MCH / "v2_macd_length.png", dpi=125)
    plt.close(fig)


def impulse_example(mk):
    I = M.ind(mk)
    code = "AAPL" if "AAPL" in mk["C"].columns else mk["C"].columns[0]
    sl = slice("2023-01-01", "2024-06-30")
    imp = M.impulse(I)[code].loc[sl]
    c = I["C"][code].loc[sl]
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1.4]})
    cols = imp.map({1: "#27ae60", -1: "#c0392b", 0: "#2980b9"})
    axs[0].scatter(c.index, c.values, c=cols.values, s=6)
    axs[0].set_title(f"{code} 종가와 임펄스 색(초록 = 13일 지수평균·히스토그램 둘 다 상승, 빨강 = 둘 다 하락, 파랑 = 엇갈림)", fontsize=9.5)
    axs[1].bar(I["hist"][code].loc[sl].index, I["hist"][code].loc[sl].values, color="#95a5a6", width=1.0, label="일반 MACD 히스토그램")
    axs[1].plot(I["zhist"][code].loc[sl], color="#c0392b", lw=1.0, label="제로 래그 히스토그램")
    axs[1].axhline(0, color="black", lw=0.7)
    axs[1].legend(fontsize=8)
    for ax in axs:
        plain(ax)
    fig.tight_layout()
    fig.savefig(MCH / "v2_impulse_zerolag_example.png", dpi=125)
    plt.close(fig)


def yearly_bars():
    """최종 설정 연도별(20자리) vs 벤치 — RSI 보조 규칙(미국)과 느린 MACD 결합(미국·한국)."""
    yr = pd.read_csv(R.RES / "3_final_yearly.csv", index_col=0)
    ym = pd.read_csv(M.RES / "3_final_yearly.csv", index_col=0)
    print("RSI 연도별 열:", list(yr.columns))
    print("MACD 연도별 열:", list(ym.columns))
    return yr, ym


def main():
    mks = {n: R.market(n) for n in ("KR", "US")}
    cum(mks)
    rsi_vs_random()
    factor_alpha()
    pullback_grid()
    macd_length()
    impulse_example(mks["US"])
    yearly_bars()
    print("저장 끝: rsi_trend_range/charts/v2_cum_KR·US, v2_rsi_vs_random_entry, v2_factor_alpha, v2_pullback_grid / "
          "macd_variants/charts/v2_cum_KR·US, v2_factor_alpha, v2_macd_length, v2_impulse_zerolag_example")


if __name__ == "__main__":
    main()
