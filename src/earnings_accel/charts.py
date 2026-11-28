# -*- coding: utf-8 -*-
"""이익 가속도 전략 — 6) 차트 (matplotlib, 맑은 고딕). 결과는 charts/*.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
DATA, RES, CH = HERE / "data", HERE / "results", HERE / "charts"
CH.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.edgecolor": "#b8b7b0",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRAY = "#8a8984"


def stock_panel(mk, code, name, unit, fn):
    """위: 월말 주가(로그), 아래: TTM 영업이익. 가속(acc>0) 공시 구간 음영. 축은 하나씩(이중축 없음)."""
    px = pd.read_pickle(DATA / f"{mk}_px.pkl")[code].dropna()
    p = px.resample("ME").last().loc["2016-01-01":]
    Q = pd.read_pickle(DATA / f"{mk}_qm.pkl")
    q = Q[Q["code"] == code].dropna(subset=["op_ttm"])
    q = q[q["qend"] >= "2016-01-01"]
    fig, ax = plt.subplots(2, 1, figsize=(8.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    for _, r in q.dropna(subset=["acc"]).iterrows():
        a0 = r["avail"]
        nxt = q[q["avail"] > a0]["avail"]
        a1 = nxt.iloc[0] if len(nxt) else p.index[-1]
        if r["acc"] > 0:
            for a in ax:
                a.axvspan(a0, a1, color=C3, alpha=0.10, lw=0)
    ax[0].plot(p.index, p.values, color=C1, lw=2)
    ax[0].set_yscale("log")
    ax[0].set_title(f"{name}: 월말 주가(로그 눈금)", loc="left", fontsize=10)
    ax[1].bar(q["qend"], q["op_ttm"] / unit[0], width=60, color=C2, edgecolor="white", linewidth=1)
    ax[1].axhline(0, color=GRAY, lw=0.8)
    ax[1].set_title(f"최근 4분기 영업이익 합계({unit[1]}, 분기말 기준)", loc="left", fontsize=10)
    ax[1].text(0.01, 0.92, "초록 음영 = 공시된 이익 증가 폭이 커지는 중(가속도 > 0)인 기간", transform=ax[1].transAxes,
               fontsize=8, color="#52514e", va="top")
    fig.tight_layout()
    fig.savefig(CH / fn, dpi=170)
    plt.close(fig)


def leads():
    E = pd.read_csv(RES / "events.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=False)
    for a, mk, nm in [(ax[0], "kr", "한국"), (ax[1], "us", "미국")]:
        g = E[(E["시장"] == mk) & (E["종류"] == "정점")]["이익정점앞선개월"]
        bins = np.arange(-12.5, 25, 3)
        a.hist(g.clip(-12, 24), bins=bins, color=C1, edgecolor="white", linewidth=2)
        a.axvline(0, color=GRAY, lw=1, ls="--")
        a.axvline(g.median(), color=C2, lw=2)
        a.set_title(f"{nm} 경기순환주 {len(g):,}건: 중앙값 {g.median():.0f}개월 먼저", loc="left", fontsize=10)
        a.set_xlabel("주가 꼭대기가 이익 정점(분기말)보다 앞선 개월 (+ = 주가가 먼저)")
        a.set_ylabel("건수")
    fig.tight_layout()
    fig.savefig(CH / "lead_hist.png", dpi=170)
    plt.close(fig)


def curves():
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for a, mk, nm in [(ax[0], "kr", "한국"), (ax[1], "us", "미국")]:
        S = pd.read_pickle(RES / f"{mk}_series.pkl")
        for col, lab, c in [("경기순환주_acc_T3", "가속 상위 1/3", C1), ("경기순환주_acc_T1", "가속 하위 1/3", C2),
                            ("경기순환주 가속 중만 보유", "가속 중만 보유", C3), ("경기순환주 동일가중", "경기순환주 전체", GRAY)]:
            nav = (1 + S[col].fillna(0)).cumprod()
            a.plot(nav.index, nav.values, color=c, lw=2 if c != GRAY else 1.6, label=lab, ls="-" if c != GRAY else "--")
        a.set_title(f"{nm}: 경기순환주 안에서 누적 수익(1 = 시작)", loc="left", fontsize=10)
        a.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(CH / "curves.png", dpi=170)
    plt.close(fig)


def per_paradox():
    d = pd.read_csv(RES / "main_table.csv")
    d = d[d["조건"] == "기본"]
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    for a, mk, nm in [(ax[0], "kr", "한국"), (ax[1], "us", "미국")]:
        x = np.arange(3)
        for k, (grp, c) in enumerate([("경기순환주", C2), ("안정주", C1)]):
            v = [d[(d["시장"] == mk) & (d["구분"] == f"{grp} · 이익수익률(PER 역수) {t} 1/3")]["CAGR"].iloc[0] for t in ["하위", "중간", "상위"]]
            a.bar(x + (k - 0.5) * 0.38, np.array(v) * 100, width=0.36, color=c, label=grp, edgecolor="white", linewidth=2)
        a.set_xticks(x, ["PER 높음\n(이익수익률 하위)", "중간", "PER 낮음\n(이익수익률 상위)"])
        a.axhline(0, color=GRAY, lw=0.8)
        a.set_title(f"{nm}: 연평균 수익률(%)", loc="left", fontsize=10)
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "per_paradox.png", dpi=170)
    plt.close(fig)


def robust_bar():
    d = pd.read_csv(RES / "robust_table.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
    for a, mk, nm in [(ax[0], "kr", "한국"), (ax[1], "us", "미국")]:
        g = d[d["시장"] == mk].reset_index(drop=True)
        y = np.arange(len(g))[::-1]
        v = g["롱숏CAGR"] * 100
        a.barh(y, v, color=[C1 if x >= 0 else C2 for x in v], height=0.6, edgecolor="white", linewidth=2)
        a.axvline(0, color=GRAY, lw=0.8)
        a.set_yticks(y, g["조건"].str.replace("·", ", "))
        a.set_title(f"{nm}: 가속 상위 - 하위 연평균(%p)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(CH / "robust.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    stock_panel("kr", "000660", "SK하이닉스", (1e12, "조 원"), "hynix.png")
    stock_panel("us", "MU", "마이크론", (1e9, "십억 달러"), "micron.png")
    leads()
    curves()
    per_paradox()
    robust_bar()
    print("차트 저장", sorted(x.name for x in CH.glob("*.png")))
