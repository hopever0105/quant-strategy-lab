# -*- coding: utf-8 -*-
"""v2 보고서용 차트(step4_charts.py 복사본, 그림 제목·범례에서 내부 코드 이름 제거, v2_ 파일로 저장. 원본 그림은 그대로)
원래 설명: (저장된 결과만 읽음, 계산 없음)
1) 4_equity_KR/US.png: M1 영상 규칙 vs 폭+국면 변형(자리 20·후보 전체 동일가중) vs 벤치 누적(로그, 눈금은 일반 숫자)
2) 4_signal_count.png: 진입일 신호 수별 진입일 평균 수익(비용 뒤) — 한국·미국 M1 기본 (0_trades 재계산)
3) 4_yearly_final.png: 최종 후보(밴드 0.3·고점 20·눌림 10 + 폭+국면, 자리 20) 연도별 수익 vs 벤치
4) 4_cluster_vs_trade.png: 거래 단위 평균 vs 진입일 단위 평균(비용 뒤) 설정별
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES, CH = HERE / "results", HERE / "charts"
CH.mkdir(exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
COST = {"KR": 0.0025, "US": 0.001}
NAME = {"KR": "한국", "US": "미국"}


def plain(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def equity(m):
    sets = [("M1 기본_자리", "영상 규칙 그대로(자리 20)"), ("M1 폭국면_자리", "폭+국면(자리 20)"),
            ("M1 폭국면_후보", "폭+국면(후보 전체 동일가중)"),
            ("M1 밴드0.3고점20눌림10_폭국면_자리", "밴드 0.3·고점 20·눌림 10 + 폭+국면(자리 20)"),
            ("M1 밴드0.3고점20눌림10_폭국면_후보", "밴드 0.3·고점 20·눌림 10 + 폭+국면(동일가중)")]
    fig, ax = plt.subplots(figsize=(10, 5))
    for key, lab in sets:
        r = pd.read_pickle(RES / f"3_ret_{m}_{key.replace(' ', '_')}.pkl")
        ax.plot((1 + r).cumprod(), label=lab, lw=1.2)
    y = pd.read_csv(RES / "3_rev3_yearly.csv", index_col=0)
    sys.path.insert(0, str(HERE))
    import kl_lib as K
    mk = K.market(m)
    b = mk["bench"].reindex(r.index).fillna(0)
    ax.plot((1 + b).cumprod(), label="코스피" if m == "KR" else "SPY", color="gray", lw=1.4)
    ax.set_yscale("log")
    plain(ax)
    ax.set_title(f"{NAME[m]} 더블 볼린저 눌림 돌파 누적 수익(로그 눈금, 1 = 2000-02 시작)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CH / f"v2_equity_{m}.png", dpi=120)
    plt.close(fig)


def signal_count():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, m in zip(axes, ("KR", "US")):
        tr = pd.read_pickle(RES / f"0_trades_{m}_M1.pkl")
        c = COST[m]
        part = tr.t_part >= 0
        g = np.where(part, (tr.p_part * tr.frac + tr.p_exit * (1 - tr.frac)) / tr.fill, tr.p_exit / tr.fill)
        tr["ret"] = g * (1 - c) / (1 + c) - 1
        dm = tr.groupby("t").ret.mean()
        n = tr.groupby("t").size()
        bins = pd.cut(n, [0, 1, 3, 10, 30, 1e9], labels=["1건", "2~3건", "4~10건", "11~30건", "31건 이상"])
        v = dm.groupby(bins, observed=False).mean() * 100
        cnt = dm.groupby(bins, observed=False).size()
        ax.bar(v.index.astype(str), v.values, color=["#c0504d" if x < 0 else "#4f81bd" for x in v.values])
        for i, (x, k) in enumerate(zip(v.values, cnt.values)):
            ax.text(i, x, f"{x:+.2f}%\n({k}일)", ha="center", va="bottom" if x >= 0 else "top", fontsize=8)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{NAME[m]} 더블 볼린저 눌림 돌파: 같은 날 신호 수별 진입일 평균 수익(비용 뒤)")
        ax.set_ylabel("%")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(CH / "v2_signal_count.png", dpi=120)
    plt.close(fig)


def yearly():
    y = pd.read_csv(RES / "3_rev3_yearly.csv", index_col=0)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, m in zip(axes, ("KR", "US")):
        s = y[f"{m} M1 밴드0.3·고점20·눌림10 폭+국면 | 자리20"] * 100
        b = y[f"{m} 벤치"] * 100
        x = np.arange(len(y))
        ax.bar(x - 0.2, s.values, 0.4, label="최종 후보(자리 20)")
        ax.bar(x + 0.2, b.values, 0.4, label="코스피" if m == "KR" else "SPY", color="gray")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{NAME[m]} 연도별 수익률(%) — 밴드 0.3·고점 20·눌림 10 + 시장 폭 + 지수 200일선 위")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        ax.set_xticks(x)
        ax.set_xticklabels(y.index, rotation=90)
    fig.tight_layout()
    fig.savefig(CH / "v2_yearly_final.png", dpi=120)
    plt.close(fig)


def cluster():
    c = pd.read_csv(RES / "3_rev3_cluster.csv")
    c = c[c["시장"].isin(["KR", "US"])]
    lab = c["시장"].map(NAME) + " " + c["설정"].astype(str).str.replace("M1", "더블 볼린저 눌림 돌파", regex=False).str.replace("M3", "볼린저 RSI 돌파", regex=False).str.replace("M2", "RSI 다이버전스 되돌림", regex=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    yy = np.arange(len(c))
    ax.barh(yy + 0.2, c["거래평균"] * 100, 0.4, label="거래 단위 평균")
    ax.barh(yy - 0.2, c["날짜평균"] * 100, 0.4, label="진입일 단위 평균", color="#c0504d")
    ax.set_yticks(yy)
    ax.set_yticklabels(lab, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("비용 뒤 거래당 수익(%)")
    ax.set_title("거래 단위 vs 진입일 단위 평균: 같은 날 몰린 신호를 하나로 보면 우위가 사라진다")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(CH / "v2_cluster_vs_trade.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    for m in ("KR", "US"):
        equity(m)
    signal_count()
    yearly()
    cluster()
    print("차트 저장:", sorted(p.name for p in CH.glob("v2_*.png")))
