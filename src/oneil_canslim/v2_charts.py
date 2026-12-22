# -*- coding: utf-8 -*-
"""B-14 보고서용 그림 다시 그리기 (새 계산 없음, results/ CSV 만 읽음)
- v2_1_cum_final.png : 1_cum_final.png 의 로그 축 눈금이 '6×10^-1' 지수 표기 + 마이너스 깨짐 → 일반 숫자 눈금
- v2_2_ablation.png  : 2_ablation.png 의 '−A' 같은 눈금 글자가 깨짐 → 'A 제외' 로 풀어 씀
- v2_7_stop_grid.png : 7_stop_grid.png 범례가 선을 가림 → 범례를 그림 밖으로
- v2_3_neighbors·v2_4_yearly·v2_5_factor·v2_6_holdings.png : 원래 그림 제목의 내부 약칭(장기판·전체판)을 풀어 쓴 이름으로(값은 같은 CSV·work/ret3.pkl)
실행: python v2_charts.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RES, CH = HERE / "results", HERE / "charts"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

LAB = {"KR_LONG": "한국 시총 상위 500 (2017-04~, C 제외)", "KR": "한국 시총 상위 500 (2019-05~, C 포함)",
       "KRALL_LONG": "한국 전 종목 (2017-04~, C 제외)", "KRALL": "한국 전 종목 (2019-05~, C 포함)",
       "US": "미국 거래대금 상위 1,000 (2011-01~)"}

# ---------------------------------------------------------------- 1. 누적
R = pd.read_csv(RES / "3_daily_returns.csv", index_col=0, parse_dates=True, encoding="utf-8-sig")
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, key in zip(axs, ["KR_LONG", "KRALL_LONG", "US"]):
    bn = "SPY" if key == "US" else "코스피"
    for tag, col, lw in [("최종", "#c0392b", 2.0), ("손절 없음", "#e67e22", 1.2), ("지수", "#34495e", 1.4),
                         ("지수+M", "#7f8c8d", 1.0), ("동일가중", "#95a5a6", 1.0)]:
        s = R[f"{key}|{tag}"].dropna()
        lab = {"최종": "CAN SLIM 최종(손절 8%)", "손절 없음": "CAN SLIM 손절 없음", "지수": bn,
               "지수+M": bn + " + 200일선 아래 현금", "동일가중": "유니버스 동일가중"}[tag]
        ax.plot((1 + s).cumprod(), color=col, lw=lw, label=lab, ls="--" if tag == "지수+M" else "-")
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ticks = [t for t in [0.5, 0.6, 0.8, 1, 1.5, 2, 3, 4, 5, 6, 8] if lo <= t <= hi]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(LAB[key], fontsize=10)
    ax.set_ylabel("1원이 된 금액(로그 축)", fontsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(CH / "v2_1_cum_final.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 2. 조건 빼기
S1 = pd.read_csv(RES / "1_rev1_summary.csv", encoding="utf-8-sig")
order = ["1/n 다 투자", "−C", "−A", "−N", "−S", "−L", "−M", "가격만 N·L·M", "재무만 C·A·M", "L·M", "L만(상대강도 상위20)"]
name = {"1/n 다 투자": "조건 전부(1/n)", "가격만 N·L·M": "가격만 N·L·M", "재무만 C·A·M": "재무만 C·A·M",
        "L·M": "L·M 만", "L만(상대강도 상위20)": "상대강도 상위 20만"}
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, key in zip(axs, ["KR_LONG", "KRALL_LONG", "US"]):
    d = S1[S1["구분"] == key].set_index("실험")["연수익(CAGR)"].reindex(order).dropna()
    cols = ["#c0392b" if i == 0 else ("#2980b9" if v > 0 else "#7f8c8d") for i, v in enumerate(d.values)]
    ax.barh(range(len(d)), d.values * 100, color=cols)
    labels = [name.get(x, x.replace("−", "") + " 제외") for x in d.index]
    ax.set_yticks(range(len(d)), labels, fontsize=8)
    for i, v in enumerate(d.values):
        ax.text(v * 100 + (0.4 if v >= 0 else -0.4), i, f"{v * 100:.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(LAB[key] + "\n조건 하나씩 빼기 — 연수익 %(비용 뒤, 1/n)", fontsize=9)
    ax.grid(alpha=0.3, axis="x")
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0 - 3, x1 + 3)
fig.tight_layout()
fig.savefig(CH / "v2_2_ablation.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 7. 손절 폭
S3 = pd.read_csv(RES / "3_rev3_summary.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(10, 4.2))
for key, col in [("KR_LONG", "#c0392b"), ("KR", "#e67e22"), ("KRALL_LONG", "#8e44ad"), ("KRALL", "#2980b9"), ("US", "#34495e")]:
    d = S3[S3["구분"] == key].set_index("실험")
    ys = [d.loc[k, "샤프"] for k in ["손절 6%", "손절 7%", "최종(손절 8%)", "손절 10%", "손절 15%", "기본(손절 없음)"]]
    ax.plot(range(6), ys, "o-", color=col, label=LAB[key])
ax.set_xticks(range(6), ["6%", "7%", "8%(최종)", "10%", "15%", "없음"])
ax.set_xlabel("손절 폭(그달 산 값 대비 종가 하락)")
ax.set_ylabel("샤프(비용 뒤)")
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
ax.grid(alpha=0.3)
ax.set_title("손절 폭에 따른 샤프", fontsize=10)
fig.tight_layout()
fig.savefig(CH / "v2_7_stop_grid.png", dpi=130)
plt.close(fig)

import numpy as np  # noqa: E402

# ---------------------------------------------------------------- 3. 주변값
S2 = pd.read_csv(RES / "2_rev2_summary.csv", encoding="utf-8-sig")
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
for ax, key in zip(axs, ["KR_LONG", "US"]):
    d = S2[S2["구분"] == key].set_index("실험")
    d = d[~d.index.str.contains("점수|A통과|1/max\\(n,5\\)")]
    ax.barh(range(len(d)), d["샤프"].values, color=["#c0392b" if "기본" in i else "#2980b9" for i in d.index])
    ax.set_yticks(range(len(d)), d.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_title(LAB[key] + " — 주변값 샤프(비용 뒤)", fontsize=9)
    ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(CH / "v2_3_neighbors.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 4. 연도별
fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
for ax, key in zip(axs, ["KR_LONG", "US"]):
    Y = pd.read_csv(RES / f"3_yearly_{key}.csv", index_col=0, encoding="utf-8-sig")
    bn = "코스피" if key != "US" else "SPY"
    x = np.arange(len(Y))
    ax.bar(x - 0.2, Y["최종"] * 100, 0.4, color="#c0392b", label="CAN SLIM 최종")
    ax.bar(x + 0.2, Y[bn] * 100, 0.4, color="#34495e", label=bn)
    ax.set_xticks(x, Y.index, fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(LAB[key] + " 연도별 수익(%)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(CH / "v2_4_yearly.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 5. 요인
FR = pd.read_csv(RES / "3_rev3_factor.csv", encoding="utf-8-sig")
nmap = {"Mkt-RF": "시장", "SMB": "규모", "HML": "가치", "RMW": "수익성", "CMA": "투자", "MOM": "모멘텀"}
fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
for ax, (keys, cols) in zip(axs, [(["KR_LONG", "KR", "KRALL_LONG", "KRALL"], ["Mkt-RF", "SMB", "HML", "MOM"]),
                                  (["US"], ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"])]):
    wv = 0.8 / len(keys)
    for i, key in enumerate(keys):
        rr = FR[(FR["구분"] == key) & (FR["대상"] == "최종")].iloc[0]
        ax.bar(np.arange(len(cols)) + (i - (len(keys) - 1) / 2) * wv, [rr[c_] for c_ in cols], wv,
               label=f"{LAB[key]} 알파 {rr['알파(연)'] * 100:+.1f}%(t {rr['알파t']:.1f})")
    ax.set_xticks(range(len(cols)), [nmap[c_] for c_ in cols])
    ax.axhline(0, color="k", lw=0.8)
    ax.legend(fontsize=7)
    ax.set_title("최종 전략 요인 노출(일간 회귀 계수)", fontsize=9)
    ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(CH / "v2_5_factor.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 6. 보유 종목 수
EX = pd.read_pickle(HERE / "work" / "ret3.pkl")["EXTRA"]
fig, axs = plt.subplots(2, 1, figsize=(13, 6))
for ax, key in zip(axs, ["KR_LONG", "US"]):
    n, npass = EX[(key, "보유")], EX[(key, "npass")]
    ax.bar(n.index, n.values, width=20, color="#c0392b", label="보유 종목 수(지수 200일선 아래면 0)")
    ax.plot(npass.index, npass.values, color="#2980b9", lw=1, label="조건 전부 통과 종목 수")
    ax.set_title(LAB[key], fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "v2_6_holdings.png", dpi=130)
plt.close(fig)
print("저장: v2_1~v2_7 그림 7장")
