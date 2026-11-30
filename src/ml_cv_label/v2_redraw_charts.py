# -*- coding: utf-8 -*-
"""보고서용 차트 다시 그리기 (원래 charts/1~5 는 그대로 두고 v2_ 새 파일)
- v2_4_특징중요도.png: 특징 이름을 풀어 쓴 말로
- v2_5_한국_연도별.png: 세로축 %, 범례에서 'KR' 빼기
숫자는 results/2_중요도_변동성상관.csv, results/4_최종_연도별.csv 그대로.
실행: python v2_redraw_charts.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CH = HERE / "charts"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

NAME = {
    "r5": "최근 5일 수익",
    "r21": "최근 21일 수익",
    "mom12_1": "12개월 모멘텀(최근 1개월 제외)",
    "mom6_1": "6개월 모멘텀(최근 1개월 제외)",
    "vol20": "20일 변동성",
    "vol60": "60일 변동성",
    "z20": "20일 볼린저 위치(z)",
    "ma200": "200일 이동평균 대비",
    "max21": "21일 중 최대 하루 수익",
    "min21": "21일 중 최소 하루 수익",
}
MK = {"KR": "한국", "US": "미국"}

# ---------------------------------------------------------------- 특징 중요도
d = pd.read_csv(RES / "2_중요도_변동성상관.csv", encoding="utf-8-sig")
d = d[d["항목"].str.startswith("특징 중요도")].copy()
d["특징"] = d["항목"].str.replace("특징 중요도(이득 비중) ", "", regex=False)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, mkt in zip(axes, ["KR", "US"]):
    x = d[d["시장"] == mkt].pivot(index="특징", columns="설정", values="값")
    x = x.loc[x["트리플 배리어"].sort_values().index]
    y = np.arange(len(x))
    ax.barh(y - 0.2, x["고정 기간"] * 100, 0.4, label="고정 기간 레이블", color="#4472C4")
    ax.barh(y + 0.2, x["트리플 배리어"] * 100, 0.4, label="트리플 배리어 레이블", color="#ED7D31")
    ax.set_yticks(y)
    ax.set_yticklabels([NAME[k] for k in x.index], fontsize=9)
    ax.xaxis.set_major_formatter(mtick.FormatStrFormatter("%.0f%%"))
    ax.set_title(f"{MK[mkt]}: 특징 중요도(나무 분할 이득 비중, 2001~2024 학습)", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(CH / "v2_4_특징중요도.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 한국 연도별
y = pd.read_csv(RES / "4_최종_연도별.csv", encoding="utf-8-sig", index_col=0)
cols = [("KR 후보", "후보 모델", "#1F3864"), ("KR 동일가중", "유니버스 동일가중", "#ED7D31"),
        ("KR 코스피", "코스피", "#70AD47"), ("KR 저변동 10% + 버퍼", "저변동 10% + 버퍼", "#C00000")]
fig, ax = plt.subplots(figsize=(13, 4.6))
w = 0.2
xs = np.arange(len(y))
for i, (c, lab, col) in enumerate(cols):
    ax.bar(xs + (i - 1.5) * w, y[c] * 100, w, label=lab, color=col)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(xs)
ax.set_xticklabels([str(i) for i in y.index], rotation=90, fontsize=9)
ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.0f%%"))
ax.set_title("한국: 연도별 수익률(비용 후, 2026년은 10월 22일까지)", fontsize=11)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=9, ncol=4, loc="upper center")
fig.tight_layout()
fig.savefig(CH / "v2_5_한국_연도별.png", dpi=150)
plt.close(fig)
print("저장: charts/v2_4_특징중요도.png, charts/v2_5_한국_연도별.png")
