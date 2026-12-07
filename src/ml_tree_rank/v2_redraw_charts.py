# -*- coding: utf-8 -*-
"""보고서용 v2 차트: 내부 코드 이름 대신 한글 특징 이름. results/*.csv 만 읽음(새 계산 없음)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
RES, CH = HERE / "results", HERE / "charts"

NAME = {
    "r5": "5일 수익", "r21": "21일 수익", "mom12_1": "12-1 모멘텀", "mom6_1": "6-1 모멘텀",
    "vol20": "20일 변동성", "vol60": "60일 변동성", "z20": "20일 이격(z 점수)", "ma200": "200일선 대비",
    "max21": "21일 최대 일간 수익", "min21": "21일 최소 일간 수익", "liq20": "20일 평균 거래대금",
    "amtr": "거래대금 급증(20일/120일)", "amihud": "비유동성(아미후드)", "beta": "베타",
    "ivol": "잔차 변동성", "skew60": "60일 왜도", "hi52": "52주 고점 근접", "mcap": "시가총액",
}

# 1) 특징 중요도
imp = pd.read_csv(RES / "1_중요도.csv", encoding="utf-8-sig")
imp = imp[imp["모델"] == "reg_all"]
fig, axs = plt.subplots(1, 2, figsize=(11, 5))
for ax, (nm, g) in zip(axs, imp.groupby("시장")):
    g = g.sort_values("이득 비중")
    ax.barh([NAME[x] for x in g["특징"]], g["이득 비중"] * 100, color="#1F3864" if nm == "KR" else "#7f7f7f")
    ax.set_title(f"{'한국' if nm == 'KR' else '미국'} 특징 중요도(2026년 모델, 시장 특징 없음)", fontsize=10)
    ax.set_xlabel("나무 분할 이득 비중(%)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "v2_5_특징중요도.png", dpi=130)
plt.close(fig)

# 2) 한국 연도별 수익(후보·시장 특징 없음·동일가중·코스피)
yr = pd.read_csv(RES / "4_최종_연도별.csv", encoding="utf-8-sig")
k = yr[yr["시장"] == "KR"].set_index("연도")
cols = [("후보", "#1F3864"), ("시장 특징 없음", "#9dc3e6"), ("유니버스 동일가중", "#bfbfbf"), ("코스피", "#c55a11")]
fig, ax = plt.subplots(figsize=(11, 4.6))
w = 0.2
xs = range(len(k))
for i, (c, col) in enumerate(cols):
    ax.bar([x + (i - 1.5) * w for x in xs], k[c] * 100, width=w, label=c, color=col)
ax.set_xticks(list(xs))
ax.set_xticklabels([str(int(y)) for y in k.index], rotation=90, fontsize=8)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("연 수익(%)")
ax.set_title("한국 연도별 수익(비용 뒤, 2026년은 10월 22일까지)", fontsize=11)
ax.legend(fontsize=8, ncol=4)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "v2_6_한국_연도별.png", dpi=130)
plt.close(fig)
print("v2 차트 저장 완료")
