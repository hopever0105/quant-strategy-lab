# -*- coding: utf-8 -*-
"""B-28 보고서용 새 그림: 누적수익 범례의 내부 약칭(AE)을 풀어 쓴 판. results/4_최종_대표_일별.csv 만 읽음(새 계산 없음)."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
daily = pd.read_csv(HERE / "results" / "4_최종_대표_일별.csv", index_col=0, parse_dates=True, encoding="utf-8-sig")
NM = {"AE(수익률)·업종+공적분": "수익률 오토인코더 · 업종+공적분",
      "AE(수익률+가치)·업종": "수익률+재무 오토인코더 · 업종",
      "재무만(가치질)·기본": "재무 8개 유사도 · 기본",
      "재무만(규모)·기본": "규모만 유사도 · 기본"}
fig, ax = plt.subplots(figsize=(11, 4.8))
for c in daily:
    ax.plot((1 + daily[c].fillna(0)).cumprod(), label=NM.get(c, c), lw=1.3)
ax.axhline(1, color="gray", lw=0.6)
ax.set_title("짝 고르는 방법별 누적 수익 (비용 0.20% 차감, 2015-01~2026-10)")
ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig(HERE / "charts" / "v2_fig1_누적수익.png", dpi=150); plt.close(fig)
print("저장 v2_fig1_누적수익.png")
