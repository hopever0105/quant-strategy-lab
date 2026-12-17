# -*- coding: utf-8 -*-
"""B-28 보고서용 새 그림: 범례의 내부 약칭(B 최종·A 최종)을 풀어 쓴 판. 원래 그림은 그대로 둔다(새 계산 없음)."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
R = HERE / "results"; C = HERE / "charts"
out = pd.read_pickle(R / "final_out.pkl")


def nm(k):
    k = str(k)
    if k.startswith("B 최종"):
        return "필터 더한 규칙(이후 방식)"
    if k.startswith("A 최종"):
        return "필터 더한 규칙(이전 방식)"
    if k.startswith("기본"):
        return "기본 규칙(확률 상위 20%)"
    if "지정" in k:
        return "지정 규칙(변동성 상위 1/3 + 확률 비례)"
    return k


print("원래 이름:", list(out.keys()))
fig, ax = plt.subplots(figsize=(10, 5))
for k, v in out.items():
    ax.plot((1 + v[0]).cumprod(), label=nm(k))
ax.axvline(pd.Timestamp("2022-01-01"), color="gray", ls="--"); ax.text(pd.Timestamp("2022-02-01"), ax.get_ylim()[1] * 0.97, "검증 구간 →")
ax.set_title("KODEX 반도체 장중 매수: 누적 가치(왕복 비용 0.10%)"); ax.legend(); fig.tight_layout(); fig.savefig(C / "v2_01_누적가치.png", dpi=130); plt.close(fig)
yr = pd.read_csv(R / "연도별.csv", index_col=0)
print("연도별 열:", list(yr.columns))
yr.columns = [nm(c) for c in yr.columns]
fig, ax = plt.subplots(figsize=(11, 4.5)); yr.mul(100).plot.bar(ax=ax); ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("%"); ax.set_title("연도별 수익(비용 0.10%, 2026은 11월까지)")
fig.tight_layout(); fig.savefig(C / "v2_02_연도별.png", dpi=130); plt.close(fig)
print("저장 v2_01·v2_02")
