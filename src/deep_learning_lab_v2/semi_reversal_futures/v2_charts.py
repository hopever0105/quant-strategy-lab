# -*- coding: utf-8 -*-
"""B-28 보고서용 새 그림: 범례의 내부 약칭(B 최종·A 최종)을 풀어 쓴 판. 원래 그림은 그대로 둔다(새 계산 없음, final_out.pkl 만 읽음)."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
R = HERE / "results"; C = HERE / "charts"
out = pd.read_pickle(R / "final_out.pkl")
NM = {"기본": "기본 규칙", "B 최종": "좁힌 규칙(이후 방식)", "A 최종": "좁힌 규칙(이전 방식)"}
print("원래 이름:", list(out.keys()))
fig, ax = plt.subplots(figsize=(10, 5))
for k, v in out.items():
    ax.plot((1 + v[0]).cumprod(), label=NM.get(k, k))
ax.axvline(pd.Timestamp("2022-01-01"), color="gray", ls="--"); ax.text(pd.Timestamp("2022-02-01"), ax.get_ylim()[1] * 0.97, "검증 구간 →")
ax.set_title("반도체 주식선물 장중 매도: 누적 가치(비용 후)"); ax.legend(); fig.tight_layout(); fig.savefig(C / "v2_01_누적가치.png", dpi=130); plt.close(fig)
print("저장 v2_01_누적가치.png")

# 2 현물 vs 선물 1회 비용 전·후 (step4_charts.py 와 같은 계산, 이름만 풀어 씀)
import numpy as np
from lib import run
p = pd.read_pickle(R / "panel.pkl")
rows = {"기본 규칙\n현물 공매도": run(p, {"q": 80, "inst": "spot"}), "기본 규칙\n선물 매도": run(p, {"q": 80}),
        "좁힌 규칙\n현물 공매도": run(p, {"q": 90, "vol_hi": True, "regime": "above", "inst": "spot"}), "좁힌 규칙\n선물 매도": out["B 최종"][:3]}
lab = list(rows); gross = [rows[k][2].gross.mean() * 100 for k in lab]; net = [rows[k][2].net.mean() * 100 for k in lab]
print("비용 전:", [round(g, 3) for g in gross], "비용 후:", [round(n, 3) for n in net])
x = np.arange(len(lab)); fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - 0.2, gross, 0.4, label="비용 전"); ax.bar(x + 0.2, net, 0.4, label="비용 후")
ax.set_xticks(x, lab); ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("매매 1회 평균(%)"); ax.set_title("현물 공매도 vs 주식선물 매도: 1회 평균 수익"); ax.legend()
fig.tight_layout(); fig.savefig(C / "v2_02_현물_선물_비교.png", dpi=130); plt.close(fig)
print("저장 v2_02_현물_선물_비교.png")
