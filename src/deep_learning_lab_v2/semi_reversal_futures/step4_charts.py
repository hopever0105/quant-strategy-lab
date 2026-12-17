# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lib import HERE, run
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
R = HERE / "results"; C = HERE / "charts"
out = pd.read_pickle(R / "final_out.pkl"); p = pd.read_pickle(R / "panel.pkl")
# 1 누적
fig, ax = plt.subplots(figsize=(10, 5))
for k, v in out.items():
    ax.plot((1 + v[0]).cumprod(), label=k)
ax.axvline(pd.Timestamp("2022-01-01"), color="gray", ls="--"); ax.text(pd.Timestamp("2022-02-01"), ax.get_ylim()[1]*0.97, "검증 구간 →")
ax.set_title("반도체 주식선물 장중 매도: 누적 가치(비용 후)"); ax.legend(); fig.tight_layout(); fig.savefig(C / "01_누적가치.png", dpi=130); plt.close(fig)
# 2 선물 vs 현물 1회 비용 전·후
rb = pd.read_csv(R / "강건성.csv")
rows = {"기본 규칙 현물": run(p, {"q": 80, "inst": "spot"}), "기본 규칙 선물": run(p, {"q": 80}),
        "B 최종 현물": run(p, {"q": 90, "vol_hi": True, "regime": "above", "inst": "spot"}), "B 최종 선물": out["B 최종"][:3]}
lab = list(rows); gross = [rows[k][2].gross.mean()*100 for k in lab]; net = [rows[k][2].net.mean()*100 for k in lab]
x = np.arange(len(lab)); fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x-0.2, gross, 0.4, label="비용 전"); ax.bar(x+0.2, net, 0.4, label="비용 후")
ax.set_xticks(x, lab); ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("매매 1회 평균(%)"); ax.set_title("현물 공매도 vs 주식선물 매도: 1회 평균 수익"); ax.legend()
fig.tight_layout(); fig.savefig(C / "02_현물_선물_비교.png", dpi=130); plt.close(fig)
# 3 연도별
yr = pd.read_csv(R / "연도별.csv", index_col=0)
fig, ax = plt.subplots(figsize=(10, 4.5)); yr[["기본", "B 최종", "A 최종"]].mul(100).plot.bar(ax=ax)
ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("%"); ax.set_title("연도별 수익(비용 후)"); fig.tight_layout(); fig.savefig(C / "03_연도별.png", dpi=130); plt.close(fig)
# 4 무작위 진입
sims = pd.read_csv(R / "무작위진입.csv")["무작위_일평균"] * 1e4
real = out["B 최종"][0].mean() * 1e4
fig, ax = plt.subplots(figsize=(8, 4)); ax.hist(sims, bins=40, color="#999"); ax.axvline(real, color="r", label=f"실제 {real:.2f}bp")
ax.set_title("무작위 진입 1,000번 vs 실제(일평균, bp)"); ax.legend(); fig.tight_layout(); fig.savefig(C / "04_무작위진입.png", dpi=130); plt.close(fig)
# 5 시장 장중과 산점도
t = out["B 최종"][2]
fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(t.k200_intra*100, t.net*100, s=10, alpha=0.6)
ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("그날 코스피200 선물 장중 수익(%)"); ax.set_ylabel("매매 1회 순수익(%)"); ax.set_title("수익 원천: 반도체 되돌림 = 시장 전체 장중 하락")
fig.tight_layout(); fig.savefig(C / "05_시장장중_산점도.png", dpi=130); plt.close(fig)
print("차트 5개 저장")
