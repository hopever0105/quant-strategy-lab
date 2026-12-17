# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lib import HERE, load_panel, run
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
R = HERE / "results"; C = HERE / "charts"; p = load_panel()
out = pd.read_pickle(R / "final_out.pkl")
fig, ax = plt.subplots(figsize=(10, 5))
for k, v in out.items(): ax.plot((1 + v[0]).cumprod(), label=k)
ax.axvline(pd.Timestamp("2022-01-01"), color="gray", ls="--"); ax.text(pd.Timestamp("2022-02-01"), ax.get_ylim()[1] * 0.97, "검증 구간 →")
ax.set_title("KODEX 반도체 장중 매수: 누적 가치(왕복 비용 0.10%)"); ax.legend(); fig.tight_layout(); fig.savefig(C / "01_누적가치.png", dpi=130); plt.close(fig)
yr = pd.read_csv(R / "연도별.csv", index_col=0)
fig, ax = plt.subplots(figsize=(11, 4.5)); yr.mul(100).plot.bar(ax=ax); ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("%"); ax.set_title("연도별 수익(비용 0.10%, 2026은 11월까지)")
fig.tight_layout(); fig.savefig(C / "02_연도별.png", dpi=130); plt.close(fig)
vt = pd.read_csv(R / "변동성구간.csv"); pv = vt.pivot(index="변동성 구간", columns="기간", values="1회평균_비용전").mul(100)[["전체", "학습 2014-2021", "검증 2022-2026"]]
fig, ax = plt.subplots(figsize=(8, 4.5)); pv.plot.bar(ax=ax, rot=0); ax.axhline(0.10, color="r", ls="--", lw=1); ax.text(2.4, 0.12, "왕복 비용 0.10%", color="r", ha="right")
ax.set_ylabel("매매 1회 평균(비용 전, %)"); ax.set_title("최근 20일 변동성 구간별 1회 수익(기본 신호일)"); fig.tight_layout(); fig.savefig(C / "03_변동성구간.png", dpi=130); plt.close(fig)
cfg = {"기본": {}, "지정 규칙": {"vol": "3rd", "size": True}}
import json
lg = pd.read_csv(R / "회차표.csv")
for m in "AB": cfg[f"{m} 최종"] = json.loads(lg[lg.방식 == m].iloc[-1]["설정"])
costs = [0.0005, 0.0010, 0.0015, 0.0020]
fig, ax = plt.subplots(figsize=(8, 4.5))
for nm, c in cfg.items():
    s = []
    for co in costs:
        d, t = run(p, c, "091160", co); s.append(d.mean() / d.std() * np.sqrt(252))
    ax.plot([x * 100 for x in costs], s, marker="o", label=nm)
ax.set_xlabel("왕복 비용(%)"); ax.set_ylabel("샤프"); ax.set_title("비용 민감도: 변동성 필터가 비용에 덜 민감하다"); ax.legend(); fig.tight_layout(); fig.savefig(C / "04_비용민감도.png", dpi=130); plt.close(fig)
sims = pd.read_csv(R / "무작위진입.csv")["무작위_같은필터"] * 100
real = pd.read_csv(R / "강건성.csv").iloc[0]["1회평균_비용후"]
fig, ax = plt.subplots(figsize=(8, 4.5)); ax.hist(sims, bins=50, color="#999"); 
d, t = run(p, cfg["B 최종"], "091160", 0.0010); ax.axvline(t.gross.mean() * 100, color="r", lw=2); ax.text(t.gross.mean() * 100, ax.get_ylim()[1] * 0.9, " B 최종 실제", color="r")
ax.set_xlabel("매매 1회 평균 장중 수익(%, 비용 전)"); ax.set_title("무작위 진입 대조: 같은 변동성·200일선 필터 통과일 중 무작위 5,000번"); fig.tight_layout(); fig.savefig(C / "05_무작위진입.png", dpi=130); plt.close(fig)
print("차트 5개 저장")
