# -*- coding: utf-8 -*-
"""S-004 차트 (results/*.csv, 검증_예측.npz 에서 그림)"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_v as M  # noqa: E402
import data_v  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
RES, CH = HERE / "results", HERE / "charts"
CH.mkdir(exist_ok=True)

Pn = M.prepare()
f = M.features(Pn)
di, ci = M.sample_index(Pn, f)
sp = M.split_masks(Pn, di)
sh = Pn["sh"][di, ci]
cal = Pn["cal"].reindex(Pn["days"][di])
exp = cal["동시만기"].values == 1

# 1 평균 시간대 비율
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(7)
for lab, m, c in [("학습(~2025-06)", sp["learn"], "#4C72B0"), ("검증(2025-07~)", sp["oos"], "#DD8452"), ("동시만기일(전체)", exp, "#C44E52")]:
    ax.plot(x, sh[m].mean(0) * 100, marker="o", label=lab, color=c)
ax.set_xticks(x, data_v.BUCKETS)
ax.set_ylabel("하루 거래량 중 비율(%)")
ax.set_title("한국 거래대금 상위 200 종목의 시간대별 거래량 비율")
ax.legend()
fig.tight_layout(); fig.savefig(CH / "1_시간대별_비율.png", dpi=150); plt.close(fig)

# 2 회차별 학습 내 평가 L1
r = pd.read_csv(RES / "회차별.csv")
r = r[r.이름 != "균등1/7"]
fig, ax = plt.subplots(figsize=(10, 4.5))
col = r.계열.map({"base": "#8C8C8C", "lgbm": "#4C72B0", "cnn": "#55A868", "ens": "#8172B2"})
ax.barh(r.이름 + " (" + r.회차 + ")", r.L1, color=col)
ax.invert_yaxis()
ax.set_xlim(r.L1.min() - 1, r.L1.max() + 0.5)
ax.set_xlabel("L1 오차(%p, 낮을수록 좋음) — 학습 내 평가 2025-01~06")
ax.set_title("회차별 시도 17개 (유지는 1% 넘게 좋아진 것만)")
fig.tight_layout(); fig.savefig(CH / "2_회차별_오차.png", dpi=150); plt.close(fig)

# 3 검증 구분별
g = pd.read_csv(RES / "검증_구분별.csv")
g = g[g.종목일 > 0]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
w = 0.27
y = np.arange(len(g))
for k, (nm, c) in enumerate([("기준_평균20", "#8C8C8C"), ("LGBM_최종", "#4C72B0"), ("CNN_최종", "#55A868")]):
    axs[0].barh(y + (k - 1) * w, g[f"{nm}_L1"], w, label=nm, color=c)
    axs[1].barh(y + (k - 1) * w, g[f"{nm}_bp"], w, label=nm, color=c)
for a, t in zip(axs, ["L1 오차(%p)", "VWAP 차이(bp)"]):
    a.set_yticks(y, g.구분 + " (" + g.날수.astype(str) + "일)")
    a.invert_yaxis(); a.set_xlabel(t)
axs[0].legend(fontsize=8)
fig.suptitle("검증 구간(2025-07-01~2026-10-22) 구분별 오차")
fig.tight_layout(); fig.savefig(CH / "3_검증_구분별.png", dpi=150); plt.close(fig)

# 4 날별 개선 추이
z = np.load(RES / "검증_예측.npz")
d2, c2 = z["di"], z["ci"]
lb, _ = M.evaluate(Pn, d2, c2, z["기준_평균20"] if "기준_평균20" in z.files else z["기준_최종"])
ll, _ = M.evaluate(Pn, d2, c2, z["LGBM_최종"])
lc, _ = M.evaluate(Pn, d2, c2, z["CNN_최종"])
s = pd.DataFrame({"LGBM": lb - ll, "CNN": lb - lc}).groupby(Pn["days"][d2]).mean()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(s.index, s.LGBM.rolling(20).mean(), label="LGBM (20일 이동평균)", color="#4C72B0")
ax.plot(s.index, s.CNN.rolling(20).mean(), label="CNN (20일 이동평균)", color="#55A868")
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("기준 대비 L1 오차 감소(%p)")
ax.set_title("검증 구간 날별 개선 (0 위 = 기준보다 좋음)")
ax.legend(); fig.tight_layout(); fig.savefig(CH / "4_검증_날별개선.png", dpi=150); plt.close(fig)
print("양수 날 비율 LGBM", float((s.LGBM > 0).mean()), "CNN", float((s.CNN > 0).mean()))

# 5 LGBM 중요도
imp = pd.read_csv(RES / "검증중요도_LGBM_기본.csv", index_col=0).iloc[:, 0]
imp = imp / imp.sum() * 100
fig, ax = plt.subplots(figsize=(7, 4))
imp.sort_values().plot.barh(ax=ax, color="#4C72B0")
ax.set_xlabel("정보 이득 비중(%)")
ax.set_title("LightGBM 특징 중요도 (학습 전체로 적합)")
fig.tight_layout(); fig.savefig(CH / "5_LGBM_중요도.png", dpi=150); plt.close(fig)
