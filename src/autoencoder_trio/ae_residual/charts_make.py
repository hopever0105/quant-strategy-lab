# -*- coding: utf-8 -*-
"""차트: charts/1_IC.png(점수별 주간 IC·t), charts/2_롱숏누적_KR·US.png(주간 롱숏 비용 전 누적: rev5·오차 빼기·무작위 빼기·오토인코더 잔차),
charts/3_오차구간.png(복원 오차 세 구간별 rev5 IC) + results/6_연도별_롱숏.md(표)"""
import sys

import matplotlib
import numpy as np
import pandas as pd

import ar_lib as A

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
C, EC = A.C, A.EC
d = pd.concat([pd.read_csv(A.OUT / f"{k}_전략.csv") for k in ("1", "2")])
d = d[d["설정"].str.endswith("주간 하위10 제외")]
d["점수"] = d["설정"].str.replace(" 주간 하위10 제외", "")
order = ["ae_res5", "ae_res5_k2", "ae_res5_k8", "pca_res5", "ae_err", "ae_mask", "pca_mask", "dist5", "rev5z", "rev5", "rev21", "rev5_lowerr"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for a, n in zip(ax, ["KR", "US"]):
    y = d[d["시장"] == n].set_index("점수").reindex(order).dropna(subset=["주 IC"])
    col = ["#c0392b" if k.startswith(("ae", "pca")) else "#7f8c8d" for k in y.index]
    a.bar(range(len(y)), y["주 IC"], color=col)
    for i, (v, t) in enumerate(zip(y["주 IC"], y["주 IC t"])):
        a.text(i, max(v, 0), f"t {t:.1f}", ha="center", va="bottom", fontsize=7)
    a.set_xticks(range(len(y)))
    a.set_xticklabels(y.index, rotation=45, ha="right", fontsize=8)
    a.axhline(0, color="k", lw=0.5)
    a.set_title(f"{'한국 시총 상위 500' if n == 'KR' else '미국 거래대금 상위 1,000'}: 점수별 다음 5일 IC (빨강 = 복원 모델)")
fig.tight_layout()
fig.savefig(A.CHART / "1_IC.png", dpi=120)
plt.close(fig)
lab = {"rev5": "단순 5일 반전", "rev5_lowerr": "복원 오차 큰 3분의 1 빼기", "rev5_rand0": "무작위 3분의 1 빼기(위약)", "ae_res5": "오토인코더 잔차"}
for n in ["KR", "US"]:
    mk = EC.mk_of(n)
    nd = C.next_day_map(mk)
    Rr = mk["R"].astype("float64").fillna(0.0)
    base = pd.read_pickle(A.WORK / f"pred_rev5_{n}.pkl")
    base["rk"] = base.groupby("d")["p"].rank(pct=True)
    u = np.random.default_rng(0).random(len(base))
    hi = base.assign(u=u).groupby("d")["u"].transform(lambda v: v.rank(pct=True) > 2 / 3)
    rnd = base.copy()
    rnd["p"] = np.where(hi.values, 0.5, base["rk"].values)
    fig, a = plt.subplots(figsize=(11, 5))
    for t, nm in lab.items():
        pr = rnd if t == "rev5_rand0" else pd.read_pickle(A.WORK / f"pred_{t}_{n}.pkl")
        W, WS = C.weights(pr, q=0.1, freq="W", nd=nd)
        rl = C.E.backtest(Rr, mk["rf"], W, cost=0.0, end=mk["U"].index[-1])["ret"]
        rs = C.E.backtest(Rr, mk["rf"], WS, cost=0.0, end=mk["U"].index[-1])["ret"]
        ls = (rl - rs.reindex(rl.index).fillna(0))
        ls = ls[ls.index >= pr["d"].min()]
        a.plot(ls.index, (1 + ls).cumprod(), label=nm, lw=1.0)
    a.set_yscale("log")
    a.set_title(f"{'한국' if n == 'KR' else '미국'}: 주간 상위 10% − 하위 10% 누적(비용 전, 로그) — 비용 뒤는 모두 손실")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(A.CHART / f"2_롱숏누적_{n}.png", dpi=120)
    plt.close(fig)
e = pd.read_csv(A.OUT / "2_오차구간_IC.csv")
fig, a = plt.subplots(figsize=(7, 4))
for j, n in enumerate(["KR", "US"]):
    y = e[e["시장"] == n]
    a.bar(np.arange(3) + j * 0.38, y["rev5 주 IC"], width=0.36, label="한국" if n == "KR" else "미국")
a.set_xticks(np.arange(3) + 0.19)
a.set_xticklabels(["복원 오차 작음", "중간", "큼"])
a.set_title("복원 오차 구간별 5일 반전 IC — 한국은 오차 큰 종목에서 반전 약함")
a.legend()
fig.tight_layout()
fig.savefig(A.CHART / "3_오차구간.png", dpi=120)
plt.close(fig)
y = pd.read_csv(A.OUT / "4_연도별_롱숏.csv", index_col=0)
cols = [c for c in y.columns if any(c.endswith(" " + k) for k in ["rev5", "rev5_lowerr", "rev5_rand0", "rev5_lowvol", "ae_res5"])]
y = y[cols]
lines = ["| 연도 | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
for i, r in y.iterrows():
    lines.append(f"| {i} | " + " | ".join(f"{v:+.1%}".replace("-", "−") for v in r.values) + " |")
open(A.OUT / "6_연도별_롱숏.md", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
