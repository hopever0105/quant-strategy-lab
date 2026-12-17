# -*- coding: utf-8 -*-
"""최종 실행(3회차 보완점 반영)
① 같은 보유 기간 무작위 대조: 무작위는 중심선 위 종목이 많아 3일 만에 청산돼 건당 비교가 불공정 →
   볼린저·무작위 모두 '중심선 청산 없이 정확히 H일 보유'로 맞춰 비용 전 성과 비교(H = 5, 10, 20)
② 미국 2일 RSI 결합안의 앞/뒤 절반
③ 최종 차트: 누적 수익(최선 후보·지수), 연도별 초과수익
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bb_lib as B
from step3_round3 import rsi  # noqa: F401  (같은 함수 재사용, 3회차 실행은 다시 하지 않음)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

rows, half = [], []
for name in ["KR", "US"]:
    mk = B.market(name)
    z, up = pd.read_pickle(B.WORK / f"feat_{name}.pkl")
    for H in [5, 10, 20]:
        bb = B.run(mk, z, up, exit_z=99, H=H, cost=0.0)
        rd = [B.run(mk, z, up, exit_z=99, H=H, cost=0.0, ignore_z=True, random_seed=s) for s in range(3)]
        tb = bb["trades"]["수익"]
        tr = pd.concat([x["trades"]["수익"] for x in rd])
        rows.append({"시장": name, "보유일": H, "볼린저 거래 수": len(tb), "볼린저 건당 평균": tb.mean(), "볼린저 승률": (tb > 0).mean(),
                     "무작위 건당 평균": tr.mean(), "무작위 승률": (tr > 0).mean(), "차이(건당)": tb.mean() - tr.mean(),
                     "차이 t": (tb.mean() - tr.mean()) / np.sqrt(tb.var() / len(tb) + tr.var() / len(tr))})
        print(name, H, flush=True)
    if name == "US":
        R2 = rsi(mk["C"].ffill())
        full = B.run(mk, z, up, rsi=R2, rsi_max=10, H=20)
        idx = full["ret"].index
        mid = idx[len(idx) // 2]
        for tl, ex in [("앞 절반", dict(end=mid)), ("뒤 절반", dict(start=mid))]:
            res = B.run(mk, z, up, rsi=R2, rsi_max=10, H=20, **ex)
            half.append(B.summarize(mk, res, f"US H=20 + 2일 RSI<10 · {tl}"))

pd.DataFrame(rows).to_csv(B.OUT / "4_같은보유기간_무작위대조.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(half).to_csv(B.OUT / "4_미국RSI결합_절반.csv", index=False, encoding="utf-8-sig")

# ---- 차트
rets = pd.read_pickle(B.WORK / "rets3.pkl")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, name, bn in [(axes[0], "KR", "코스피"), (axes[1], "US", "SPY")]:
    for k, lab in [(f"{name} 최선 후보", "볼린저 최선 후보"), (f"{name} RSI 결합", "+ 2일 RSI<10"), (f"{name} 지수", bn)]:
        r = rets[k]
        ax.plot((1 + r).cumprod().index, np.log10((1 + r).cumprod()), label=lab, lw=1.2)
    ax.set_title("한국" if name == "KR" else "미국(생존편향 있음)")
    ax.set_ylabel("누적 가치(log10)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(B.CHART / "1_누적수익.png", dpi=150)

base = {n: pd.read_pickle(B.WORK / f"base_{n}.pkl")["ret"] for n in ["KR", "US"]}
fig, ax = plt.subplots(figsize=(11, 3.4))
yr = B.E.yearly({"한국 초과": rets["KR 최선 후보"] - rets["KR 지수"] * 0 , "x": rets["KR 지수"]})
kr = B.E.yearly({"a": rets["KR 최선 후보"], "b": rets["KR 지수"]})
us = B.E.yearly({"a": rets["US 최선 후보"], "b": rets["US 지수"]})
x = np.arange(len(kr.index))
ax.bar(x - 0.2, kr["a"] - kr["b"], 0.4, label="한국 최선 후보 − 코스피")
ax.bar(x + 0.2, (us["a"] - us["b"]).reindex(kr.index), 0.4, label="미국 최선 후보 − SPY")
ax.set_xticks(x)
ax.set_xticklabels(kr.index, rotation=90, fontsize=8)
ax.axhline(0, color="k", lw=0.8)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(B.CHART / "2_연도별_초과.png", dpi=150)

# 횡단면 누적(BRAIN 형태)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, name in [(axes[0], "KR"), (axes[1], "US")]:
    mk = B.market(name)
    z, up = pd.read_pickle(B.WORK / f"feat_{name}.pkl")
    for w in [1, 5]:
        zz = z if w == 1 else z.rolling(w, min_periods=3).mean()
        sp, ic, tv = B.xs_test(mk, zz, up, cond=True)
        c = 25 if name == "KR" else 10
        ax.plot(sp.index, sp.cumsum(), label=f"{w}일 평균 · 비용 전", lw=1)
        ax.plot(sp.index, (sp - 2 * tv * c / 1e4).cumsum(), label=f"{w}일 평균 · 비용 {c}bp 뒤", lw=1, ls="--")
    ax.set_title(("한국" if name == "KR" else "미국") + " 횡단면 롱숏(상위−하위 10%) 누적 합")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(B.CHART / "3_횡단면_누적.png", dpi=150)
print("끝")
