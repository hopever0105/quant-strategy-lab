# -*- coding: utf-8 -*-
"""차트: charts/1_누적_KR·US.png(보유·200일선·변동성 맞춤·지수 변동성 높음 → 50%·오차 변화 높음 → 50%·무작위 대조, 로그),
charts/2_이상지수_KR·US.png(평균 복원 오차 이상 지수와 지수, 학습 블록 경계 표시) + results/6_연도별.md"""
import sys

import matplotlib
import numpy as np
import pandas as pd

HERE = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "deep_learning_five/lstm_regime"))
import rg_lib as G  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
OUT, WORK, CH = HERE / "results", HERE / "work", HERE / "charts"
START = pd.Timestamp("2005-01-01")


def roll_pct(s, n=104, minp=52):
    return s.rolling(n, min_periods=minp).apply(lambda v: (v <= v[-1]).mean(), raw=True)


YS = {}
for name in ["KR", "US"]:
    mk, r, rf, df = G.frame(name)
    idx = pd.read_pickle(WORK / f"idx_{name}.pkl")
    idx["err_chg"] = roll_pct(idx["err_mean"] - idx["err_mean"].shift(1).rolling(13).mean())
    idx["ivol_rp"] = roll_pct(idx["ivol"])
    day = r.index[r.index >= START]
    v20 = r.rolling(20).std() * np.sqrt(252)

    def wk(flag):
        s = pd.Series(np.where(flag, 0.5, 1.0), index=idx.index)
        return s.reindex(day.union(s.index)).ffill().reindex(day).fillna(1.0)
    rate = float((idx["err_chg"] > 0.8).mean())
    sets = {"보유": pd.Series(1.0, index=day), "200일선": (df["P"] > df["ma200"]).astype(float).reindex(day),
            "변동성 맞춤 12%": (0.12 / v20).clip(upper=1.0).fillna(1.0).reindex(day),
            "지수 변동성 104주 > 0.8 → 50%": wk(idx["ivol_rp"] > 0.8),
            "오차 변화 > 0.8 → 50%": wk(idx["err_chg"] > 0.8),
            "무작위 대조(같은 비율)": wk(np.random.default_rng(0).random(len(idx)) > 1 - rate)}
    fig, a = plt.subplots(figsize=(11, 5))
    for lab, w in sets.items():
        met, ret, _ = G.run(mk, r, rf, w, lab, START)
        a.plot(ret.index, (1 + ret).cumprod(), lw=1.0, label=f"{lab} (샤프 {met['샤프']:.2f}, MDD {met['최대낙폭']:.0%})")
        YS[f"{name} {lab}"] = (1 + ret).groupby(ret.index.year).prod() - 1
    a.set_yscale("log")
    a.set_title(f"{'코스피' if name == 'KR' else 'SPY'}: 시장 비중 규칙별 누적(로그, 편도 0.05%, 현금은 무위험)")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / f"1_누적_{name}.png", dpi=120)
    plt.close(fig)
    fig, a = plt.subplots(figsize=(11, 4.5))
    a.plot(idx.index, idx["err_mean"], color="#c0392b", lw=0.8, label="유니버스 평균 복원 오차(이상 지수)")
    for y in range(2008, 2027, 3):
        a.axvline(pd.Timestamp(f"{y}-01-01"), color="#bbbbbb", lw=0.6, ls="--")
    b = a.twinx()
    b.plot(df.index[df.index >= START], df["P"][df.index >= START], color="#7f8c8d", lw=0.8, label="지수")
    b.set_yscale("log")
    a.set_title(f"{'한국' if name == 'KR' else '미국'}: 이상 지수(점선 = 3년 학습 블록 경계) — 수준이 블록마다 달라짐")
    a.legend(loc="upper left", fontsize=8)
    b.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / f"2_이상지수_{name}.png", dpi=120)
    plt.close(fig)
y = pd.DataFrame(YS)
y.to_csv(OUT / "6_연도별.csv", encoding="utf-8-sig")
lines = ["| 연도 | " + " | ".join(y.columns) + " |", "|---" * (len(y.columns) + 1) + "|"]
for i, r_ in y.iterrows():
    lines.append(f"| {i} | " + " | ".join(f"{v:+.1%}".replace("-", "−") for v in r_.values) + " |")
(OUT / "6_연도별.md").write_text("\n".join(lines), encoding="utf-8")
for c in y.columns:
    if "보유" in c:
        continue
    m = c.split()[0]
    print(c, "보유보다 높은 해", int((y[c] > y[f"{m} 보유"] + 1e-9).sum()), "/", len(y))
