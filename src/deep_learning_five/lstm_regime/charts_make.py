# -*- coding: utf-8 -*-
"""차트: charts/1_누적_KR·US.png(보유·200일선·LSTM 이진·비례·변동성 맞춤, 로그), 2_확률_KR·US.png(LSTM 확률과 지수),
3_AUC.png(설정별 표본 밖 AUC·이진 샤프) + results/6_연도별_최종.csv·마크다운"""
import sys

import matplotlib
import numpy as np
import pandas as pd

import rg_lib as G

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
START = pd.Timestamp("2005-01-01")
YS = {}
for name in ["KR", "US"]:
    mk, r, rf, df = G.frame(name)
    pr = pd.read_pickle(G.WORK / f"pred_base_{name}.pkl")
    m = pd.concat([pr.rename("p"), df[["P", "ma200"]]], axis=1)
    m = m[m.index >= START]
    vol20 = r.rolling(20).std().reindex(m.index) * np.sqrt(252)
    sets = {"보유": pd.Series(1.0, index=m.index), "200일선": (m["P"] > m["ma200"]).astype(float),
            "LSTM 이진": (m["p"] > 0.5).astype(float), "LSTM 비례": (2 * m["p"] - 0.5).clip(0, 1),
            "변동성 맞춤 12%": (0.12 / vol20).clip(upper=1.0).fillna(1.0)}
    fig, a = plt.subplots(figsize=(11, 5))
    for lab, w in sets.items():
        met, ret, res = G.run(mk, r, rf, w, lab, START)
        a.plot(ret.index, (1 + ret).cumprod(), label=f"{lab} (샤프 {met['샤프']:.2f}, MDD {met['최대낙폭']:.0%})")
        YS[f"{name} {lab}"] = (1 + ret).groupby(ret.index.year).prod() - 1
    a.set_yscale("log")
    a.set_title(f"{'코스피' if name == 'KR' else 'SPY'}: 비중 규칙별 누적(로그, 편도 0.05%, 현금은 무위험)")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(G.CHART / f"1_누적_{name}.png", dpi=120)
    plt.close(fig)
    fig, a = plt.subplots(figsize=(11, 4.5))
    a.plot(m.index, m["p"], color="#c0392b", lw=0.7, label="LSTM 확률(다음 21일 초과 > 0)")
    a.axhline(0.5, color="k", lw=0.5, ls="--")
    a.set_ylim(0.2, 0.9)
    b = a.twinx()
    b.plot(m.index, m["P"], color="#7f8c8d", lw=0.8, label="지수")
    b.plot(m.index, m["ma200"], color="#2980b9", lw=0.6, label="200일선")
    b.set_yscale("log")
    a.set_title(f"{'코스피' if name == 'KR' else 'SPY'}: LSTM 확률은 하락장에서도 대부분 0.5 위")
    a.legend(loc="upper left", fontsize=8)
    b.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(G.CHART / f"2_확률_{name}.png", dpi=120)
    plt.close(fig)
rows = []
for t in ["logit", "base", "r1_shuf", "r1_h32", "r3_s59", "r3_s1014"]:
    fn = G.OUT / f"{t}_성과.csv"
    if fn.exists():
        d = pd.read_csv(fn)
        d = d[d["설정"].str.endswith("이진")]
        rows.append(d[["시장", "설정", "AUC", "샤프"]])
x = pd.concat(rows)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a, n in zip(ax, ["KR", "US"]):
    y = x[x["시장"] == n]
    a.bar(range(len(y)), y["AUC"], color="#c0392b")
    for i, (au, sh) in enumerate(zip(y["AUC"], y["샤프"])):
        a.text(i, au, f"{au:.2f}\n샤프 {sh:.2f}", ha="center", va="bottom", fontsize=7)
    a.axhline(0.5, color="k", lw=0.6, ls="--")
    a.set_xticks(range(len(y)))
    a.set_xticklabels([s.replace(" 이진", "") for s in y["설정"]], fontsize=8, rotation=20)
    a.set_ylim(0.3, 0.6)
    a.set_title(f"{'코스피' if n == 'KR' else 'SPY'}: 표본 밖 AUC(0.5 = 동전)와 이진 비중 샤프")
fig.tight_layout()
fig.savefig(G.CHART / "3_AUC.png", dpi=120)
plt.close(fig)
df = pd.DataFrame(YS)
df.to_csv(G.OUT / "6_연도별_최종.csv", encoding="utf-8-sig")
print("| 연도 | " + " | ".join(df.columns) + " |")
print("|---" * (len(df.columns) + 1) + "|")
for y, r_ in df.iterrows():
    print(f"| {y} | " + " | ".join(f"{v:.1%}".replace("-", "−") for v in r_.values) + " |")
