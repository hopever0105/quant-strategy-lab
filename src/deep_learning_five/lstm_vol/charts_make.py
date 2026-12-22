# -*- coding: utf-8 -*-
"""차트: charts/1_정확도.png(예측기별 변동성 순위 상관), 2_누적_KR·US.png(저변동30·역변동성 동일가중 대비 누적 배수),
3_비율.png(저변동 비율별 알파 t), 4_잔차.png(LSTM 만 아는 부분 res60 — 정확도 vs 수익)
+ results/6_연도별_최종.csv·화면 마크다운(연도별 표)"""
import sys

import matplotlib
import numpy as np
import pandas as pd

import vl_lib as V

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
LAB = {"base": "LSTM", "r3_s23": "LSTM(시드 2·3)", "har": "HAR 선형", "hv60": "과거 60일", "hv20": "과거 20일", "ens_lh": "LSTM+HAR", "ens_l60": "LSTM+60일", "res60": "LSTM 잔차(60일 뺌)"}
acc = pd.concat([pd.read_csv(V.OUT / f"{f}_정확도.csv") for f in ["0", "1", "2", "5"]]).drop_duplicates(["시장", "예측기"])
acc = acc[acc["예측기"] != "res60"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a, n in zip(ax, ["KR", "US"]):
    x = acc[acc["시장"] == n].sort_values("변동성 순위 상관")
    a.barh([LAB[k] for k in x["예측기"]], x["변동성 순위 상관"], color=["#c0392b" if k == "base" else "#7f8c8d" for k in x["예측기"]])
    for i, v in enumerate(x["변동성 순위 상관"]):
        a.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    a.set_xlim(0.5, x["변동성 순위 상관"].max() * 1.08)
    a.set_title(f"{'한국' if n == 'KR' else '미국'}: 다음 21일 변동성 순위 맞힘(날짜별 순위 상관 평균)", fontsize=10)
fig.tight_layout()
fig.savefig(V.CHART / "1_정확도.png", dpi=120)
plt.close(fig)

ys = pd.read_csv(V.OUT / "1_연도별.csv", index_col=0)
for n in ["KR", "US"]:
    fig, a = plt.subplots(figsize=(11, 4.8))
    e = ys[f"{n} 동일가중"]
    for c, lab in [(f"{n} base 저변동30", "LSTM 저변동30%"), (f"{n} hv60 저변동30", "과거 60일 저변동30%"), (f"{n} base 역변동성", "LSTM 역변동성"),
                   (f"{n} hv60 고변동10 제외", "과거 60일 고변동10% 제외")]:
        r = (1 + ys[c]).cumprod() / (1 + e).cumprod()
        a.plot(r.index, r.values, marker="o", ms=3, label=lab)
    a.axhline(1, color="k", lw=0.6)
    a.set_title(f"{'한국' if n == 'KR' else '미국'}: 동일가중 대비 누적 배수(연 단위, 비용 뒤)")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(V.CHART / f"2_누적_{n}.png", dpi=120)
    plt.close(fig)

sw = pd.read_csv(V.OUT / "4_비율.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a, n in zip(ax, ["KR", "US"]):
    for pk, c in [("base", "#c0392b"), ("hv60", "#7f8c8d")]:
        x = sw[(sw["시장"] == n) & (sw["예측기"] == pk)]
        a.plot(x["비율"] * 100, x["t"], marker="o", color=c, label=LAB[pk])
    a.axhline(2, color="k", lw=0.5, ls="--")
    a.set_xlabel("저변동 비율(%)")
    a.set_ylabel("동일가중 대비 알파 t")
    a.set_title("한국" if n == "KR" else "미국")
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(V.CHART / "3_비율.png", dpi=120)
plt.close(fig)

a2 = pd.read_csv(V.OUT / "2_정확도.csv")
s2 = pd.read_csv(V.OUT / "2_전략.csv")
fig, ax = plt.subplots(figsize=(7, 4.5))
for n, c in [("KR", "#c0392b"), ("US", "#2980b9")]:
    acc_ = float(a2[(a2["시장"] == n) & (a2["예측기"] == "res60")]["변동성 순위 상관"].iloc[0])
    t_ = float(s2[(s2["시장"] == n) & (s2["설정"] == "res60 저변동30") & (s2["비용배수"] == 1.0)]["동일가중 대비 t"].iloc[0])
    ax.bar(["한국" if n == "KR" else "미국"], [t_], color=c)
    ax.text(0 if n == "KR" else 1, t_, f"변동성 순위 상관 {acc_:.2f}\n저변동30 t {t_:.2f}", ha="center", va="bottom" if t_ > 0 else "top", fontsize=9)
ax.axhline(0, color="k", lw=0.6)
ax.set_title("LSTM 이 과거 변동성보다 더 아는 부분: 변동성은 맞히지만 수익은 안 됨")
fig.tight_layout()
fig.savefig(V.CHART / "4_잔차.png", dpi=120)
plt.close(fig)

cols = ["KR 동일가중", "KR base 저변동30", "KR hv60 저변동30", "KR base 고변동10 제외", "KR hv60 고변동10 제외", "KR base 역변동성",
        "US 동일가중", "US base 저변동30", "US hv60 저변동30", "US base 역변동성"]
df = ys[cols]
df.to_csv(V.OUT / "6_연도별_최종.csv", encoding="utf-8-sig")
print("| 연도 | " + " | ".join(cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for y, r in df.iterrows():
    print(f"| {y} | " + " | ".join(f"{v:.1%}".replace("-", "−") for v in r.values) + " |")
for c in cols:
    if "동일가중" in c:
        continue
    print(f"{c}: 동일가중 이긴 해 {(df[c] > df[c[:2] + ' 동일가중']).sum()} / {df[c].notna().sum()}")
