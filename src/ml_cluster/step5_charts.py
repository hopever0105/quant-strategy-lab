# -*- coding: utf-8 -*-
"""5단계 차트(1-6 군집) — 보완 3 결과(work/ret4_*.pkl, results/*.csv)만 읽어 charts/*.png 저장. 계산 없음."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
OUT, WORK, CH = HERE / "results", HERE / "work", HERE / "charts"
CH.mkdir(exist_ok=True)
MK = {"KR": "한국", "US": "미국"}


def cum(r):
    return (1 + r.fillna(0)).cumprod()


# 1. 분산 포트폴리오 누적(로그)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
lab = {"ew": "동일가중", "iv": "역변동성", "hrp_wr": "HRP(잔차 + 와드)", "외톨이20%제외_iv": "외톨이 20% 제외 + 역변동성"}
for ax, nm in zip(axs, ["KR", "US"]):
    r = pd.read_pickle(WORK / f"ret4_{nm}.pkl")
    for k, l in lab.items():
        ax.plot(cum(r[k]), label=l, lw=1.6 if k == "외톨이20%제외_iv" else 1.0)
    ax.set_yscale("log")
    ax.set_title(f"{MK[nm]}: 분산 포트폴리오 누적(로그, 비용 뒤)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "1_배분_누적.png", dpi=130)
plt.close(fig)

# 2. 신호 상위 10% 누적(한국·미국)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
lab = {"B_평균상관잔차 +버퍼": "평균 상관 잔차 상위 10% + 버퍼", "B_1-4후보_외톨이제외 +버퍼": "1-4 후보 외톨이 제외 + 버퍼",
       "B_1-4후보 +버퍼": "1-4 후보 + 버퍼", "B_ew": "동일가중"}
for ax, nm in zip(axs, ["KR", "US"]):
    r = pd.read_pickle(WORK / f"ret4_{nm}.pkl")
    for k, l in lab.items():
        if k in r:
            ax.plot(cum(r[k][r[k].index >= "2005-01-01"]), label=l)
    ax.set_yscale("log")
    ax.set_title(f"{MK[nm]}: 신호 상위 10% 매수 누적(로그, 비용 뒤)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "2_신호_누적.png", dpi=130)
plt.close(fig)

# 3. 종목 평균 상관 시계열
fig, ax = plt.subplots(figsize=(11, 4))
for nm in ["KR", "US"]:
    s = pd.read_csv(OUT / f"0_평균상관_{nm}.csv", index_col=0, parse_dates=True).iloc[:, 0]
    ax.plot(s, label=MK[nm])
ax.set_title("종목 평균 상관(지난 252일, 월말)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "3_평균상관_시계열.png", dpi=130)
plt.close(fig)

# 4. 군집 구조: 가장 큰 군집 몫(평균 연결 vs 와드)
a = pd.read_csv(OUT / "0_군집구조.csv")
a = a[a["표"].str.startswith("A")]
b = pd.read_csv(OUT / "2_군집구조.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, nm in zip(axs, ["KR", "US"]):
    x = a[a["시장"] == nm]
    ax.plot(x["K"], x["가장 큰 군집 몫"], "o-", label="평균 연결(원 상관)")
    for tb, l in [("A 원 상관 와드", "와드(원 상관)"), ("A 잔차 상관 와드", "와드(시장 뺀 잔차 상관)")]:
        y = b[(b["시장"] == nm) & (b["표"] == tb)]
        if len(y):
            ax.plot(y["열"].str[2:].astype(int), y["가장 큰 군집 몫"], "o-", label=l)
    ax.set_xlabel("군집 수 K")
    ax.set_ylabel("가장 큰 군집에 든 종목 비율")
    ax.set_title(f"{MK[nm]}: 군집 쏠림")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "4_군집_쏠림.png", dpi=130)
plt.close(fig)

# 5. 종목 평균 상관 10분위 → 다음 21일 수익 순위·12개월 안 거래 종료
d = pd.read_csv(OUT / "2_평균상관10분위.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for nm in ["KR", "US"]:
    x = d[d["시장"] == nm]
    axs[0].plot(x["cdec"] + 1, x["rk"], "o-", label=MK[nm])
axs[0].axhline(0.5, color="gray", lw=0.8)
axs[0].set_title("평균 상관 10분위(1 = 가장 낮음)별 다음 21일 수익 순위")
axs[0].legend()
x = d[d["시장"] == "KR"]
axs[1].bar(x["cdec"] + 1, x["end12"] * 100)
axs[1].set_title("한국: 12개월 안 거래 종료 비율(%)")
for ax in axs:
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "5_외톨이_진단.png", dpi=130)
plt.close(fig)

# 6. 위약: 군집 번호 섞기 IC t 분포 vs 진짜(5일 반전, 원 상관 와드 K 20)
w = pd.read_csv(OUT / "3_위약.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, nm in zip(axs, ["KR", "US"]):
    x = w[w["시장"] == nm]
    real = x[x["시드"].astype(str) == "진짜"]["월 IC t"].iloc[0]
    ax.hist(x[x["시드"].astype(str) != "진짜"]["월 IC t"], bins=10, color="gray", label="군집 번호 섞기 20번")
    ax.axvline(real, color="red", label=f"진짜 군집 {real:.2f}")
    ax.set_title(f"{MK[nm]}: 군집 안 5일 반전 IC t — 진짜 vs 위약")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CH / "6_위약_군집섞기.png", dpi=130)
plt.close(fig)

# 7. 평균 상관 잔차 롱숏·상위 초과 연도별(한국)
y = pd.read_csv(OUT / "4_롱숏_연도별.csv")
x = y[(y["시장"] == "KR") & (y["신호"] == "res1")]
fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(x["연도"] - 0.2, x["롱숏 월평균"] * 100, width=0.4, label="상위 10% − 하위 10%")
ax.bar(x["연도"] + 0.2, x["상위10% − 전체 월평균"] * 100, width=0.4, label="상위 10% − 전체")
ax.axhline(0, color="black", lw=0.8)
ax.set_title("한국: 평균 상관 잔차 신호 — 연도별 월평균(%, 다음 21일 수익, 비용 전)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "7_평균상관잔차_연도별.png", dpi=130)
plt.close(fig)

print("차트", sorted(p.name for p in CH.glob("*.png")))
