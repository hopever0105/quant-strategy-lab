# -*- coding: utf-8 -*-
"""보고서용 새 차트(계산 없음): work/ret4_*.pkl, results/4_차이검정.csv·4b_무작위점검.csv 만 읽음.
- v2_2_신호_누적.png : 2_신호_누적.png 의 내부 번호 범례를 풀어 쓴 판
- v2_8_차이검정.png : 외톨이 20% 제외가 무엇과 같은지(역변동성·저베타·고변동·고정 무작위 대비 t)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
OUT, WORK, CH = HERE / "results", HERE / "work", HERE / "charts"
MK = {"KR": "한국", "US": "미국"}


def cum(r):
    return (1 + r.fillna(0)).cumprod()


# 1. 신호 상위 10% 누적
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
lab = {"B_1-4후보_외톨이제외 +버퍼": "트리앙상블 후보, 외톨이 제외 + 버퍼",
       "B_1-4후보 +버퍼": "트리앙상블 후보 + 버퍼",
       "B_평균상관잔차 +버퍼": "평균 상관 잔차 상위 10% + 버퍼",
       "B_ew": "유니버스 동일가중"}
for ax, nm in zip(axs, ["KR", "US"]):
    r = pd.read_pickle(WORK / f"ret4_{nm}.pkl")
    for k, l in lab.items():
        if k in r:
            s = r[k]
            ax.plot(cum(s[s.index >= "2005-01-01"]), label=l, lw=1.6 if "외톨이" in k else 1.0)
    ax.set_yscale("log")
    ax.set_title(f"{MK[nm]}: 신호 상위 10% 매수 누적(로그, 비용 뒤, 2005~)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "v2_2_신호_누적.png", dpi=130)
plt.close(fig)

# 2. 차이 검정 막대
d = pd.read_csv(OUT / "4_차이검정.csv", encoding="utf-8-sig")
b = pd.read_csv(OUT / "4b_무작위점검.csv", encoding="utf-8-sig")
items = [("외톨이20%제외_iv − iv", "외톨이 20% 제외 − 역변동성"),
         ("외톨이20%제외_iv − 저베타20%제외_iv", "외톨이 − 저베타 20% 제외"),
         ("외톨이20%제외_iv − 고변동20%제외_iv", "외톨이 − 고변동 20% 제외"),
         ("시장상관20%제외_iv − iv", "시장 상관 20% 제외 − 역변동성"),
         ("상관잔차20%제외_iv − iv", "베타·변동성 뺀 평균 상관 20% 제외 − 역변동성")]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True)
for ax, nm in zip(axs, ["KR", "US"]):
    names, ts = [], []
    for k, l in items:
        x = d[(d["시장"] == nm) & (d["비교"] == k)]
        names.append(l)
        ts.append(float(x["t"].iloc[0]))
    rf = b[(b["시장"] == nm) & (b["비용 배수"] == 1.0) & (b["설정"].str.startswith("rf"))]["역변동성 대비 t"]
    names.append("종목마다 고정된 무작위 20% 제외 − 역변동성(5번 평균)")
    ts.append(float(rf.mean()))
    col = ["#1F3864" if abs(t) >= 2 else "#9DB3D6" for t in ts]
    ax.barh(range(len(ts))[::-1], ts, color=col)
    ax.set_yticks(range(len(ts))[::-1])
    ax.set_yticklabels([n.replace("−", "-") for n in names] if nm == "KR" else [""] * len(names), fontsize=8)
    for i, t in zip(range(len(ts))[::-1], ts):
        ax.text(t + (0.08 if t >= 0 else -0.08), i, f"{t:.2f}", va="center", ha="left" if t >= 0 else "right", fontsize=8)
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(2, color="gray", lw=0.6, ls="--")
    ax.axvline(-2, color="gray", lw=0.6, ls="--")
    ax.set_title(f"{MK[nm]}: 월수익 차이 t (뉴이·웨스트, 비용 뒤)")
    ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(CH / "v2_8_차이검정.png", dpi=130)
plt.close(fig)
print("저장 완료")
