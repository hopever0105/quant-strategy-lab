# -*- coding: utf-8 -*-
"""B-15 꾸준 성장주 보고서용 새 그림 (v2_)
기존 charts/2_decompose.png·7_holdings.png 는 축 이름에 내부 약칭('성장3' 등)이 찍혀 있어 풀어 쓴 이름으로 다시 그린다.
값은 그대로: 2 는 results/1_rev1_summary.csv, 7 은 work/ret3.pkl(step3_rev3.py 가 저장한 EXTRA). 새 계산 없음.
실행: python v2_charts.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
RES, CH, WORK = HERE / "results", HERE / "charts", HERE / "work"
LAB = {"KR": "한국 시총 상위 500(2017-04~)", "KRALL": "한국 전 종목(2017-04~)", "US": "미국 상위 1,000(2012~, 생존편향)"}
KEYS = ["KR", "KRALL", "US"]

# ---------------------------------------------------------------- 2. 조건 나누기
NAME = {
    "기본 성장3 + 저변동": "3년 연속 성장 + 저변동(최종)",
    "성장3만": "3년 연속 성장만",
    "저변동만(하위 50%)": "저변동만(하위 50%)",
    "재무 있음 + 저변동(대조)": "재무 자료 있음 + 저변동(대조)",
    "성장1 + 저변동": "1년 성장 + 저변동",
    "성장2 + 저변동": "2년 연속 성장 + 저변동",
    "성장4 + 저변동": "4년 연속 성장 + 저변동",
    "성장5 + 저변동": "5년 연속 성장 + 저변동",
    "매출3만 + 저변동": "매출만 3년 연속 + 저변동",
    "영업이익3만 + 저변동": "영업이익만 3년 연속 + 저변동",
    "유니버스 동일가중": "유니버스 동일가중",
}
S1 = pd.read_csv(RES / "1_rev1_summary.csv", encoding="utf-8-sig")
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
for ax, key in zip(axs, KEYS):
    d = S1[S1["구분"] == key].set_index("실험")["연수익(CAGR)"]
    d = d[~d.index.duplicated()]
    d = d.reindex([o for o in NAME if o in d.index])
    cols = ["#c0392b" if i == 0 else ("#e67e22" if ("저변동만" in x or "재무 있음" in x) else ("#95a5a6" if "동일가중" in x else "#2980b9"))
            for i, x in enumerate(d.index)]
    ax.barh(range(len(d)), d.values * 100, color=cols)
    for i, v in enumerate(d.values * 100):
        ax.text(v + (0.15 if v >= 0 else -0.15), i, f"{v:.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=7)
    ax.set_xlim(min(0, d.min() * 100 * 1.15), d.max() * 100 * 1.12)
    ax.set_yticks(range(len(d)), [NAME[x] for x in d.index], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(LAB[key] + " — 조건 나누기(비용 뒤 연수익 %)", fontsize=9)
    ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(CH / "v2_2_decompose.png", dpi=130)
plt.close(fig)
print("v2_2_decompose.png")

# ---------------------------------------------------------------- 7. 보유 종목 수
EXTRA = pd.read_pickle(WORK / "ret3.pkl")["EXTRA"]
fig, axs = plt.subplots(3, 1, figsize=(13, 8))
for ax, key in zip(axs, KEYS):
    ng = EXTRA[(key, "npass_g3")]
    n0 = EXTRA[(key, "npass")]
    ax.bar(n0.index, n0.values, width=20, color="#c0392b", label="최종 보유 종목 수(3년 연속 성장 + 저변동)")
    ax.plot(ng.index, ng.values, color="#2980b9", lw=1, label="3년 연속 매출·영업이익 증가 통과 종목 수")
    ax.set_title(LAB[key], fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "v2_7_holdings.png", dpi=130)
plt.close(fig)
print("v2_7_holdings.png")
