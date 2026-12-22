# -*- coding: utf-8 -*-
"""보완 3 덧붙임: 종목 선택 몫을 현금 비중과 떼어 보기
step3 의 '투자한 달 전략 − 지수'는 전략이 한 달에 자본의 10~100%만 주식에 넣어 현금 효과가 섞임 →
고른 종목 자체(종목·월 수익, 손절 반영, 비용 전)를 같은 달 지수·유니버스 동일가중과 비교. 월별 평균을 낸 뒤 NW t.
그리고 2_ablation 차트의 '−' 글자(맑은 고딕 일부 환경에서 깨짐)를 '-'로 바꿔 다시 그림."""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cs_lib as L  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
E = L.E
OUT = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


MK = {"KR": L.ctx("KR"), "US": L.ctx("US"), "KRALL": L.ctx("KRALL")}
R3 = pd.read_pickle(L.WORK / "ret3.pkl")["RET"]
rows = []
for key, mk in [("KR_LONG", "KR"), ("KR", "KR"), ("KRALL_LONG", "KRALL"), ("KRALL", "KRALL"), ("US", "US")]:
    c = MK[mk]
    SM = pd.read_csv(L.RES / f"3_stock_month_{key}.csv", parse_dates=["t"])
    rb = L.rebal_from(c, key)
    ends = dict(zip(rb, rb[1:] + [c["end"]]))
    k = c["idx"].ffill()
    ew = R3[(key, "동일가중")]
    im, em = {}, {}
    for t in SM["t"].unique():
        t = pd.Timestamp(t)
        b = ends[t]
        im[t] = k.loc[:b].iloc[-1] / k.loc[:t].iloc[-1] - 1
        seg = ew[(ew.index > t) & (ew.index <= b)]
        em[t] = (1 + seg).prod() - 1
    SM["idx"] = SM["t"].map(im)
    SM["ew"] = SM["t"].map(em)
    g = SM.groupby("t").agg(stock=("r", "mean"), idx=("idx", "first"), ew=("ew", "first"), n=("r", "size"))
    d1 = g["stock"] - g["idx"]
    d2 = g["stock"] - g["ew"]
    _, t1 = E.nw_t(d1)
    _, t2 = E.nw_t(d2)
    p(f"{key:10s} 투자한 달 {len(g)}개월, 달마다 고른 종목 평균(손절 반영·비용 전) {g['stock'].mean():+.2%} vs 지수 {g['idx'].mean():+.2%} "
      f"→ 차이 {d1.mean():+.2%}(NW t {t1:.2f}, 이긴 달 {(d1 > 0).mean():.0%}) / vs 유니버스 동일가중 {g['ew'].mean():+.2%} → {d2.mean():+.2%}(t {t2:.2f})")
    rows.append({"구분": key, "개월": len(g), "종목 평균": g["stock"].mean(), "지수": g["idx"].mean(), "차이(지수)": d1.mean(), "t(지수)": t1,
                 "이긴 달": (d1 > 0).mean(), "동일가중": g["ew"].mean(), "차이(동일가중)": d2.mean(), "t(동일가중)": t2})
pd.DataFrame(rows).to_csv(L.RES / "3b_selection.csv", index=False, encoding="utf-8-sig")

LAB = {"KR_LONG": "한국 시총500 장기판(C 없음, 2017~)", "KRALL_LONG": "한국 전 종목 장기판(2017~)", "US": "미국 상위 1,000(2011~)"}
S1 = pd.read_csv(L.RES / "1_rev1_summary.csv")
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
order = ["1/n 다 투자", "−C", "−A", "−N", "−S", "−L", "−M", "가격만 N·L·M", "재무만 C·A·M", "L·M", "L만(상대강도 상위20)"]
for ax, key in zip(axs, ["KR_LONG", "KRALL_LONG", "US"]):
    d = S1[S1["구분"] == key].set_index("실험")["연수익(CAGR)"].reindex(order).dropna()
    cols = ["#c0392b" if i == 0 else ("#2980b9" if v > 0 else "#7f8c8d") for i, v in enumerate(d.values)]
    ax.barh(range(len(d)), d.values * 100, color=cols)
    lab = [x.replace("1/n 다 투자", "전부(1/n)").replace("−", "빼기 ") for x in d.index]
    ax.set_yticks(range(len(d)), lab, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(LAB[key] + " — 조건 빼기(CAGR %)", fontsize=9)
    ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(L.CH / "2_ablation.png", dpi=130)
plt.close(fig)
(L.RES / "3b_selection_console.txt").write_text("\n".join(OUT), encoding="utf-8")
L.touch_queue("보완3·선택 몫까지")
L.log("보완 3 덧붙임: 종목 선택 몫(현금 효과 분리) → results/3b_selection.csv, 2_ablation 차트 글자 수정")
