# -*- coding: utf-8 -*-
"""S-006 차트·국면 표: python charts_x.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
RES, CH = HERE / "results", HERE / "charts"
CH.mkdir(exist_ok=True)

# 1 평균 일정
s = pd.read_csv(RES / "검증_평균일정.csv", index_col=0)
s["TWAP"] = [1 / 6] * 6 + [0]
ax = s[["TWAP", "VWAP40", "QL_최종", "실제비율"]].plot.bar(figsize=(9, 4.5), width=0.8)
ax.set_ylabel("하루 판매량 중 비중"); ax.set_title("검증 구간 평균 판매 일정 (구간별)")
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(CH / "1_평균일정.png", dpi=150); plt.close()

# 2 회차별 학습 내 평가
r = pd.read_csv(RES / "회차별.csv")
r = r[r["방식"].str.startswith("QL")].drop_duplicates("방식")
fig, ax = plt.subplots(figsize=(10, 5))
cols = ["#888" if v < 0 else "#2b6cb0" for v in r["TWAP대비_bp"]]
ax.barh(r["회차"] + " " + r["방식"], r["TWAP대비_bp"], color=cols)
ax.axvline(21.58, color="red", ls="--", label="VWAP40 (+21.58bp)")
ax.axvline(0, color="k", lw=0.8); ax.invert_yaxis(); ax.legend()
ax.set_xlabel("TWAP 대비 평균 체결가 차이(bp, 학습 내 평가 2025-01~06)"); ax.set_title("회차별 Q-러닝 시도")
plt.tight_layout(); plt.savefig(CH / "2_회차별.png", dpi=150); plt.close()

# 3 검증 누적 (날짜 평균 Δ 의 누적합)
d = pd.read_csv(RES / "검증_날짜별.csv", index_col=0, parse_dates=True)
ax = d[["QL_최종", "VWAP40"]].cumsum().plot(figsize=(9, 4.5))
ax.set_ylabel("누적 bp (날짜 평균의 합)"); ax.set_title("검증 구간 TWAP 대비 누적 개선")
plt.tight_layout(); plt.savefig(CH / "3_검증누적.png", dpi=150); plt.close()

# 4 강건성
k = pd.read_csv(RES / "강건성.csv")
ax = k.set_index("시험")[["QL_TWAP대비bp", "VWAP40_TWAP대비bp"]].plot.barh(figsize=(9, 6))
ax.axvline(0, color="k", lw=0.8); ax.invert_yaxis(); ax.set_xlabel("TWAP 대비 bp (검증 구간)")
ax.set_title("강건성: 시드·충격 가정·주문 크기·기간")
plt.tight_layout(); plt.savefig(CH / "4_강건성.png", dpi=150); plt.close()

# 5 분해
x = pd.read_csv(RES / "검증_추가.csv", index_col=0)["값"]
dec = pd.DataFrame({"가격 시점": [float(x["분해_가격시점bp"]), float(x["VWAP40분해_가격시점bp"])],
                    "충격 줄이기": [float(x["분해_충격bp"]), float(x["VWAP40분해_충격bp"])]}, index=["QL_최종", "VWAP40"])
ax = dec.plot.bar(stacked=True, figsize=(6, 4.5)); plt.xticks(rotation=0)
ax.set_ylabel("TWAP 대비 bp"); ax.set_title("개선의 원천 분해 (검증)")
plt.tight_layout(); plt.savefig(CH / "5_원천분해.png", dpi=150); plt.close()

# 200일선 국면
sys.path.insert(0, str(HERE.parent / "intraday_volume"))
import data_v
ks = pd.Series(data_v.build()["ks_level"]).sort_index()
ks.index = pd.to_datetime(ks.index)
up = (ks > ks.rolling(200, min_periods=150).mean()).reindex(d.index)
g = d.groupby(up.map({True: "코스피 200일선 위", False: "200일선 아래"})).agg(["mean", "count"]).round(2)
g.to_csv(RES / "검증_200일선국면.csv", encoding="utf-8-sig")
print(g.to_string())
