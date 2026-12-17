# -*- coding: utf-8 -*-
"""E11 마무리: 최종 설정(A 이전 방식 = 오토40 + 하락장 현금20, B 이후 방식 = 오토30) 대 v1 짝 비교, 깎은 점수, 연도별, 차트 (2026-12-12).
입력: 2_대회_r0·a1·a2·a3·rb_대회별.csv, 1_거름_구간.csv. 출력: 3_최종_대회별.csv, 3_최종_요약.csv, 3_위성_연도별.csv, charts/*.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

H = Path(__file__).resolve().parent
(H / "charts").mkdir(exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
NTRIAL = 30
g = pd.concat([pd.read_csv(H / f"2_대회_{s}_대회별.csv") for s in ["r0", "a1", "a2", "a3", "rb"]], ignore_index=True)
g = g.drop_duplicates(["설정", "round"])
F = {"v1": "v1", "B 이후(오토30)": "오토30", "A 이전(오토40+하락현금20)": "오토40 하락현금20"}
T = pd.DataFrame({k: g[g.설정 == v].set_index("round").pct for k, v in F.items()})
RET = pd.DataFrame({k: g[g.설정 == v].set_index("round").ret for k, v in F.items()})
AA = pd.DataFrame({k: g[g.설정 == v].set_index("round").A for k, v in F.items()})
out = pd.concat({"순위백분위": T, "수익률": RET, "관리점수": AA}, axis=1).round(1)
out.to_csv(H / "3_최종_대회별.csv", encoding="utf-8-sig")
print(out.to_string())


def emax(n):
    return (1 - 0.5772) * norm.ppf(1 - 1 / n) + 0.5772 * norm.ppf(1 - 1 / (n * np.e))


rows = []
for k in list(F)[1:]:
    for nm, rr in [("전체 14", T.index), ("학습 0~9", T.index[T.index <= 9]), ("검증 10~13", T.index[T.index >= 10])]:
        d = (T.loc[rr, "v1"] - T.loc[rr, k])            # 순위 백분위 개선(+면 좋아짐)
        x = (RET.loc[rr, k] - RET.loc[rr, "v1"]) / 100     # 2개월 수익 차이
        n = len(d)
        sr = x.mean() / x.std()
        rows.append(dict(설정=k, 구간=nm, 대회수=n, 백분위개선=d.mean(), 개선t=d.mean() / d.std() * np.sqrt(n),
                         깎은개선=d.mean() - emax(NTRIAL) * d.std() / np.sqrt(n), 이긴대회=int((d > 0).sum()),
                         수익차_평균=x.mean() * 100, 수익차_샤프연율=sr * np.sqrt(6),
                         수익차_깎은샤프연율=(sr - emax(NTRIAL) / np.sqrt(n)) * np.sqrt(6)))
S = pd.DataFrame(rows).round(2)
S.to_csv(H / "3_최종_요약.csv", index=False, encoding="utf-8-sig")
print(S.to_string())

# 위성 신호(오토인코더 상위 5) 2개월 구간 초과 연도별
R = pd.read_csv(H / "1_거름_구간.csv", parse_dates=["d"]).set_index("d")
Y = R[["2_오토인코더국면", "1_수주잔고", "기준_무작위5", "기준_v1비슷16"]].groupby(R.index.year).mean().mul(100).round(2)
Y.to_csv(H / "3_위성_연도별.csv", encoding="utf-8-sig")
print(Y.to_string())

# 차트 1: 대회별 순위 백분위
fig, ax = plt.subplots(figsize=(10, 4.2))
w = 0.27
for j, k in enumerate(F):
    ax.bar(T.index + (j - 1) * w, T[k], width=w, label=k)
ax.axvline(9.5, color="gray", ls="--")
ax.text(9.6, ax.get_ylim()[1] * 0.92, "검증 →", color="gray")
ax.set_xlabel("대회 회차")
ax.set_ylabel("순위 백분위(낮을수록 좋음)")
ax.set_title("대회 14개 순위 백분위: v1 대 위성 붙인 최종 설정")
ax.legend()
fig.tight_layout()
fig.savefig(H / "charts" / "1_대회별_백분위.png", dpi=150)
# 차트 2: 위성 신호 연도별 2개월 초과
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(Y.index, Y["2_오토인코더국면"], color="#3b6fb6", label="오토인코더+국면 상위 5")
ax.plot(Y.index, Y["기준_무작위5"], color="gray", marker="o", label="무작위 5종목")
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("2개월 구간 평균 초과(%p)")
ax.set_title("위성 신호 연도별 2개월 초과수익(비용 0.4% 차감)")
ax.legend()
fig.tight_layout()
fig.savefig(H / "charts" / "2_위성_연도별초과.png", dpi=150)
# 차트 3: 위성 종류별 대회 평균 백분위(무작위 대조 포함)
sm = g.groupby("설정").pct.mean()
keys = ["v1", "오토30", "오토40 하락현금20", "v1+수주20", "v1+신고가눌림20"] + [f"무작위30 s{i}" for i in range(5)]
fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(keys[::-1], sm.reindex(keys[::-1]), color=["#999999" if "무작위" in x else "#3b6fb6" for x in keys[::-1]])
ax.axvline(sm["v1"], color="red", ls="--", lw=1)
ax.set_xlabel("대회 14개 평균 순위 백분위(낮을수록 좋음)")
ax.set_title("위성 종류별 평균 순위: 신호 위성 대 무작위 위성")
fig.tight_layout()
fig.savefig(H / "charts" / "3_위성종류_무작위대조.png", dpi=150)
print("차트 3개 저장")
