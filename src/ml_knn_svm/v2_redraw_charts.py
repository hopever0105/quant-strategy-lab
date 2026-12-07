# -*- coding: utf-8 -*-
"""보고서용 v2 차트: 내부 설정 이름 대신 풀어 쓴 이름. results/*.csv 만 읽음(새 계산 없음).
- v2_1_누적수익_KR/US: 4_최종_연도별.csv 의 연도별 수익을 연말 기준으로 복리 누적(일간 곡선 대신)
- v2_2_연도별IC, v2_6_비용민감도: 원래 차트와 같은 값, 이름만 바꿈
- v2_7_국면별_보유특징_KR: 4_국면별_보유특징.csv
- v2_8_모델별_t비교: 1~3_전략.csv 의 동일가중 대비 t
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
RES, CH = HERE / "results", HERE / "charts"


def rd(f):
    return pd.read_csv(RES / f, encoding="utf-8-sig")


NM = {
    "knn_mkt3": "KNN + 시장 상태(한국 후보)",
    "후보 knn_mkt3": "KNN + 시장 상태(한국 후보)",
    "regime20": "비슷한 국면 20일",
    "regime40_nd": "비슷한 국면 40일·상태 3개(미국 후보)",
    "후보 regime40_nd": "비슷한 국면 40일·상태 3개(미국 후보)",
    "regime_lin": "선형 국면 규칙",
    "1-4 후보(시장 특징 LightGBM)": "트리(LightGBM) + 시장 상태",
}

# 1) 누적 수익(연말 기준)
yr = rd("4_최종_연도별.csv")
for mk, cols, ix in [("KR", ["후보 knn_mkt3", "regime20", "regime_lin", "1-4 후보(시장 특징 LightGBM)", "저변동 규칙", "유니버스 동일가중", "코스피"], "코스피"),
                     ("US", ["후보 regime40_nd", "regime20", "knn_mkt3", "1-4 후보(시장 특징 LightGBM)", "저변동 규칙", "유니버스 동일가중", "SPY"], "SPY")]:
    g = yr[yr["시장"] == mk].set_index("연도")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for c in cols:
        s = (1 + g[c].astype(float)).cumprod()
        s = pd.concat([pd.Series([1.0], index=[g.index.min() - 1]), s])
        lw = 2.6 if c.startswith("후보") else 1.2
        ax.plot(s.index, s.values, label=NM.get(c, c), lw=lw, marker="o" if c.startswith("후보") else None, ms=3)
    ax.set_yscale("log")
    end = "2026-10-22" if mk == "KR" else "2026-11-19"
    ax.set_title(f"{'한국' if mk == 'KR' else '미국'} 누적 가치(연말 기준, 로그, 비용 뒤, 2004년 말 = 1, 마지막 점은 {end})", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlabel("연말")
    fig.tight_layout()
    fig.savefig(CH / f"v2_1_누적수익_{mk}.png", dpi=130)
    plt.close(fig)

# 2) 연도별 IC
icy = rd("4_연도별IC.csv")
fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for ax, (mk, g) in zip(axs, icy.groupby("시장")):
    pv = g.pivot(index="연도", columns="설정", values="월 IC")
    pv = pv[["knn_mkt3", "regime20", "regime40_nd", "regime_lin"]]
    pv.columns = [NM[c] for c in pv.columns]
    pv.plot.bar(ax=ax, width=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"{'한국' if mk == 'KR' else '미국'} — 연도별 월 IC(예측과 다음 21일 수익의 순위 상관)", fontsize=10.5)
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(axis="y", alpha=0.3)
axs[-1].set_xlabel("연도")
fig.tight_layout()
fig.savefig(CH / "v2_2_연도별IC.png", dpi=130)
plt.close(fig)

# 6) 비용 민감도
be = rd("4_손익분기비용.csv")
fig, ax = plt.subplots(figsize=(8, 4.3))
for mk, lb in [("KR", "한국 KNN + 시장 상태"), ("US", "미국 비슷한 국면 40일·상태 3개")]:
    g = be[be["시장"] == mk]
    ax.plot(g["편도 비용"].astype(float) * 100, g["동일가중 대비 알파"].astype(float) * 100, marker="o", label=lb)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("편도 비용(%)")
ax.set_ylabel("동일가중 대비 알파(연 %)")
ax.set_title("거래비용에 따른 알파(후보, 버퍼 30%)", fontsize=10.5)
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "v2_6_비용민감도.png", dpi=130)
plt.close(fig)

# 7) 국면별 보유 특징(한국)
tl = rd("4_국면별_보유특징.csv")
FN = {"beta": "베타", "ivol": "잔차 변동성", "vol60": "60일 변동성", "mom12_1": "12-1 모멘텀", "r21": "21일 수익",
      "hi52": "52주 고점 근접", "liq20": "거래대금", "mcap": "시가총액"}
k = tl[(tl["시장"] == "KR") & (tl["설정"] == "knn_mkt3")].set_index("국면")
fig, ax = plt.subplots(figsize=(10, 4.3))
xs = np.arange(len(FN))
for i, (rg, col) in enumerate([("200일선 아래", "#c55a11"), ("200일선 위", "#1F3864")]):
    ax.bar(xs + (i - 0.5) * 0.38, [k.loc[rg, f] for f in FN], width=0.38, label=f"코스피 {rg}", color=col)
ax.axhline(0.5, color="k", lw=0.8, ls="--")
ax.set_xticks(xs)
ax.set_xticklabels(list(FN.values()), fontsize=9)
ax.set_ylabel("고른 종목의 평균 백분위(0.5 = 보통)")
ax.set_title("한국 후보가 국면별로 고른 종목의 성격", fontsize=10.5)
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "v2_7_국면별_보유특징_KR.png", dpi=130)
plt.close(fig)

# 8) 모델별 t 비교(한국·미국, 버퍼 30%)
S = pd.concat([rd("1_전략.csv"), rd("2_전략.csv"), rd("3_전략.csv")], ignore_index=True)
S = S.drop_duplicates(["시장", "설정"], keep="last").set_index(["시장", "설정"])
ROWS = [("knn1000 +버퍼", "KNN(이웃 1,000)"), ("svr_lin +버퍼", "선형 SVR"), ("svr_rbf_s3 +버퍼", "RBF SVR(시드 3개)"),
        ("ic_all +버퍼", "국면 무시 요인 가중"), ("regime20 +버퍼", "비슷한 국면 20일"), ("regime40_nd +버퍼", "비슷한 국면 40일·상태 3개"),
        ("knn_mkt3 +버퍼", "KNN + 시장 상태(배율 3)"), ("regime20_shuf0 +버퍼", "위약: 시장 상태 섞기"), ("lgb_all(1-4) +버퍼", "트리(시장 상태 없음)"),
        ("lgb_mkt(1-4 후보) +버퍼", "트리 + 시장 상태")]
have = [(c, l) for c, l in ROWS if ("KR", c) in S.index]
print("없는 설정:", [c for c, _ in ROWS if ("KR", c) not in S.index])
fig, ax = plt.subplots(figsize=(10.5, 4.8))
xs = np.arange(len(have))
for i, mk in enumerate(["KR", "US"]):
    v = [S.loc[(mk, c), "동일가중 대비 t"] if (mk, c) in S.index else np.nan for c, _ in have]
    ax.bar(xs + (i - 0.5) * 0.38, v, width=0.38, label="한국" if mk == "KR" else "미국", color="#1F3864" if mk == "KR" else "#9dc3e6")
ax.axhline(2, color="r", lw=0.8, ls="--")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(xs)
ax.set_xticklabels([l for _, l in have], rotation=25, ha="right", fontsize=8.5)
ax.set_ylabel("동일가중 대비 알파 t")
ax.set_title("모델별 동일가중 대비 t(버퍼 30%, 비용 뒤) — 모델 종류보다 시장 상태 사용 여부가 크다", fontsize=10.5)
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(CH / "v2_8_모델별_t비교.png", dpi=130)
plt.close(fig)
print("v2 차트 저장 완료")
