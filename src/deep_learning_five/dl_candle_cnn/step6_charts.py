# -*- coding: utf-8 -*-
"""차트(보고서용): python step6_charts.py
1_누적초과.png    : CNN 기본(주간 상위 10%) 비용 전·뒤 vs 동일가중 누적 초과(한국·미국)
2_분위.png        : CNN 확률 10분위별 다음 5일 초과(연환산) 한국·미국
3_대리계수.png    : 대리 모형(그림 특징 → CNN 확률) 평균 계수 t (한국·미국)
4_평균그림.png    : 한국 CNN 확률 상위 10% vs 하위 10% 표본의 평균 그림(2017~2019 검증 블록 표본)
5_특징IC.png      : 단순 특징·거래대금 고름 단독 IC(다음 21일) 한국·미국
6_고름연도IC.png  : 거래대금 고름 20일 연도별 IC (한국·미국)
7_월간누적.png    : 월간 하위 10% 제외 — CNN·저변동·거래대금 고름 vs 동일가중 누적 초과(한국)
"""
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import cc_lib as C  # noqa: E402
import eval_common as EC  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
CH = C.CHART
NM = {"KR": "한국", "US": "미국"}


def cum_ex(r, ew):
    ex = (r - ew.reindex(r.index).fillna(0))
    return (1 + ex).cumprod()


# 1) 누적 초과
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, name in zip(axs, ["KR", "US"]):
    mk = EC.mk_of(name)
    pr = pd.read_pickle(C.WORK / f"pred_base_{name}.pkl")
    start = pr["d"].min()
    ew = EC.ew_of(name, start)
    for cm, lab in [(0.0, "비용 전"), (1.0, "비용 뒤")]:
        met, res, W, WS = C.evaluate(mk, pr, ew, "x", cost_mult=cm) if cm > 0 else C.evaluate(mk, pr, ew, "x", cost_mult=1e-9)
        r = res["ret"][res["ret"].index >= start]
        ax.plot(cum_ex(r, ew), label=f"상위 10% {lab}")
    ax.axhline(1, color="gray", lw=0.8)
    ax.set_title(f"{NM[name]}: CNN 주간 상위 10% 대비 동일가중 누적")
    ax.legend()
fig.tight_layout()
fig.savefig(CH / "1_누적초과.png", dpi=130)
plt.close(fig)

# 2) 분위
d = pd.read_csv(C.OUT / "1_분위.csv")
d = d[d["설정"] == "CNN 기본"]
fig, ax = plt.subplots(figsize=(8, 4))
for k, name in enumerate(["KR", "US"]):
    g = d[d["시장"] == name]
    ax.bar(g["분위(0=낮은 점수)"] + (k - 0.5) * 0.4, g["연 초과(주간×52)"] * 100, width=0.4, label=NM[name])
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("CNN 확률 10분위 (0 = 가장 낮음)")
ax.set_ylabel("다음 5일 초과 연환산(%)")
ax.set_title("CNN 확률 분위별 다음 5일 초과(비용 전)")
ax.legend()
fig.tight_layout()
fig.savefig(CH / "2_분위.png", dpi=130)
plt.close(fig)

# 3) 대리 계수
f = C.OUT / "3_base_대리모형_계수.csv"
if f.exists():
    d = pd.read_csv(f)
    d = d[d["특징"] != "평균 R2"]
    lab = {"f_cl20": "창 안 종가 위치", "f_cl1": "당일 종가 위치", "f_uwick": "윗꼬리", "f_lwick": "아랫꼬리", "f_body": "몸통",
           "f_sl5": "5일 기울기", "f_sl20": "20일 기울기", "f_ma": "종가-이동평균", "f_v1": "마지막 날 거래대금", "f_v5": "5일 평균 거래대금",
           "f_v20": "20일 평균 거래대금(고름)", "f_rng5": "5일 봉 길이", "f_since_hi": "고점 이후 경과", "r5": "5일 수익", "r20": "20일 수익",
           "vol20": "20일 변동성", "vsurge": "거래대금 급증"}
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, name in zip(axs, ["KR", "US"]):
        g = d[d["시장"] == name].set_index("특징")
        ax.barh([lab[i] for i in g.index], g["평균 계수"], color=["tab:blue" if v > 0 else "tab:red" for v in g["평균 계수"]])
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_title(f"{NM[name]}: CNN 확률을 설명하는 그림 특징(평균 계수)")
    fig.tight_layout()
    fig.savefig(CH / "3_대리계수.png", dpi=130)
    plt.close(fig)

# 4) 평균 그림
import torch  # noqa: E402

meta, X = C.samples(EC.mk_of("KR"))
pr = pd.read_pickle(C.WORK / "pred_base_KR.pkl")
key = meta[["d", "code"]].reset_index().rename(columns={"index": "ix"})
pr = pr.merge(key, on=["d", "code"])
pr = pr[(pr["d"] >= "2017-01-01") & (pr["d"] < "2020-01-01")]
pr["q"] = pr.groupby("d")["p"].rank(pct=True)
fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (lab_, m) in zip(axs, [("CNN 확률 상위 10%", pr["q"] > 0.9), ("CNN 확률 하위 10%", pr["q"] <= 0.1)]):
    ix = np.sort(pr.loc[m, "ix"].values.astype(int))
    img = C.render(torch.from_numpy(np.asarray(X[ix], dtype=np.float32))).mean(0)[0].numpy()
    ax.imshow(img[::-1], cmap="gray_r", aspect="auto")
    ax.set_title(f"한국 {lab_} 평균 그림 (2017~2019, {len(ix):,}개)")
    ax.set_xlabel("20일 (하루 3칸: 시가·고저·종가)")
    ax.set_yticks([])
fig.tight_layout()
fig.savefig(CH / "4_평균그림.png", dpi=130)
plt.close(fig)

# 5) 특징 IC
f = C.OUT / "4_IC.csv"
if f.exists():
    d = pd.read_csv(f)
    d = d[(d["구분"] == "단독") & (d["목표"] == "ret21")]
    nm = {"ev20": "거래대금 고름 20일", "ev60": "거래대금 고름 60일", "lvl20": "거래대금 수준", "max20": "20일 최대 일간 수익",
          "vol20": "20일 변동성", "r20": "20일 수익", "r5": "5일 수익", "vsurge": "거래대금 급증", "turn": "회전율"}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, name in zip(axs, ["KR", "US"]):
        g = d[d["시장"] == name]
        ax.barh([nm[i] for i in g["점수"]], g["IC"], color=["tab:blue" if v > 0 else "tab:red" for v in g["IC"]])
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_title(f"{NM[name]}: 단독 IC (다음 21일, 2001~)")
    fig.tight_layout()
    fig.savefig(CH / "5_특징IC.png", dpi=130)
    plt.close(fig)
    # 6) 연도별
    d = pd.read_csv(f)
    d = d[d["구분"] == "연도"]
    fig, ax = plt.subplots(figsize=(11, 4))
    for k, name in enumerate(["KR", "US"]):
        g = d[d["시장"] == name]
        yrs = g["점수"].str[-4:].astype(int)
        ax.bar(yrs + (k - 0.5) * 0.4, g["IC"], width=0.4, label=NM[name])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title("거래대금 고름(20일) 연도별 IC (다음 21일)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CH / "6_고름연도IC.png", dpi=130)
    plt.close(fig)

# 7) 월간 하위 10% 제외 누적 초과 (한국)
mk = EC.mk_of("KR")
pr = EC.with_simple("KR", pd.read_pickle(C.WORK / "pred_base_KR.pkl"))
start = pr["d"].min()
ew = EC.ew_of("KR", start)
fig, ax = plt.subplots(figsize=(9, 4.2))
for lab_, s in [("CNN", pr["p"]), ("20일 저변동", -pr["vol20"])]:
    b = pr.copy()
    b["p"] = s
    met, res, W, WS = C.evaluate(mk, b[b["p"].notna()], ew, lab_, q=0.9, freq="M")
    r = res["ret"][res["ret"].index >= start]
    ax.plot(cum_ex(r, ew), label=f"{lab_} 하위 10% 제외(비용 뒤)")
ax.axhline(1, color="gray", lw=0.8)
ax.set_title("한국 월간: 하위 10% 제외 대비 동일가중 누적 (2005~)")
ax.legend()
fig.tight_layout()
fig.savefig(CH / "7_월간누적.png", dpi=130)
plt.close(fig)
print("차트 끝")
