# -*- coding: utf-8 -*-
"""차트: charts/1_모델별IC.png, 2_격자계수_KR·US.png, 3_누적초과_KR·US.png, 4_분위.png, 5_연도별IC.png"""
import sys

import matplotlib
import numpy as np
import pandas as pd

import ls_lib as I

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
C, EC = I.C, I.EC
LAB = {"base": "LSTM", "r1_shuf": "LSTM(날짜 순서 섞음)", "r1_h64": "LSTM(은닉 64)", "r3_s23": "LSTM(시드 2·3)", "logitseq": "요약값 로지스틱",
       "igcnn": "1-9 지표 격자 CNN", "logit225": "1-9 로지스틱(225칸)", "lowvol": "20일 저변동", "lgbm": "1-4 LightGBM", "lstm_lv": "LSTM + 저변동"}

# 1) 모델별 IC
rows = []
for f in ["1", "1r", "2", "6"]:
    fn = I.OUT / f"{f}_전략.csv"
    if not fn.exists():
        continue
    d = pd.read_csv(fn)
    d = d[(d["비용배수"] == 1.0) & d["설정"].str.endswith("하위10 제외")]
    for _, r in d.iterrows():
        tg = r["설정"].replace(" 하위10 제외", "")
        if tg in LAB:
            rows.append({"시장": r["시장"], "모델": tg, "IC": r["주 IC"], "알파": r["동일가중 대비 알파"], "t": r["동일가중 대비 t"]})
ic = pd.DataFrame(rows).drop_duplicates(["시장", "모델"])
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, n in zip(ax, ["KR", "US"]):
    x = ic[ic["시장"] == n].sort_values("IC")
    a.barh([LAB[m] for m in x["모델"]], x["IC"], color=["#c0392b" if m == "base" else "#7f8c8d" for m in x["모델"]])
    for k, (v, t) in enumerate(zip(x["IC"], x["t"])):
        a.text(v, k, f" {v:.3f} (매수 t {t:.1f})", va="center", fontsize=8)
    a.set_title(f"{'한국' if n == 'KR' else '미국'}: 다음 21일 IC(표본 밖)\n괄호 =하위10% 제외 매수의 동일가중 대비 t", fontsize=10)
    a.set_xlim(min(0, x["IC"].min()) * 1.2, x["IC"].max() * 1.6)
fig.tight_layout()
fig.savefig(I.CHART / "1_모델별IC.png", dpi=120)
plt.close(fig)

# 2) 격자 계수 지도
g = pd.read_csv(I.OUT / "1_base_격자계수.csv")
for n in ["KR", "US"]:
    x = g[g["시장"] == n]
    t = x["t"].values.reshape(len(I.IND), I.NDAY)
    fig, a = plt.subplots(figsize=(9, 6))
    v = np.nanmax(np.abs(t))
    im = a.imshow(t, cmap="RdBu_r", vmin=-min(v, 20), vmax=min(v, 20), aspect="auto")
    a.set_yticks(range(len(I.IND)))
    a.set_yticklabels(I.IND_KO)
    a.set_xticks(range(I.NDAY))
    a.set_xticklabels([f"d-{I.NDAY - 1 - j}" if j < I.NDAY - 1 else "d" for j in range(I.NDAY)], fontsize=7, rotation=45)
    fig.colorbar(im, ax=a, label="t 값(±20 에서 자름)")
    a.set_title(f"{'한국' if n == 'KR' else '미국'}: LSTM 예측 순위를 1-9 지표 격자 225칸에 회귀한 계수의 t(월말 Fama-MacBeth)")
    fig.tight_layout()
    fig.savefig(I.CHART / f"2_격자계수_{n}.png", dpi=120)
    plt.close(fig)

# 3) 누적 초과(동일가중 대비, 비용 뒤)
SETS = {"KR": [("base", {"q": 0.9}), ("logitseq", {"q": 0.9}), ("lowvol", {"q": 0.9}), ("base", {"q": 0.1, "buffer": 0.3}), ("lgbm", {"q": 0.1, "buffer": 0.3})],
        "US": [("base", {"q": 0.9}), ("lowvol", {"q": 0.9}), ("base", {"q": 0.1, "buffer": 0.3})]}
START = pd.Timestamp("2005-01-01")
for n, sets in SETS.items():
    mk = EC.mk_of(n)
    fig, a = plt.subplots(figsize=(11, 5))
    for tg, kw in sets:
        if tg == "lowvol":
            m = pd.read_pickle(C.WORK / f"meta_{n}_20.pkl")
            pr = m[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
            pr["p"] = -m["vol20"]
        else:
            fn = I.WORK / f"pred_{tg}_{n}.pkl"
            pr = pd.read_pickle(fn if fn.exists() else I.IG_WORK / f"pred_{tg}_{n}.pkl")
        pr = pr[(pr["d"] >= START) & pr["p"].notna()]
        ew = EC.ew_of(n, pr["d"].min())
        met, res, W, WS = C.evaluate(mk, pr, ew, tg, freq="M", target="ret21", **kw)
        r = res["ret"][res["ret"].index >= pr["d"].min()]
        e = ew.reindex(r.index).fillna(0)
        cum = (1 + r).cumprod() / (1 + e).cumprod()
        lab = f"{LAB[tg]} {'하위10% 제외' if kw['q'] == 0.9 else '상위10%+버퍼'}"
        a.plot(cum.index, cum.values, label=f"{lab} (t {met['동일가중 대비 t']:.1f})")
    a.set_yscale("log")
    a.axhline(1, color="k", lw=0.6)
    a.set_ylabel("동일가중 대비 누적 배수(로그 눈금, 1 = 동일가중)")
    a.set_title(f"{'한국' if n == 'KR' else '미국'}: 월간 매수 전용, 비용 뒤, 동일가중 대비 누적")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(I.CHART / f"3_누적초과_{n}.png", dpi=120)
    plt.close(fig)

# 4) 10분위(다음 21일 초과, 주간 표본 → 연율은 ×52 이라 겹침 — 모양만 봄)
d = pd.read_csv(I.OUT / "1_분위.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a, n in zip(ax, ["KR", "US"]):
    for tg, c in [("base 하위10 제외", "#c0392b"), ("logitseq 하위10 제외", "#2980b9"), ("lowvol 하위10 제외", "#7f8c8d")]:
        x = d[(d["시장"] == n) & (d["설정"] == tg)]
        a.plot(x["분위(0=낮은 점수)"], x["연 초과(주간×52)"] * 100 / 52, marker="o", label=LAB[tg.split(" ")[0]], color=c)
    a.axhline(0, color="k", lw=0.6)
    a.set_xlabel("예측 10분위(0 = 낮음)")
    a.set_ylabel("다음 21일 유니버스 대비 초과(%, 표본 평균)")
    a.set_title("한국" if n == "KR" else "미국")
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(I.CHART / "4_분위.png", dpi=120)
plt.close(fig)

# 5) 연도별 IC
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for a, n in zip(ax, ["KR", "US"]):
    for tg, c in [("1_base", "#c0392b"), ("1r_shuf", "#2980b9")]:
        x = pd.read_csv(I.OUT / f"{tg}_IC.csv")
        x = x[(x["시장"] == n) & x["구분"].astype(str).str.isdigit()]
        a.bar(x["구분"].astype(int) + (-0.2 if tg == "1_base" else 0.2), x["IC"], width=0.4, color=c, label=("LSTM" if tg == "1_base" else "LSTM(날짜 섞음)"))
    a.axhline(0, color="k", lw=0.6)
    a.set_title(f"{'한국' if n == 'KR' else '미국'}: 연도별 IC(다음 21일)")
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(I.CHART / "5_연도별IC.png", dpi=120)
plt.close(fig)
I.p("차트 끝")
