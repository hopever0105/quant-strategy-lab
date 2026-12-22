# -*- coding: utf-8 -*-
"""보고서 그림 8장 (charts/v2_*.png). 숫자는 다섯 폴더 results/ 와 이 폴더 results/ 에서만 읽는다."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ST = HERE.parent
CH = HERE / "charts"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9, "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
RED, GR, BL, LG, OR = "#C00000", "#7F7F7F", "#2F5597", "#BFBFBF", "#ED7D31"
rd = lambda p: pd.read_csv(ST / p, encoding="utf-8-sig")
me = lambda f: pd.read_csv(HERE / "results" / f, encoding="utf-8-sig")


def save(f):
    plt.tight_layout(); plt.savefig(CH / f, dpi=170); plt.close()


NM = {"20일 저변동": "20일 저변동\n(단순 규칙)", "그림 CNN": "차트 그림\nCNN", "지표 CNN": "지표 격자\nCNN", "LSTM": "LSTM\n순위", "LSTM 변동성": "LSTM\n변동성", "LightGBM": "LightGBM\n(참고)"}
A = pd.concat([me("A_저변동대비_KR.csv"), me("A_저변동대비_US.csv")]).set_index(["시장", "모델"])

# 1 하위 10% 제외 초과
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5), sharey=True)
for a, k, t in zip(ax, ("KR", "US"), ("한국", "미국")):
    y = [A.loc[(k, n), "동일가중 대비 연"] * 100 for n in NM]
    b = a.bar(range(len(NM)), y, color=[GR] + [RED] * 4 + [LG], width=.65)
    for i, (v, n) in enumerate(zip(y, NM)):
        a.text(i, v + .06, f"+{v:.1f}%\n(t {A.loc[(k, n), '동일가중 대비 t']:.1f})", ha="center", fontsize=7.5)
    a.axhline(y[0], color=GR, ls="--", lw=.8)
    a.set_xticks(range(len(NM)), list(NM.values()), fontsize=7.5); a.set_title(t); a.set_ylim(0, 4.4)
ax[0].set_ylabel("동일가중 대비 연 초과 (%)")
save("v2_1_excess.png")

# 2 입력 예시
sys.path.insert(0, str(ST / "deep_learning_five/dl_candle_cnn"))
import cc_lib as C  # noqa: E402
X = np.load(ST / "deep_learning_five/dl_candle_cnn/work/X_KR_20.npy", mmap_mode="r")
G = np.load(ST / "deep_learning_five/dl_indicator_grid/work/G_KR.npy", mmap_mode="r")
S = np.load(ST / "deep_learning_five/lstm_rank/work/S_KR.npy", mmap_mode="r")
i = 400000
fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.3), gridspec_kw={"width_ratios": [1, 1.05, 1.2]})
im = np.squeeze(np.asarray(C.render(__import__("torch").from_numpy(np.array(X[i:i + 1])))))
ax[0].imshow(im, cmap="gray", aspect="auto", origin="lower"); ax[0].set_title("차트 그림 CNN: 20일 봉과 거래대금"); ax[0].set_xticks([]); ax[0].set_yticks([]); ax[0].grid(False)
g = np.asarray(G[i], float).squeeze()
g = g if g.max() <= 1.01 else g / g.max()
lab = ["1일 수익", "5일 수익", "20일 수익", "60일 수익", "120일 수익", "20일선 이격", "200일선 이격", "볼린저 %B", "스토캐스틱", "RSI", "MACD", "20일 변동성", "거래대금 급증", "거래대금 고름", "거래대금 수준"]
ax[1].imshow(g, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto"); ax[1].set_yticks(range(15), lab, fontsize=6.5); ax[1].set_xticks([0, 14], ["15일 전", "오늘"]); ax[1].grid(False); ax[1].set_title("지표 격자 CNN: 15지표 × 15일")
s = np.asarray(S[i], float).squeeze()
for j, (c, n) in enumerate(((0, "수익률 순위"), (3, "거래대금 순위"), (4, "하루 범위 순위"))):
    ax[2].plot(s[:, c] - j * 1.2, color=[RED, BL, GR][j], lw=1, label=n)
ax[2].set_yticks([]); ax[2].set_xticks([0, 59], ["60일 전", "오늘"]); ax[2].legend(fontsize=7, loc="upper left"); ax[2].set_ylim(-3.1, 1.6); ax[2].set_title("LSTM: 60일 하루 자료 (7개 중 3개)")
save("v2_2_inputs.png")

# 3 차트 그림 CNN 주간: 분위와 비용
q = rd("deep_learning_five/dl_candle_cnn/results/1_분위.csv"); q = q[q["설정"] == "CNN 기본"]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2), gridspec_kw={"width_ratios": [1.5, 1]})
for j, (k, t, c) in enumerate((("KR", "한국", RED), ("US", "미국", GR))):
    v = q[q["시장"] == k].iloc[:, 3].values * 100
    ax[0].bar(np.arange(1, 11) + (j - .5) * .38, v, width=.38, color=c, label=t)
ax[0].axhline(0, color="k", lw=.7); ax[0].set_xticks(range(1, 11)); ax[0].set_xlabel("신경망이 매긴 순위 묶음 (10 = 가장 좋다고 본 종목)"); ax[0].set_ylabel("연 초과 수익, 비용 전 (%)"); ax[0].legend(); ax[0].set_title("비용 전: 한국만 순서대로 늘어난다")
w = rd("deep_learning_five/dl_candle_cnn/results/1_전략.csv"); w = w[(w["설정"] == "CNN 기본") & (w["비용배수"] == 1) & (w["시장"] == "KR")].iloc[0]
be = w["롱숏 월(비용 전)"] * 12 / (2 * (w["매수쪽 연 회전율"] + w["매도쪽 연 회전율"])) * 100
ax[1].bar(["이익이 0이\n되는 비용", "가정한\n실제 비용"], [be, .25], color=[RED, GR], width=.5)
for x_, v in enumerate((be, .25)):
    ax[1].text(x_, v + .006, f"{v:.2f}%", ha="center")
ax[1].set_ylim(0, .3); ax[1].set_title("한국: 한 번 거래할 때 비용 (편도)")
save("v2_3_weekly.png")
print("손익분기", be)

# 4 무엇을 봤나
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True)
for a, f, t in zip(ax, ("deep_learning_five/dl_indicator_grid", "deep_learning_five/lstm_rank"), ("지표 격자 CNN", "LSTM 순위")):
    d = rd(f"{f}/results/1_base_대리계수.csv"); d = d[(d["시장"] == "KR") & ~d["지표(한글)"].fillna("회귀").str.contains("회귀|설명력")]
    d = d.reindex(d["계수(마지막 날)"].abs().sort_values(ascending=False).index).head(7)[::-1]
    a.barh(d["지표(한글)"], d["계수(마지막 날)"], color=[RED if v < 0 else BL for v in d["계수(마지막 날)"]]); a.axvline(0, color="k", lw=.7); a.set_title(t)
    for y_, v in enumerate(d["계수(마지막 날)"]):
        a.text(v + (.02 if v > 0 else -.02), y_, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right", fontsize=7.5)
    a.set_xlim(-1, .75); a.set_xlabel("순위에 준 무게 (음수 = 낮을수록 좋게 봄)")
save("v2_4_saw.png")

# 5 섞기 위약
fig, ax = plt.subplots(figsize=(9.6, 3.1))
g5 = [("로지스틱 15", "로지스틱\n지표 15개"), ("다층 신경망", "다층 신경망"), ("지표 CNN", "지표 격자\nCNN"), ("지표 CNN 날짜섞음", "지표 격자 CNN\n날짜 섞음"), ("요약값 로지스틱", "로지스틱\n요약값 28개"), ("LSTM", "LSTM 순위"), ("LSTM 날짜섞음", "LSTM 순위\n날짜 섞음"), ("20일 저변동", "20일 저변동")]
v = [A.loc[("KR", n), "월말 순위상관"] for n, _ in g5]
ax.bar(range(8), v, color=[LG, LG, RED, OR, LG, RED, OR, GR], width=.6)
for i_, x_ in enumerate(v):
    ax.text(i_, x_ + .0015, f"{x_:.3f}", ha="center", fontsize=8)
ax.set_xticks(range(8), [b for _, b in g5], fontsize=8); ax.set_ylabel("다음 21일 수익과의 순위 상관"); ax.set_ylim(0, .1)
save("v2_5_shuffle.png")

# 6 변동성: 정확도와 초과
ac = pd.concat([rd("deep_learning_five/lstm_vol/results/1_정확도.csv"), rd("deep_learning_five/lstm_vol/results/2_정확도.csv")]); st = pd.concat([rd("deep_learning_five/lstm_vol/results/1_전략.csv"), rd("deep_learning_five/lstm_vol/results/2_전략.csv")]); st = st[(st["비용배수"] == 1) & (st["시장"] == "KR")].set_index("설정")
ac = ac[ac["시장"] == "KR"].set_index("예측기")["변동성 순위 상관"]
k = [("hv60", "과거 60일"), ("har", "선형 결합"), ("base", "LSTM"), ("res60", "LSTM만\n아는 부분")]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.1))
for a, v, t, fm in ((ax[0], [ac[i_] for i_, _ in k], "다음 달 변동성을 맞힌 정도 (순위 상관)", "{:.2f}"), (ax[1], [st.loc[f"{i_} 고변동10 제외", "동일가중 대비 알파"] * 100 for i_, _ in k], "고변동 10%를 뺐을 때 연 알파 (%, 비용 뒤)", "{:+.1f}%")):
    a.bar(range(4), v, color=[GR, LG, RED, OR], width=.55); a.set_xticks(range(4), [b for _, b in k]); a.set_title(t); a.axhline(0, color="k", lw=.7); a.margins(y=.18)
    for i_, x_ in enumerate(v):
        a.text(i_, x_ + (.012 if a is ax[0] else .06) * (1 if x_ > 0 else -4), fm.format(x_), ha="center", fontsize=8.5)
save("v2_6_vol.png")

# 7 국면 확률
sys.path.insert(0, str(ST / "deep_learning_five/lstm_regime"))
import rg_lib as RG  # noqa: E402
fig, ax = plt.subplots(2, 2, figsize=(9.6, 4.4), sharex="col", gridspec_kw={"height_ratios": [1.3, 1]})
for j, (n, t) in enumerate((("KR", "코스피"), ("US", "S&P 500 ETF"))):
    mk, r, rf, df = RG.frame(n)
    p = pd.concat([pd.read_pickle(RG.WORK / f"pred_{x_}_{n}.pkl") for x_ in ("base", "r3_s59", "r3_s1014")], axis=1).mean(axis=1)["2005":].dropna()
    P = df["P"].reindex(p.index); ax[0, j].plot(P / P.iloc[0], color="k", lw=.9); ax[0, j].set_yscale("log"); ax[0, j].set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"]); ax[0, j].minorticks_off(); ax[0, j].set_title(f"{t} (2005년 = 1)")
    ax[1, j].plot(p, color=RED, lw=.7); ax[1, j].axhline(.5, color=GR, ls="--", lw=.9); ax[1, j].set_ylim(.2, .9)
ax[1, 0].set_ylabel("오를 확률 (LSTM)")
save("v2_7_regime.png")

# 8 200일선 띠
E = me("E_200일선_다른자료.csv"); E = E[E["기간"] == "전체"].set_index(["지수", "규칙"])
ix = list(dict.fromkeys(E.index.get_level_values(0)))
fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.2))
for a, c, t, mlt in ((ax[0], "낙폭", "최대 낙폭 (%)", 100), (ax[1], "샤프", "샤프", 1), (ax[2], "2008 뺀 샤프", "2008년을 뺀 샤프", 1)):
    for j, (ru, co) in enumerate((("보유", GR), ("±2% 띠", RED))):
        a.bar(np.arange(6) + (j - .5) * .38, [E.loc[(i_, ru), c] * mlt for i_ in ix], width=.38, color=co, label="그대로 보유" if j == 0 else "200일선 ±2% 띠")
    a.set_xticks(range(6), ["미국", "일본", "독일", "영국", "홍콩", "한국"]); a.set_title(t)
    if c != "낙폭":
        a.set_ylim(0, .8)
ax[1].legend(fontsize=7.5, loc="upper right")
save("v2_8_band.png")

# 9 거래대금 고름
W, AD = me("D_고름_창길이.csv"), me("D_고름_더하기.csv").set_index("설정")
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.1), gridspec_kw={"width_ratios": [1, 1.25]})
ax[0].bar(W["창"].astype(str), W["t"], color=BL, width=.55); ax[0].axhline(2, color=GR, ls="--", lw=.8); ax[0].set_title("혼자 볼 때: 창 길이별 t 값"); ax[0].set_xlabel("평균을 내는 날 수")
kk = ["LightGBM + 고름 25% 상위10", "LightGBM + 고름 50% 상위10", "저변동 + 고름 상위10", "저변동 + 고름 하위10제외"]
v = AD.loc[kk, "원래 모델 대비 연"] * 100
ax[1].barh(["LightGBM 상위 10%\n+ 고름 25%", "LightGBM 상위 10%\n+ 고름 50%", "저변동 상위 10%\n+ 고름 50%", "저변동 하위 10% 제외\n+ 고름 50%"][::-1], v[::-1], color=RED, height=.55)
for y_, (x_, t_) in enumerate(zip(v[::-1], AD.loc[kk, "원래 모델 대비 t"][::-1])):
    ax[1].text(x_ - .08, y_, f"{x_:+.1f}% (t {t_:.1f})", va="center", ha="right", fontsize=8)
ax[1].set_xlim(-7.2, .3); ax[1].set_title("다른 규칙에 더하면: 연 수익 변화 (%)")
save("v2_9_even.png")
