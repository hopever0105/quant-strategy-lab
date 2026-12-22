# -*- coding: utf-8 -*-
"""보고서 그림 8장 (charts/v2_*.png). results/ 와 work/mc_base.npz 의 저장된 값만 쓴다."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _paths import RES, CH, WORK

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9, "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
RED, GR, BL, LG, OR = "#C00000", "#7F7F7F", "#2F5597", "#BFBFBF", "#ED7D31"
rd = lambda f, **k: pd.read_csv(RES / f, encoding="utf-8-sig", **k)


def save(f):
    plt.tight_layout(); plt.savefig(CH / f, dpi=170); plt.close()


d = rd("1_대표1회_신호20개.csv"); w = d["학습 상관"].abs().idxmax(); x = np.arange(1, 21)
fig, ax = plt.subplots(2, 1, figsize=(9.6, 3.9), sharex=True, sharey=True)
for a, c, t in zip(ax, ("학습 상관", "이후 상관"), ("고를 때 본 기간 (2006~2015)", "그 다음 기간 (2016~2025)")):
    a.bar(x, d[c], color=[RED if i == w else LG for i in range(20)]); a.axhline(0, color="k", lw=.7); a.set_title(t, fontsize=9.5); a.set_ylim(-.32, .36)
    v = d[c][w]; a.text(w + 1, v + (.015 if v > 0 else -.015), f"{v:+.2f}", ha="center", va="bottom" if v > 0 else "top", color=RED)
    for s in (-.0913, .0913): a.axhline(s, color=GR, ls="--", lw=.7)
ax[1].set_xticks(x); ax[1].set_xlabel("난수로 만든 신호 번호 (점선은 우연히 나오는 보통 크기)"); ax[0].set_ylabel("코스피와의 상관"); save("v2_1_one.png")

M = np.load(WORK / "mc_base.npz")
fig, ax = plt.subplots(figsize=(9.6, 3)); b = np.arange(-.35, .45, .02)
ax.hist(M["best_tr"], b, color=RED, alpha=.8, label=f"고를 때 본 상관 (평균 {M['best_tr'].mean():.2f})"); ax.hist(M["best_te"], b, color=GR, alpha=.65, label="그 뒤 10년의 상관 (평균 0.00)")
ax.set_xlabel("1등으로 뽑힌 난수 신호와 코스피의 상관"); ax.set_ylabel("횟수 (2,000번 중)"); ax.legend(); save("v2_2_mc.png")

B = rd("2_보완1.csv"); n = B[B["실험"].str.contains("시도 수")]; k = n["설정"].str.extract(r"(\d+)")[0].astype(int)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.1), sharey=True)
ax[0].plot(k, n["학습최고상관"], "o-", color=RED, label="고를 때 본 상관"); ax[0].plot(k, n["이후상관"], "o-", color=GR, label="그 뒤 상관"); ax[0].set_xscale("log"); ax[0].set_xticks(k, [f"{i:,}" for i in k]); ax[0].minorticks_off(); ax[0].set_xlabel("시험한 신호 개수"); ax[0].legend(fontsize=8); ax[0].set_ylabel("1등 신호의 상관")
for i, v in zip(k, n["학습최고상관"]): ax[0].text(i, v + .012, f"{v:.2f}", ha="center", fontsize=8)
L_ = B[B["실험"].str.contains("길이")]; kk = L_["설정"].str.extract(r"(\d+)")[0].astype(int); xx = np.arange(len(L_))
ax[1].bar(xx - .19, L_["학습최고상관"], .38, color=RED); ax[1].bar(xx + .19, L_["이후상관"], .38, color=GR); ax[1].set_xticks(xx, [f"{i}개월" for i in kk]); ax[1].set_xlabel("고를 때 본 자료의 길이 (신호 20개)"); ax[1].set_ylim(-.02, .36)
for i, v in zip(xx, L_["학습최고상관"]): ax[1].text(i - .19, v + .008, f"{v:.2f}", ha="center", fontsize=8)
save("v2_3_trials.png")

R = rd("3_보완2_실제지표20.csv").head(10)[::-1]; g = np.sign(R["학습상관"]); y = np.arange(10)
fig, ax = plt.subplots(figsize=(9.6, 3.6)); ax.barh(y + .19, R["학습상관"].abs(), .38, color=RED, label="고를 때 (2006~2015)"); ax.barh(y - .19, R["이후상관"] * g, .38, color=GR, label="그 뒤 (2016~2025)")
ax.set_yticks(y, [f"{int(r)}등  {s}" for r, s in zip(R["학습순위"], R["지표"])]); ax.axvline(0, color="k", lw=.7); ax.legend(fontsize=8, loc="lower right"); ax.set_xlabel("코스피 다음 달 수익과의 상관"); save("v2_4_real.png")

A = rd("5_A_다른나라.csv"); a1, a2 = A["학습 샤프"] - A["보유 학습"], A["이후 샤프"] - A["보유 이후"]
fig, ax = plt.subplots(figsize=(9.6, 3.1)); x = np.arange(len(A)); ax.bar(x - .2, a1, .4, color=RED, label="고를 때"); ax.bar(x + .2, a2, .4, color=GR, label="그 뒤 10년"); ax.axhline(0, color="k", lw=.7)
s = A["나라"].ne(A["나라"].shift()).values.nonzero()[0]; e = list(s[1:]) + [len(A)]
for i, j in zip(s, e):
    ax.axvline(i - .5, color="k", lw=.5, alpha=.4)
ax.set_xticks([(i + j - 1) / 2 for i, j in zip(s, e)], [A["나라"][i].split()[0] for i in s]); ax.set_ylabel("지수 보유와의 샤프 차이"); ax.legend(fontsize=8); ax.set_xlim(-.6, len(A) - .4); save("v2_5_world.png")

F = rd("4_보완3_기준별.csv"); cs = list(dict.fromkeys(F["경우"])); ns = list(dict.fromkeys(F["기준"])); fig, ax = plt.subplots(figsize=(9.6, 3))
for j, (c, co, l) in enumerate(zip(cs, (LG, OR, RED), ("가짜 20개만 있을 때 (통과하면 안 됨)", "상관 0.10짜리 진짜 하나를 섞었을 때", "상관 0.20짜리 진짜 하나를 섞었을 때"))):
    v = F[F["경우"] == c]["통과비율"].values * 100; ax.bar(np.arange(4) + (j - 1) * .27, v, .27, color=co, label=l)
    for i, z in enumerate(v): ax.text(i + (j - 1) * .27, z + 1, f"{z:.0f}%", ha="center", fontsize=8)
ax.set_xticks(range(4), ["보통 기준\n(t값 2)", "시도 횟수 보정\n(t값 3.09)", "t값 3", "깎은 샤프\n(확률 95%)"]); ax.set_ylabel("1등이 통과한 비율 (%)"); ax.set_ylim(0, 95); ax.legend(fontsize=8); save("v2_6_gate.png")

C = rd("5_C_필요한기간.csv").set_index("개월"); Z = rd("5_C_종목쌓기.csv")
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.1), sharey=True)
for c, co in (("0.2", RED), ("0.1", OR), ("0.05", BL)): ax[0].plot(C.index / 12, C[c] * 100, "o-", color=co, ms=4, label=f"진짜 신호의 상관 {float(c):.2f}")
ax[0].set_xscale("log"); ax[0].set_xticks([10, 20, 50, 100, 200, 500], ["10년", "20년", "50년", "100년", "200년", "500년"]); ax[0].minorticks_off(); ax[0].axhline(80, color=GR, ls="--", lw=.8); ax[0].legend(fontsize=8); ax[0].set_ylabel("진짜가 1등으로 뽑힐 확률 (%)"); ax[0].set_title("지수 하나만 볼 때: 필요한 기간")
ax[1].bar(range(len(Z)), Z["진짜가 1등"] * 100, color=RED, width=.55); ax[1].axhline(80, color=GR, ls="--", lw=.8); ax[1].set_xticks(range(len(Z)), [f"{i:,}개" for i in Z["종목 수"]]); ax[1].set_title("종목을 여러 개 볼 때: 10년 자료, 진짜 상관 0.03"); ax[1].set_ylim(0, 108)
for i, v in enumerate(Z["진짜가 1등"] * 100): ax[1].text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8)
save("v2_7_need.png")

q = rd("4_보완3_롤링_월수익.csv", index_col=0, parse_dates=True); h = rd("3_보완2_고른지표_월수익.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(9.6, 3)); z = lambda s: pd.concat([pd.Series([1.], index=[s.index[0] - pd.offsets.MonthEnd(1)]), (1 + s).cumprod()])
u = h["2016":"2025"]
ax.plot(z(u["코스피"]), color="k", lw=1.2, label="코스피 보유"); ax.plot(z(q["롤링재선정"]), color=OR, lw=1.3, label="해마다 1등을 다시 고름"); ax.plot(z(u["고른지표_월수익"]), color=RED, lw=1.3, label="2015년의 1등을 계속 씀"); ax.legend(fontsize=8); ax.set_ylabel("2016년 = 1"); save("v2_8_nav.png")
