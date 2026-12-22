# -*- coding: utf-8 -*-
"""차트 6장"""
import numpy as np, pandas as pd
import lib as L
plt = L.setup_plot()
R = L.RES; C = L.CH
t = pd.read_csv(R / "1_대표1회_신호20개.csv")
fig, ax = plt.subplots(figsize=(10, 4.8)); x = np.arange(20)
ax.bar(x - 0.2, t["학습 상관"], 0.4, label="학습 2006~2015", color="#4c72b0"); ax.bar(x + 0.2, t["이후 상관"], 0.4, label="이후 2016~2025", color="#dd8452")
p = t["학습 상관"].abs().idxmax(); ax.annotate("학습 1등", (p - 0.2, t["학습 상관"][p]), xytext=(p - 3, 0.25), arrowprops=dict(arrowstyle="->"))
for v in (0.0913, -0.0913): ax.axhline(v, ls=":", c="gray")
ax.set_xticks(x); ax.set_xticklabels(t["신호"], rotation=60, fontsize=8); ax.set_ylabel("코스피 다음 달 수익과의 상관"); ax.legend()
ax.set_title("가짜 신호 20개: 학습 1등(0.27)이 이후 0.06으로 (점선 = 표준오차 ±0.091)"); fig.tight_layout(); fig.savefig(C / "1_대표1회_20개_학습vs이후.png", dpi=150); plt.close(fig)

M = np.load(L.WORK / "mc_base.npz")
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.hist(M["best_tr"], bins=60, alpha=.7, label=f"학습 1등 상관(평균 {M['best_tr'].mean():.3f})", color="#4c72b0")
ax.hist(M["best_te"], bins=60, alpha=.7, label=f"같은 신호 이후 상관(평균 {M['best_te'].mean():.3f})", color="#dd8452")
ax.axvline(0.15, c="k", ls="--", lw=1); ax.text(0.152, ax.get_ylim()[1]*.9, "0.15", fontsize=9)
ax.set_title("2,000번 반복: 학습에서 고른 1등의 상관 분포"); ax.set_xlabel("상관"); ax.legend(); fig.tight_layout(); fig.savefig(C / "2_몬테카를로_분포.png", dpi=150); plt.close(fig)

b = pd.read_csv(R / "2_보완1.csv"); g = b[b["실험"] == "가 시도 수"]; n = g["설정"].str[2:].astype(int)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(n, g["학습최고상관"], "o-", label="학습 1등 상관(실험)"); ax.plot(n, g["이론값"], "k--", label="이론값 E[max|Z|]/√120"); ax.plot(n, g["이후상관"], "s-", label="이후 상관")
ax.set_xscale("log"); ax.axhspan(0.03, 0.05, color="green", alpha=.15, label="쓸 만한 진짜 신호 IC 0.03~0.05"); ax.set_xlabel("시험한 가짜 신호 수(로그)"); ax.set_ylabel("상관"); ax.legend(); ax.set_title("많이 시험할수록 가짜 1등이 진짜보다 좋아 보인다")
fig.tight_layout(); fig.savefig(C / "3_시도수_vs_학습1등.png", dpi=150); plt.close(fig)

r2 = pd.read_csv(R / "3_보완2_실제지표20.csv"); s = np.sign(r2["학습상관"])
fig, ax = plt.subplots(figsize=(8, 6)); ax.scatter(r2["학습상관"].abs(), r2["이후상관"] * s)
for _, rr in r2.iterrows(): ax.annotate(rr["지표"], (abs(rr["학습상관"]), rr["이후상관"] * np.sign(rr["학습상관"])), fontsize=7)
ax.axhline(0, c="gray"); ax.set_xlabel("학습 상관 절댓값"); ax.set_ylabel("이후 상관(학습 부호로 맞춤)"); ax.set_title("그럴듯한 실제 지표 20개: 학습 1등이 이후 음수")
fig.tight_layout(); fig.savefig(C / "4_실제지표20_학습vs이후.png", dpi=150); plt.close(fig)

q = pd.read_csv(R / "4_보완3_기준별.csv")
fig, ax = plt.subplots(figsize=(9, 4.5)); cases = q["경우"].unique(); crit = q["기준"].unique(); w = 0.2
for i, c in enumerate(crit):
    v = [q[(q["경우"] == k) & (q["기준"] == c)]["통과비율"].iloc[0] for k in cases]
    ax.bar(np.arange(len(cases)) + (i - 1.5) * w, v, w, label=c)
ax.set_xticks(range(len(cases))); ax.set_xticklabels(cases); ax.set_ylabel("학습 1등이 기준을 통과한 비율"); ax.legend(); ax.set_title("기준별 통과율: 가짜만일 때는 오탐, 진짜가 섞이면 검출")
fig.tight_layout(); fig.savefig(C / "5_기준별_통과율.png", dpi=150); plt.close(fig)

w_ = pd.read_csv(R / "4_보완3_롤링_월수익.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(9, 4.5)); ((1 + w_).cumprod()).plot(ax=ax); ax.set_title("실제 지표 20개 중 매년 1등 다시 고르기 vs 코스피 보유(2016~2025)"); ax.set_ylabel("누적(시작 1)")
fig.tight_layout(); fig.savefig(C / "6_롤링재선정_누적.png", dpi=150); plt.close(fig)
print("차트 6장 저장")
