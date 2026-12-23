import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False}); D = pd.read_csv("results/2_final_all.csv"); f, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
for a, (m, k) in zip(ax, (("KR", "한국"), ("US", "미국"))):
    d = D[D["시장"] == m]; s = d["보정뒤_바로잡음"] != "안 남음"; a.axhline(0, c="#888", lw=.8); a.axvline(0, c="#888", lw=.8); a.scatter(d["대조_학습"], d["대조_검증"], s=18, c="#9aa5b1", label="지표 최종 판"); a.scatter(d[s]["대조_학습"], d[s]["대조_검증"], s=34, c="#c0392b", label="전체 시도 보정 통과")
    b = d[d["보조"]]; a.scatter(b["대조_학습"], b["대조_검증"], s=90, facecolors="none", edgecolors="#1f4e79", label="장부 '보조' 5개"); [a.annotate(x["id"], (x["대조_학습"], x["대조_검증"]), fontsize=8, xytext=(6, 5), textcoords="offset points") for _, x in b.iterrows()]; a.set(title=k, xlabel="학습 구간 초과수익(연 %p, 2001~2014)"); a.legend(fontsize=8, loc="lower right")
ax[0].set_ylabel("검증 구간 초과수익(연 %p, 2015~)"); f.suptitle("신호 뺀 대조보다 얼마나 나았나: 학습과 검증"); f.tight_layout(); f.savefig("charts/학습_검증.png", dpi=150)
for c in ("금리_깎은확률_폴더", "금리_깎은확률_전체", "대조_깎은확률_폴더", "대조_깎은확률_전체", "대조_깎은확률_능력0분산"): print(c, (D[c] > .95).groupby(D["시장"]).sum().to_dict())
print(D.groupby("시장")[["금리_기준샤프_전체", "대조_기준샤프_전체"]].first())
T = pd.read_csv("results/10_rank_tests.csv")
for f_, sg in (("ind_er", "12-1 모멘텀 + 1년 효율비"), ("ind_emv", "EMV − 같은 기간 수익"), ("ind_nvi", "NVI − PVI"), ("ind_corr", "상관 수준 낮음"), ("ind_dpo", "순환 바닥(−DPO)")): print(T[(T["폴더"] == f_) & (T["신호"] == sg)][["시장", "신호", "주기", "시험", "전체", "전체t", "검증", "검증t", "검증BH", "전체Bonf"]].round(3).to_string(index=False, header=False))
