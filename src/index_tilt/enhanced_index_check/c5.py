import re
src = open("c4.py", encoding="utf-8").read().split("hold = {}")[0].replace("R.append(ev(w, \"기본판\")[0]); ", ""); exec(src)
Z6 = comp(list(PT)); Z3 = comp(["37", "40", "57"]); ZR = {}; ZM = {}
def res(d, C): A = FS[d][C].rank(pct=True).fillna(.5) * 2 - 1; A["c"] = 1.; b = np.linalg.lstsq(A.values, Z[d].values, rcond=None)[0]; e = pd.Series(Z[d].values - A.values @ b, A.index).rank(); return (2 * e - 1) / len(e) - 1
for d in me: ZR[d] = res(d, list(FS[d])); ZM[d] = res(d, ["모멘텀"])
V = {"기본판": w, "6개 평균": weights(Z6), "2014년까지로 고름": weights(Z3), "요인 넷 뺀 점수": weights(ZR), "모멘텀만 뺀 점수": weights(ZM)}; R = []; Y = {}
for k, v in V.items():
    for c in (0., 1.): o, x = ev(v, f"{k} 비용 {c:.0f}배", cost=c); o["2016~20"] = nw(x["2016":"2020"])[0]; R.append(o); Y[k, c] = x
T_ = show(R, "7_precost.csv"); print(T_[["판", "2016~20"]].round(2).to_string(index=False))
n, _ = sim(w); n = n[S0:S1]; i, _ = sim(BW); i = i[S0:S1]; print("252일 기준 연수익", [round(((q.iloc[-1] / q.iloc[0]) ** (252 / (len(q) - 1)) - 1) * 100, 2) for q in (n, i)])
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11}); f, ax = plt.subplots(figsize=(10, 4.8)); y96 = pd.read_pickle(W / "c2.pkl"); y96 = [v for k, v in y96.items() if "저장 파일" in k][0]
for x, c, l in ((Y["기본판", 1.], "#0b3c6f", "기본판(37·51·57번 평균)"), (Y["2014년까지로 고름", 1.], "#d08a2e", "2014년까지 성과로 고른 셋"), (Y["6개 평균", 1.], "#3f9c8f", "고르지 않은 6개 평균"), (y96, "#9aa3ad", "저장된 예측 96개 평균"), (Y["요인 넷 뺀 점수", 1.], "#c0504d", "요인 넷을 뺀 점수")): s = x.cumsum() * 100; ax.plot(s.index.to_timestamp(), s, color=c, lw=2, label=f"{l} {s.iloc[-1]:+.0f}%p")
ax.axvline(pd.Timestamp("2015-01-01"), color="#666", lw=.9, ls="--"); ax.axhline(0, color="#444", lw=.8); ax.set_ylabel("지수 대비 월 초과의 누적(%p, 비용 뒤)"); ax.legend(frameon=False, loc="upper left"); [ax.spines[z].set_visible(False) for z in ("top", "right")]; f.tight_layout(); f.savefig(HERE / "charts/01_고르는_방법별.png", dpi=150)
