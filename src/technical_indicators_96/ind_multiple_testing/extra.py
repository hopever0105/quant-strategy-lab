# -*- coding: utf-8 -*-
"""3단계(명세에 없던 추가 확인): 남은 지표가 서로·기존 모멘텀과 같은 것인지, 방법의 오류율, 순위 시험의 보정"""
import re; src = open("analyze.py", encoding="utf-8").read().split("AUX = {")[0]; exec(src.replace("Path(__file__)", "Path('analyze.py')")); from collections import Counter
D = pd.read_csv(RES / "2_final_all.csv"); P = {k: pd.read_pickle(H / f"work/t_{k}.pkl") for k in IDS}
# (1) 남은 지표끼리의 상관, 기존 순위 대비
fp = {(k, nm): {a: monthly(b).loc["2001-02":"2026-09"] for a, b in pd.read_pickle(H.parent / FO[k][0] / f"work/final_{nm}.pkl").items()} for k in IDS for nm in MK}; REF = {k: json.load(open(H.parent / FO[k][0] / "results/3_summary_KR.json", encoding="utf-8"))["ref"] for k in IDS}
R = []
for nm in MK:
    d = np.column_stack([(fp[k, nm]["최종"] - fp[k, nm]["기존"]).fillna(0).values for k in IDS]); va = np.asarray(fp[IDS[0], nm]["최종"].index.astype(str) >= "2015-01"); M, Mv = multi(d, counts(len(d), 6)), multi(d[va], counts(int(va.sum()), 6)); p = np.array([1 - stats.norm.cdf(nw(d[va][:, j]).tvalues[0]) if d[va][:, j].std() > 1e-9 else 1. for j in range(len(IDS))]); q = bh(p)
    print(nm, "기존 순위 대비: White", M["rc"], "SPA", M["spa"], "RW 통과", int((M["rw"] < .05).sum()), "| 검증 SPA", Mv["spa"]["일치"], "BH 통과", int((q < .05).sum()), "보정 전", int((p < .05).sum()))
    for j, k in enumerate(IDS): R.append(dict(시장=nm, id=k, 폴더=FO[k][0], 견준순위=REF[k], 전체=d[:, j].mean() * 1200, 전체t=M["t"][j], 전체RW=M["rw"][j], 검증=d[va][:, j].mean() * 1200, 검증p=p[j], 검증BH=q[j]))
R = pd.DataFrame(R); R.to_csv(RES / "8_vs_existing.csv", index=False, encoding="utf-8-sig"); S = list(D[(D["시장"] == "KR") & (D["보정뒤"] == "일부 남음")]["id"]); print(R[(R["시장"] == "KR") & R["id"].isin(S + ["S-030", "S-064", "S-067", "S-102"])].round(3).to_string(index=False)); print(R.sort_values("전체t", ascending=False).head(6).round(3).to_string(index=False))
c = pd.DataFrame({FO[k][0]: fp[k, "KR"]["최종"] - fp[k, "KR"]["대조"] for k in S}); print("한국 남은 10개 초과수익 상관"); print(c.corr().round(2).to_string()); c.corr().to_csv(RES / "9_survivor_corr.csv", encoding="utf-8-sig"); print("평균 상관", c.corr().values[np.triu_indices(len(S), 1)].mean(), "최소", c.corr().values.min())
# 12-1 모멘텀(S-103)·52주 고점(S-104)·추세 순위 하나로 설명되는지: S-109 폴더의 비교용 12-1 모멘텀 시도를 요인으로
T9 = P["S-109"]["T"]; j = T9.index[T9["바꾼것"] == "(비교) 12-1 모멘텀"][0]; mom = (P["S-109"]["R"]["KR"][j] - P["S-109"]["G"]["KR"][j]).loc["2001-02":"2026-09"]; T4 = P["S-104"]["T"]; h = (P["S-104"]["R"]["KR"][0] - P["S-104"]["G"]["KR"][0]).loc["2001-02":"2026-09"]; print("요인:", T9.loc[j, "cfg"], "|", T4.loc[0, "cfg"])
B_ = []
for k in S:
    y = c[FO[k][0]]; X_ = np.column_stack([mom, h]); v = nw(y.values, X_); va = np.asarray(y.index.astype(str) >= "2015-01"); w = nw(y.values[va], X_[va]); B_.append(dict(id=k, 폴더=FO[k][0], 초과=y.mean() * 1200, 요인뺀초과=v.params[0] * 1200, t=v.tvalues[0], 모멘텀계수=v.params[1], 고점계수=v.params[2], R2=v.rsquared, 검증_요인뺀초과=w.params[0] * 1200, 검증t=w.tvalues[0]))
B_ = pd.DataFrame(B_); B_.to_csv(RES / "9_survivor_factor.csv", index=False, encoding="utf-8-sig"); print(B_.round(2).to_string(index=False))
# (2) 어떤 시도가 전체 시험을 통과했나
TT = pd.read_csv(RES / "2_trials_all.csv"); 
for s in ("KR_대조", "KR_동일"): z = TT[TT[s + "_RW"] < .05]; print(s, len(z), dict(Counter(z["폴더"])))
print("동일가중 대비 통과한 최종 판:", D[(D["동일_전체RW"] < .05)][["시장", "id", "폴더"]].values.tolist())
# (3) 깎은 샤프: 시도 샤프의 분산 대신 '능력이 0일 때의 분산(1/T)' 을 쓴 판
for nm in MK:
    n = pd.read_csv(RES / "3_multiple_tests.csv"); Ne = n[(n["시장"] == nm) & (n["비교"] == "신호 뺀 대조 대비") & n["묶음"].str.startswith("모든") & (n["블록"] == 6)]["유효시도수"].iloc[0]; q = [dsr((fp[k, nm]["최종"] - fp[k, nm]["대조"]).values, 1 / 308, Ne) for k in IDS]; D.loc[D["시장"] == nm, "대조_깎은확률_능력0분산"] = [x[2] for x in q]; D.loc[D["시장"] == nm, "대조_정보비율"] = [x[0] for x in q]; print(nm, "유효 시도", round(Ne), "기준 정보비율", round(q[0][1], 2), "0.95 넘는 것", [k for k, x in zip(IDS, q) if x[2] > .95])
D.to_csv(RES / "2_final_all.csv", index=False, encoding="utf-8-sig")
# (4) 방법 점검: 평균을 0으로 만든 실제 자료에서 가짜 표본을 뽑아 오류율(5%가 정상)
for nm in MK:
    d = np.concatenate([(P[k]["R"][nm] - P[k]["G"][nm]).loc["2001-02":"2026-09"].fillna(0).values for k in IDS], 1).astype(float); d = d[:, d.std(0) > 1e-9]; d -= d.mean(0); g = counts(len(d), 6, 200); e = []
    ix = np.empty((200, len(d)), int); T = len(d); ix[:, 0] = rng.integers(0, T, 200)
    for t in range(1, T): z = rng.random(200) < 1 / 6; ix[:, t] = np.where(z, rng.integers(0, T, 200), (ix[:, t - 1] + 1) % T)
    for i in range(200): M = multi(d[ix[i]], counts(T, 6, 800)); e.append((M["spa"]["일치"] < .05, (M["rw"] < .05).any(), M["rc"] < .05))
    print(nm, "능력 0인 가짜 자료 200벌의 오류율 SPA·RW·White", np.mean(e, 0))
# (5) 순위 시험(상위−하위, 통제 뒤 계수) 보정
L = []
for k in IDS:
    for nm in MK: t = pd.read_csv(H.parent / FO[k][0] / f"results/1_tests_{nm}.csv"); t = t[t["시험"].isin(["상위−하위", "통제 뒤 계수"])]; t.insert(0, "id", k); t.insert(1, "폴더", FO[k][0]); L.append(t)
L = pd.concat(L, ignore_index=True); L = L[["id", "폴더", "시장", "신호", "주기", "시험", "전체", "전체t", "학습", "학습t", "검증", "검증t"]].dropna(); L["중복"] = L.duplicated(["시장", "주기", "시험", "학습t", "검증t"]); L["검증p"] = 1 - stats.norm.cdf(np.sign(L["학습"]) * L["검증t"]); out = []
for (nm, s), g in L[~L["중복"]].groupby(["시장", "시험"]): b = bh(g["검증p"].values); L.loc[g.index, "검증BH"] = b; L.loc[g.index, "검증Bonf"] = np.minimum(g["검증p"] * len(g), 1); a = 2 * (1 - stats.norm.cdf(g["전체t"].abs())); L.loc[g.index, "전체Bonf"] = np.minimum(a * len(g), 1); L.loc[g.index, "전체BH"] = bh(a); out.append(dict(시장=nm, 시험=s, 시험수=len(g), 검증_보정전=int((g["검증p"] < .05).sum()), 검증_BH=int((b < .05).sum()), 검증_Bonf=int((g["검증p"] * len(g) < .05).sum()), 전체_BH=int((bh(a) < .05).sum()), 전체_Bonf=int((a * len(g) < .05).sum()), 학습검증_상관=stats.spearmanr(g["학습t"], g["검증t"])[0]))
key = ["시장", "주기", "시험", "학습t", "검증t"]; f = L[~L["중복"]].set_index(key)[["검증BH", "검증Bonf", "전체Bonf", "전체BH"]]; L = L.drop(columns=["검증BH", "검증Bonf", "전체Bonf", "전체BH"]).join(f, on=key); L.to_csv(RES / "10_rank_tests.csv", index=False, encoding="utf-8-sig"); O = pd.DataFrame(out); O.to_csv(RES / "10_rank_tests_summary.csv", index=False, encoding="utf-8-sig"); print(O.round(3).to_string(index=False)); print("검증 BH 통과:"); print(L[(L["검증BH"] < .05) & ~L["중복"]].sort_values(["시장", "시험", "검증BH"]).round(3).to_string(index=False)[:9000]); print("보조 5개"); z = L[L["폴더"].isin(["ind_dpo", "ind_er", "ind_emv", "ind_nvi", "ind_corr"])]; print(z[(z["전체t"].abs() > 2.5)].round(3).to_string(index=False)[:9000])
