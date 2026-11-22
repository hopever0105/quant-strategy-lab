# -*- coding: utf-8 -*-
"""6단계: 비지도 — 좋은 종목이 한 종류가 아닐 수 있다 → 좋은 종목끼리 군집으로 나눠 유형별 공통점
① 좋은 종목(보유 3·5년, 수익·샤프·마틴 상위 10%)의 산 시점 특징(연도 안 백분위)으로 KMeans, 군집 수 2~6 중 실루엣 최고
② 군집별 '특징 모양'(백분위 중앙값이 50에서 가장 먼 특징)과 업종·연도 분포
③ 유형 원형으로 고르기 (워크포워드): 학습 연도 좋은 종목으로 군집 중심을 구하고, 시험 연도 전 종목 중 중심에 가장 가까운 10%를 보유
   → 적중률(그 유형이 정말 좋은 종목이 되나)과 수익
④ 전 종목을 군집으로 나눈 뒤 군집별 좋은 종목 비율 (어떤 유형에서 좋은 종목이 많이 나오나)
출력: results/6_군집_모양.csv, 6_군집_업종.csv, 6_원형_검증.csv, 6_전종목군집_배율.csv
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import data as D
from step4_traits import nw_t
from step5_validate import prep, COST

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

LABS = ["수익|상위10%", "샤프|상위10%", "마틴|상위10%", "텐배거|상위10%"]


def num_cols(P):
    return [c for c in P.columns if not c.startswith("업종_")]


def fit_k(Z, ks=range(2, 7)):
    best = None
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
        s = silhouette_score(Z, km.labels_, sample_size=min(3000, len(Z)), random_state=0)
        if best is None or s > best[0]:
            best = (s, k, km)
    return best


def main():
    shape_rows, sec_rows, proto_rows, all_rows = [], [], [], []
    for H in [1, 3, 5]:
        df, P, kc = prep(H)
        cols = num_cols(P)
        # 과거 3년 지표·재무는 결측이 많은 해가 있어 결측은 50(보통)으로
        Z = P[cols].fillna(0.5).values - 0.5
        years = sorted(df["연도"].unique())
        for lab in LABS:
            y = df[lab].astype(bool).values
            s, k, km = fit_k(Z[y])
            lbl = km.labels_
            W = pd.DataFrame(Z[y] + 0.5, columns=cols) * 100
            W["군집"] = lbl
            for c_ in range(k):
                med = W[W["군집"] == c_][cols].median()
                dev = (med - 50).abs().sort_values(ascending=False).head(10)
                shape_rows.append({"보유": H, "라벨": lab, "군집수": k, "실루엣": s, "군집": c_ + 1,
                                   "종목수": int((lbl == c_).sum()),
                                   "특징모양(중앙 백분위)": ", ".join(f"{f} {med[f]:.0f}" for f in dev.index)})
                g = df[y].iloc[np.where(lbl == c_)[0]]
                sec = g["업종"].value_counts(normalize=True).head(3)
                sec_rows.append({"보유": H, "라벨": lab, "군집": c_ + 1,
                                 "상위업종": ", ".join(f"{a} {b * 100:.0f}%" for a, b in sec.items()),
                                 "매수연도 중앙": g["연도"].median(),
                                 "2015년 이후 비율%": (g["연도"] >= 2015).mean() * 100,
                                 "CAGR 중앙%": g["CAGR"].median() * 100})
            # ③ 원형 워크포워드
            for T in years:
                tr = [yy for yy in years if yy + H <= T]
                if len(tr) < 5:
                    continue
                itr = df["연도"].isin(tr).values & y
                if itr.sum() < 50:
                    continue
                kk = fit_k(Z[itr], ks=[k])[2]
                ite = (df["연도"] == T).values
                dist = kk.transform(Z[ite]).min(axis=1)
                g = df[ite].copy()
                sel = pd.Series(dist, index=g.index).rank(pct=True, method="first") <= 0.10
                cs = (g.loc[sel, "누적배수"] * (1 - COST)).mean() ** (1 / H) - 1
                ca = (g["누적배수"] * (1 - COST)).mean() ** (1 / H) - 1
                proto_rows.append({"보유": H, "라벨": lab, "연도": T, "적중률": g.loc[sel, lab].mean(),
                                   "기본비율": g[lab].mean(), "선택CAGR": cs, "전체CAGR": ca, "코스피CAGR": kc.get(T)})
        # ④ 전 종목 군집
        kmA = KMeans(n_clusters=8, n_init=10, random_state=0).fit(Z)
        A = df[["연도"] + LABS + ["나쁨_상장폐지", "나쁨_80%이상손실"]].copy()
        A["군집"] = kmA.labels_ + 1
        rate = A.groupby("군집")[LABS + ["나쁨_상장폐지", "나쁨_80%이상손실"]].mean() / A[LABS + ["나쁨_상장폐지", "나쁨_80%이상손실"]].mean()
        rate["종목비율%"] = A["군집"].value_counts(normalize=True).sort_index() * 100
        Wc = pd.DataFrame(Z + 0.5, columns=cols) * 100
        Wc["군집"] = A["군집"].values
        shapes = []
        for c_ in rate.index:
            med = Wc[Wc["군집"] == c_][cols].median()
            dev = (med - 50).abs().sort_values(ascending=False).head(8)
            shapes.append(", ".join(f"{f} {med[f]:.0f}" for f in dev.index))
        rate["특징모양"] = shapes
        # 연도 앞뒤 절반 배율
        for half, cond in [("앞(~2011)", A["연도"] <= 2011), ("뒤(2012~)", A["연도"] > 2011)]:
            sub = A[cond]
            rate[f"수익상위배율_{half}"] = sub.groupby("군집")["수익|상위10%"].mean() / sub["수익|상위10%"].mean()
        rate.insert(0, "보유", H)
        all_rows.append(rate.reset_index())
        print("보유", H, "완료", flush=True)
    pd.DataFrame(shape_rows).round(3).to_csv(D.OUT / "6_군집_모양.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sec_rows).round(2).to_csv(D.OUT / "6_군집_업종.csv", index=False, encoding="utf-8-sig")
    PR = pd.DataFrame(proto_rows)
    PR.round(4).to_csv(D.OUT / "6_원형_연도별.csv", index=False, encoding="utf-8-sig")
    out = []
    for (H, lab), g in PR.groupby(["보유", "라벨"]):
        ex = g["선택CAGR"] - g["전체CAGR"]
        out.append({"보유": H, "라벨": lab, "시험연도수": len(g), "적중배율": g["적중률"].mean() / g["기본비율"].mean(),
                    "적중t": nw_t((g["적중률"] - g["기본비율"]).values, H), "전체대비초과%p": ex.mean() * 100,
                    "전체대비t": nw_t(ex.values, H), "이긴연도": f"{int((ex > 0).sum())}/{len(g)}",
                    "코스피대비초과%p": (g["선택CAGR"] - g["코스피CAGR"]).mean() * 100})
    O = pd.DataFrame(out)
    O.round(3).to_csv(D.OUT / "6_원형_검증.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_rows).round(2).to_csv(D.OUT / "6_전종목군집_배율.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 200)
    print(pd.DataFrame(shape_rows).to_string(index=False))
    print(O.round(2).to_string(index=False))
    print(pd.concat(all_rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
