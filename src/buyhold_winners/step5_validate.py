# -*- coding: utf-8 -*-
"""5단계: 공통점으로 규칙을 만들어 안 쓴 기간에 시험 (워크포워드 + 블록 교차검증)

모형 3가지 (모두 학습 구간 정보만 사용)
  A 점수 규칙 : 학습 구간에서 좋은 종목의 평균 백분위가 50과 뚜렷이 다른 특징(|t|≥2, |차이|≥5점) 상위 6개 → 방향 맞춘 백분위 평균 = 점수
  B LightGBM  : 특징을 연도 안 백분위로 바꿔 학습, 예측 확률 = 점수 (SHAP 기여도 저장)
  C 결정나무  : 깊이 3, 잎 최소 200종목 → if-then 규칙
시험 방법
  워크포워드 : 시험 매수 연도 T마다, 결과가 T 이전에 확정된(매수 연도 + H ≤ T) 연도만으로 학습. 학습 연도 5개 이상부터.
  블록 교차검증: 매수 연도 3년씩 묶음. 시험 묶음과 보유 기간이 겹치는 학습 연도는 뺌(앞뒤 H년 비움 = 퍼징·엠바고).
평가 (시험 연도마다 점수 상위 10% 동일가중으로 사서 H년 보유)
  적중률 = 고른 종목 중 실제 좋은 종목 비율 (기본 비율과 비교, 배율)
  수익 = 고른 종목 H년 CAGR − 전 종목 동일가중 CAGR / − 코스피 CAGR, 이긴 연도 수, Newey-West t (시차 H)
  나쁨 라벨은 '피하기': 점수 상위 20%를 뺀 나머지 보유 vs 전체
출력: results/5_검증_요약.csv, 5_검증_연도별.csv, 5_SHAP.csv, 5_점수규칙_특징.csv, 5_결정나무_규칙.txt
"""
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.tree import DecisionTreeClassifier, export_text

import data as D
from step4_traits import nw_t

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

TARGETS = [f"{k}|상위10%" for k in ["샤프", "수익", "마틴", "오메가", "정보비율", "클레노우", "젠센알파", "R2", "텐배거",
                                   "1년구간승률", "트레이너", "월승률", "짧은물림"]] + \
          ["샤프|샤프≥0.5", "샤프|샤프≥1.0", "업종내수익|상위10%", "나쁨_상장폐지", "나쁨_80%이상손실", "나쁨_샤프<0"]
TOP = 0.10
AVOID = 0.20
COST = 0.003     # 왕복 0.3% (H년에 한 번)


def prep(H):
    L = pd.read_pickle(D.WORK / "labels_all.pkl")
    M = pd.read_pickle(D.WORK / "metrics_ext.pkl")
    X = pd.read_pickle(D.WORK / "features.pkl")
    K = pd.read_pickle(D.WORK / "kospi.pkl")
    df = L[L["보유"] == H].merge(X, on=["종목코드", "연도"], how="left", suffixes=("", "_x"))
    df = df.merge(M[M["보유"] == H][["종목코드", "연도", "CAGR", "누적배수"]], on=["종목코드", "연도"])
    feats = [c for c in X.columns if c not in ("종목코드", "연도", "업종")]
    P = df.groupby("연도")[feats].rank(pct=True)
    # 업종 더미는 넣지 않음: 상장폐지 종목은 업종이 비어 있어 생존 여부가 새어 나감
    kc = K[K["보유"] == H].set_index("연도")["CAGR"]
    return df, P, kc


def score_rule(Ptr, ytr, yrs, Pte, H, k=6):
    stats = []
    for f in Ptr.columns:
        if f.startswith("업종_"):
            continue
        d = pd.DataFrame({"p": Ptr[f] * 100, "y": ytr, "Y": yrs}).dropna()
        if d["y"].sum() < 30:
            continue
        yp = d[d["y"]].groupby("Y")["p"].mean() - 50
        t = nw_t(yp.values, H)
        stats.append((f, yp.mean(), t))
    S = pd.DataFrame(stats, columns=["특징", "차이", "t"]).dropna()
    S = S[(S["t"].abs() >= 2) & (S["차이"].abs() >= 5)]
    S = S.reindex(S["t"].abs().sort_values(ascending=False).index).head(k)
    if S.empty:
        return pd.Series(0.5, index=Pte.index), S
    sc = sum((Pte[f].fillna(0.5) if s > 0 else 1 - Pte[f].fillna(0.5)) for f, s in zip(S["특징"], S["차이"])) / len(S)
    return sc, S


def lgb_fit(Ptr, ytr):
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, n_jobs=4,
                           deterministic=True, force_row_wise=True, verbose=-1)
    m.fit(Ptr.values, ytr.astype(int).values)
    return m


def tree_fit(Ptr, ytr):
    t = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=0, class_weight="balanced")
    t.fit(Ptr.fillna(0.5).values, ytr.astype(int).values)
    return t


def evaluate(df, sc, test_years, lab, kc, avoid):
    rows = []
    for Y in test_years:
        g = df[df["연도"] == Y]
        s = sc.reindex(g.index)
        if avoid:
            sel = s.rank(pct=True) <= 1 - AVOID
        else:
            sel = s.rank(pct=True, method="first") > 1 - TOP
        y = g[lab].astype(bool)
        H = int(g["보유"].iloc[0])
        cag_sel = ((g.loc[sel, "누적배수"] * (1 - COST)).mean()) ** (1 / H) - 1
        cag_all = (g["누적배수"] * (1 - COST)).mean() ** (1 / H) - 1
        rows.append({"연도": Y, "선택수": int(sel.sum()), "적중률": y[sel].mean(), "기본비율": y.mean(),
                     "선택CAGR": cag_sel, "전체동일CAGR": cag_all, "코스피CAGR": kc.get(Y, np.nan)})
    return pd.DataFrame(rows)


def summarize(E, H, lab, model, scheme, avoid):
    if E.empty:
        return None
    ex_all = E["선택CAGR"] - E["전체동일CAGR"]
    ex_k = E["선택CAGR"] - E["코스피CAGR"]
    hit = E["적중률"] - E["기본비율"]
    return {"보유": H, "라벨": lab, "모형": model, "방법": scheme, "용도": "피하기" if avoid else "고르기",
            "시험연도수": len(E), "첫시험연도": int(E["연도"].min()),
            "적중률%": E["적중률"].mean() * 100, "기본비율%": E["기본비율"].mean() * 100,
            "적중배율": E["적중률"].mean() / E["기본비율"].mean() if E["기본비율"].mean() > 0 else np.nan,
            "적중t": nw_t(hit.values, H),
            "선택CAGR%": E["선택CAGR"].mean() * 100, "전체동일CAGR%": E["전체동일CAGR"].mean() * 100,
            "코스피CAGR%": E["코스피CAGR"].mean() * 100,
            "전체대비초과%p": ex_all.mean() * 100, "전체대비t": nw_t(ex_all.values, H),
            "전체대비이긴연도": f"{int((ex_all > 0).sum())}/{len(E)}",
            "코스피대비초과%p": ex_k.mean() * 100, "코스피대비t": nw_t(ex_k.dropna().values, H),
            "코스피대비이긴연도": f"{int((ex_k > 0).sum())}/{int(ex_k.notna().sum())}"}


def folds(years, H, scheme):
    years = sorted(years)
    if scheme == "워크포워드":
        for T in years:
            tr = [y for y in years if y + H <= T]
            if len(tr) >= 5:
                yield [T], tr
    else:
        y0 = years[0]
        blocks = {}
        for y in years:
            blocks.setdefault((y - y0) // 3, []).append(y)
        for b, te in blocks.items():
            lo, hi = min(te), max(te)
            tr = [y for y in years if (y + H < lo) or (y > hi + H)]
            if len(tr) >= 5:
                yield te, tr


def main():
    summ, yearly, shap_rows, rule_rows = [], [], [], []
    tree_txt = []
    for H in [1, 3, 5, 10]:
        df, P, kc = prep(H)
        years = sorted(df["연도"].unique())
        feat_cols = list(P.columns)
        for lab in TARGETS:
            if lab not in df.columns or df[lab].sum() < 100:
                continue
            avoid = lab.startswith("나쁨")
            y = df[lab].astype(bool)
            for scheme in (["워크포워드", "블록교차"] if H < 10 else ["워크포워드"]):
                scA, scB, scC = (pd.Series(np.nan, index=df.index) for _ in range(3))
                tests = []
                for te, tr in folds(years, H, scheme):
                    itr = df["연도"].isin(tr)
                    ite = df["연도"].isin(te)
                    if y[itr].sum() < 30:
                        continue
                    tests += te
                    sA, S = score_rule(P[itr], y[itr], df.loc[itr, "연도"], P[ite], H)
                    scA[ite] = sA
                    for _, r in S.iterrows():
                        rule_rows.append({"보유": H, "라벨": lab, "방법": scheme, "시험연도": te[0], **r.to_dict()})
                    mb = lgb_fit(P[itr], y[itr])
                    scB[ite] = mb.predict_proba(P[ite].values)[:, 1]
                    if scheme == "워크포워드":
                        contrib = mb.booster_.predict(P[ite].values, pred_contrib=True)[:, :-1]
                        pv = P[ite].values
                        for j, f in enumerate(feat_cols):
                            cj = contrib[:, j]
                            ok = ~np.isnan(pv[:, j])
                            dirn = np.corrcoef(pv[ok, j], cj[ok])[0, 1] if ok.sum() > 30 and cj[ok].std() > 0 else np.nan
                            shap_rows.append({"보유": H, "라벨": lab, "시험연도": te[0], "특징": f,
                                              "평균|기여|": np.abs(cj).mean(), "방향상관": dirn})
                    mc = tree_fit(P[itr], y[itr])
                    scC[ite] = mc.predict_proba(P[ite].fillna(0.5).values)[:, 1] + 1e-9 * P[ite].iloc[:, 0].fillna(0.5).values
                for nm, sc in [("A점수규칙", scA), ("B_LightGBM", scB), ("C결정나무", scC)]:
                    E = evaluate(df, sc, sorted(set(tests)), lab, kc, avoid)
                    s = summarize(E, H, lab, nm, scheme, avoid)
                    if s:
                        summ.append(s)
                        yearly.append(E.assign(보유=H, 라벨=lab, 모형=nm, 방법=scheme))
                print(H, lab, scheme, "시험", len(set(tests)), flush=True)
            # 설명용: 전체 연도로 결정나무 1개
            t = tree_fit(P, y)
            tree_txt.append(f"\n===== 보유 {H}년 · {lab} (전체 연도로 학습, 설명용) =====\n" +
                            export_text(t, feature_names=feat_cols, decimals=2, show_weights=True))
    S = pd.DataFrame(summ)
    ntest = len(S)
    S["다중검정기준t"] = norm.ppf(1 - 0.05 / (2 * ntest))
    S.round(3).to_csv(D.OUT / "5_검증_요약.csv", index=False, encoding="utf-8-sig")
    pd.concat(yearly).round(4).to_csv(D.OUT / "5_검증_연도별.csv", index=False, encoding="utf-8-sig")
    SH = pd.DataFrame(shap_rows).groupby(["보유", "라벨", "특징"]).agg(평균기여=("평균|기여|", "mean"),
                                                                    방향상관=("방향상관", "mean")).reset_index()
    SH.round(4).to_csv(D.OUT / "5_SHAP.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rule_rows).round(3).to_csv(D.OUT / "5_점수규칙_특징.csv", index=False, encoding="utf-8-sig")
    (D.OUT / "5_결정나무_규칙.txt").write_text("".join(tree_txt), encoding="utf-8")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 400)
    cols = ["보유", "라벨", "모형", "방법", "시험연도수", "적중배율", "적중t", "전체대비초과%p", "전체대비t", "전체대비이긴연도",
            "코스피대비초과%p", "코스피대비이긴연도"]
    print("검정 수", ntest, "보정 기준 t", round(S["다중검정기준t"].iloc[0], 2))
    print(S[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
