# -*- coding: utf-8 -*-
"""1회차(기본): 한국·미국 OLS(순위 특징 → 21일 수익 순위) vs LightGBM판 LightGBM reg_all, 같은 월말 표본
월 리밸런싱 예측 상위 10% 동일가중 + 롱숏 + 월 IC, 비용 편도 한국 0.25%·미국 0.10%(tr_lib.strat), 비용 2배 같이.
SHAP: 2025년까지 학습한 LightGBM(LightGBM판 설정) 하나의 TreeSHAP 평균 |값| vs OLS 계수×특징 표준편차.
출력: results/1_전략.csv·1_IC연도별.csv·1_중요도.csv·1_OLS계수.csv, work/pred_*_ols.pkl
"""
import sys
import time

import numpy as np
import pandas as pd

import lv_lib as A

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
p = A.p
t0 = time.time()
ROWS, ICY, IMP, COEF = [], [], [], []


def row(mk, pr, ew, tag):
    met, _, _, _ = T.strat(mk, pr, ew, tag)
    met2, _, _, _ = T.strat(mk, pr, ew, tag, cost_mult=2.0)
    met["비용 2배 연"] = met2["연수익(CAGR)"]
    ROWS.append(met)
    _, _, ic = T.month_ic(pr)
    for y, v in ic.groupby(ic.index.year).mean().items():
        ICY.append({"시장": mk["name"], "모델": tag, "연도": y, "월 IC": v})
    p(f"{mk['name']} {tag:10s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
      f"EW대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 회전 {met['연 회전율(편도)']:.1f} "
      f"비용2배 {met['비용 2배 연']:.1%} 롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")


def shap_imp(mk, df, feats):
    import lightgbm as lgb
    d = df[(df["d"] >= "2001-01-01") & (df["t1"] < "2025-12-20")]
    X = d[feats].values.astype("float32")
    m = lgb.LGBMRegressor(**T.PRM).fit(X, d["rk"].values)
    te = df[df["d"] >= "2026-01-01"]
    if len(te) < 1000:
        te = d.sample(50000, random_state=0)
    sv = m.predict(te[feats].values.astype("float32"), pred_contrib=True)[:, :-1]
    return pd.Series(np.abs(sv).mean(0), index=feats)


if __name__ == "__main__":
    for name in ["KR", "US"]:
        mk = M.market(name)
        feats = T.feats_for(name)
        df = T.base_frame(mk)
        t1 = time.time()
        pr, cf = A.wf_lin(df, feats, alpha=0.0, cidx=mk["C"].index, keep=True)
        pd.to_pickle(pr, A.WORK / f"pred_{name}_ols.pkl")
        p(f"{name} OLS 학습·예측 {time.time() - t1:.0f}초, 표본 {pr['p'].notna().sum():,}")
        tree = A.restrict(A.tree_pred(name, "reg_all"), pr)
        ols = A.restrict(pr, tree)
        mm0 = CB.month_points(ols)
        ew = CB.ew_ret(mk, mm0["d"].min())
        row(mk, ols, ew, "OLS")
        row(mk, tree, ew, "LightGBM")
        mg = ols.merge(tree[["d", "code", "p"]].rename(columns={"p": "pt"}), on=["d", "code"])
        mg["p"] = mg.groupby("d")["p"].rank(pct=True) + mg.groupby("d")["pt"].rank(pct=True)
        row(mk, mg[["d", "code", "ret", "rk", "t1", "p"]], ew, "반반 섞기")
        ewm = E.metrics(ew, mk["rf"], bench=mk["bench"], name="동일가중")
        ROWS.append(dict(ewm, 시장=name, 설정="유니버스 동일가중"))
        p(f"{name} 동일가중 연 {ewm['연수익(CAGR)']:.1%} 샤프 {ewm['샤프']:.2f}")
        # 두 예측의 날짜별 순위 상관
        rc = mg.merge(ols[["d", "code", "p"]].rename(columns={"p": "po"}), on=["d", "code"])
        rcor = CB.month_points(rc).groupby("d").apply(lambda g: g["po"].rank().corr(g["pt"].rank())).mean()
        p(f"{name} OLS·LightGBM 월말 예측 순위 상관 평균 {rcor:.2f}")
        imp = shap_imp(mk, df, feats)
        sd = pd.Series(A.rank_feats(df.sample(200000, random_state=0), feats).std(0), index=feats)
        last = cf.iloc[-1][feats]
        for f in feats:
            IMP.append({"시장": name, "특징": f, "SHAP 평균|값|": imp[f], "OLS 계수(마지막 해)": last[f],
                        "OLS |계수×표준편차|": abs(last[f] * sd[f])})
        cf.insert(0, "시장", name)
        COEF.append(cf.reset_index().rename(columns={"index": "검증 해"}))
        top = imp.sort_values(ascending=False).head(5)
        p(f"{name} SHAP 상위5 " + ", ".join(f"{k} {v:.4f}" for k, v in top.items()))
        pd.DataFrame(ROWS).to_csv(A.OUT / "1_전략.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ICY).to_csv(A.OUT / "1_IC연도별.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(IMP).to_csv(A.OUT / "1_중요도.csv", index=False, encoding="utf-8-sig")
    pd.concat(COEF).to_csv(A.OUT / "1_OLS계수.csv", index=False, encoding="utf-8-sig")
    p(f"끝 {time.time() - t0:.0f}초")
