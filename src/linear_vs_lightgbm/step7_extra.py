# -*- coding: utf-8 -*-
"""7단계(새 시도 아님, 판정 숫자 안 바꿈): 결과기록 ⑥·SHAP 마무리용 추가 계산과 차트
  1) 상위 5% 종목·월 기여: 최종 설정(한국 버퍼 20%, 미국 버퍼 없음) 보유 종목의 다음 달 수익 중
     상위 5%(종목·월)를 빼면 월평균 보유 수익이 얼마나 줄어드는지
  2) SHAP 안정성: 2010·2015·2020·2025년 말까지 학습한 LightGBM(LightGBM판 설정)의 다음 해 표본 TreeSHAP 평균 |값| 순위
  3) SHAP 의존도: 2025년 모델에서 ivol·mcap(한국)·liq20·beta(미국) 값 10분위별 평균 SHAP
  4) 차트: 누적 수익(최종 설정 vs 동일가중), 연도별 초과, SHAP vs 선형 중요도, SHAP 의존도
출력: results/7_상위기여.csv·7_SHAP안정성.csv·7_SHAP의존도.csv, charts/*.png
"""
import sys
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import lv_lib as A  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
M, E, CB, T = A.M, A.E, A.CB, A.T
p = A.p
t0 = time.time()
BUF = {"KR": 0.2, "US": None}
CUTS = [2010, 2015, 2020, 2025]
DEP = {"KR": ["ivol", "mcap", "liq20", "mom12_1"], "US": ["ivol", "beta", "liq20", "mom12_1"]}
TOP, STAB, DEPR = [], [], []
CUM = {}


def top_contrib(name, tag, pr, W):
    """보유 종목의 다음 21일 수익(ret)으로 상위 5% 종목·월 기여"""
    mm = CB.month_points(pr).set_index(["d", "code"])["ret"]
    rows = []
    for d, w in W.items():
        for c in w.index:
            if (d, c) in mm.index:
                rows.append((d, c, mm.loc[(d, c)]))
    h = pd.DataFrame(rows, columns=["d", "code", "ret"]).dropna()
    cut = h["ret"].quantile(0.95)
    allm = h.groupby("d")["ret"].mean().mean()
    exm = h[h["ret"] < cut].groupby("d")["ret"].mean().mean()
    top = h[h["ret"] >= cut]
    TOP.append(dict(시장=name, 설정=tag, 보유종목월=len(h), 상위5퍼센트_기준수익=cut, 월평균_전체=allm,
                    월평균_상위5퍼센트제외=exm, 상위5퍼센트_수익합비중=top["ret"].sum() / h["ret"].sum(),
                    상위5퍼센트_종목수=top["code"].nunique()))
    p(f"  {name} {tag}: 월평균 {allm:+.2%} → 상위5% 빼면 {exm:+.2%}, 수익합 비중 {top['ret'].sum() / h['ret'].sum():.0%}")


def shap_model(df, feats, cut):
    import lightgbm as lgb
    d = df[(df["d"] >= "2001-01-01") & (df["t1"] < f"{cut}-12-20")]
    m = lgb.LGBMRegressor(**T.PRM).fit(d[feats].values.astype("float32"), d["rk"].values)
    te = df[(df["d"] >= f"{cut + 1}-01-01") & (df["d"] < f"{cut + 2}-01-01")]
    if len(te) > 60000:
        te = te.sample(60000, random_state=0)
    sv = m.predict(te[feats].values.astype("float32"), pred_contrib=True)[:, :-1]
    return te, sv


if __name__ == "__main__":
    for name in ["KR", "US"]:
        mk = M.market(name)
        feats = T.feats_for(name)
        bf = BUF[name]
        lin = pd.read_pickle(A.WORK / f"pred_{name}_lin_r2.pkl")
        tree = A.restrict(A.tree_pred(name, "reg_all"), lin)
        lin = A.restrict(lin, tree)
        tm = A.restrict(A.restrict(A.tree_mkt_avg(name), tree), lin)
        ew = CB.ew_ret(mk, CB.month_points(lin)["d"].min())
        for tag, pr in [("선형 최종", lin), ("LightGBM 시장특징+시드3", tm)]:
            met, res, W, _ = T.strat(mk, pr, ew, tag, buffer=bf)
            CUM[(name, tag)] = res["ret"]
            top_contrib(name, tag, pr, W)
        CUM[(name, "동일가중")] = ew
        # SHAP 안정성·의존도
        df = T.base_frame(mk)
        for cut in CUTS:
            te, sv = shap_model(df, feats, cut)
            imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
            for r, (f, v) in enumerate(imp.items(), 1):
                STAB.append(dict(시장=name, 학습끝=cut, 특징=f, 순위=r, SHAP평균절대값=v))
            p(f"  {name} {cut} 모델 상위5: " + ", ".join(f"{k} {v:.4f}" for k, v in imp.head(5).items()))
            if cut == 2025:
                for f in DEP[name]:
                    j = feats.index(f)
                    x = te[f].values
                    ok = ~np.isnan(x)
                    q = pd.qcut(pd.Series(x[ok]).rank(method="first"), 10, labels=False) + 1
                    g = pd.DataFrame({"분위": q.values, "x": x[ok], "shap": sv[ok, j]}).groupby("분위").agg(
                        특징중앙값=("x", "median"), 평균SHAP=("shap", "mean"))
                    for k, rr in g.iterrows():
                        DEPR.append(dict(시장=name, 특징=f, 분위=int(k), 특징중앙값=rr["특징중앙값"], 평균SHAP=rr["평균SHAP"]))
        pd.DataFrame(TOP).to_csv(A.OUT / "7_상위기여.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(STAB).to_csv(A.OUT / "7_SHAP안정성.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(DEPR).to_csv(A.OUT / "7_SHAP의존도.csv", index=False, encoding="utf-8-sig")
        p(f"{name} 끝 {time.time() - t0:.0f}초")

    # ---- 차트 ----
    A.CHART.mkdir(exist_ok=True)
    nm = {"KR": "한국", "US": "미국"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for i, name in enumerate(["KR", "US"]):
        for tag in ["선형 최종", "LightGBM 시장특징+시드3", "동일가중"]:
            r = CUM[(name, tag)]
            r = r[r.index >= "2005-01-01"]
            ax[i].plot((1 + r).cumprod(), label=tag, lw=1.4 if tag != "동일가중" else 1.0)
        ax[i].axvline(pd.Timestamp("2019-01-01"), color="gray", ls="--", lw=0.8)
        ax[i].set_yscale("log")
        ax[i].set_title(f"{nm[name]} 누적 수익(로그, 점선 뒤 = 검증 구간)")
        ax[i].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(A.CHART / "1_누적수익.png", dpi=130)
    plt.close(fig)

    yr = pd.read_csv(A.OUT / "4_연도별.csv")
    yr["초과"] = yr["수익"] - yr["동일가중"]
    fig, ax = plt.subplots(2, 1, figsize=(12, 7))
    for i, name in enumerate(["KR", "US"]):
        pv = yr[(yr["시장"] == name) & (yr["설정"] != "선형+LightGBM 반반")].pivot(index="연도", columns="설정", values="초과")
        pv.plot.bar(ax=ax[i], width=0.8)
        ax[i].axhline(0, color="k", lw=0.6)
        ax[i].set_title(f"{nm[name]} 연도별 동일가중 대비 초과수익")
        ax[i].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax[i].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(A.CHART / "2_연도별초과.png", dpi=130)
    plt.close(fig)

    imp = pd.read_csv(A.OUT / "1_중요도.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for i, name in enumerate(["KR", "US"]):
        d = imp[imp["시장"] == name].set_index("특징")
        d = d[["SHAP 평균|값|", "OLS |계수×표준편차|"]]
        d = d / d.max()
        d.sort_values("SHAP 평균|값|").plot.barh(ax=ax[i])
        ax[i].set_title(f"{nm[name]} 특징 중요도(최댓값=1): LightGBM SHAP vs 선형 계수")
    fig.tight_layout()
    fig.savefig(A.CHART / "3_중요도비교.png", dpi=130)
    plt.close(fig)

    dep = pd.DataFrame(DEPR)
    fig, ax = plt.subplots(2, 4, figsize=(15, 7))
    for i, name in enumerate(["KR", "US"]):
        for j, f in enumerate(DEP[name]):
            d = dep[(dep["시장"] == name) & (dep["특징"] == f)]
            ax[i, j].plot(d["분위"], d["평균SHAP"], marker="o")
            ax[i, j].axhline(0, color="k", lw=0.6)
            ax[i, j].set_title(f"{nm[name]} {f}")
            ax[i, j].set_xlabel("특징 10분위(1=가장 낮음)")
    fig.suptitle("SHAP 의존도: 특징 분위별 평균 SHAP(2025년까지 학습, 2026 표본)")
    fig.tight_layout()
    fig.savefig(A.CHART / "4_SHAP의존도.png", dpi=130)
    plt.close(fig)

    st = pd.DataFrame(STAB)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for i, name in enumerate(["KR", "US"]):
        d = st[st["시장"] == name].pivot(index="특징", columns="학습끝", values="순위")
        d = d.loc[d.mean(1).sort_values().index[:8]]
        for f, row in d.iterrows():
            ax[i].plot(row.index, row.values, marker="o", label=f)
        ax[i].invert_yaxis()
        ax[i].set_title(f"{nm[name]} SHAP 순위 변화(상위 8개)")
        ax[i].set_xticks(CUTS)
        ax[i].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(A.CHART / "5_SHAP안정성.png", dpi=130)
    plt.close(fig)
    p(f"차트 5개 저장, 끝 {time.time() - t0:.0f}초")
