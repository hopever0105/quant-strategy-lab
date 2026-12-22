# -*- coding: utf-8 -*-
"""딥러닝 종합 정리 보고서용 다시 계산: 폴더마다 따로 낸 종목 순위 예측을 '같은 종목·같은 날·같은 매매 규칙·같은 비용'으로 다시 매매.
모델은 다시 학습하지 않는다(저장된 표본 밖 예측만 읽음). 새 후보를 고르지 않는다. 실매매 없음, KRX 요청 없음.
 python checks.py KR | US
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent; ST = H.parent
sys.path.insert(0, str(ST / "mlp_cross_section"))
import mx_lib as A  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
name = sys.argv[1]; mk = M.market(name); (H / "results").mkdir(exist_ok=True); (H / "work").mkdir(exist_ok=True)
KEY = ["d", "code", "ret", "rk", "t1"]
P = lambda f, c="p", s=1: pd.read_pickle(ST / f)[["d", "code", c]].rename(columns={c: "p"}).assign(p=lambda x: x["p"] * s).dropna()


def nw(x, k=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; e = x - x.mean(); n = len(x); v = e @ e / n
    for j in range(1, k + 1): v += 2 * (1 - j / (k + 1)) * (e[j:] @ e[:-j]) / n
    return x.mean(), x.mean() / np.sqrt(v / n)


def mlp():
    a, b = P(f"mlp_cross_section/work/pred_{name}_mkt_yd.pkl"), P(f"mlp_cross_section/work/pred_{name}_mkt_yd_s345.pkl").rename(columns={"p": "q"}); x = a.merge(b, on=["d", "code"]); x["p"] = (x["p"] + x["q"]) / 2; return x[["d", "code", "p"]]


W4 = "ml_tree_rank/work/"
S = {"그림을 읽는 CNN": ("딥러닝", 0, P(f"deep_learning_five/dl_candle_cnn/work/pred_r1_y21_{name}.pkl")), "지표를 읽는 CNN": ("딥러닝", 0, P(f"deep_learning_five/dl_indicator_grid/work/pred_base_{name}.pkl")), "LSTM 순위": ("딥러닝", 0, P(f"deep_learning_five/lstm_rank/work/pred_base_{name}.pkl")),
     "LSTM 변동성": ("딥러닝", 0, P(f"deep_learning_five/lstm_vol/work/pred_base_{name}.pkl", "pv", -1)), "신경망(MLP)": ("딥러닝", 0, P(f"mlp_cross_section/work/pred_{name}_base.pkl")), "신경망(MLP) + 시장 상태": ("딥러닝", 1, mlp()),
     "조건부 오토인코더 + 시장 상태": ("딥러닝", 1, A.ca_pred(name, "mkt600")[["d", "code", "p"]].dropna()),
     "LightGBM": ("머신러닝", 0, A.tree_pred(name, "reg_all")[["d", "code", "p"]].dropna()), "LightGBM + 시장 상태": ("머신러닝", 1, A.tree_mkt_avg(name)[["d", "code", "p"]].dropna()), "KNN": ("머신러닝", 0, P(f"ml_knn_svm/work/p1_{name}_knn1000.pkl")),
     "KNN + 시장 상태": ("머신러닝", 1, P(f"ml_knn_svm/work/p2_{name}_knn_mkt3.pkl")), "SVM": ("머신러닝", 0, P(f"ml_knn_svm/work/p1_{name}_svr_rbf.pkl")), "선형회귀": ("선형", 0, P(f"linear_vs_lightgbm/work/pred_{name}_ols.pkl")), "선형회귀 × 시장 상태": ("선형", 1, P(f"linear_vs_lightgbm/work/pred_{name}_lin_r2.pkl")),
     "로지스틱 (60일 요약 28개)": ("선형", 0, P(f"deep_learning_five/lstm_rank/work/pred_logitseq_{name}.pkl"))}
B = T.base_frame(mk); B = B[B["d"].isin(S["신경망(MLP)"][2]["d"].unique())]
b = B[KEY + ["vol60", "hi52", "r21", "mom12_1", "beta", "mkt_tr"]].copy(); r = lambda c: b.groupby("d")[c].rank(pct=True).fillna(.5)
lo = b["mkt_tr"] < 0
for k, v in {"60일 저변동": -r("vol60"), "52주 고점 근접": r("hi52"), "한 달 하락(반전)": -r("r21"), "저변동 + 반전": -r("vol60") - r("r21"), "시장 상태별 간단한 규칙": pd.Series(np.where(lo, (r("beta") + 1 - r("r21")) / 2, (r("hi52") + r("mom12_1") + 1 - r("beta")) / 3), b.index)}.items():
    S[k] = ("간단한 규칙", int("상태" in k), b[["d", "code"]].assign(p=v))
base = b[KEY]
for i, (k, (_, _, p)) in enumerate(S.items()):
    n0 = len(base); base = base.merge(p.rename(columns={"p": f"p{i}"}), on=["d", "code"]); print(f"{k:22s} {n0:,} → {len(base):,}", flush=True)
print("공통 표본", base["d"].nunique(), "달", base["d"].min(), base["d"].max(), "달 평균 종목", len(base) / base["d"].nunique())
EW = CB.ew_ret(mk, CB.month_points(base.assign(p=0.0))["d"].min())
mon = lambda x: (1 + x).groupby(x.index.to_period("M")).prod() - 1
Rr = mk["R"].astype("float64").fillna(0.0)
WE = {t: pd.Series(1 / len(g), index=g["code"].values) for t, g in base.groupby("d")}
E2 = E.backtest(Rr, mk["rf"], WE, cost=mk["cost"], end=mk["U"].index[-1])["ret"]; ew = mon(E2)
rows, X = [], {}
for i, (k, (kind, st, _)) in enumerate(S.items()):
    pr = base[KEY].assign(p=base[f"p{i}"]); met, res, W, _ = T.strat(mk, pr, E2, k, buffer=.3); x = (mon(res["ret"]) - ew).dropna(); X[k] = x
    ic = pr.groupby("d").apply(lambda g: g["p"].corr(g["ret"], method="spearman"), include_groups=False); a, t = nw(x); q = x.index.year
    o = {"시장": name, "모델": k, "종류": kind, "시장 상태": st, "IC": ic.mean(), "IC t": ic.mean() / ic.std() * np.sqrt(len(ic)), "연수익": met["연수익(CAGR)"], "낙폭": met["최대낙폭"], "샤프": met["샤프"], "회전율": met["연 회전율(편도)"], "초과 연": a * 12, "초과 t": t}
    for l, m in (("2005~2015", q < 2016), ("2016~", q > 2015)): a, t = nw(x[m]); o.update({f"{l} 초과": a * 12, f"{l} t": t})
    rows.append(o)
D, X = pd.DataFrame(rows), pd.DataFrame(X)
dm = base["ret"] - base.groupby("d")["ret"].transform("mean")
for i, k in enumerate(S):
    q = base.groupby("d")[f"p{i}"].rank(pct=True)
    for l, m in (("상위 10%", q > .9), ("하위 10%", q <= .1)): a, t = nw(dm[m].groupby(base["d"][m]).mean()); D.loc[i, [l + " 월", l + " t"]] = a, t
EN = {"LightGBM + 오토인코더": ["LightGBM + 시장 상태", "조건부 오토인코더 + 시장 상태"], "LightGBM + 신경망": ["LightGBM + 시장 상태", "신경망(MLP) + 시장 상태"], "세 모델": ["LightGBM + 시장 상태", "신경망(MLP) + 시장 상태", "조건부 오토인코더 + 시장 상태"], "네 모델 (KNN까지)": ["LightGBM + 시장 상태", "신경망(MLP) + 시장 상태", "조건부 오토인코더 + 시장 상태", "KNN + 시장 상태"]}
en = []
for k, c in {**{x: [x] for x in EN["네 모델 (KNN까지)"]}, **EN}.items():
    met, res, W, _ = T.strat(mk, base[KEY].assign(p=sum(base.groupby("d")[f"p{list(S).index(x)}"].rank(pct=True) for x in c)), E2, k, buffer=.3); x = (mon(res["ret"]) - ew).dropna(); a, t = nw(x); z = x[x.index.year > 2015]; a2, t2 = nw(z); v, w = nw((x - X["LightGBM + 시장 상태"]).dropna())
    en.append({"시장": name, "묶음": k, "연수익": met["연수익(CAGR)"], "낙폭": met["최대낙폭"], "샤프": met["샤프"], "초과 연": a * 12, "초과 t": t, "2016~ 초과": a2 * 12, "2016~ t": t2, "LightGBM과 차이": v * 12, "차이 t": w})
en = pd.DataFrame(en); en.to_csv(H / "results" / f"4_묶음_{name}.csv", index=False, encoding="utf-8-sig"); print(en.round(3).to_string()); print(D[["모델", "IC", "상위 10% 월", "상위 10% t", "하위 10% 월", "하위 10% t"]].round(4).to_string())
X[EN["네 모델 (KNN까지)"]].corr().to_csv(H / "results" / f"5_상관_{name}.csv", encoding="utf-8-sig")
import statsmodels.api as sm
for ref, cs in (("저변동·반전 뺀 뒤", ["60일 저변동", "한 달 하락(반전)"]), ("LightGBM+상태 뺀 뒤", ["LightGBM + 시장 상태"])):
    out = []
    for k in D["모델"]:
        if k in cs: out.append((np.nan, np.nan)); continue
        f = sm.OLS(X[k], sm.add_constant(X[cs]), missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": 5}); out.append((f.params["const"] * 12, f.tvalues["const"]))
    D[ref], D[ref + " t"] = zip(*out)
D["LightGBM+상태와 상관"] = [X[k].corr(X["LightGBM + 시장 상태"]) for k in D["모델"]]; D["저변동과 상관"] = [X[k].corr(X["60일 저변동"]) for k in D["모델"]]
D.to_csv(H / "results" / f"1_같은조건_{name}.csv", index=False, encoding="utf-8-sig"); X.to_pickle(H / "work" / f"excess_{name}.pkl")
g = {n: X[[k for k in X if S[k][1] == s and S[k][0] != "간단한 규칙"]].mean(axis=1) for n, s in (("시장 상태를 쓴 모델 평균", 1), ("쓰지 않은 모델 평균", 0))}
a, t = nw(g["시장 상태를 쓴 모델 평균"] - g["쓰지 않은 모델 평균"]); u = []
for n, x in {**g, "차이": g["시장 상태를 쓴 모델 평균"] - g["쓰지 않은 모델 평균"]}.items(): a, t = nw(x); u.append({"시장": name, "묶음": n, "초과 연": a * 12, "t": t})
for kd in ("딥러닝", "머신러닝", "선형", "간단한 규칙"): a, t = nw(X[[k for k in X if S[k][0] == kd]].mean(axis=1)); u.append({"시장": name, "묶음": kd + " 평균", "초과 연": a * 12, "t": t})
f = pd.DataFrame({"y": X.stack().groupby(level=1).mean()}); u.append({"시장": name, "묶음": "IC와 초과의 순위 상관", "초과 연": D["IC"].corr(D["초과 연"], method="spearman"), "t": np.nan})
pd.DataFrame(u).to_csv(H / "results" / f"2_묶음비교_{name}.csv", index=False, encoding="utf-8-sig")
e = E.metrics(E2, mk["rf"], bench=mk["bench"], name="동일가중"); i_ = E.metrics(mk["bench"].reindex(E2.index).fillna(0), mk["rf"], bench=mk["bench"], name="지수")
pd.DataFrame([{"시장": name, "이름": n, "연수익": z["연수익(CAGR)"], "낙폭": z["최대낙폭"], "샤프": z["샤프"], "달": base["d"].nunique(), "달 평균 종목": len(base) / base["d"].nunique(), "시작": base["d"].min(), "끝": base["d"].max()} for n, z in (("동일가중", e), ("지수", i_))]).to_csv(H / "results" / f"3_기준_{name}.csv", index=False, encoding="utf-8-sig")
print(D.drop(columns=["시장", "종류"]).round(3).to_string()); print(pd.DataFrame(u).round(3).to_string()); print(open(H / "results" / f"3_기준_{name}.csv", encoding="utf-8-sig").read())
