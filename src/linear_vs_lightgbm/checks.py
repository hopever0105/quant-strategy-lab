# -*- coding: utf-8 -*-
"""보고서 전 추가 점검(선형 vs LightGBM). 새 후보를 고르지 않고 '트리가 왜 나은가'만 가른다. 실매매 없음, KRX 요청 없음.
 A <시장>  선형을 단계별로 늘려 LightGBM 까지의 거리를 나눠 봄(고유변동성 꼬리 더미, 10분위 더미, 국면 교차, 특징끼리 교차) + 교차를 막은 트리
 B <시장>  두 모델을 같은 달끼리 짝지어 비교, 국면·앞뒤·연도, 특정 해 빼기
 C <시장>  회전율을 맞춘 무작위 100개
 F         거래대금·시가총액 구간별(한국)
 I <시장>  고른 종목 가운데 고유변동성이 큰 종목의 비중
 G <시장>  크게 오른 종목을 전략과 후보 전체에서 똑같이 지워 보기
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
import pandas as pd

import lv_lib as A
from step4_r3 import BUF

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
A.OUT.mkdir(exist_ok=True)
job, name = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "KR")
mk = M.market(name); bf = BUF[name]
KEY = ["d", "code", "ret", "rk", "t1"]
lin = pd.read_pickle(A.WORK / f"pred_{name}_lin_r2.pkl")
tree = A.restrict(A.tree_pred(name, "reg_all"), lin)
lin = A.restrict(lin, tree)
tm = A.restrict(A.restrict(A.tree_mkt_avg(name), tree), lin)
EW = CB.ew_ret(mk, CB.month_points(lin)["d"].min())


def sv(d, f):
    d.to_csv(A.OUT / f, index=False, encoding="utf-8-sig"); print("\n" + f + "\n" + d.round(4).to_string(), flush=True)


def nw(x, k=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    e = x - x.mean(); n = len(x); v = e @ e / n
    for j in range(1, k + 1):
        v += 2 * (1 - j / (k + 1)) * (e[j:] @ e[:-j]) / n
    return x.mean(), x.mean() / np.sqrt(v / n)


mon = lambda r: (1 + r).groupby(r.index.to_period("M")).prod() - 1


def go(pr, ew=None):
    met, res, W, _ = T.strat(mk, pr, EW if ew is None else ew, "x", buffer=bf)
    return met, res["ret"], W


def row(lab, met, r, base=None):
    rf = mk["rf"].reindex(r.index).fillna(0); x = r - rf; s = lambda m: x[m].mean() / x[m].std() * np.sqrt(252)
    a, t = nw(mon(r) - mon(EW.reindex(r.index).fillna(0)))
    o = {"시장": name, "모델": lab, "연수익": met["연수익(CAGR)"], "낙폭": met["최대낙폭"], "샤프": met["샤프"], "학습샤프": s((r.index >= "2005") & (r.index < "2019")), "검증샤프": s(r.index >= "2019"), "회전율": met["연 회전율(편도)"],
         "알파": met["동일가중 대비 알파"], "알파 t": met["동일가중 대비 t"], "초과 연": a * 12, "초과 t": t, "IC": met["월 IC"]}
    if base is not None:
        d, u = nw((mon(base) - mon(r)).dropna()); o.update({"LightGBM - 이 모델 연": d * 12, "차이 t": u})
    return o


def wf_ls(db, X, cidx):
    """해마다 다시 푸는 최소제곱(더미가 겹쳐 아주 작은 릿지). X 는 float32, 절편 포함"""
    y = (db["rk"].values - .5).astype("float32"); p = np.full(len(db), np.nan)
    for tr, te, yr in M.walk_forward(db["d"], db["t1"], range(2005, 2027), embargo_days=5, cidx=cidx):
        G = np.zeros((X.shape[1],) * 2); g = np.zeros(X.shape[1])
        for k in np.array_split(tr, max(1, len(tr) // 100000)):
            x = X[k]; G += (x.T @ x).astype("float64"); g += (x.T @ y[k]).astype("float64")
        p[te] = X[te] @ np.linalg.solve(G + np.eye(len(G)) * 1e-4 * len(tr), g)
    return A.restrict(db[KEY].assign(p=p), tree)


if job == "A":
    feats = T.feats_for(name); cidx = mk["C"].index
    df = T.base_frame(mk).copy(); db = df[df["d"] >= "2001-01-01"].reset_index(drop=True); del df
    lv = (1 + CB.ew_ret(mk, pd.Timestamp("2000-01-01"))).cumprod()
    s = ((lv > lv.rolling(200, min_periods=150).mean()).astype(float) * 2 - 1).reindex(pd.to_datetime(db["d"])).fillna(0).values.astype("float32")[:, None]
    X = A.rank_feats(db, feats).astype("float32"); one = np.ones((len(X), 1), "float32")
    iv = X[:, [feats.index("ivol")]]; top = (iv > .8).astype("float32")
    q = np.clip(((X + 1) * 5).astype(int), 0, 9)
    D = np.concatenate([(q == j).astype("float32") for j in range(1, 10)], axis=1)
    ii = [(i, j) for i in range(len(feats)) for j in range(i + 1, len(feats))]
    reg = lambda Z: np.concatenate([one, Z, s, Z * s], axis=1)
    met, rt, _ = go(tm); rows = [row("LightGBM 최종", met, rt)]

    def add(lab, pr):
        met, r, _ = go(pr); rows.append(row(lab, met, r, rt)); print(lab, round(met["샤프"], 3), round(met["동일가중 대비 t"], 2), flush=True)

    add("선형", wf_ls(db, np.concatenate([one, X], 1), cidx))
    add("선형 + 고유변동성 꼬리", wf_ls(db, np.concatenate([one, X, top], 1), cidx))
    add("선형 + 10분위 더미", wf_ls(db, np.concatenate([one, D], 1), cidx))
    add("선형 × 국면 (선형 최종)", lin)
    add("선형 × 국면 + 고유변동성 꼬리", wf_ls(db, reg(np.concatenate([X, top], 1)), cidx))
    z = lin.merge(db[["d", "code"]].assign(v=iv[:, 0]), on=["d", "code"], how="left")
    z["p"] = np.where(z["v"] > .8, z["p"] - 10, z["p"]); add("선형 최종에서 고유변동성 상위 10% 빼기", z[KEY + ["p"]])
    add("10분위 더미 × 국면", wf_ls(db, reg(D), cidx))
    Z = np.concatenate([X] + [X[:, [i]] * X[:, [j]] for i, j in ii], axis=1)
    add("선형 + 특징끼리 곱", wf_ls(db, np.concatenate([one, Z], 1), cidx))
    add("선형 + 특징끼리 곱, 국면", wf_ls(db, reg(Z), cidx)); del Z, D
    add("트리, 교차 없음", A.restrict(T.wf(db, feats, "reg", cidx, prm=dict(num_leaves=2, learning_rate=.1)), tree))
    add("트리 (국면 정보 없음)", tree)
    sv(pd.DataFrame(rows), f"8_A_단계별_{name}.csv")

if job == "B":
    R = {k: go(v)[1] for k, v in (("선형", lin), ("LightGBM", tm))}
    d = pd.DataFrame({k: mon(r) for k, r in R.items()}); d["동일가중"] = mon(EW.reindex(R["선형"].index).fillna(0)); d["지수"] = mon(mk["bench"].reindex(R["선형"].index).fillna(0))
    d = d["2005":]; y = d.index.year; bm = d["지수"]
    g = {"전체": y > 0, "2005~2010": y < 2011, "2011~2015": (y > 2010) & (y < 2016), "2016~2020": (y > 2015) & (y < 2021), "2021~2026": y > 2020, "2009 제외": y != 2009, "2020 제외": y != 2020, "2005~2009 제외": y > 2009, "지수가 오른 달": bm > 0, "지수가 내린 달": bm <= 0}
    rows = []
    for k, m in g.items():
        o = {"시장": name, "구간": k, "달 수": int(np.sum(m))}
        for c, v in (("선형 초과", d["선형"] - d["동일가중"]), ("LightGBM 초과", d["LightGBM"] - d["동일가중"]), ("LightGBM - 선형", d["LightGBM"] - d["선형"])):
            a, t = nw(v[m]); o.update({c + " 연": a * 12, c + " t": t})
        rows.append(o)
    sv(pd.DataFrame(rows), f"8_B_짝비교_{name}.csv")
    pd.DataFrame({**R, "동일가중": EW.reindex(R["선형"].index), "지수": mk["bench"].reindex(R["선형"].index)}).to_pickle(A.WORK / f"chk_daily_{name}.pkl")

if job == "C":
    n, rho = int(sys.argv[3]), float(sys.argv[4])
    dl = sorted(lin["d"].unique()); codes = lin["code"].unique(); rng = np.random.default_rng(11)
    idx = lin["d"].map({d: i for i, d in enumerate(dl)}).values, lin["code"].map({c: i for i, c in enumerate(codes)}).values; rows = []
    for i in range(n):
        z = np.empty((len(dl), len(codes)), "float32"); z[0] = rng.standard_normal(len(codes))
        for j in range(1, len(dl)): z[j] = rho * z[j - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(codes))
        met, r, _ = go(lin[KEY].assign(p=z[idx])); rows.append({"시장": name, "번호": i, "연수익": met["연수익(CAGR)"], "샤프": met["샤프"], "알파": met["동일가중 대비 알파"], "t": met["동일가중 대비 t"], "회전율": met["연 회전율(편도)"]})
        if i == 2: print(name, "회전율", [round(x["회전율"], 2) for x in rows], flush=True)
    d = pd.DataFrame(rows)
    if n > 9: d.to_csv(A.OUT / f"8_C_무작위_{name}.csv", index=False, encoding="utf-8-sig")
    print(d.describe(percentiles=[.05, .95]).round(3).to_string())

if job == "F":
    b = T.base_frame(mk)[["d", "code", "liq20", "mcap"]]; Rr = mk["R"].astype("float64").fillna(0.0); rows = []
    for lab, pr in (("선형", lin), ("LightGBM", tm)):
        x = pr.merge(b, on=["d", "code"], how="left")
        for c, nm in (("liq20", "거래대금"), ("mcap", "시가총액")):
            q = x.groupby("d")[c].rank(pct=True)
            for l2, m in (("큰 절반", q > .5), ("작은 절반", q <= .5)):
                s = x[m]; W = {t: pd.Series(1 / len(g), index=g["code"].values) for t, g in s.groupby("d")}
                e2 = E.backtest(Rr, mk["rf"], W, cost=mk["cost"], end=mk["U"].index[-1])["ret"]
                met, r, _ = go(s[KEY + ["p"]], ew=e2); a, t = nw(mon(r) - mon(e2.reindex(r.index).fillna(0)))
                rows.append({"모델": lab, "구간": f"{nm} {l2}", "연수익": met["연수익(CAGR)"], "낙폭": met["최대낙폭"], "초과 연": a * 12, "초과 t": t})
    sv(pd.DataFrame(rows), "8_F_크기별.csv")

if job == "G":
    rows = []
    for lab, pr in (("선형", lin), ("LightGBM", tm)):
        mm = CB.month_points(pr); W, _ = CB.weights_from(mm, q=.1, buffer=bf); h = pd.concat([pd.DataFrame({"d": d, "code": w.index}) for d, w in W.items()]).assign(h=1)
        x = mm.merge(h, on=["d", "code"], how="left"); x = x[x["d"].isin(W.keys())]
        for cut in (99, .5, .25):
            y = x[x["ret"] < cut]; a, t = nw((y[y["h"] == 1].groupby("d")["ret"].mean() - y.groupby("d")["ret"].mean()).dropna())
            rows.append({"시장": name, "모델": lab, "지운 기준": cut, "보유 종목 중 지운 비율": 1 - (y["h"] == 1).sum() / (x["h"] == 1).sum(), "후보 중 지운 비율": 1 - len(y) / len(x), "초과 연(비용 전)": a * 12, "t": t})
    sv(pd.DataFrame(rows), f"8_G_큰상승제외_{name}.csv")

if job == "I":
    b = T.base_frame(mk)[["d", "code", "ivol"]]; b["q"] = b.groupby("d")["ivol"].rank(pct=True); rows = []
    for lab, pr in (("선형", lin), ("LightGBM", tm)):
        W, _ = CB.weights_from(CB.month_points(pr), q=.1, buffer=bf)
        h = pd.concat([pd.DataFrame({"d": d, "code": w.index}) for d, w in W.items()]).merge(b, on=["d", "code"], how="left")
        rows.append({"시장": name, "모델": lab, "고유변동성 상위 10% 비중": (h["q"] > .9).mean(), "상위 20% 비중": (h["q"] > .8).mean(), "평균 순위": h["q"].mean()})
    sv(pd.DataFrame(rows), f"8_I_고유변동성비중_{name}.csv")
