# -*- coding: utf-8 -*-
"""1-3 실험용 공통: 표본 합치기·walk-forward 예측·월 리밸런싱 백테스트·요인 회귀 (step2~4 가 씀, ml_cv.py 는 모듈 본체)"""
import importlib.util
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

import ml_cv as M

sys.path.insert(0, str(M.STRAT / "denoise_lab"))
import dn_lib as L   # noqa: E402

_sp = importlib.util.spec_from_file_location("dn_step5", M.STRAT / "denoise_lab" / "step5_decompose.py")
_m5 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_m5)
kr_factors, us_factors = _m5.kr_factors, _m5.us_factors

E = M.E
PRM = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.5, subsample_freq=1,
           colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=0, n_jobs=8)


def labeled(X, lb, fwd=None):
    df = X.merge(lb[["d", "code", "y", "ret", "t1"]], on=["d", "code"], how="inner")
    if fwd is not None:
        df = df.merge(fwd, on=["d", "code"], how="left")
    return df.dropna(subset=M.FEATS + ["y"]).sort_values(["d", "code"]).reset_index(drop=True)


def lgb_fit(Xtr, ytr, w=None, prm=None):
    return lgb.LGBMClassifier(**(prm or PRM)).fit(Xtr, ytr > 0, sample_weight=w)


def logit_fit(Xtr, ytr, w=None):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, max_iter=200).fit(Xtr - 0.5, ytr > 0, sample_weight=w)


def wf_predict(df, cidx, fit=lgb_fit, years=range(2005, 2027), window=None, weights=None, start="2001-01-01", keep_models=False):
    db = df[df["d"] >= start].reset_index(drop=True)
    Xb, yb = db[M.FEATS].values, db["y"].values
    wb = None if weights is None else weights[(df["d"] >= start).values]
    pred = np.full(len(db), np.nan)
    models = {}
    for tr, te, y in M.walk_forward(db["d"], db["t1"], years, embargo_days=5, cidx=cidx, window=window):
        m = fit(Xb[tr], yb[tr], None if wb is None else wb[tr])
        Xt = Xb[te] - 0.5 if fit is logit_fit else Xb[te]
        pred[te] = m.predict_proba(Xt)[:, 1]
        if keep_models:
            models[y] = m
    db["p"] = pred
    return (db, models) if keep_models else db


def month_points(db):
    db = db[db["p"].notna()].copy()
    db["m"] = db["d"].dt.to_period("M")
    last = db.groupby("m")["d"].transform("max")
    return db[db["d"] == last]


def weights_from(mm, score="p", q=0.1, buffer=None):
    """상위 q 동일가중. buffer=0.3 이면 보유 종목이 상위 30% 안에 있으면 계속 들고, 빈자리만 새 상위로 채움"""
    W, WS = {}, {}
    held = []
    for d, g in mm.groupby("d"):
        g = g.sort_values(score, ascending=False)
        n = max(int(len(g) * q), 5)
        if buffer is None:
            top = list(g["code"].iloc[:n])
        else:
            keep_zone = set(g["code"].iloc[: int(len(g) * buffer)])
            top = [c for c in held if c in keep_zone][:n]
            for c in g["code"]:
                if len(top) >= n:
                    break
                if c not in top:
                    top.append(c)
        held = top
        W[d] = pd.Series(1.0 / len(top), index=top)
        WS[d] = pd.Series(1.0 / n, index=g["code"].iloc[-n:].values)
    return W, WS


def ew_ret(mk, start):
    pp = L.dm_prep(mk, mk["C"].ffill())
    uni = {t: u for t, u in pp["uni"].items() if t >= start}
    Rr = mk["R"].astype("float64").fillna(0.0)
    return E.backtest(Rr, mk["rf"], {t: pd.Series(1.0 / len(u), index=u) for t, u in uni.items() if len(u)},
                      cost=mk["cost"], end=mk["U"].index[-1])["ret"]


def evaluate(mk, W, WS, ew, name, tag, cost_mult=1.0):
    Rr = mk["R"].astype("float64").fillna(0.0)
    end = mk["U"].index[-1]
    cost = mk["cost"] * cost_mult
    res = E.backtest(Rr, mk["rf"], W, cost=cost, end=end)
    resb = E.backtest(Rr, mk["rf"], WS, cost=cost, end=end)
    r = res["ret"]
    met = E.metrics(r, mk["rf"], bench=mk["bench"], turn=res["turn"], trades=res["trades"], name=tag)
    a, t = L.alpha_vs(r, ew, mk["rf"])
    ls = E.to_month(res["gross"]) - E.to_month(resb["gross"].reindex(res["gross"].index).fillna(0))
    mls, tls = E.nw_t(ls)
    met.update({"시장": name, "설정": tag, "비용배수": cost_mult, "동일가중 대비 알파": a, "동일가중 대비 t": t,
                "롱숏 월(비용 전)": mls, "롱숏 t": tls,
                "롱숏 연 비용 뒤": (mls - 2 * (res["turn"].mean() + resb["turn"].mean()) * cost) * 12})
    for seg, s0, s1 in [("앞", "2005-01-01", "2013-01-01"), ("뒤", "2013-01-01", "2027-01-01")]:
        rs = r[(r.index >= s0) & (r.index < s1)]
        es = ew.reindex(rs.index).fillna(0)
        met[f"{seg} 연수익"] = (1 + rs).prod() ** (252 / len(rs)) - 1
        met[f"{seg} 동일가중 대비 알파"], met[f"{seg} 동일가중 대비 t"] = L.alpha_vs(rs, es, mk["rf"])
    return met, res


def lowvol_factor(mk):
    """유니버스 안 60일 변동성 3분위(월말 형성): 낮은 − 높은, 다음 달 일간"""
    C = mk["C"].ffill()
    R = C.pct_change(fill_method=None)
    U = mk["U"].reindex(C.index).fillna(False)
    vol = mk["R"].astype("float64").rolling(60, min_periods=40).std()
    me = C.groupby(C.index.to_period("M")).tail(1).index
    out = pd.Series(np.nan, index=C.index)
    for a, b in zip(me[:-1], me[1:]):
        m = (U.index > a) & (U.index <= b)
        if not m.any():
            continue
        u = U.loc[m].iloc[0]
        cols = u[u].index
        s = vol.loc[a, cols].dropna()
        if len(s) < 30:
            continue
        days = R.index[m]
        lo = s[s <= s.quantile(1 / 3)].index
        hi = s[s >= s.quantile(2 / 3)].index
        out.loc[days] = R.loc[days, lo].mean(axis=1) - R.loc[days, hi].mean(axis=1)
    return out


def factors(mk):
    f, cols = (kr_factors(mk) if mk["name"] == "KR" else us_factors(mk))
    f["LVOL"] = lowvol_factor(mk).reindex(f.index)
    return f, cols + ["LVOL"]


def freg(r, f, cols, excess=True):
    import statsmodels.api as sm
    d = pd.concat([r.rename("r"), f], axis=1, join="inner").dropna()
    y = d["r"] - d["RF"] if excess else d["r"]
    m = sm.OLS(y, sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    row = {"알파(연)": m.params["const"] * 252, "알파t": m.tvalues["const"], "R2": m.rsquared, "표본": len(d)}
    for c in cols:
        row[c] = m.params[c]
        row[c + "_t"] = m.tvalues[c]
    return row
