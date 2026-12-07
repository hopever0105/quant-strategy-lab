# -*- coding: utf-8 -*-
"""BRAIN ⑧ 트리앙상블(LightGBM) 다음 달 종목 수익 순위 예측 — 공통 코드 (1-4)

재사용
- ml_cv_label/ml_cv.py : 표본 날짜·가격 특징 10개·고정 기간 레이블(t1)·walk-forward(purge·embargo)·고유도 가중
- ml_cv_label/cv_bt.py : 월 리밸런싱 상위 10%(버퍼)·백테스트·동일가중 대비 알파·요인 회귀
- dual_momentum/data.py : 한국 거래대금(ohlc_panel.load() 경유)·월말 시가총액(MySQL 캐시), 미국 종가·거래량. KRX 요청 없음

추가 특징(그날 종가까지 아는 값, 날짜별 유니버스 안 백분위 순위)
- liq20  : 20일 평균 거래대금(로그) — 규모·유동성
- amtr   : 20일 평균 거래대금 / 120일 평균 — 관심 급증
- amihud : 20일 평균 |일간 수익| / 거래대금 — 비유동성
- beta   : 252일 시장(코스피·SPY) 베타
- ivol   : 60일 잔차 변동성(일간 수익 − 베타 × 시장)
- skew60 : 60일 일간 수익 왜도
- hi52   : 종가 / 252일 최고 종가(로그) — 52주 신고가 근접
- mcap   : (한국만) 직전 월말 시가총액
시장 특징(종목 공통, 순위 아님): mkt_tr = 지수/200일선 − 1, mkt_v60 = 지수 60일 변동성, mkt_r21 = 지수 21일 수익
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "ml_cv_label"))
import ml_cv as M      # noqa: E402
import cv_bt as CB     # noqa: E402

sys.path.insert(0, str(STRAT / "dual_momentum"))
import data as D       # noqa: E402

E = M.E
L = CB.L
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
CVW = STRAT / "ml_cv_label" / "work"

PRICE = list(M.FEATS)
EXTRA = ["liq20", "amtr", "amihud", "beta", "ivol", "skew60", "hi52"]
MKTF = ["mkt_tr", "mkt_v60", "mkt_r21"]


def feats_for(name, mkt=False):
    f = PRICE + EXTRA + (["mcap"] if name == "KR" else [])
    return f + (MKTF if mkt else [])


def amount(mk):
    """거래대금 날짜×종목(유니버스 열에 맞춤)"""
    if mk["name"] == "KR":
        amt = D.load_kr()["amt"]
    else:
        u = D.load_us()
        amt = (u["raw"] * u["vol"]).fillna(0.0)
    return amt.reindex(index=mk["C"].index, columns=mk["C"].columns).fillna(0.0).astype("float64")


def extra_features(mk, dates):
    fn = WORK / f"fe_W_{mk['name']}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    CF = mk["C"].ffill().astype("float64")
    R = mk["R"].astype("float64")
    U = mk["U"]
    amt = amount(mk)
    a20 = amt.rolling(20, min_periods=15).mean()
    a120 = amt.rolling(120, min_periods=80).mean()
    am = amt.where(amt > 0)
    b = mk["bench"].reindex(R.index).astype("float64")
    cov = R.rolling(252, min_periods=150).cov(b)
    var = b.rolling(252, min_periods=150).var()
    beta = cov.div(var, axis=0)
    resid = R - beta.mul(b, axis=0)
    f = {
        "liq20": np.log(a20.where(a20 > 0)),
        "amtr": a20 / a120.where(a120 > 0),
        "amihud": (R.abs() / am).rolling(20, min_periods=15).mean(),
        "beta": beta,
        "ivol": resid.rolling(60, min_periods=40).std(),
        "skew60": R.rolling(60, min_periods=40).skew(),
        "hi52": np.log(CF / CF.rolling(252, min_periods=200).max()),
    }
    dates = pd.DatetimeIndex([d for d in dates if d in U.index])
    um = U.loc[dates]
    out = []
    for k, v in f.items():
        x = v.reindex(dates).where(um).rank(axis=1, pct=True)
        out.append(x.stack().rename(k))
    if mk["name"] == "KR":
        me = D.month_ends(CF.index, "2000-01-01")
        mc = D.load_mcap_kr(me)
        # 표본일 d 에는 d 이전(같은 날 포함) 마지막 월말 시가총액
        mcd = mc.reindex(CF.index).ffill().reindex(dates).reindex(columns=U.columns)
        out.append(mcd.where(um).rank(axis=1, pct=True).stack().rename("mcap"))
    X = pd.concat(out, axis=1)
    X.index.names = ["d", "code"]
    X = X.reset_index()
    # 시장 특징
    ix = mk["idx"].astype("float64")
    mf = pd.DataFrame({"mkt_tr": ix / ix.rolling(200, min_periods=200).mean() - 1,
                       "mkt_v60": b.rolling(60, min_periods=40).std(),
                       "mkt_r21": ix / ix.shift(21) - 1}).reindex(dates)
    mf.index.name = "d"
    X = X.merge(mf.reset_index(), on="d", how="left")
    pd.to_pickle(X, fn)
    return X


def base_frame(mk):
    """주간 표본 × (가격 10 + 추가 특징) × 고정 기간 21일 레이블(ret, t1). 1-3 캐시(fx_W) 재사용"""
    name = mk["name"]
    fn = WORK / f"df_W_{name}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    ev = M.event_dates(mk, "W")
    X = M.price_features(mk, ev)
    Xe = extra_features(mk, ev)
    fx = pd.read_pickle(CVW / f"fx_W_{name}.pkl")
    tb = pd.read_pickle(CVW / f"tb_W_{name}.pkl")[["d", "code", "y"]].rename(columns={"y": "y_tb"})
    df = X.merge(Xe, on=["d", "code"], how="left").merge(fx, on=["d", "code"], how="inner").merge(tb, on=["d", "code"], how="left")
    df = df.dropna(subset=PRICE + ["ret"]).sort_values(["d", "code"]).reset_index(drop=True)
    df["rk"] = df.groupby("d")["ret"].rank(pct=True)                      # 다음 21일 수익 날짜별 순위(0~1)
    df["dec"] = np.minimum((df["rk"] * 10).astype(int), 9)               # 10분위(0~9) — 순위 학습 관련도
    pd.to_pickle(df, fn)
    return df


# ---------------------------------------------------------------- 모델
PRM = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.5, subsample_freq=1,
           colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=0, n_jobs=8)


def wf(df, feats, kind, cidx, years=range(2005, 2027), start="2001-01-01", prm=None, weights=None, window=None,
       target="rk", keep=False):
    """walk-forward(해마다 재학습, 확장 창, t1 < 검증 시작 − 5거래일). kind: reg(순위 회귀) / rank(lambdarank 10분위) / clf(트리플 배리어 분류)
    반환: 표본 DataFrame(d, code, ret, rk, p) [+ 해마다 모델]"""
    import lightgbm as lgb
    prm = dict(PRM, **(prm or {}))
    m0 = (df["d"] >= start).values
    db = df[m0].reset_index(drop=True)
    w = None if weights is None else np.asarray(weights)[m0]
    Xb = db[feats].values.astype("float32")
    pred = np.full(len(db), np.nan)
    models = {}
    for tr, te, y in M.walk_forward(db["d"], db["t1"], years, embargo_days=5, cidx=cidx, window=window):
        if kind == "reg":
            m = lgb.LGBMRegressor(**prm).fit(Xb[tr], db[target].values[tr], sample_weight=None if w is None else w[tr])
            pred[te] = m.predict(Xb[te])
        elif kind == "rank":
            trs = tr[np.argsort(db["d"].values[tr], kind="stable")]
            grp = db["d"].values[trs]
            _, cnt = np.unique(grp, return_counts=True)
            p2 = dict(prm)
            p2.update(objective="lambdarank", label_gain=list(range(10)), lambdarank_truncation_level=60)
            m = lgb.LGBMRanker(**p2).fit(Xb[trs], db["dec"].values[trs], group=cnt)
            pred[te] = m.predict(Xb[te])
        elif kind == "clf":
            ok = tr[np.isfinite(db["y_tb"].values[tr])]
            m = lgb.LGBMClassifier(**prm).fit(Xb[ok], db["y_tb"].values[ok] > 0, sample_weight=None if w is None else w[ok])
            pred[te] = m.predict_proba(Xb[te])[:, 1]
        if keep:
            models[y] = m
    out = db[["d", "code", "ret", "rk", "t1"]].copy()
    out["p"] = pred
    return (out, models) if keep else out


def month_ic(pr):
    """월 리밸런싱 표본일의 날짜별 스피어만 순위 상관(예측 vs 다음 21일 수익)"""
    mm = CB.month_points(pr)
    ic = mm.groupby("d").apply(lambda g: g["p"].rank().corr(g["ret"].rank()) if len(g) > 20 else np.nan).dropna()
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic)), ic


def strat(mk, pr, ew, tag, q=0.1, buffer=None, cost_mult=1.0):
    mm = CB.month_points(pr)
    W, WS = CB.weights_from(mm, q=q, buffer=buffer)
    met, res = CB.evaluate(mk, W, WS, ew, mk["name"], tag, cost_mult=cost_mult)
    ic, ict, _ = month_ic(pr)
    met.update({"월 IC": ic, "월 IC t": ict})
    return met, res, W, WS


def cand13(name):
    """1-3 한국·미국 후보(트리플 배리어 + 고유도 가중, 시드 0·1·2 예측 평균) 예측"""
    fs = [CVW / f"pred2_{name}_tb_w.pkl", CVW / f"pred3_{name}_tbw_s1.pkl", CVW / f"pred3_{name}_tbw_s2.pkl"]
    out = None
    for i, f in enumerate(fs):
        x = pd.read_pickle(f)[["d", "code", "p", "ret", "t1"]].rename(columns={"p": f"p{i}"})
        out = x if out is None else out.merge(x[["d", "code", f"p{i}"]], on=["d", "code"], how="inner")
    out["p"] = out[["p0", "p1", "p2"]].mean(axis=1)
    return out[["d", "code", "ret", "t1", "p"]]
