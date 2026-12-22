# -*- coding: utf-8 -*-
"""X-003 선형회귀 vs LightGBM 종목 선택·SHAP — 공통 코드

같은 주간 표본·같은 특징(LightGBM판 ml_tree_rank base_frame, feats_for)·같은 walk-forward(해마다 확장 창 재학습,
t1 < 검증 시작 − 5거래일)에서
  - 선형: 날짜별 횡단면 순위(−1~1)로 바꾼 특징 → 다음 21일 수익 순위(rk) 최소제곱(OLS) / 릿지
  - LightGBM: LightGBM판 reg_all 예측(tree_pred) 재사용
SHAP: LightGBM 자체 TreeSHAP(predict(pred_contrib=True)) — shap 패키지 없이 같은 값.
재사용: mlp_cross_section/mx_lib.py(M·E·CB·T·restrict·tree_pred·month_frame·pack·split_months)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "mlp_cross_section"))
import mx_lib as MX  # noqa: E402

M, E, CB, L, T = MX.M, MX.E, MX.CB, MX.L, MX.T
OUT = HERE / "results"
CHART = HERE / "charts"
WORK = HERE / "work"
month_frame, pack, split_months = MX.month_frame, MX.pack, MX.split_months
restrict, tree_pred, tree_mkt_avg = MX.restrict, MX.tree_pred, MX.tree_mkt_avg


def p(s):
    print(s, flush=True)


def rank_feats(df, feats):
    """날짜별 횡단면 백분위 → −1~1, 결측은 0(가운데)"""
    X = df.groupby("d")[feats].rank(pct=True)
    return (X * 2 - 1).fillna(0.0).values.astype("float64")


def wf_lin(df, feats, alpha=0.0, cidx=None, years=range(2005, 2027), start="2001-01-01", target="rk", keep=False, window=None):
    """선형 walk-forward. alpha=0 이면 OLS, >0 이면 릿지(절편 제외 벌점). 반환: (d, code, ret, rk, t1, p) [+ 해마다 계수]"""
    m0 = (df["d"] >= start).values
    db = df[m0].reset_index(drop=True)
    X = rank_feats(db, feats)
    X1 = np.column_stack([np.ones(len(X)), X])
    y = db[target].values.astype("float64") - 0.5
    pred = np.full(len(db), np.nan)
    coefs = {}
    for tr, te, yr in M.walk_forward(db["d"], db["t1"], years, embargo_days=5, cidx=cidx, window=window):
        A = X1[tr].T @ X1[tr]
        R = np.eye(A.shape[0]) * alpha * len(tr)
        R[0, 0] = 0.0
        b = np.linalg.solve(A + R, X1[tr].T @ y[tr])
        pred[te] = X1[te] @ b
        coefs[yr] = b
    out = db[["d", "code", "ret", "rk", "t1"]].copy()
    out["p"] = pred
    if keep:
        return out, pd.DataFrame(coefs, index=["절편"] + list(feats)).T
    return out


def wf_lin_X(df, X, cidx=None, years=range(2005, 2027), start="2001-01-01", target="rk", window=None):
    """미리 만든 특징 행렬 X(df 와 같은 행 순서)로 OLS walk-forward"""
    m0 = (df["d"] >= start).values
    db = df[m0].reset_index(drop=True)
    X1 = np.column_stack([np.ones(m0.sum()), np.asarray(X)[m0]])
    y = db[target].values.astype("float64") - 0.5
    pred = np.full(len(db), np.nan)
    for tr, te, yr in M.walk_forward(db["d"], db["t1"], years, embargo_days=5, cidx=cidx, window=window):
        b = np.linalg.lstsq(X1[tr], y[tr], rcond=None)[0]
        pred[te] = X1[te] @ b
    out = db[["d", "code", "ret", "rk", "t1"]].copy()
    out["p"] = pred
    return out
