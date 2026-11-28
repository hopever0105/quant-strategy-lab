# -*- coding: utf-8 -*-
"""이익 가속도 전략 — 2) 신호. 월말마다 '그때 공시된' 분기 실적만으로 계산.

분기 지표(종목별 연속 분기):
  op_ttm, sales_ttm  : 최근 4분기 합 (분기 간격 70~110일이 4번 이어질 때만)
  g     = (op_ttm − 1년 전 op_ttm) ÷ 1년 전 sales_ttm        이익 증가 폭(매출 대비)
  acc   = g − 직전 분기 g                                    가속도
  acc2  = g − 2분기 전 g                                     (변형)
  gp    = op_ttm ÷ 1년 전 op_ttm − 1  (둘 다 흑자일 때)       % 증가율(변형)
  accp  = gp − 직전 분기 gp
  cyc   = 그 분기까지 분기 영업이익률 표준편차(최근 16, 최소 8분기)
월 패널: 월말 t에 avail ≤ t 인 가장 최근 분기(분기말이 t−200일 이후) 값을 붙인다. lag_m 개월 늦추기 지원.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def quarter_metrics(Q):
    out = []
    for code, g in Q.groupby("code", sort=False):
        g = g.sort_values("qend").drop_duplicates("qend").reset_index(drop=True)
        if len(g) < 9:
            continue
        gap = g["qend"].diff().dt.days
        ok = gap.between(70, 110)
        run = ok.rolling(3).sum() == 3          # 이 분기 포함 4분기 연속
        g["op_ttm"] = g["op"].rolling(4).sum().where(run)
        g["sales_ttm"] = g["sales"].rolling(4).sum().where(run)
        # 1년 전(4분기 전)이 실제로 350~380일 전인지
        yr = (g["qend"] - g["qend"].shift(4)).dt.days.between(350, 380)
        op0, s0 = g["op_ttm"].shift(4), g["sales_ttm"].shift(4)
        g["g"] = ((g["op_ttm"] - op0) / s0).where(yr & (s0 > 0))
        g["acc"] = g["g"] - g["g"].shift(1)
        g["acc2"] = g["g"] - g["g"].shift(2)
        g["gp"] = (g["op_ttm"] / op0 - 1).where(yr & (op0 > 0) & (g["op_ttm"] > 0))
        g["accp"] = g["gp"] - g["gp"].shift(1)
        m = (g["op"] / g["sales"]).where(g["sales"] > 0).clip(-2, 2)
        g["margin_ttm"] = (g["op_ttm"] / g["sales_ttm"]).where(g["sales_ttm"] > 0)
        g["cyc"] = m.rolling(16, min_periods=8).std()
        g["code"] = code
        out.append(g)
    return pd.concat(out, ignore_index=True)


def monthly_panel(QM, months, lag_m=0):
    """월말 × 종목 → 그때 알 수 있는 최신 분기 지표."""
    cols = ["code", "qend", "avail", "op_ttm", "sales_ttm", "g", "acc", "acc2", "gp", "accp", "cyc", "margin_ttm"]
    if "sector" in QM.columns:
        cols.append("sector")
    q = QM[cols].copy()
    q["avail"] = q["avail"] + pd.DateOffset(months=lag_m)
    q = q.sort_values("avail")
    T = pd.DataFrame({"t": pd.DatetimeIndex(months)}).sort_values("t")
    rows = []
    for code, g in q.groupby("code", sort=False):
        x = pd.merge_asof(T, g.drop(columns="code"), left_on="t", right_on="avail", direction="backward")
        x = x[x["qend"].notna() & ((x["t"] - x["qend"]).dt.days <= 200 + 31 * lag_m)]
        x["code"] = code
        rows.append(x)
    return pd.concat(rows, ignore_index=True)


def build(mk, lag_m=0, save=True):
    Q = pd.read_pickle(DATA / f"{mk}_q.pkl")
    QM = quarter_metrics(Q)
    if save and lag_m == 0:
        QM.to_pickle(DATA / f"{mk}_qm.pkl")
    px = pd.read_pickle(DATA / f"{mk}_px.pkl")
    months = px.resample("ME").last().index
    months = months[months >= "2010-01-31"]
    P = monthly_panel(QM, months, lag_m)
    if save:
        P.to_pickle(DATA / f"{mk}_sig_lag{lag_m}.pkl")
    return P


if __name__ == "__main__":
    for mk in ["kr", "us"]:
        P = build(mk)
        print(mk, P.shape, P["t"].min().date(), P["t"].max().date(), "acc 있음", round(P["acc"].notna().mean(), 2))
