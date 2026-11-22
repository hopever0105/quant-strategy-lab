# -*- coding: utf-8 -*-
"""일목 전략이 단순 이동평균(40주선)을 넘어서는지 + 1990년 이후(지수 대부분 존재)만 다시 보기

입력: results/_rets_w.pkl (run.py 결과)
출력: results/w_vs_ma40.csv
- 동일가중 일목 전략 초과수익 = a + b × 동일가중 40주선 초과수익 + c × 동일가중 보유 초과수익 → a 의 t
"""
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as bt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def ols_t(y, X, lag=4):
    X = np.column_stack([np.ones(len(y))] + list(X))
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], X[ok]
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for L in range(1, lag + 1):
        g = u[L:].T @ u[:-L]
        S += (1 - L / (lag + 1)) * (g + g.T)
    V = XtX @ S @ XtX
    return b[0] * 52, b[0] / np.sqrt(V[0, 0])


def main():
    R = pd.read_pickle(OUT / "_rets_w.pkl")
    codes = [c for c in R[next(iter(R))] if c[0] in "SZB" and c != "_cash"]
    cash = pd.DataFrame({t: v["_cash"] for t, v in R.items()})
    rows = []
    for since in ["1929-01-01", "1990-01-01", "2008-01-01"]:
        lo = pd.Timestamp(since)
        def ew(code):
            df = pd.DataFrame({t: v[code] for t, v in R.items() if code in v})
            df = df[df.index >= lo]
            return df.mean(axis=1).dropna()
        bh = ew("BH")
        rc = cash[cash.index >= lo].mean(axis=1).reindex(bh.index).fillna(0)
        ma = ew("Z1").reindex(bh.index)
        for code in codes:
            e = ew(code).reindex(bh.index)
            ex = e - rc
            sh = ex.mean() / ex.std() * np.sqrt(52)
            a1, t1 = ols_t(ex.values, [(bh - rc).values])
            a2, t2 = ols_t(ex.values, [(bh - rc).values, (ma - rc).values])
            eq = (1 + e.fillna(0)).cumprod()
            rows.append({"시작": since[:4], "전략": code, "동일가중 샤프": sh, "연수익률": eq.iloc[-1] ** (52 / len(e)) - 1,
                         "최대낙폭": (eq / eq.cummax() - 1).min(),
                         "알파(연, 보유 대비)": a1, "알파t(보유 대비)": t1,
                         "알파(연, 보유+40주선 대비)": a2, "알파t(보유+40주선 대비)": t2})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "w_vs_ma40.csv", index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(main().round(3).to_string())
