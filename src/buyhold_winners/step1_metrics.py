# -*- coding: utf-8 -*-
"""1단계: 매수 연도(Y) × 보유 연수(H)마다 전 종목 보유 성과지표 계산 → work/metrics.pkl, work/kospi.pkl
매수: Y년 4월 마지막 거래일 종가 / 매도: Y+H년 4월 마지막 거래일 종가
실행: python step1_metrics.py
"""
import sys

import numpy as np
import pandas as pd

import data as D
from metrics import cohort_metrics

sys.stdout.reconfigure(encoding="utf-8")


def april_end(dates, y):
    d = dates[(dates.year == y) & (dates.month == 4)]
    return d[-1] if len(d) else None


def main():
    c, _ = D.load_prices()
    dates = c.index
    kospi = D.load_kospi(dates)
    rf = D.load_rf(dates)
    panel = D.load_panel()
    rows, krows = [], []
    for Y in sorted(panel["연도"].unique()):
        b = april_end(dates, Y)
        U = panel.loc[panel["연도"] == Y, "종목코드"]
        U = [u for u in U if u in c.columns and pd.notna(c.at[b, u])]
        for H in D.HORIZONS:
            e = april_end(dates, Y + H)
            if e is None:
                continue
            px = c.loc[b:e, U]
            m, ko, arf = cohort_metrics(px, kospi.loc[b:e], rf.loc[b:e], H)
            m.index.name = "종목코드"
            m = m.reset_index()
            m["연도"], m["보유"] = Y, H
            rows.append(m)
            ko = ko.copy()
            ko["연도"], ko["보유"], ko["무위험연"] = Y, H, arf
            krows.append(ko)
            print(Y, H, len(U), f"코스피 CAGR {ko['CAGR']:.3f}", f"상폐 {int(m['상장폐지'].sum())}", flush=True)
    M = pd.concat(rows, ignore_index=True)
    K = pd.DataFrame(krows).reset_index(drop=True)
    M.to_pickle(D.WORK / "metrics.pkl")
    K.to_pickle(D.WORK / "kospi.pkl")
    print(M.shape)
    print(M.groupby("보유")[["CAGR", "샤프", "MDD", "트레이너", "R2", "오메가"]].median())


if __name__ == "__main__":
    main()
