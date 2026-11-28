# -*- coding: utf-8 -*-
"""1부. 수출과 코스피의 시차 — 1년인가 5개월인가. 결과: results/part1_*.csv, part1.json
부호: '코스피가 L개월 먼저' = 코스피 1년 수익(t)과 수출 증가율(t+L)의 상관.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
DATA, RES = HERE / "data", HERE / "results"
RES.mkdir(exist_ok=True)
END = "2026-10-31"          # 11월은 진행 중인 달이라 제외


def nw_t(y, x, lags):
    X = np.column_stack([np.ones(len(y)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b[1], b[1] / np.sqrt(V[1, 1]), r2


def series():
    M = pd.read_pickle(DATA / "raw_monthly.pkl").loc[:END]
    k = np.log(M["코스피"]).diff(12).rename("코스피1년")
    ex = {}
    for src in ["수출_관세청", "수출_국제수지"]:
        for w in (1, 3, 6, 12):
            ex[(src, w)] = np.log(M[src].rolling(w).sum()).diff(12)
    return M, k, ex


def lagcorr(k, x, lags=range(-12, 25)):
    return pd.Series({L: k.corr(x.shift(-L)) for L in lags})


def main():
    M, k, ex = series()
    out = {}
    # 1) 간격 × 측정 창 상관표
    rows, best = [], []
    for (src, w), x in ex.items():
        r = lagcorr(k, x)
        n = int(pd.concat([k, x], axis=1).dropna().shape[0])
        rows.append(pd.Series(r, name=f"{src}_{w}개월"))
        best.append(dict(출처=src, 합계개월=w, 최적간격=int(r.idxmax()), 최고상관=round(r.max(), 3),
                         같은달=round(r[0], 3), 코스피12개월먼저=round(r[12], 3), 수출12개월먼저=round(r[-12], 3), 표본월=n))
    T = pd.DataFrame(rows).T
    T.index.name = "코스피가_먼저인_개월"
    T.to_csv(RES / "part1_lagcorr.csv", encoding="utf-8-sig")
    B = pd.DataFrame(best)
    B.to_csv(RES / "part1_best.csv", index=False, encoding="utf-8-sig")
    print(B.to_string())

    x3 = ex[("수출_관세청", 3)]
    # 2) 1년~0개월 표 (관세청 3개월) + 예측 회귀 NW t
    reg = []
    for L in range(0, 13):
        j = pd.concat([x3.shift(-L).rename("y"), k.rename("x")], axis=1).dropna()
        b, t, r2 = nw_t(j["y"].values, j["x"].values, lags=L + 12)
        hit = (np.sign(j["y"]) == np.sign(j["x"])).mean()
        reg.append(dict(코스피가먼저=L, 상관=round(j["y"].corr(j["x"]), 3), 계수=round(b, 3), NW_t=round(t, 2),
                        R2=round(r2, 3), 방향일치=round(hit, 3), 표본=len(j)))
    # 반대 방향: 수출 증가율(t)로 코스피 다음 12개월 수익
    kf = k.shift(-12)
    j = pd.concat([kf.rename("y"), x3.rename("x")], axis=1).dropna()
    b, t, r2 = nw_t(j["y"].values, j["x"].values, lags=12)
    j2 = pd.concat([kf.rename("y"), x3.diff(3).rename("x")], axis=1).dropna()
    b2, t2, r22 = nw_t(j2["y"].values, j2["x"].values, lags=12)
    R = pd.DataFrame(reg)
    R.to_csv(RES / "part1_regress.csv", index=False, encoding="utf-8-sig")
    out["반대방향"] = dict(수출증가율로_다음12개월코스피=dict(상관=round(j["y"].corr(j["x"]), 3), NW_t=round(t, 2), R2=round(r2, 3)),
                       수출증가율3개월변화로=dict(상관=round(j2["y"].corr(j2["x"]), 3), NW_t=round(t2, 2), R2=round(r22, 3)))
    print(R.to_string())
    print(out["반대방향"])

    # 3) 겹치지 않는 표본: 12개 시작 달마다 1년 간격 표본을 뽑아 간격별 상관 → 평균
    nov = {}
    for L in range(0, 13):
        cs = []
        for ph in range(12):
            idx = k.index[(k.index.month - 1) % 12 == ph]
            j = pd.concat([k.reindex(idx), x3.shift(-L).reindex(idx)], axis=1).dropna()
            cs.append(j.iloc[:, 0].corr(j.iloc[:, 1]))
        nov[L] = dict(평균상관=round(float(np.mean(cs)), 3), 최소=round(float(np.min(cs)), 3), 최대=round(float(np.max(cs)), 3),
                      표본=int(len(j)))
    NV = pd.DataFrame(nov).T
    NV.index.name = "코스피가먼저"
    NV.to_csv(RES / "part1_nonoverlap.csv", encoding="utf-8-sig")
    print(NV.to_string())

    # 4) 안정성: 앞뒤 절반, 8년 이동 창
    halves = {}
    for a, b_ in [("2001", "2013"), ("2014", "2026")]:
        kk = k.loc[a:b_]
        r = pd.Series({L: kk.corr(x3.shift(-L).loc[a:b_]) for L in range(-12, 25)})
        halves[f"{a}~{b_}"] = dict(최적간격=int(r.idxmax()), 최고상관=round(r.max(), 3), 같은달=round(r[0], 3), 코스피12개월먼저=round(r[12], 3))
    out["절반"] = halves
    roll = {}
    ends = pd.date_range("2009-12-31", END, freq="YE")
    for e in ends:
        s = e - pd.DateOffset(years=8)
        kk = k.loc[s:e]
        r = pd.Series({L: kk.corr(x3.shift(-L).loc[s:e]) for L in range(-6, 19)})
        roll[str(e.year)] = dict(최적간격=int(r.idxmax()), 최고상관=round(r.max(), 3))
    RO = pd.DataFrame(roll).T
    RO.index.name = "8년창끝"
    RO.to_csv(RES / "part1_rolling.csv", encoding="utf-8-sig")
    out["이동창_최적간격_범위"] = [int(RO["최적간격"].min()), int(RO["최적간격"].max())]
    out["이동창_최적간격_중앙값"] = float(RO["최적간격"].median())

    # 5) 연간 재현(영상 차트 방식): 코스피 연간 등락률 vs 상품수출 연간 증가율
    A = pd.read_pickle(DATA / "annual.pkl")
    A.index = A.index.year
    ya = pd.DataFrame({"코스피": A["코스피"].pct_change(), "수출": A["상품수출"].pct_change()}).loc[1981:2025]
    ann = dict(기간=[int(ya.index.min()), int(ya.index.max())], 표본=int(len(ya.dropna())),
               같은해=round(ya["수출"].corr(ya["코스피"]), 3),
               작년코스피_올해수출=round(ya["수출"].corr(ya["코스피"].shift(1)), 3),
               작년수출_올해코스피=round(ya["코스피"].corr(ya["수출"].shift(1)), 3),
               코스피2년전=round(ya["수출"].corr(ya["코스피"].shift(2)), 3))
    for a, b_ in [(1981, 2003), (2004, 2025)]:
        z = ya.loc[a:b_]
        ann[f"{a}~{b_}_작년코스피_올해수출"] = round(z["수출"].corr(z["코스피"].shift(1)), 3)
        ann[f"{a}~{b_}_같은해"] = round(z["수출"].corr(z["코스피"]), 3)
    # 같은 연간 비교를 월별 자료로: 12월 말 기준 코스피 1년 수익 vs 다음 해 12월 말 기준 수출 12개월 합 증가율
    x12 = ex[("수출_국제수지", 12)]
    dec = k.index[k.index.month == 12]
    j = pd.concat([k.reindex(dec), x12.shift(-12).reindex(dec)], axis=1).dropna()
    ann["월별자료로_같은비교(12월기준)"] = round(j.iloc[:, 0].corr(j.iloc[:, 1]), 3)
    out["연간"] = ann
    ya.to_csv(RES / "part1_annual.csv", encoding="utf-8-sig")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(RES / "part1.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
