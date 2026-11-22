# -*- coding: utf-8 -*-
"""4단계: '좋은 종목'(라벨)과 나머지의 산 시점 특징 비교
- 라벨: 지표 1개(절대·상대 전부) + 나쁨 3개 + 지표 2개(서로 다른 묶음 대표끼리만, 상대: 둘 다 상위 20% / 절대: 둘 다 기준 통과)
- 연속 특징: 연도 안 백분위(0~100). 좋은 종목 평균 백분위의 연도별 값 → Newey-West t (보유 기간이 겹쳐 연도끼리 상관 → 시차 H)
             5분위 배율 = 그 분위의 좋은 종목 비율 ÷ 전체 좋은 종목 비율 (1.0 = 효과 없음)
- 이진 특징(흑자전환·적자 등): 특징=1일 때 좋은 종목 비율 ÷ 전체 비율
- 업종: 업종별 배율
- 앞뒤 절반(매수 2000~2011 / 2012~) 같은 방향인지
- 다중검정: 전체 검정 수로 Benjamini-Hochberg q값
출력: results/4_특징비교_전체.csv, 4_라벨별_상위특징.csv, 4_업종배율.csv, 4_쌍라벨_개수.csv
"""
import sys
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

import data as D

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

REPS = ["샤프", "수익", "마틴", "오메가", "정보비율", "클레노우", "젠센알파", "R2", "텐배거", "1년구간승률", "트레이너",
        "월승률", "짧은물림"]       # 5년 기준 묶음 대표 (꼬리비율·월왜도는 '좋음' 기준이 아니라 짝짓기에서 뺌)
MAINABS = {"샤프": "샤프≥0.5", "수익": "CAGR≥15%", "마틴": "마틴≥1", "오메가": "오메가≥1.5", "정보비율": "정보비율≥0.5",
           "클레노우": "클레노우≥0.2", "젠센알파": "알파≥5%·t≥2", "R2": "R²≥0.8(상승)", "텐배거": "최고 10배 이상",
           "1년구간승률": "1년구간승률≥70%", "트레이너": "트레이너≥0.15", "월승률": "월승률≥60%",
           "짧은물림": "최장물림≤1년·수익>0"}
BIN = ["EPS적자", "영업적자", "흑자전환"]
MIN_POS = 30


def nw_t(x, lag):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 5:
        return np.nan
    d = x - x.mean()
    s = (d @ d) / n
    for l in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - l / (lag + 1)) * (d[l:] @ d[:-l]) / n
    return x.mean() / np.sqrt(s / n) if s > 0 else np.nan


def add_pair_labels(L, M):
    M = M.set_index(["종목코드", "연도", "보유"])
    Lk = L.set_index(["종목코드", "연도", "보유"])
    from step2_labels_overlap import SPEC
    grp_rank = {}
    for k in REPS:
        col, hi, _ = SPEC[k]
        rk = M.groupby(level=["연도", "보유"])[col].rank(pct=True)
        if not hi:
            rk = 1 - rk
            rk = rk.where(M["CAGR"] > 0, 0)
        grp_rank[k] = rk.fillna(0)
    new = {}
    for a, b in combinations(REPS, 2):
        new[f"쌍상대|{a}+{b}"] = (grp_rank[a] > 0.8) & (grp_rank[b] > 0.8)
        new[f"쌍절대|{a}+{b}"] = Lk[f"{a}|{MAINABS[a]}"] & Lk[f"{b}|{MAINABS[b]}"]
    P = pd.DataFrame(new).reindex(Lk.index).fillna(False)
    return pd.concat([Lk, P], axis=1).reset_index()


def study(df, lab, feats, H):
    rows = []
    y = df[lab].astype(bool)
    if y.sum() < MIN_POS:
        return rows
    base = y.mean()
    half = df["연도"] <= 2011
    for f in feats:
        x = df[f]
        ok = x.notna()
        if (y & ok).sum() < MIN_POS:
            continue
        d = df.loc[ok, ["연도", f]].copy()
        d["y"] = y[ok]
        if f in BIN:
            r1 = d.loc[d[f] == 1, "y"].mean() / d["y"].mean() if (d[f] == 1).any() else np.nan
            yr = d.groupby("연도").apply(lambda g: g.loc[g[f] == 1, "y"].mean() - g["y"].mean() if (g[f] == 1).sum() >= 5 else np.nan)
            rows.append({"보유": H, "라벨": lab, "특징": f, "좋은종목수": int(d["y"].sum()), "기본비율%": base * 100,
                         "평균백분위": np.nan, "t(NW)": nw_t(yr.values, H), "1분위배율": np.nan, "5분위배율": r1,
                         "앞절반t": nw_t(yr[yr.index <= 2011].values, H), "뒷절반t": nw_t(yr[yr.index > 2011].values, H),
                         "연도수": int(yr.notna().sum())})
            continue
        d["p"] = d.groupby("연도")[f].rank(pct=True) * 100
        d["q"] = np.minimum((d["p"] / 20).apply(np.ceil), 5).clip(lower=1)
        yp = d[d["y"]].groupby("연도")["p"].mean() - 50
        yp = yp[d[d["y"]].groupby("연도").size() >= 3]
        lift = d.groupby("q")["y"].mean() / d["y"].mean()
        rows.append({"보유": H, "라벨": lab, "특징": f, "좋은종목수": int(d["y"].sum()), "기본비율%": d["y"].mean() * 100,
                     "평균백분위": yp.mean() + 50, "t(NW)": nw_t(yp.values, H), "1분위배율": lift.get(1.0),
                     "5분위배율": lift.get(5.0), "앞절반t": nw_t(yp[yp.index <= 2011].values, H),
                     "뒷절반t": nw_t(yp[yp.index > 2011].values, H), "연도수": int(yp.size)})
    return rows


def main():
    M = pd.read_pickle(D.WORK / "metrics_ext.pkl")
    L = pd.read_pickle(D.WORK / "labels.pkl")
    X = pd.read_pickle(D.WORK / "features.pkl")
    L = add_pair_labels(L, M)
    L.to_pickle(D.WORK / "labels_all.pkl")
    feats = [c for c in X.columns if c not in ("종목코드", "연도", "업종")]
    labs = [c for c in L.columns if "|" in c or c.startswith("나쁨")]
    labs = [c for c in labs if not c.startswith("업종내") or True]
    out, secs, cnts = [], [], []
    for H in [1, 3, 5, 10]:
        df = L[L["보유"] == H].merge(X, on=["종목코드", "연도"], how="left", suffixes=("", "_x"))
        for lab in labs:
            cnts.append({"보유": H, "라벨": lab, "좋은종목수": int(df[lab].sum()), "비율%": df[lab].mean() * 100})
            out += study(df, lab, feats, H)
            if df[lab].sum() >= MIN_POS:
                s = df.groupby("업종")[lab].mean() / df[lab].mean()
                secs.append(pd.Series(s, name=(H, lab)))
        print("보유", H, "완료", len(out), flush=True)
    R = pd.DataFrame(out)
    p = pd.Series(2 * (1 - norm.cdf(R["t(NW)"].abs())), index=R.index)
    R["p"] = p
    o = np.argsort(p.fillna(1).values)
    m = len(p)
    q = np.empty(m)
    q[o] = np.minimum.accumulate((p.fillna(1).values[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    R["q(BH)"] = np.minimum(q, 1)
    R["같은방향"] = np.sign(R["앞절반t"]) == np.sign(R["뒷절반t"])
    R["최대배율"] = R[["1분위배율", "5분위배율"]].max(axis=1)
    R["방향"] = np.where(R["t(NW)"] > 0, "높을수록", "낮을수록")
    R.round(4).to_csv(D.OUT / "4_특징비교_전체.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cnts).round(2).to_csv(D.OUT / "4_쌍라벨_개수.csv", index=False, encoding="utf-8-sig")
    S = pd.DataFrame(secs)
    S.index = pd.MultiIndex.from_tuples(S.index, names=["보유", "라벨"])
    S.round(2).to_csv(D.OUT / "4_업종배율.csv", encoding="utf-8-sig")
    sig = R[(R["q(BH)"] < 0.05) & R["같은방향"]]
    top = sig.assign(at=sig["t(NW)"].abs()).sort_values("at", ascending=False).groupby(["보유", "라벨"]).head(6)
    top.drop(columns="at").round(3).to_csv(D.OUT / "4_라벨별_상위특징.csv", index=False, encoding="utf-8-sig")
    print("검정 수", m, "q<0.05·앞뒤 같은 방향", len(sig))
    # 특징별로 몇 개 라벨에서 살아남았나
    sm = sig.groupby(["보유", "특징", "방향"]).size().unstack(0).fillna(0).astype(int)
    sm["합"] = sm.sum(axis=1)
    sm = sm.sort_values("합", ascending=False)
    sm.to_csv(D.OUT / "4_특징별_살아남은라벨수.csv", encoding="utf-8-sig")
    print(sm.head(40).to_string())


if __name__ == "__main__":
    main()
