# -*- coding: utf-8 -*-
"""2단계: '좋은 종목' 기준(지표별 절대·상대) 만들기 + 지표끼리 겹침 확인 → 묶음
- 상대: 같은 매수 연도·보유 연수 안에서 상위 10%
- 절대: 아래 SPEC의 기준값
- 겹침: ① 순위 상관(스피어만, 연도별 평균) ② 상위 10% 종목 겹침(자카드 = 교집합 ÷ 합집합, 연도별 평균)
- 묶음: 자카드 ≥ 0.75 이고 순위 상관 ≥ 0.9 인 지표끼리 (완전 연결: 묶음 안 모든 쌍이 기준 통과) → '확실히 같은 것'만 묶음
출력: work/labels.pkl, results/2_라벨_개수.csv, 2_겹침_자카드_H*.csv, 2_순위상관_H*.csv, 2_묶음.csv
"""
import sys

import numpy as np
import pandas as pd

import data as D

sys.stdout.reconfigure(encoding="utf-8")
import warnings  # noqa: E402

warnings.filterwarnings("ignore")

# 이름: (값 열, 높을수록 좋음?, [(라벨이름, 조건 함수)] 절대 기준)
SPEC = {
    "수익": ("CAGR", True, [("CAGR≥15%", lambda m: m["CAGR"] >= 0.15)]),
    "텐배거": ("최고배수", True, [("최고 10배 이상", lambda m: m["최고배수"] >= 10)]),
    "샤프": ("샤프", True, [("샤프≥0.5", lambda m: m["샤프"] >= 0.5), ("샤프≥1.0", lambda m: m["샤프"] >= 1.0),
                         ("샤프≥1.25", lambda m: m["샤프"] >= 1.25)]),
    "PSR": ("PSR", True, [("PSR≥0.95", lambda m: m["PSR"] >= 0.95)]),
    "소르티노": ("소르티노", True, [("소르티노≥1.5", lambda m: m["소르티노"] >= 1.5)]),
    "칼마": ("칼마", True, [("칼마≥0.5", lambda m: m["칼마"] >= 0.5)]),
    "마틴": ("마틴", True, [("마틴≥1", lambda m: m["마틴"] >= 1)]),
    "스털링": ("스털링", True, [("스털링≥1", lambda m: m["스털링"] >= 1)]),
    "버크": ("버크", True, [("버크≥0.3", lambda m: m["버크"] >= 0.3)]),
    "짧은물림": ("최장물림년", False, [("최장물림≤1년·수익>0", lambda m: (m["최장물림년"] <= 1) & (m["CAGR"] > 0))]),
    "낙폭30_지수이김": (None, True, [("낙폭≤30%·코스피이김", lambda m: (m["MDD"] <= 0.30) & (m["누적배수"] > m["코스피누적"]))]),
    "트레이너": ("트레이너", True, [("트레이너≥0.15", lambda m: m["트레이너"] >= 0.15)]),
    "젠센알파": ("젠센알파", True, [("알파≥5%·t≥2", lambda m: (m["젠센알파"] >= 0.05) & (m["알파t"] >= 2))]),
    "정보비율": ("정보비율", True, [("정보비율≥0.5", lambda m: m["정보비율"] >= 0.5)]),
    "M2": ("M2", True, [("M²>0", lambda m: m["M2"] > 0)]),
    "포착": ("포착차", True, [("상승포착>1·하락포착<0.7", lambda m: (m["상승포착"] > 1) & (m["하락포착"] < 0.7))]),
    "월승률": ("월승률", True, [("월승률≥60%", lambda m: m["월승률"] >= 0.6)]),
    "1년구간승률": ("1년구간승률", True, [("1년구간승률≥70%", lambda m: m["1년구간승률"] >= 0.7)]),
    "R2": ("R2", True, [("R²≥0.8(상승)", lambda m: m["R2"] >= 0.8)]),
    "클레노우": ("클레노우", True, [("클레노우≥0.2", lambda m: m["클레노우"] >= 0.2)]),
    "오메가": ("오메가", True, [("오메가≥1.5", lambda m: m["오메가"] >= 1.5)]),
    "이익고통": ("이익고통", True, [("이익고통≥1", lambda m: m["이익고통"] >= 1)]),
    "꼬리비율": ("꼬리비율", True, [("꼬리비율≥1.2", lambda m: m["꼬리비율"] >= 1.2)]),
    "월왜도": ("월왜도", True, [("월왜도≥1", lambda m: m["월왜도"] >= 1)]),
    "CVaR비율": ("CVaR비율", True, []),
    "업종내수익": ("업종내CAGR", True, []),
    "업종내샤프": ("업종내샤프", True, []),
}
BAD = {
    "나쁨_상장폐지": lambda m: m["상장폐지"],
    "나쁨_80%이상손실": lambda m: m["누적배수"] <= 0.2,
    "나쁨_샤프<0": lambda m: m["샤프"] < 0,
}
PRIORITY = ["수익", "샤프", "칼마", "트레이너", "R2", "젠센알파", "정보비율", "오메가", "마틴", "월승률", "텐배거"]


def build_labels(M, K, info):
    M = M.merge(K[["연도", "보유", "CAGR", "누적배수"]].rename(columns={"CAGR": "코스피CAGR", "누적배수": "코스피누적"}),
                on=["연도", "보유"])
    M["업종"] = M["종목코드"].map(info["업종"])
    M["포착차"] = M["상승포착"] - M["하락포착"]
    g = M.groupby(["연도", "보유", "업종"])
    M["업종내CAGR"] = g["CAGR"].rank(pct=True)
    M["업종내샤프"] = g["샤프"].rank(pct=True)
    L = M[["종목코드", "연도", "보유", "업종"]].copy()
    grp = M.groupby(["연도", "보유"])
    for k, (col, hi, absl) in SPEC.items():
        if col is not None:
            if k.startswith("업종내"):
                L[f"{k}|상위10%"] = M[col] >= 0.9
            else:
                rk = grp[col].rank(pct=True)          # 작은 값 → 0, 큰 값 → 1
                ok = M[col].notna()
                if k == "짧은물림":
                    ok &= M["CAGR"] > 0
                L[f"{k}|상위10%"] = ((rk > 0.9) & ok) if hi else ((rk <= 0.1) & ok)
        for nm, f in absl:
            L[f"{k}|{nm}"] = f(M).fillna(False).astype(bool)
    for k, f in BAD.items():
        L[k] = f(M).fillna(False).astype(bool)
    return M, L


def overlap(M, L, H):
    keys = [k for k, v in SPEC.items() if v[0] is not None and not k.startswith("업종내")]
    sub = M[M["보유"] == H]
    lab = L[L["보유"] == H]
    rho, jac = [], []
    for Y, g in sub.groupby("연도"):
        vals = pd.DataFrame({k: (g[SPEC[k][0]] if SPEC[k][1] else -g[SPEC[k][0]]) for k in keys})
        rho.append(vals.rank().corr(method="pearson"))
        lb = lab[lab["연도"] == Y]
        S = {k: set(lb.loc[lb[f"{k}|상위10%"], "종목코드"]) for k in keys}
        J = pd.DataFrame(index=keys, columns=keys, dtype=float)
        for a in keys:
            for b in keys:
                u = S[a] | S[b]
                J.loc[a, b] = len(S[a] & S[b]) / len(u) if u else np.nan
        jac.append(J)
    R = sum(rho) / len(rho)
    Jm = sum(jac) / len(jac)
    return R, Jm


def group(R, J, jt=0.75, rt=0.9):
    keys = list(R.index)
    ok = (J >= jt) & (R >= rt)
    groups = []
    left = sorted(keys, key=lambda k: -J.loc[k].drop(k).mean())
    used = set()
    for k in left:
        if k in used:
            continue
        g = [k]
        for o in left:
            if o in used or o in g:
                continue
            if all(ok.loc[o, x] for x in g):
                g.append(o)
        used |= set(g)
        groups.append(g)
    out = []
    for i, g in enumerate(groups, 1):
        pri = [p for p in PRIORITY if p in g]
        rep = pri[0] if pri else max(g, key=lambda k: J.loc[k, g].mean())
        inner = J.loc[g, g].values[np.triu_indices(len(g), 1)] if len(g) > 1 else np.array([np.nan])
        out.append({"묶음": i, "대표": rep, "지표": ", ".join(g), "개수": len(g),
                    "묶음안_최소자카드": np.nanmin(inner) if len(g) > 1 else np.nan,
                    "묶음안_최소상관": np.nanmin(R.loc[g, g].values[np.triu_indices(len(g), 1)]) if len(g) > 1 else np.nan})
    return pd.DataFrame(out)


def main():
    M = pd.read_pickle(D.WORK / "metrics.pkl")
    K = pd.read_pickle(D.WORK / "kospi.pkl")
    info = D.load_info()
    M, L = build_labels(M, K, info)
    M.to_pickle(D.WORK / "metrics_ext.pkl")
    L.to_pickle(D.WORK / "labels.pkl")
    lc = [c for c in L.columns if "|" in c or c.startswith("나쁨")]
    cnt = L.groupby("보유")[lc].mean().T * 100
    cnt.columns = [f"{h}년 비율%" for h in cnt.columns]
    per = L.groupby(["보유", "연도"])[lc].sum()
    for h in sorted(L["보유"].unique()):
        cnt[f"{h}년 연평균개수"] = per.loc[h].mean()
        cnt[f"{h}년 최소개수"] = per.loc[h].min()
    cnt.round(2).to_csv(D.OUT / "2_라벨_개수.csv", encoding="utf-8-sig")
    allg = []
    for H in [1, 3, 5, 10]:
        R, J = overlap(M, L, H)
        R.round(3).to_csv(D.OUT / f"2_순위상관_H{H}.csv", encoding="utf-8-sig")
        J.round(3).to_csv(D.OUT / f"2_겹침_자카드_H{H}.csv", encoding="utf-8-sig")
        G = group(R, J)
        G.insert(0, "보유", H)
        allg.append(G)
        print(f"\n== 보유 {H}년 묶음")
        print(G.to_string(index=False))
    pd.concat(allg).to_csv(D.OUT / "2_묶음.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(cnt.round(1).to_string())


if __name__ == "__main__":
    main()
