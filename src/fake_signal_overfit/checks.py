# -*- coding: utf-8 -*-
"""보고서 전 추가 점검(가짜 신호 실험).
 A 다른 나라·다른 시기: 지수만으로 만드는 지표 14개, 학습 120개월 → 이후 120개월을 5년씩 옮기며 여섯 나라에서 반복. 한국은 원래 지표 20개로 시작 해도 바꿔 봄
 B 서로 닮은 신호 20개를 시험하면 부푸는 정도가 줄어드나
 C 진짜 신호를 1등으로 찾으려면 몇 달이 필요한가(시계열) / 종목을 몇 개 쌓아야 하나(횡단면)
실매매 없음. KRX 요청 없음."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import lib as L
sys.stdout.reconfigure(encoding="utf-8")


def sv(d, f):
    d.to_csv(L.RES / f, index=False, encoding="utf-8-sig"); print("\n" + f + "\n" + d.round(3).to_string())


def ind14(r):
    p = (1 + r.fillna(0)).cumprod(); F = {}
    for n in (1, 3, 6, 9, 12): F[f"{n}개월 수익"] = p.pct_change(n)
    for n in (3, 6, 10, 12): F[f"{n}개월 평균 대비"] = p / p.rolling(n).mean() - 1
    for n in (3, 6, 12): F[f"{n}개월 변동성"] = r.rolling(n).std()
    F["변동성 3/12개월 비"] = r.rolling(3).std() / r.rolling(12).std(); F["12-1 모멘텀"] = p.shift(1).pct_change(11)
    return pd.DataFrame(F).shift(1)


def one(X, r, s):
    a, b, c = pd.Timestamp(f"{s}-01-01"), pd.Timestamp(f"{s + 10}-01-01"), pd.Timestamp(f"{s + 20}-01-01")
    tr, te = (X.index >= a) & (X.index < b), (X.index >= b) & (X.index < c)
    if tr.sum() < 118 or te.sum() < 100 or X[tr].isna().any().any(): return None
    ct, ce = X[tr].corrwith(r[tr]), X[te].corrwith(r[te]); w = ct.abs().idxmax(); g = np.sign(ct[w]); mu = X[w][tr].mean()
    f = lambda m: L.sharpe(L.timing_returns((g * (X[w][m] - mu)).values, r[m].values))
    return {"학습 시작": s, "고른 지표": w, "학습 상관": abs(ct[w]), "이후 상관": ce[w] * g, "학습 샤프": f(tr), "이후 샤프": f(te), "보유 학습": L.sharpe(r[tr]), "보유 이후": L.sharpe(r[te]),
            "순위 이어짐": pd.Series(ct.abs()).corr(ce * np.sign(ct), method="spearman")}


rows = []
for n, s in pd.read_pickle(L.HERE.parent / "deep_learning_five/work/idx.pkl" if hasattr(L, "HERE") else Path(__file__).resolve().parent.parent / "deep_learning_five/work/idx.pkl").items():
    s = pd.Series(np.asarray(s, float).ravel(), index=pd.DatetimeIndex(s.index)).dropna()
    r = s.resample("ME").last().pct_change().dropna(); r = r[r.index < "2026-01-01"]
    X = ind14(r)
    for y in range(1972, 2008):
        if (y - 1972) % 5 == 4:
            o = one(X, r, y)
            if o: rows.append({"나라": n, **o})
A = pd.DataFrame(rows); sv(A, "5_A_다른나라.csv")
print(A[["학습 상관", "이후 상관", "학습 샤프", "이후 샤프", "보유 학습", "보유 이후", "순위 이어짐"]].mean().round(3), "이후 상관>0:", (A["이후 상관"] > 0).mean(), "이후 보유 이김:", (A["이후 샤프"] > A["보유 이후"]).mean(), "학습 보유 이김:", (A["학습 샤프"] > A["보유 학습"]).mean(), len(A))
r = L.monthly()["ksm"].dropna(); X = L.features().reindex(r.index); r = r[r.index < "2026-01-01"]; X = X[X.index < "2026-01-01"]
sv(pd.DataFrame([o for y in range(2000, 2008) if (o := one(X, r, y))]), "5_A_한국시작해.csv")

rng = np.random.default_rng(5); y = L.target(); y1, y2 = y[:"2015"].values, y["2016":].values; rows = []
for rho in (0, .3, .5, .7, .9):
    S = np.sqrt(rho) * rng.standard_normal((2000, 240, 1)) + np.sqrt(1 - rho) * rng.standard_normal((2000, 240, 20))
    a, b = L.corr_cols(S[:, :120], y1), L.corr_cols(S[:, 120:], y2); p = np.abs(a).argmax(1); i = np.arange(2000)
    rows.append({"신호끼리 상관": rho, "학습 1등 상관": np.abs(a[i, p]).mean(), "이후 상관": (b[i, p] * np.sign(a[i, p])).mean(), "t>2 통과": (np.abs(a[i, p]) * np.sqrt(118) / np.sqrt(1 - a[i, p] ** 2) > 2).mean()})
sv(pd.DataFrame(rows), "5_B_닮은신호.csv")

rows = []; Ns = 20000
for ic in (.05, .1, .2):
    for T in (120, 240, 600, 1200, 2400, 3600, 4800, 6000):
        f = np.abs(rng.standard_normal((Ns, 20))).max(1) / np.sqrt(T); t = ic + rng.standard_normal(Ns) * np.sqrt(1 - ic ** 2) / np.sqrt(T)
        rows.append({"진짜 상관": ic, "개월": T, "년": T / 12, "진짜가 1등": (t > f).mean()})
C = pd.DataFrame(rows); sv(C.pivot(index="개월", columns="진짜 상관", values="진짜가 1등").reset_index(), "5_C_필요한기간.csv")
rows = []
for n in (1, 10, 50, 100, 500, 2000):     # 종목 n개를 쌓은 월 IC 120개월, 진짜 IC 0.03, 종목 사이 상관 없음
    T = 120 * n; f = np.abs(rng.standard_normal((Ns, 20))).max(1) / np.sqrt(T); t = .03 + rng.standard_normal(Ns) / np.sqrt(T)
    rows.append({"종목 수": n, "가짜 1등 IC": f.mean(), "진짜가 1등": (t > f).mean()})
sv(pd.DataFrame(rows), "5_C_종목쌓기.csv")
