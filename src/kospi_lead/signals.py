# -*- coding: utf-8 -*-
"""코스피 선행 지표 — 2) 후보 신호와 백테스트 엔진(2부·3부 공용).

신호 값은 '그 달 말에 알 수 있는 값'으로 맞춘다: 변환 → 발표 시차만큼 뒤로 민다(shift).
부호: 경기에 좋은 방향이 + 가 되게 뒤집는다(재고율·스프레드·VIX·실업수당·원/달러 상승은 −).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
END = "2026-10-31"
TRAIN = ("2001-01-31", "2013-12-31")
TEST = ("2014-01-31", END)
COST = 0.001

# 이름: (원자료 열 또는 계산식, 변환, 부호, 발표 시차(개월), 분류)
CAND = {
    "경기선행지수 순환변동치": ("선행지수순환변동치", "d6", 1, 2, "국내 경기"),
    "선행종합지수(원계열)": ("선행종합지수", "yoy", 1, 2, "국내 경기"),
    "동행지수 순환변동치(대조)": ("동행지수순환변동치", "d6", 1, 2, "국내 경기"),
    "경제심리지수": ("경제심리지수", "d6", 1, 1, "국내 심리"),
    "제조업 업황전망 BSI": ("제조업업황전망BSI", "d6", 1, 0, "국내 심리"),
    "제조업 재고율": ("제조업재고율", "d6", -1, 2, "국내 경기"),
    "국고3년−CD 금리차": ("SPREAD_KR_3Y_CD", "level", 1, 0, "국내 금리"),
    "국고10년−3년 금리차": ("SPREAD_KR_10Y_3Y", "level", 1, 0, "국내 금리"),
    "회사채 AA− 신용 스프레드": ("SPREAD_KR_CREDIT", "d6", -1, 0, "국내 금리"),
    "원/달러 환율": ("DEXKOUS", "yoy", -1, 0, "환율"),
    "수출 증가율(관세청 3개월)": ("수출_관세청", "yoy3", 1, 1, "수출"),
    "반도체 수출 증가율": ("반도체수출지수", "yoy3", 1, 1, "수출"),
    "중국 수출 증가율": ("XTEXVA01CNM667S", "yoy3", 1, 2, "해외 경기"),
    "일본 수출 증가율": ("XTEXVA01JPM667S", "yoy3", 1, 2, "해외 경기"),
    "미국 10년−3개월 금리차": ("T10Y3M", "level", 1, 0, "해외 금리"),
    "미국 신용 스프레드(BAA−10년)": ("BAA10Y", "d6", -1, 0, "해외 금리"),
    "VIX": ("VIXCLS", "d6", -1, 0, "해외 금융"),
    "미국 금융여건(NFCI)": ("NFCI", "d6", -1, 0, "해외 금융"),
    "미국 실업수당 청구": ("ICSA", "yoy", -1, 0, "해외 경기"),
    "미국 내구재 주문": ("DGORDER", "yoy3", 1, 1, "해외 경기"),
    "미시간 소비심리": ("UMCSENT", "d6", 1, 0, "해외 심리"),
    "시카고연준 활동지수(CFNAI)": ("CFNAI", "ma3", 1, 1, "해외 경기"),
    "구리 가격": ("PCOPPUSDM", "yoy", 1, 1, "원자재"),
    "필라델피아 반도체지수": ("필라델피아반도체", "r6", 1, 0, "해외 주가"),
    "대만 지수": ("대만지수", "r6", 1, 0, "해외 주가"),
    "OECD 미국 선행지수": ("USALOLITONOSTSAM", "d6", 1, 2, "해외 경기"),
    "OECD 중국 선행지수": ("CHNLOLITONOSTSAM", "d6", 1, 2, "해외 경기"),
    "OECD 한국 선행지수": ("KORLOLITONOSTSAM", "d6", 1, 2, "국내 경기"),
}


def raw():
    M = pd.read_pickle(DATA / "raw_monthly.pkl").loc[:END].copy()
    M["SPREAD_KR_3Y_CD"] = M["국고3년"] - M["CD91"]
    M["SPREAD_KR_10Y_3Y"] = M["국고10년"] - M["국고3년"]
    M["SPREAD_KR_CREDIT"] = M["회사채AA"] - M["국고3년"]
    return M


def transform(x, how):
    if how == "d6":
        return x - x.shift(6)
    if how == "yoy":
        return np.log(x).diff(12)
    if how == "yoy3":
        return np.log(x.rolling(3).sum()).diff(12)
    if how == "r6":
        return np.log(x).diff(6)
    if how == "ma3":
        return x.rolling(3).mean()
    if how == "level":
        # 금리차는 늘 양수인 경우가 많아 0 기준이 의미 없음 → 그때까지의 중앙값 대비(2026-11-27 검토 중 수정)
        return x - x.expanding(36).median()
    return x


def signals(extra_lag=0, M=None):
    M = raw() if M is None else M
    S = {}
    for nm, (col, how, sgn, lag, _) in CAND.items():
        S[nm] = (transform(M[col], how) * sgn).shift(lag + extra_lag)
    return pd.DataFrame(S)


def market(M=None):
    """월 수익: 코스피(가격 + 배당수익률/12), 현금(CD91 전달 말 금리/12)."""
    M = raw() if M is None else M
    k = M["코스피"]
    dy = M["코스피배당수익률"].copy()
    A = pd.read_pickle(DATA / "annual.pkl")["배당수익률"].dropna()
    for y, v in A.items():                     # 2004년 전 월값이 없으면 그 해 연간 값
        m = (dy.index.year == y.year) & dy.isna()
        dy[m] = v
    dy = dy.ffill()
    eq = k.pct_change() + dy.shift(1) / 100 / 12
    cash = M["CD91"].shift(1) / 100 / 12
    ma10 = (k > k.rolling(10).mean()).astype(float).where(k.rolling(10).mean().notna())
    return pd.DataFrame({"eq": eq, "cash": cash, "kospi": k, "ma10": ma10})


def backtest(sig_in, R, start, end, cost=COST):
    """sig_in(t)=1 이면 t+1 달 코스피, 0이면 현금. NaN 은 보유로 본다(신호 없음 = 기본 보유)."""
    s = sig_in.reindex(R.index).shift(1)              # t 말 신호 → t+1 달 수익
    s = s.fillna(1.0)
    r = s * R["eq"] + (1 - s) * R["cash"].fillna(0)
    sw = s.diff().abs().fillna(0)
    r = r - sw * cost
    r = r.loc[start:end].dropna()
    return r, sw.loc[start:end]


def metrics(r, R=None, sw=None):
    nav = (1 + r).cumprod()
    yrs = len(r) / 12
    exc = r - R["cash"].reindex(r.index).fillna(0) if R is not None else r
    out = dict(CAGR=nav.iloc[-1] ** (1 / yrs) - 1, 변동성=r.std() * np.sqrt(12),
               샤프=exc.mean() / r.std() * np.sqrt(12), MDD=(nav / nav.cummax() - 1).min(), 개월=len(r))
    if sw is not None:
        out["바꾼횟수"] = int(sw.sum())
        out["연평균바꾼횟수"] = float(sw.sum() / yrs)
    return out


def nw(y, X, lags=3):
    X = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    return b, b / np.sqrt(np.diag(V))
