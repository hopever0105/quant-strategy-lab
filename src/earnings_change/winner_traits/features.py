# -*- coding: utf-8 -*-
"""그해 이익/위험 상위 종목(사후 정의)의 '연초' 특징 패널 만들기. KRX 요청 없음.

상위 종목: 그해(Y) 1년 일별 수익으로 구한 PSR·소르티노·칼마5·정보비율 순위 평균
  - 시장 상위: 코스피·코스닥 각각 상위 20
  - 섹터 상위: WICS 10개 섹터 각각 상위 3
대상: 전년 말(F)에 거래 중인 보통주, 20일 평균 거래대금 3억 원 이상.
      그해 중 상장폐지·거래정지로 비율을 못 구한 종목도 '상위 아님'으로 비교군에 남긴다(생존편향 방지).
특징: 모두 F(전년 말) 이전 정보.  재무는 F 시점에 공시돼 있던 전전년도(Y−2) 연간 (사업보고서는 3월 말 공시).
참고(사후): 그해(Y) 영업이익 변화 → 실적이 받친 급등인지 확인용.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RR = (Path(__file__).resolve().parent / "risk_ratio_rank")
sys.path.insert(0, str(RR))
from data import load_prices, load_info, load_index, load_rf, CACHE  # noqa: E402
from metrics import compute  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
MIN_AMT = 3e8


def load_fs():
    d = pd.read_csv(CACHE / "larry" / "dart_fs.csv", dtype={"code": str})
    d["fy"] = d["fy"].astype(int)
    return d.drop_duplicates(["code", "fy"]).set_index(["code", "fy"]).sort_index()


def load_mcap_apr():
    f = pd.read_pickle(CACHE / "larry" / "factor_panel_v2.pkl")[["code", "date", "mcap"]].dropna()
    return f  # 매년 4월 말 시가총액(억 원)


def main():
    c, amt = load_prices()
    dates = c.index
    info = load_info(c.columns)
    idx_ret = load_index(dates).pct_change(fill_method=None)
    rf = load_rf(dates).fillna(0)
    amt20 = amt.rolling(20, min_periods=10).mean()
    amt120 = amt.rolling(120, min_periods=60).mean()
    r = c.pct_change(fill_method=None)
    vol60 = r.rolling(60, min_periods=40).std() * np.sqrt(252)
    fs = load_fs()
    mc = load_mcap_apr()
    rows = []
    for Y in range(2002, 2026):
        F = dates[dates.year == Y - 1][-1]
        E = dates[dates.year == Y][-1]
        iF, iE = dates.get_loc(F), dates.get_loc(E)
        if iF < 756:
            pass
        base = c.loc[F].notna() & (amt20.loc[F] >= MIN_AMT) & info["common"] & (info["market"].fillna("?") != "KONEX")
        U = base[base].index
        # 그해 성과
        px = c.iloc[iF:iE + 1][U]
        full = px.count() >= 0.9 * len(px)
        m = compute(px.loc[:, full], idx_ret, rf, info["market"])
        sc = sum(m[k].rank(ascending=False) for k in ["PSR", "소르티노", "칼마5", "정보비율"]) / 4
        yr_ret = px.ffill().iloc[-1] / px.iloc[0] - 1
        df = pd.DataFrame(index=U)
        df["연도"] = Y
        df["종목명"] = info["name"].reindex(U)
        df["시장"] = info["market"].reindex(U)
        df["섹터"] = info["sector"].reindex(U)
        df["그해수익"] = yr_ret
        df["그해샤프"] = m["샤프"].reindex(U)
        df["점수순위"] = sc.reindex(U)
        df["시장상위"] = False
        for mk in ["KOSPI", "KOSDAQ"]:
            s = df.loc[df["시장"] == mk, "점수순위"].dropna().nsmallest(20).index
            df.loc[s, "시장상위"] = True
        df["섹터상위"] = False
        for sec, g in df[df["섹터"].notna()].groupby("섹터"):
            s = g["점수순위"].dropna().nsmallest(3).index
            df.loc[s, "섹터상위"] = True
        # 차트 특징 (F 기준)
        cF = c.loc[F, U]
        df["12개월수익_최근1개월제외"] = c.iloc[iF - 21][U] / c.iloc[iF - 252][U] - 1
        df["직전1개월수익"] = cF / c.iloc[iF - 21][U] - 1
        df["52주고점대비"] = cF / c.iloc[iF - 251:iF + 1][U].max() - 1
        df["200일선대비"] = cF / c.iloc[iF - 199:iF + 1][U].mean() - 1
        df["60일변동성"] = vol60.loc[F, U]
        df["거래대금증가_20대120"] = amt20.loc[F, U] / amt120.loc[F, U]
        df["3년고점대비"] = cF / c.iloc[max(iF - 755, 0):iF + 1][U].max() - 1
        df["log거래대금"] = np.log10(amt20.loc[F, U])
        df["주가수준_log"] = np.log10(cF)  # 수정주가라 과거는 실제 가격과 다를 수 있음(참고)
        # 시가총액: 전년 4월 말 시총 × (F 종가 ÷ 4월 말 종가)
        apr = mc[mc["date"].dt.year == Y - 1]
        if not apr.empty:
            d0 = apr["date"].iloc[0]
            d0 = dates[dates <= d0][-1]
            a = apr.set_index("code")["mcap"].reindex(U)
            df["시가총액억"] = a * cF / c.loc[d0, U]
        else:
            df["시가총액억"] = np.nan
        df["log시총"] = np.log10(df["시가총액억"])
        # 재무 (Y−2 연간, Y−3 대비)
        def get(fy, col):
            k = pd.MultiIndex.from_arrays([U, np.full(len(U), fy)])
            return pd.Series(fs[col].reindex(k).values, index=U) if col in fs.columns else pd.Series(np.nan, index=U)
        if Y - 2 >= fs.index.get_level_values(1).min():
            s2, s3 = get(Y - 2, "sales"), get(Y - 3, "sales")
            o2, o3 = get(Y - 2, "op"), get(Y - 3, "op")
            n2, e2 = get(Y - 2, "ni"), get(Y - 2, "equity")
            l2, as2, cfo2 = get(Y - 2, "liab"), get(Y - 2, "assets"), get(Y - 2, "cfo")
            df["매출증가율"] = s2 / s3 - 1
            df["영업이익증가율"] = np.where(o3 > 0, o2 / o3 - 1, np.nan)
            df["영업이익률"] = o2 / s2
            df["흑자전환"] = np.where(o2.notna() & o3.notna(), ((o3 <= 0) & (o2 > 0)).astype(float), np.nan)
            df["적자"] = np.where(o2.notna(), (o2 <= 0).astype(float), np.nan)
            df["ROE"] = np.where(e2 > 0, n2 / e2, np.nan)
            df["부채비율"] = np.where(e2 > 0, l2 / e2, np.nan)
            df["PBR"] = np.where(e2 > 0, df["시가총액억"] / e2, np.nan)
            df["PER"] = np.where(n2 > 0, df["시가총액억"] / n2, np.nan)
            df["영업현금흐름_자산"] = cfo2 / as2
            # 사후 참고: 그해 영업이익(Y) vs 전년(Y−1)
            o1, o0 = get(Y - 1, "op"), get(Y, "op")
            df["사후_그해영업이익증가"] = np.where(o1 > 0, o0 / o1 - 1, np.nan)
            df["사후_그해흑자전환"] = np.where(o1.notna() & o0.notna(), ((o1 <= 0) & (o0 > 0)).astype(float), np.nan)
        rows.append(df.reset_index().rename(columns={"index": "종목코드", "code": "종목코드"}))
        print(Y, len(U), int(df["시장상위"].sum()), int(df["섹터상위"].sum()), flush=True)
    P = pd.concat(rows, ignore_index=True)
    P.to_pickle(OUT / "panel.pkl")
    print(P.shape)


if __name__ == "__main__":
    main()
