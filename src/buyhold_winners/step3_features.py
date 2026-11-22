# -*- coding: utf-8 -*-
"""3단계: 산 시점(매년 4월 마지막 거래일)에 알 수 있던 특징 패널 → work/features.pkl
- 가격·거래: 그날 종가까지
- KRX PER·배당: 그날 공표 값
- 재무(DART 연간): 직전 사업연도(Y−1, 3월 말까지 공시) — 2014년 매수부터, 증가율은 2015년 매수부터
- 과거 3년 성과지표: 매수일 직전 3년(756거래일) 창에 같은 지표 함수 적용
"""
import sys
import warnings

import numpy as np
import pandas as pd

import data as D
from metrics import cohort_metrics

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

PAST_KEEP = ["샤프", "CAGR", "MDD", "칼마", "R2", "월왜도", "꼬리비율", "상승포착", "하락포착", "젠센알파", "정보비율",
             "월승률", "최장물림년", "최고배수"]


def main():
    c, amt = D.load_prices()
    dates = c.index
    kospi = D.load_kospi(dates)
    rf = D.load_rf(dates)
    info = D.load_info()
    panel = D.load_panel()
    fs = D.load_dart()
    r = c.pct_change(fill_method=None)
    first_valid = c.apply(lambda s: s.first_valid_index())
    rows = []
    for Y in sorted(panel["연도"].unique()):
        P = panel[panel["연도"] == Y].set_index("종목코드")
        b = P["매수일"].iloc[0]
        b = dates[dates <= b][-1]
        ib = dates.get_loc(b)
        U = [u for u in P.index if u in c.columns and pd.notna(c.at[b, u])]
        P = P.loc[U]
        F = pd.DataFrame(index=pd.Index(U, name="종목코드"))
        F["연도"] = Y
        F["log시총"] = np.log10(P["mcap"])
        for k in ["회전율", "베타", "MAX", "200일선대비", "변동성60일", "WR10", "모멘텀12_1", "ROE", "PBR"]:
            F[k] = P[k]
        F["log거래대금"] = np.log10(P["거래대금억"])
        # 바이오·코스닥·업종: 상장폐지 종목은 업종·시장 정보가 비어 있어(listing_info) 생존 여부가 새어 나감 → 모형·비교에서 뺌
        cb = c.loc[b, U]
        for nm, k in [("수익1개월", 21), ("수익3개월", 63), ("수익6개월", 126), ("수익36개월", 756)]:
            F[nm] = cb / c.iloc[max(ib - k, 0)][U] - 1 if ib - k >= 0 else np.nan
        F["52주고점대비"] = cb / c.iloc[ib - 251:ib + 1][U].max() - 1
        F["52주저점대비"] = cb / c.iloc[ib - 251:ib + 1][U].min() - 1
        F["3년고점대비"] = cb / c.iloc[max(ib - 755, 0):ib + 1][U].max() - 1
        F["상장연차"] = (b - first_valid.reindex(U)).dt.days / 365.25
        # log주가 제외: 수정주가라 나중 액면분할(↓)·감자(↑)가 과거 가격 수준에 반영됨 = 미래정보
        a1 = amt.iloc[ib - 251:ib + 1][U]
        F["무거래일비율"] = (a1.fillna(0) <= 0).mean()
        ill = (r.iloc[ib - 251:ib + 1][U].abs() / a1.where(a1 > 0)).mean()
        F["log비유동성"] = np.log10(ill * 1e8)
        F["거래대금증가_20대120"] = a1.iloc[-20:].mean() / amt.iloc[ib - 119:ib + 1][U].mean()
        F["업종"] = info["업종"].reindex(U).values      # 참고용(상장폐지 종목은 대부분 비어 있음)
        # KRX PER·배당
        kf = D.load_krx_fund(b)
        if kf is not None:
            per = kf["PER"].reindex(U)
            F["PER"] = per.where(per > 0)
            F["E/P"] = np.where(per > 0, 1 / per, np.where(kf["EPS"].reindex(U) < 0, -0.0001, np.nan))
            F["EPS적자"] = (kf["EPS"].reindex(U) < 0).astype(float).where(kf["EPS"].reindex(U).notna())
            F["배당수익률"] = kf["DIV"].reindex(U) / 100.0
        # 과거 3년 성과지표 (3년 전 가격이 있는 종목만)
        if ib >= 756:
            pw = c.iloc[ib - 756:ib + 1][U]
            ok = pw.iloc[0].notna() & (pw.notna().mean() > 0.9)
            if ok.sum() > 10:
                pm, _, _ = cohort_metrics(pw.loc[:, ok], kospi.iloc[ib - 756:ib + 1], rf.iloc[ib - 756:ib + 1], 3)
                for k in PAST_KEEP:
                    F[f"과거3년_{k}"] = pm[k].reindex(U)
        # DART 연간 (Y−1, Y−2)
        def g(fy, col):
            k = pd.MultiIndex.from_arrays([U, np.full(len(U), fy)])
            return pd.Series(fs[col].reindex(k).values, index=U, dtype=float)
        fy = Y - 1
        if fy >= 2013:
            s1, o1, n1 = g(fy, "sales"), g(fy, "op"), g(fy, "ni")
            e1, l1, a_1, cfo1 = g(fy, "equity"), g(fy, "liab"), g(fy, "assets"), g(fy, "cfo")
            ca1, cl1, inv1, cap1, ltd1 = g(fy, "ca"), g(fy, "cl"), g(fy, "inv"), g(fy, "capex"), g(fy, "ltd")
            mc = P["mcap"]            # 억 원 (DART 금액도 억 원)
            F["영업이익률"] = o1 / s1.where(s1 > 0)
            F["부채비율"] = l1 / e1.where(e1 > 0)
            F["영업현금흐름_자산"] = cfo1 / a_1
            F["발생액_자산"] = (n1 - cfo1) / a_1
            F["설비투자_자산"] = cap1.abs() / a_1
            F["유동비율"] = ca1 / cl1.where(cl1 > 0)
            F["장기부채_자산"] = ltd1 / a_1
            F["매출_시총"] = s1 / mc
            F["영업이익_시총"] = o1 / mc
            F["영업적자"] = (o1 <= 0).astype(float).where(o1.notna())
            F["자산총계_log"] = np.log10(a_1.where(a_1 > 0))
            if fy - 1 >= 2013:
                s2, o2, inv2, a_2 = g(fy - 1, "sales"), g(fy - 1, "op"), g(fy - 1, "inv"), g(fy - 1, "assets")
                F["매출증가율"] = s1 / s2.where(s2 > 0) - 1
                F["영업이익증가율"] = np.where(o2 > 0, o1 / o2 - 1, np.nan)
                F["흑자전환"] = ((o2 <= 0) & (o1 > 0)).astype(float).where(o1.notna() & o2.notna())
                F["영업이익률변화"] = F["영업이익률"] - o2 / s2.where(s2 > 0)
                F["재고증가_매출증가차"] = (inv1 / inv2.where(inv2 > 0) - 1) - F["매출증가율"]
                F["자산증가율"] = a_1 / a_2.where(a_2 > 0) - 1
        rows.append(F.reset_index())
        print(Y, len(U), F.shape[1], flush=True)
    X = pd.concat(rows, ignore_index=True)
    X.to_pickle(D.WORK / "features.pkl")
    print(X.shape)
    print(X.notna().groupby(X["연도"]).mean().T.round(2).iloc[:, ::5].to_string())


if __name__ == "__main__":
    main()
