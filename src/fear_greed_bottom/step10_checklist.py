# -*- coding: utf-8 -*-
"""10단계: 4개 조건 위험 체크리스트 → 3개 이상이면 현금, 월 리밸런싱

조건(그날 종가·전날 발표값으로 판단)
 1 시장 폭 누적선 하락 전환 : 상승−하락 종목 수 누적선이 50일 평균 아래 (미국 us_price, 생존편향 있음)
 2 신용 금리차 확대          : BAA−10년 금리차(발표 시차 1일)가 63일 평균 위
 3 구리 약세                 : 구리 선물 종가가 200일 이동평균 아래
 4 기준금리 상승             : 연방기금 실효금리(DFF, 시차 1일)가 63거래일 전보다 높음
규칙
- 매달 마지막 거래일에 조건 수를 세고 3개 이상이면 다음 거래일부터 한 달간 현금(DFF 이자), 아니면 주식 100%
- 비교판: 매일 판단 / 2개 이상이면 현금
- S&P500·나스닥100, 1배·3배 합성, 편도 0.05%. 2007-01 ~ 2026-11-17
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import data  # noqa: E402

RES = HERE / "results"
CH = HERE / "charts"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def conditions(d):
    us, fl = d["us"], d["fred_lagged"]
    c = pd.DataFrame(index=us.index)
    ad = (us["b_adv"] - us["b_dec"]).fillna(0).cumsum()
    c["시장 폭 하락"] = ad < ad.rolling(50, min_periods=45).mean()
    sp = fl["BAA10Y"]
    c["신용 확대"] = sp > sp.rolling(63, min_periods=55).mean()
    cu = us["copper"]
    c["구리 200일선 아래"] = cu < cu.rolling(200, min_periods=180).mean()
    ff = fl["DFF"]
    c["기준금리 상승"] = ff > ff.shift(63)
    return c


def monthly(sig_daily):
    """매달 마지막 거래일 값을 다음 달 내내 유지 (backtest 가 하루 더 밀어 다음 거래일부터 적용)"""
    s = sig_daily.copy()
    last = s.index.to_series().groupby(s.index.to_period("M")).transform("max") == s.index.to_series()
    return s.where(last).ffill()


def main():
    d = data.load()
    us = d["us"]
    cond = conditions(d).loc["2006-01-01":]
    cnt = cond.sum(axis=1)
    cond.assign(조건수=cnt).loc["2007":].to_csv(RES / "10_conditions.csv", encoding="utf-8-sig")
    variants = {
        "3개 이상 현금(월)": monthly((cnt < 3).astype(float)),
        "3개 이상 현금(매일)": (cnt < 3).astype(float),
        "2개 이상 현금(월)": monthly((cnt < 2).astype(float)),
    }
    lines = [f"조건별 참인 날 비중(2007~): " + ", ".join(f"{k} {v:.0%}" for k, v in cond.loc["2007":].mean().items()),
             f"3개 이상인 날 {(cnt.loc['2007':] >= 3).mean():.1%}, 2개 이상 {(cnt.loc['2007':] >= 2).mean():.1%}"]
    rows, eqs, yr = [], {}, {}
    for k, name in (("spx", "S&P500"), ("ndx", "나스닥100")):
        px = us[k].ffill()
        px3 = C.lev3(px, us["DFF"])
        for lev, p in (("1배", px), ("3배", px3)):
            ar = p.pct_change().loc["2007-01-01":]
            bh = ar.copy()
            bh.iloc[0] -= C.COST
            rows.append({"지수": name, "배수": lev, "전략": "매수 후 보유", **C.metrics(bh, ar, us["DFF"])})
            eqs[(name, lev, "보유")] = (1 + bh).cumprod()
            yr[f"{name} {lev} 보유"] = bh
            for vn, s in variants.items():
                s2 = s.reindex(ar.index).ffill().fillna(1)
                r, pos = C.backtest(s2, ar, us["DFF"].reindex(ar.index))
                rows.append({"지수": name, "배수": lev, "전략": vn, **C.metrics(r, ar, us["DFF"], pos)})
                if vn == "3개 이상 현금(월)":
                    eqs[(name, lev, vn)] = (1 + r).cumprod()
                    yr[f"{name} {lev} {vn}"] = r
    M = pd.DataFrame(rows)
    M.to_csv(RES / "10_checklist_metrics.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    C.yearly(yr).to_csv(RES / "10_checklist_yearly.csv", encoding="utf-8-sig", float_format="%.4f")
    for _, r in M.iterrows():
        extra = f", 비중 {r['주식 비중 평균']:.0%}, 거래 {int(r['거래 수'])}" if pd.notna(r.get("주식 비중 평균")) else ""
        lines.append(f"[{r['지수']} {r['배수']}] {r['전략']}: CAGR {r['CAGR']:.1%}, MDD {r['MDD']:.1%}, 샤프 {r['샤프']:.2f}, "
                     f"알파 {r['연 알파']:.1%} (t {r['알파 t값']:.2f}){extra}")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for j, k in enumerate(("S&P500", "나스닥100")):
        for lev, ls in (("1배", "-"), ("3배", "--")):
            ax[j].plot(eqs[(k, lev, "보유")], color="gray", ls=ls, lw=0.9, label=f"{lev} 보유")
            ax[j].plot(eqs[(k, lev, "3개 이상 현금(월)")], color="#7b5ea7", ls=ls, lw=0.9, label=f"{lev} 체크리스트")
        ax[j].set_yscale("log")
        ax[j].set_title(f"{k}: 4개 조건 중 3개 이상이면 현금(월)")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "10_checklist.png", dpi=130)
    plt.close(fig)
    (RES / "10_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    for s in lines:
        print(s)


if __name__ == "__main__":
    main()
