# -*- coding: utf-8 -*-
"""6단계: 신용 필터 (BAA − 10년 국채 금리차, 발표 시차 1거래일)

규칙(그날 확인된 값으로 정하고 다음 날 적용, 편도 0.05%, 현금 = DFF 이자)
- A 확대폭: 금리차 20거래일 변화 > +0.20%p 이면 현금
- B 수준  : 금리차가 직전 1년(252일) 상위 10% 이상이면 현금
- A 또는 B: 둘 중 하나라도 걸리면 현금
- 확대폭 문턱 0.10·0.30%p 도 함께(강건성 일부)
S&P500·나스닥100, 1배·3배 합성. 매수 후 보유와 비교. 기간 2007-01 ~ 2026-11-17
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


def main():
    d = data.load()
    us = d["us"]
    sp = d["fred_lagged"]["BAA10Y"]            # 다음 날 아침에 아는 값
    chg = sp - sp.shift(20)
    q90 = sp.rolling(252, min_periods=200).quantile(0.90)
    rules = {}
    for th in (0.10, 0.20, 0.30):
        rules[f"확대폭>{th:.2f}%p"] = (chg <= th)
    rules["1년 상위10%"] = (sp < q90)
    rules["확대폭>0.20 또는 상위10%"] = (chg <= 0.20) & (sp < q90)
    lines, rows, eqs, yr = [], [], {}, {}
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
            for rn, ok in rules.items():
                s = ok.astype(float).reindex(ar.index).fillna(1)
                r, pos = C.backtest(s, ar, us["DFF"].reindex(ar.index))
                rows.append({"지수": name, "배수": lev, "전략": rn, **C.metrics(r, ar, us["DFF"], pos)})
                if rn == "확대폭>0.20 또는 상위10%":
                    eqs[(name, lev, rn)] = (1 + r).cumprod()
                    yr[f"{name} {lev} {rn}"] = r
    M = pd.DataFrame(rows)
    M.to_csv(RES / "06_credit_metrics.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    C.yearly(yr).to_csv(RES / "06_credit_yearly.csv", encoding="utf-8-sig", float_format="%.4f")
    for _, r in M.iterrows():
        extra = f", 비중 {r['주식 비중 평균']:.0%}, 거래 {int(r['거래 수'])}" if pd.notna(r.get("주식 비중 평균")) else ""
        lines.append(f"[{r['지수']} {r['배수']}] {r['전략']}: CAGR {r['CAGR']:.1%}, MDD {r['MDD']:.1%}, 샤프 {r['샤프']:.2f}, "
                     f"알파 {r['연 알파']:.1%} (t {r['알파 t값']:.2f}){extra}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for j, k in enumerate(("S&P500", "나스닥100")):
        for lev, ls in (("1배", "-"), ("3배", "--")):
            ax[j].plot(eqs[(k, lev, "보유")], color="gray", ls=ls, lw=0.9, label=f"{lev} 보유")
            ax[j].plot(eqs[(k, lev, "확대폭>0.20 또는 상위10%")], color="#1f6f8b", ls=ls, lw=0.9, label=f"{lev} 신용 필터")
        ax[j].set_yscale("log")
        ax[j].set_title(f"{k}: 신용 금리차 필터")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "06_credit_filter.png", dpi=130)
    plt.close(fig)
    (RES / "06_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    for s in lines:
        print(s)


if __name__ == "__main__":
    main()
