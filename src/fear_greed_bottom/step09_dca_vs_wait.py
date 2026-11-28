# -*- coding: utf-8 -*-
"""9단계: 2011년부터 나스닥100 월 적립 vs 현금으로 모았다가 '10 첫 도달일'에 한 번에 투자

- 매달 첫 거래일에 1(단위 금액)씩 넣는다. 2011-01 ~ 2026-11 (마지막 평가일 2026-11-17)
- 적립식: 넣는 날 종가에 바로 매수
- 대기식: 현금(DFF 이자, 전날 금리 일할)으로 쌓아 두다가 재구성 지수 첫 10 도달(25 위 → 10 아래) 신호일 다음 거래일 종가에 전액 매수.
  매수한 주식은 계속 보유, 이후 새 적립분은 다시 현금으로 쌓음. 끝날 때 남은 현금도 자산에 포함
- 비교판: 10 아래인 날이면 언제든(첫 도달이 아니어도) 다음 날 투자 / 문턱 15·5
- 대상: 나스닥100 가격지수(배당 없음)와 QQQ 수정종가(배당 포함), 3배 합성(가격지수 기준)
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
START = "2011-01-01"


def simulate(px, dff, buy_days, start=START):
    """buy_days: 대기 현금을 전액 투자하는 날(진입일). 반환: 적립식 자산, 대기식 자산(일별), 투자 횟수"""
    p = px.loc[start:].dropna()
    idx = p.index
    month_first = idx[~idx.to_period("M").duplicated()]
    rate = dff.shift(1).reindex(idx).fillna(0) / 100 / 252
    buy_set = set(buy_days)
    sh_d = sh_w = 0.0
    cash = 0.0
    eq_d, eq_w, n_buy = [], [], 0
    mf = set(month_first)
    for d in idx:
        cash *= (1 + rate.loc[d])
        if d in mf:
            sh_d += 1.0 / p.loc[d]
            cash += 1.0
        if d in buy_set and cash > 0:
            sh_w += cash / p.loc[d]
            cash = 0.0
            n_buy += 1
        eq_d.append(sh_d * p.loc[d])
        eq_w.append(sh_w * p.loc[d] + cash)
    return pd.Series(eq_d, idx), pd.Series(eq_w, idx), n_buy, len(month_first)


def entry_days(sig_days, idx):
    out = []
    for d in sig_days:
        i = idx.searchsorted(d, side="right")
        if i < len(idx):
            out.append(idx[i])
    return out


def main():
    d = data.load()
    us = d["us"]
    fg = pd.read_csv(RES / "02_fg_index.csv", index_col=0, parse_dates=True)["fg6"]
    con = data.connect()
    q = data._q(con, "SELECT `날짜` d, `수정종가` a FROM us_price WHERE `티커`='QQQ'")
    con.close()
    qqq = pd.Series(pd.to_numeric(q["a"]).values, pd.to_datetime(q["d"])).sort_index().reindex(us.index).ffill()
    ndx = us["ndx"].ffill()
    assets = {"나스닥100(가격)": ndx, "QQQ(배당 포함)": qqq, "나스닥100 3배 합성": C.lev3(ndx, us["DFF"])}
    rules = {
        "첫 10 도달(25 위→10 아래)": C.first_reach(fg, 10, 25),
        "10 아래인 모든 날": fg.index[fg < 10],
        "첫 15 도달(25 위→15 아래)": C.first_reach(fg, 15, 25),
        "첫 5 도달(25 위→5 아래)": C.first_reach(fg, 5, 25),
    }
    rows, lines, curves = [], [], {}
    for an, px in assets.items():
        idx = px.loc[START:].dropna().index
        for rn, sd in rules.items():
            sd = pd.DatetimeIndex(sd)
            sd = sd[sd >= pd.Timestamp(START) - pd.Timedelta(days=1)]
            ed, ew, nb, nm = simulate(px, us["DFF"], entry_days(sd, idx))
            rows.append({"대상": an, "대기 규칙": rn, "넣은 돈": nm, "적립식 최종": ed.iloc[-1], "대기식 최종": ew.iloc[-1],
                         "대기/적립 −1": ew.iloc[-1] / ed.iloc[-1] - 1, "일괄 투자 횟수": nb,
                         "적립식 MDD": (ed / ed.cummax() - 1).min(), "대기식 MDD": (ew / ew.cummax() - 1).min()})
            if rn.startswith("첫 10") and an.startswith("나스닥100(가격)"):
                curves = {"적립식": ed, "대기식": ew}
    T = pd.DataFrame(rows)
    T.to_csv(RES / "09_dca_vs_wait.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for _, r in T.iterrows():
        lines.append(f"[{r['대상']}] {r['대기 규칙']}: 넣은 돈 {r['넣은 돈']}, 적립식 {r['적립식 최종']:.1f} vs 대기식 {r['대기식 최종']:.1f} "
                     f"→ 대기식 {r['대기/적립 −1']:+.1%} (일괄 {r['일괄 투자 횟수']}번)")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, c in (("적립식", "#1f3b5c"), ("대기식", "#c0504d")):
        ax.plot(curves[k], color=c, lw=1, label=k)
    ax.set_title("나스닥100 매달 1씩: 바로 적립 vs 현금으로 모았다가 첫 10 도달일에 투자")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CH / "09_dca_vs_wait.png", dpi=130)
    plt.close(fig)
    (RES / "09_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    for s in lines:
        print(s)


if __name__ == "__main__":
    main()
