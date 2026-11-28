# -*- coding: utf-8 -*-
"""11단계: 종합 - 첫 10 도달 즉시 매수 vs 확인 신호를 기다렸다 매수

같은 출발선 비교: 각 첫 10 도달 신호일(3단계 이벤트)마다 1을 들고 시작해서, 신호 다음 거래일부터 N거래일(126·252) 뒤 자산을 비교
- 즉시: 신호 다음 거래일 종가에 전액 매수
- 확인 A(VIX 역전 해소): 신호일 20거래일 전 ~ 이후 사이 VIX÷VIX3M 이 1을 넘은 적이 있고, 신호일 이후 처음으로 1 이하로 돌아온 날
          (신호일에 이미 역전 해소 상태이고 직전 20일 안에 역전이 있었으면 신호일 자체) → 다음 거래일 매수
- 확인 B(츠바이크): 신호일 이후 첫 츠바이크 브레스 쓰러스트(7단계 규칙, 미국 종목) → 다음 거래일 매수
- 확인 A 또는 B 중 먼저 오는 날
- 기다리는 동안은 현금(DFF 이자). 평가 기간 안에 확인이 안 오면 끝까지 현금
대상: S&P500·나스닥100, 1배·3배 합성
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import data  # noqa: E402
from step07_zweig_us import zweig_signals  # noqa: E402

RES = HERE / "results"


def confirm_vix(ratio, ev_day, look_back=20, max_wait=252):
    idx = ratio.index
    i0 = idx.searchsorted(ev_day)
    inverted = (ratio.iloc[max(0, i0 - look_back):i0 + 1] > 1).any()
    for j in range(i0, min(len(idx), i0 + max_wait)):
        if ratio.iloc[j] > 1:
            inverted = True
        elif inverted and ratio.iloc[j] <= 1:
            return idx[j]
    return None


def wealth(px, dff, buy_day, start_i, end_i):
    """start_i(진입 가능 첫날) 에 1 보유. buy_day 의 다음 거래일 종가에 매수, 그 전에는 DFF 이자."""
    idx = px.index
    if buy_day is None:
        bi = None
    else:
        bi = max(idx.searchsorted(buy_day, side="right"), start_i)
    rate = dff.shift(1).fillna(0) / 100 / 252
    if bi is None or bi > end_i:
        return float(np.prod(1 + rate.iloc[start_i + 1:end_i + 1].values))
    cash = float(np.prod(1 + rate.iloc[start_i + 1:bi + 1].values))
    return cash * px.iloc[end_i] / px.iloc[bi]


def main():
    d = data.load()
    us = d["us"]
    fg = pd.read_csv(RES / "02_fg_index.csv", index_col=0, parse_dates=True)["fg6"]
    ev = C.first_reach(fg, 10, 25)
    ratio = (us["vix"] / us["vix3m"]).dropna()
    zsig, _ = zweig_signals(us["b_adv"].loc["2006-06-01":], us["b_dec"].loc["2006-06-01":])
    rows = []
    for e in ev:
        ca = confirm_vix(ratio, e)
        zb = zsig[zsig >= e]
        cb = zb[0] if len(zb) else None
        cab = min([x for x in (ca, cb) if x is not None], default=None)
        rows.append({"신호일": e, "확인A(VIX 해소)": ca, "확인B(츠바이크)": cb, "확인A또는B": cab})
    E = pd.DataFrame(rows)
    out, lines = [], []
    for k, name in (("spx", "S&P500"), ("ndx", "나스닥100")):
        px1 = us[k].ffill()
        for lev, px in (("1배", px1), ("3배", C.lev3(px1, us["DFF"]))):
            idx = px.index
            for _, r in E.iterrows():
                si = idx.searchsorted(r["신호일"], side="right")
                for N in (126, 252):
                    ei = si + N
                    if ei >= len(idx):
                        continue
                    rec = {"지수": name, "배수": lev, "기간": N, "신호일": r["신호일"].date()}
                    rec["즉시"] = wealth(px, us["DFF"], r["신호일"], si, ei) - 1
                    for col in ("확인A(VIX 해소)", "확인B(츠바이크)", "확인A또는B"):
                        bd = r[col] if pd.notna(r[col]) else None
                        rec[col] = wealth(px, us["DFF"], bd, si, ei) - 1
                        rec[col + " 대기일"] = (idx.searchsorted(bd, side="right") - si) if bd is not None else np.nan
                    out.append(rec)
    T = pd.DataFrame(out)
    T.to_csv(RES / "11_confirm_events.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    E.to_csv(RES / "11_confirm_dates.csv", index=False, encoding="utf-8-sig")
    srows = []
    for (name, lev, N), g in T.groupby(["지수", "배수", "기간"], sort=False):
        s = {"지수": name, "배수": lev, "기간": N, "이벤트 수": len(g)}
        for col in ("즉시", "확인A(VIX 해소)", "확인B(츠바이크)", "확인A또는B"):
            s[col + " 중간값"] = g[col].median()
            s[col + " 평균"] = g[col].mean()
            if col != "즉시":
                s[col + " 즉시보다 나은 비율"] = (g[col] > g["즉시"]).mean()
        srows.append(s)
    S = pd.DataFrame(srows)
    S.to_csv(RES / "11_confirm_summary.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    lines.append(f"확인 A 성립 {E['확인A(VIX 해소)'].notna().sum()}/{len(E)}, 확인 B 성립 {E['확인B(츠바이크)'].notna().sum()}/{len(E)}")
    for _, s in S.iterrows():
        lines.append(f"[{s['지수']} {s['배수']} {s['기간']}일] 즉시 중간 {s['즉시 중간값']:.1%}/평균 {s['즉시 평균']:.1%} | "
                     f"VIX해소 {s['확인A(VIX 해소) 중간값']:.1%}/{s['확인A(VIX 해소) 평균']:.1%} (나음 {s['확인A(VIX 해소) 즉시보다 나은 비율']:.0%}) | "
                     f"츠바이크 {s['확인B(츠바이크) 중간값']:.1%}/{s['확인B(츠바이크) 평균']:.1%} | "
                     f"A또는B {s['확인A또는B 중간값']:.1%}/{s['확인A또는B 평균']:.1%} (나음 {s['확인A또는B 즉시보다 나은 비율']:.0%})")
    (RES / "11_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    for x in lines:
        print(x)


if __name__ == "__main__":
    main()
