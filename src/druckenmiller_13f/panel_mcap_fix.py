# -*- coding: utf-8 -*-
"""S&P500 분기 패널(panel_ranked.pkl) 시가총액 고침 — 2026-11-24 실행 목록 2-20(greenberg_value) 실행 중 발견.

문제: fundamentals.snapshot 의 shares_out 은 dei:EntityCommonStockSharesOutstanding 를 (계정, 날짜)마다 한 줄만 남겨
 (1) 주식 종류가 여럿인 회사(CMCSA·V·GOOGL 등)는 한 종류만 잡히고,
 (2) 분할 직후에는 다음 공시 전까지 분할 전 주식 수가 남아 '분할 뒤 실제 종가 × 분할 전 주식 수'가 된다(예: AAPL 2020-09-30 시총 4,950억 달러, 실제 약 2조).
 → mcap·ey·bm·fcf_yield·ps 와 그 백분위가 틀린 행이 생김.
고침: t0 마다 공시일 ≤ t0 인 자료만으로
  a) 희석 가중평균 주식 수(us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding, 분기 또는 연간, 가장 늦은 기간) — 모든 주식 종류를 보통주 환산으로 합친 값
  b) 없으면 같은 기간 순이익 ÷ 희석 EPS
  기간 끝 ~ t0 사이 분할비를 곱해 맞춘 뒤, 옛 시총과 10% 넘게 다르면 새 값을 씀.
  (처음엔 dei 종류 합계를 쓰려 했으나 캐시의 dei 값이 오래된 한 값만 반복되거나 같은 값이 두 번 더해지는 경우가 있어 버림.)
  시총 = 고친 주식 수 × t0 실제 종가(panel 'close', 분할 전 원래 가격). 이 값으로 ey·bm·fcf_yield·ps 와 백분위를 다시 계산.
원본 panel_ranked.pkl 은 건드리지 않고 results/panel_ranked_mcapfix.pkl 로 저장. 실행: python panel_mcap_fix.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
FS = QUANT / "cache" / "druck13f" / "fs"
SP = QUANT / "cache" / "druck13f" / "splits"
DEI = "dei:EntityCommonStockSharesOutstanding"
DIL = "us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding"
NI = "us-gaap:NetIncomeLoss"
EPS = "us-gaap:EarningsPerShareDiluted"


def load_fs(cik):
    p = FS / f"{int(cik)}.csv.gz"
    if not p.exists():
        return None
    d = pd.read_csv(p, usecols=["concept", "unit", "start", "end", "val", "filed"])
    d = d[d["concept"].isin([DEI, DIL, NI, EPS])].copy()
    for c in ("start", "end", "filed"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d["dur"] = (d["end"] - d["start"]).dt.days
    return d


def load_splits(t):
    p = SP / f"{t}.pkl"
    if not isinstance(t, str) or not p.exists():
        return pd.Series(dtype=float)
    s = pd.read_pickle(p)
    if len(s):
        s.index = pd.to_datetime(s.index).tz_localize(None)
    return s.astype(float)


def split_fac(s, a, b):
    if a is None or not len(s):
        return 1.0
    x = s[(s.index > a) & (s.index <= b)]
    return float(np.prod(x.values)) if len(x) else 1.0


def shares_at(d, sp, t0):
    """공시일 ≤ t0 자료로 주식 수 후보: ① 희석 가중평균 주식 수(가장 늦은 분기·연간) ② 순이익 ÷ 희석 EPS(같은 기간).
    둘 다 기간 끝 ~ t0 사이 분할비를 곱함. 기간 끝이 t0 보다 400일 넘게 전이면 버림."""
    out = dict(sh_dil=np.nan, sh_eps=np.nan, sh_fix=np.nan, sh_src="")
    if d is None:
        return out
    x = d[(d["filed"] <= t0) & d["dur"].between(75, 380)]
    x = x.sort_values("filed").groupby(["concept", "start", "end"]).tail(1)
    b = x[x["concept"] == DIL]
    if len(b):
        b = b.sort_values(["end", "dur"]).iloc[-1]
        if (t0 - b["end"]).days <= 400 and b["val"] > 0:
            out["sh_dil"] = b["val"] * split_fac(sp, b["end"], t0)
    ni = x[x["concept"] == NI].set_index(["start", "end"])["val"]
    ep = x[x["concept"] == EPS].set_index(["start", "end"])["val"]
    j = pd.concat([ni.rename("ni"), ep.rename("eps")], axis=1, join="inner")
    j = j[j["eps"].abs() >= 0.05]
    if len(j):
        j = j.reset_index().sort_values(["end", "start"])
        r = j.iloc[-1]
        if (t0 - r["end"]).days <= 400:
            v = r["ni"] / r["eps"]
            if v > 0:
                out["sh_eps"] = v * split_fac(sp, r["end"], t0)
    if np.isfinite(out["sh_dil"]):
        out["sh_fix"], out["sh_src"] = out["sh_dil"], "희석"
    elif np.isfinite(out["sh_eps"]):
        out["sh_fix"], out["sh_src"] = out["sh_eps"], "순이익/EPS"
    return out


def main():
    P = pd.read_pickle(HERE / "results" / "panel_ranked.pkl")
    P["t0"] = pd.to_datetime(P["t0"])
    keys = P[["cik", "yf", "t0"]].drop_duplicates()
    rows = []
    for (cik, yf_), g in keys.groupby(["cik", "yf"], dropna=False):
        d = load_fs(cik) if pd.notna(cik) else None
        sp = load_splits(yf_)
        for t0 in g["t0"]:
            rows.append(dict(cik=cik, yf=yf_, t0=t0, **shares_at(d, sp, t0)))
    R = pd.DataFrame(rows)
    Q = P.merge(R, on=["cik", "yf", "t0"], how="left")
    Q["mcap_old"] = Q["mcap"]
    px = Q["close"]
    new = Q["sh_fix"] * px
    # 새 값을 쓰는 경우: 옛 값과 10% 넘게 다를 때만(10% 안이면 옛 dei 값이 더 최근이라 그대로).
    rr = new / Q["mcap_old"]
    use_new = new.notna() & (Q["mcap_old"].isna() | (rr - 1).abs().gt(0.10))
    Q["mcap"] = np.where(use_new, new, Q["mcap_old"])
    # 마지막 점검: 하루 거래대금 ÷ 시총(회전율)이 그 종목 평소(고른 값 기준 중앙)보다 4배 넘게 벗어나면 시총 없음 처리
    lo = np.log(Q["dollar_vol"] / Q["mcap"]).replace([np.inf, -np.inf], np.nan)
    z = (lo - lo.groupby([Q["src"], Q["yf"]]).transform("median")).abs()
    bad = z.fillna(0) > np.log(4)
    Q.loc[bad, "mcap"] = np.nan
    Q["mcap_fixed"] = use_new & ((Q["mcap"] / Q["mcap_old"] - 1).abs() > 0.001)
    Q["mcap_bad"] = bad
    usd = Q["fs_cur"] == "USD"
    fcf = Q["cfo_ttm"] - Q["capex_ttm"].fillna(0.0)
    Q["ps"] = (Q["mcap"] / Q["rev_ttm"]).where(usd & (Q["rev_ttm"] > 0))
    Q["ey"] = (Q["ni_ttm"] / Q["mcap"]).where(usd)
    Q["bm"] = (Q["eq"] / Q["mcap"]).where(usd)
    Q["fcf_yield"] = (fcf / Q["mcap"]).where(usd)
    for c in ["mcap", "ps", "ey", "bm", "fcf_yield"]:
        Q["pr_" + c] = Q.groupby(["t0", "src"])[c].rank(pct=True) * 100
    Q.to_pickle(HERE / "results" / "panel_ranked_mcapfix.pkl")
    S = Q[Q["src"] == "S&P500"].drop_duplicates(["t0", "yf"])
    ratio = (S["mcap"] / S["mcap_old"]).replace([np.inf, -np.inf], np.nan)
    print(f"S&P500 행 {len(S):,}, 새 시총으로 바꾼 행 {S['mcap_fixed'].mean():.1%}, 둘 다 이상해 시총 없음 처리 {S['mcap_bad'].mean():.1%}, "
          f"새 주식 수 출처 희석 {(S['sh_src'] == '희석').mean():.1%}·순이익/EPS {(S['sh_src'] == '순이익/EPS').mean():.1%}")
    print(f"참고: 영업현금흐름은 있는데 설비투자 계정이 없는 행 {(S['cfo_ttm'].notna() & S['capex_ttm'].isna()).mean():.1%} — 이 행의 fcf_yield 는 원본 정의대로 설비투자 0으로 계산됨(과대). 쓰는 쪽에서 설비투자 있는 행만 쓸 것.")
    print(f"새 시총 / 옛 시총: 중앙 {ratio.median():.3f}, ±10% 넘게 바뀐 행 {((ratio - 1).abs() > 0.1).mean():.1%}, 2배 이상 {(ratio >= 2).mean():.1%}, 0.5배 이하 {(ratio <= 0.5).mean():.1%}")
    big = S.assign(r=ratio).loc[ratio.sort_values(ascending=False).index[:15]]
    print("가장 크게 바뀐 행: " + "; ".join(f"{r.yf} {r.t0.date()} {r.mcap_old / 1e9:,.0f}→{r.mcap / 1e9:,.0f}억$×10" for r in big.itertuples()))
    for t, dt in [("AAPL", "2020-09-30"), ("AAPL", "2012-03-31"), ("CMCSA", "2026-03-31"), ("V", "2015-03-31"), ("GOOGL", "2018-03-31"),
                  ("NVDA", "2021-09-30"), ("EOG", "2020-03-31"), ("MSFT", "2026-03-31"), ("TSLA", "2020-12-31"), ("AMZN", "2022-09-30")]:
        z = S[(S.yf == t) & (S.t0 == pd.Timestamp(dt))]
        if len(z):
            z = z.iloc[0]
            print(f"  {t} {dt}: 주식 수 옛 {z['shares_out'] / 1e9:.2f}B → 새 {z['sh_fix'] / 1e9:.2f}B({z['sh_src']}), 종가 {z['close']:.1f}, 시총 {z['mcap_old'] / 1e9:,.0f} → {z['mcap'] / 1e9:,.0f} 십억 달러, FCF 수익률 {z['fcf_yield']:.1%}")


if __name__ == "__main__":
    main()
