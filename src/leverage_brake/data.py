# -*- coding: utf-8 -*-
"""레버리지 적립식 + 브레이크 실험 데이터 (DB만 읽음, KRX 요청 없음)

- 지수 일봉·환율·현금 금리·거시: ichimoku_lab 데이터(같은 DB 원본)를 그대로 재사용
- 실제 ETF(QQQ·QLD·TQQQ·SPY·SSO·UPRO) 수정종가: us_price → 합성 레버리지 검증용
- 나스닥100 배당: QQQ 수정종가 ÷ 종가로 배당일 수익을 구해 1999년 이후 그대로, 그 전은 연 0.6% 가정
- 합성 L배 일간 수익 = L × (지수 수익 + 배당) − (L − 1) × (전날 단기금리 + 차입 가산 0.4%) / 252 − 보수 / 252
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
sys.path.insert(0, str(QUANT / "backfill"))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("ichi_data", QUANT / "strategies" / "ichimoku_lab" / "data.py")
ichi_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ichi_data)
from bf_common import connect  # noqa: E402

CACHE = QUANT / "cache" / "leverage_brake.pkl"
FEE = {1: 0.0020, 2: 0.0095, 3: 0.0095}
SPREAD = 0.004
DIV_BEFORE_QQQ = 0.006


def _etf(con, tickers):
    ph = ",".join(["%s"] * len(tickers))
    cur = con.cursor()
    cur.execute(f"SELECT `날짜`, `티커`, `종가`, `수정종가` FROM us_price WHERE `티커` IN ({ph})", tickers)
    df = pd.DataFrame(list(cur.fetchall()), columns=["d", "t", "c", "adj"])
    cur.close()
    df["d"] = pd.to_datetime(df["d"])
    for k in ("c", "adj"):
        df[k] = pd.to_numeric(df[k], errors="coerce")
    return df


def build():
    d = ichi_data.load()
    con = connect()
    etf = _etf(con, ["QQQ", "QLD", "TQQQ", "SPY", "SSO", "UPRO"])
    con.close()
    real = etf.pivot_table(index="d", columns="t", values="adj").sort_index()
    close = etf.pivot_table(index="d", columns="t", values="c").sort_index()
    # 배당 수익(배당락일) = 수정종가 수익 ÷ 종가 수익 − 1
    div = {}
    for etf_t in ("QQQ", "SPY"):
        a, c = real[etf_t].dropna(), close[etf_t].dropna()
        x = (a / a.shift(1)) / (c / c.shift(1)) - 1
        div[etf_t] = x.clip(lower=0).fillna(0)
    out = {"ichi": d, "real": real, "div": div}
    pd.to_pickle(out, CACHE)
    return out


def load(rebuild=False):
    if CACHE.exists() and not rebuild:
        return pd.read_pickle(CACHE)
    return build()


def index_frame(D, t, div_from=None, div_const=0.0):
    """지수 일별: 종가, 시가, 가격 수익, 배당 수익, 현금 금리(연 %), VIX, 거시"""
    d = D["ichi"]
    x = d["ohlcv"][t].copy()
    rk = d["index"][t][2]
    f = pd.DataFrame(index=x.index)
    f["c"], f["o"], f["v"] = x["c"], x["o"], x["v"]
    f["r"] = x["c"].pct_change()
    if div_from is not None:
        dv = D["div"][div_from].reindex(f.index).fillna(0.0)
        first = D["div"][div_from].index[0]
        dv[f.index < first] = div_const / 252
        f["div"] = dv
    else:
        f["div"] = div_const / 252
    rate = d["rate"][rk]
    f["rf"] = rate.reindex(rate.index.union(f.index)).ffill().reindex(f.index)
    m = d["macro"]
    m = m.reindex(m.index.union(f.index)).ffill().reindex(f.index)
    f["VIX"] = m["VIX"].shift(-1)  # ichimoku 캐시는 하루 늦춘 값 → 당일 값으로 되돌림(신호는 다음 날 체결)
    f["T10Y3M"] = m["T10Y3M"]
    f["BAA10Y"] = m["BAA10Y"]
    f["NFCI"] = m["NFCI"]
    f["cur"] = d["index"][t][1]
    fx = d["fx_usd"][f["cur"].iloc[0]] / d["fx_usd"]["KRW"]
    f["krw_per_unit"] = fx.reindex(fx.index.union(f.index)).ffill().reindex(f.index)
    return f


def synth(f, L, fee=None, spread=SPREAD):
    """합성 L배 일간 수익 (현지 통화)"""
    fee = FEE[L] if fee is None else fee
    rf = (f["rf"].shift(1).bfill() / 100)
    base = f["r"].fillna(0) + f["div"]
    return L * base - (L - 1) * (rf + spread) / 252 - fee / 252


def cash_ret(f):
    return (f["rf"].shift(1).bfill() / 100 / 252)


def validate(D):
    """합성 vs 실제 ETF: 같은 기간 연수익률·일간 상관·누적 비율"""
    f = index_frame(D, "^NDX", "QQQ", DIV_BEFORE_QQQ)
    g = index_frame(D, "^GSPC", "SPY", 0.02)
    rows = []
    for name, ff, L, tk in [("QQQ", f, 1, "QQQ"), ("QLD", f, 2, "QLD"), ("TQQQ", f, 3, "TQQQ"),
                            ("SPY", g, 1, "SPY"), ("SSO", g, 2, "SSO"), ("UPRO", g, 3, "UPRO")]:
        s = synth(ff, L, fee=0.0009 if tk == "SPY" else None)
        a = D["real"][tk].dropna()
        ra = a.pct_change().dropna()
        idx = ra.index.intersection(s.index)
        ra, rs = ra.loc[idx], s.loc[idx]
        yrs = len(idx) / 252
        ca, cs = (1 + ra).prod() ** (1 / yrs) - 1, (1 + rs).prod() ** (1 / yrs) - 1
        rows.append({"상품": tk, "시작": idx[0].date(), "끝": idx[-1].date(), "실제 연수익률": ca, "합성 연수익률": cs,
                     "차이(%p)": (cs - ca) * 100, "일간 상관": np.corrcoef(ra, rs)[0, 1],
                     "누적 합성÷실제": (1 + rs).prod() / (1 + ra).prod()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    D = build()
    v = validate(D)
    v.to_csv(HERE / "results" / "validate_synthetic.csv", index=False, encoding="utf-8-sig")
    print(v.round(4).to_string())
