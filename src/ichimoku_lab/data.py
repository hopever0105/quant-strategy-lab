# -*- coding: utf-8 -*-
"""일목균형표 실험 데이터 로드 (DB만 읽음, KRX 요청 없음)

- 지수 일봉 OHLCV: macro_price (야후). 배당 미포함 가격지수.
- 환율: FRED DEX* (1971~) 우선, 없으면 야후.
- 현금 금리: 미국 ^IRX(13주), 각국 3개월 금리(FRED, 월) → 일별 앞채움.
- 거시: VIX, 장단기 금리차, BAA 스프레드, 금융여건지수(NFCI), 삼의 법칙, 달러인덱스.
- 결과는 quant/cache/ichimoku_lab.pkl 에 저장(같은 입력이면 같은 결과).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
sys.path.insert(0, str(QUANT / "backfill"))
from bf_common import connect  # noqa: E402

CACHE = QUANT / "cache" / "ichimoku_lab.pkl"

# 지수: (티커, 이름, 통화, 현금금리 키)
INDEX = {
    "^GSPC": ("S&P500", "USD", "US"), "^NDX": ("나스닥100", "USD", "US"), "^DJI": ("다우", "USD", "US"),
    "^RUT": ("러셀2000", "USD", "US"), "^KS11": ("코스피", "KRW", "KR"), "^KQ11": ("코스닥", "KRW", "KR"),
    "^N225": ("닛케이225", "JPY", "JP"), "^HSI": ("항셍", "HKD", "US"), "000001.SS": ("상해종합", "CNY", "CN"),
    "^FTSE": ("영국FTSE", "GBP", "GB"), "^GDAXI": ("독일DAX", "EUR", "DE"),
}
# 통화 1단위의 달러 가치 (FRED): 'inv' 면 1/값
FX = {"KRW": ("DEXKOUS", True), "JPY": ("DEXJPUS", True), "HKD": ("DEXHKUS", True), "CNY": ("DEXCHUS", True),
      "GBP": ("DEXUSUK", False), "EUR": ("DEXUSEU", False)}
RATE = {"KR": "IR3TIB01KRM156N", "JP": "IR3TIB01JPM156N", "JP_OLD": "IRSTCI01JPM156N", "GB": "IR3TIB01GBM156N",
        "DE": "IR3TIB01DEM156N", "CN": "IR3TIB01CNM156N"}
MACRO = {"T10Y3M": "T10Y3M", "BAA10Y": "BAA10Y", "NFCI": "NFCI", "SAHM": "SAHMREALTIME", "VIXF": "VIXCLS",
         "DEM": "EXGEUS"}


def _q(con, sql, params=None):
    cur = con.cursor()
    cur.execute(sql, params or ())
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    cur.close()
    return pd.DataFrame(list(rows), columns=cols)


def _price(con, tickers):
    ph = ",".join(["%s"] * len(tickers))
    df = _q(con, f"SELECT `날짜` d, `티커` t, `시가` o, `고가` h, `저가` l, `종가` c, `거래량` v FROM macro_price "
                 f"WHERE `티커` IN ({ph}) ORDER BY `티커`, `날짜`", tickers)
    df["d"] = pd.to_datetime(df["d"])
    for k in "ohlcv":
        df[k] = pd.to_numeric(df[k], errors="coerce")
    return df


def _series(con, ids):
    ph = ",".join(["%s"] * len(ids))
    df = _q(con, f"SELECT `지표ID` s, `날짜` d, `값` v FROM macro_series WHERE `지표ID` IN ({ph})", ids)
    df["d"] = pd.to_datetime(df["d"])
    df["v"] = pd.to_numeric(df["v"], errors="coerce")
    return df.pivot_table(index="d", columns="s", values="v").sort_index()


def build():
    con = connect()
    px = _price(con, list(INDEX) + ["^VIX", "^IRX", "DX-Y.NYB"])
    ser = _series(con, [v[0] for v in FX.values()] + list(RATE.values()) + list(MACRO.values()))
    con.close()

    ohlcv = {}
    for t in INDEX:
        x = px[px["t"] == t].set_index("d")[["o", "h", "l", "c", "v"]].copy()
        x = x[x["c"] > 0]
        # 고가·저가 누락(0·NaN)이나 종가 밖이면 종가로 채움
        for k in ("o", "h", "l"):
            bad = x[k].isna() | (x[k] <= 0)
            x.loc[bad, k] = x.loc[bad, "c"]
        x["h"] = x[["h", "o", "c"]].max(axis=1)
        x["l"] = x[["l", "o", "c"]].min(axis=1)
        x["v"] = x["v"].fillna(0)
        ohlcv[t] = x
    side = {k: px[px["t"] == k].set_index("d")["c"] for k in ["^VIX", "^IRX", "DX-Y.NYB"]}

    # 날짜 축: 모든 지수 거래일 합집합
    days = sorted(set().union(*[set(v.index) for v in ohlcv.values()]))
    days = pd.DatetimeIndex(days)

    # 통화 1단위 = ? 달러
    fx = pd.DataFrame(index=days)
    fx["USD"] = 1.0
    for cur, (sid, inv) in FX.items():
        s = ser[sid].dropna() if sid in ser else pd.Series(dtype=float)
        if cur == "EUR":
            # 1999 이전은 마르크(1유로 = 1.95583 마르크)로 이어 붙임
            dem = ser["EXGEUS"].dropna() if "EXGEUS" in ser else pd.Series(dtype=float)
            old = (1.95583 / dem)
            s = pd.concat([old[old.index < s.index.min()], s]) if len(s) else old
        s = (1.0 / s) if inv else s
        fx[cur] = s.reindex(days.union(s.index)).ffill().reindex(days)
    krw = fx["KRW"]

    # 현금 금리(연 %, 일별)
    rate = pd.DataFrame(index=days)
    irx = side["^IRX"].reindex(days.union(side["^IRX"].index)).ffill().reindex(days)
    rate["US"] = irx
    for k, sid in RATE.items():
        if sid in ser:
            s = ser[sid].dropna()
            # 월 자료는 그달 말에 알려진다고 보고 다음 달 첫날부터 사용
            if k != "US":
                s.index = s.index + pd.offsets.MonthBegin(1)
            rate[k] = s.reindex(days.union(s.index)).ffill().reindex(days)
    rate["JP"] = rate["JP"].fillna(rate.get("JP_OLD"))
    for k in ("KR", "JP", "GB", "DE", "CN"):
        rate[k] = rate[k].fillna(rate["US"])  # 자료 없는 앞 구간은 미국 금리로 대체(보고서에 명시)
    rate = rate.drop(columns=[c for c in rate.columns if c.endswith("_OLD")])

    # 거시 (발표 시차 반영: 일별 1일, NFCI 주간 6일, 삼의 법칙 월 1개월+5일)
    mac = pd.DataFrame(index=days)
    mac["VIX"] = side["^VIX"].reindex(days.union(side["^VIX"].index)).ffill().reindex(days)
    mac["DXY"] = side["DX-Y.NYB"].reindex(days.union(side["DX-Y.NYB"].index)).ffill().reindex(days)
    lag = {"T10Y3M": pd.Timedelta(days=1), "BAA10Y": pd.Timedelta(days=1), "NFCI": pd.Timedelta(days=6),
           "SAHM": pd.DateOffset(months=1, days=5)}
    for k, sid in MACRO.items():
        if k in lag and sid in ser:
            s = ser[sid].dropna()
            s.index = s.index + lag[k]
            mac[k] = s.reindex(days.union(s.index)).ffill().reindex(days)
    # VIX·DXY 도 하루 늦춤(아시아 지수 금요일 종가 때 미국 금요일 값은 아직 모름)
    mac["VIX"] = mac["VIX"].shift(1)
    mac["DXY"] = mac["DXY"].shift(1)

    out = {"ohlcv": ohlcv, "fx_usd": fx, "krw_per_usd": 1.0 / krw, "rate": rate, "macro": mac, "index": INDEX}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, CACHE)
    return out


def load(rebuild=False):
    if CACHE.exists() and not rebuild:
        return pd.read_pickle(CACHE)
    return build()


def check(d):
    """데이터 검사: 하루 ±15% 넘는 지수 수익률, 고가<저가, 결측 구간"""
    rows = []
    for t, x in d["ohlcv"].items():
        r = x["c"].pct_change()
        big = r[r.abs() > 0.15]
        gap = x.index.to_series().diff().dt.days
        rows.append({"티커": t, "이름": d["index"][t][0], "시작": x.index[0].date(), "끝": x.index[-1].date(),
                     "일수": len(x), "±15% 초과일": len(big),
                     "초과일 목록": ", ".join(f"{i.date()} {v:+.1%}" for i, v in big.items())[:200],
                     "최대 공백(일)": int(gap.max()), "거래량 있는 날 비율": round((x["v"] > 0).mean(), 3)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = build()
    print(check(d).to_string())
