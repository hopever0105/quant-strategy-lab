# -*- coding: utf-8 -*-
"""공포탐욕지수 바닥 검증 - 데이터 로드 공용 모듈 (DB만 읽음, KRX 요청 없음)

읽는 것
- macro_price(야후): ^GSPC ^NDX ^KS11 ^VIX ^VIX3M ^RUT HG=F (종가)
- macro_series(FRED): BAA10Y DFF DGS10 VIXCLS
- us_price: TLT IEF 수정종가 (sample_etf 는 2026-10-13 에서 끝나 대체)
- us_price: 개별 종목(ETF 제외) → 일별 상승·하락 종목 수, 상승·하락 거래대금, 52주 신고가·신저가 수
  · us_price 유니버스는 현재 상장 종목 위주라 생존편향 있음(과거 상장폐지 종목 없음) → 보고서에 표시
  · 전날 종가 5달러 미만 종목은 제외(동전주 잡음)
- 국내: quant/ohlc_panel.py load() (상장폐지 포함 수정주가) → 일별 상승·하락 종목 수, 상승·하락 거래대금, 52주 신고가·신저가 수
- CBOE 풋/콜 비율 과거 파일(공개 다운로드, 2006-11 ~ 2019-10): quant/cache/fear_greed/raw/*.csv
- CNN 공포탐욕 과거값: 2026-11-23 공개 주소 다운로드 실패(서버 500) → 없음

미래정보 규칙
- 여기서는 날짜별 원값만 정렬한다. FRED 일별 값(BAA10Y·DFF·DGS10)은 다음 날 아침에 확인된다고 보고,
  신호 계산 쪽에서 fred_lag(기본 1거래일)만큼 밀어서 쓴다 → load()의 "fred_lagged" 사용.
- 미국 시장 날짜 축 = ^GSPC 거래일, 국내 = ^KS11 거래일.

결과: quant/cache/fear_greed/base.pkl (같은 입력이면 같은 결과)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
sys.path.insert(0, str(QUANT / "backfill"))
sys.path.insert(0, str(QUANT))
from bf_common import connect  # noqa: E402

CDIR = QUANT / "cache" / "fear_greed"
RAW = CDIR / "raw"
BASE = CDIR / "base.pkl"
US_BREADTH = CDIR / "us_breadth.pkl"
KR_BREADTH = CDIR / "kr_breadth.pkl"

PRICE_TICKERS = ["^GSPC", "^NDX", "^KS11", "^VIX", "^VIX3M", "^RUT", "HG=F"]
FRED_IDS = ["BAA10Y", "DFF", "DGS10", "VIXCLS"]
START = "2004-01-01"     # 52주·1년 백분위 계산용 여유(분석은 2007~)
MIN_PRICE = 5.0


def _q(con, sql, params=None):
    cur = con.cursor()
    cur.execute(sql, params or ())
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    cur.close()
    return pd.DataFrame(list(rows), columns=cols)


def _prices(con):
    ph = ",".join(["%s"] * len(PRICE_TICKERS))
    df = _q(con, f"SELECT `날짜` d, `티커` t, `종가` c FROM macro_price WHERE `티커` IN ({ph}) AND `날짜`>=%s",
            PRICE_TICKERS + ["1999-01-01"])
    df["d"] = pd.to_datetime(df["d"])
    df["c"] = pd.to_numeric(df["c"], errors="coerce")
    df = df[df["c"] > 0]
    return df.pivot_table(index="d", columns="t", values="c").sort_index()


def _fred(con):
    ph = ",".join(["%s"] * len(FRED_IDS))
    df = _q(con, f"SELECT `지표ID` s, `날짜` d, `값` v FROM macro_series WHERE `지표ID` IN ({ph}) AND `날짜`>=%s",
            FRED_IDS + ["1999-01-01"])
    df["d"] = pd.to_datetime(df["d"])
    df["v"] = pd.to_numeric(df["v"], errors="coerce")
    return df.pivot_table(index="d", columns="s", values="v").sort_index()


def _bonds(con):
    """장기·중기 국채 ETF 수정종가. sample_etf 는 2026-10-13 에서 끝나 us_price(2002-07~, 수익률 차이 1e-7)를 쓴다."""
    df = _q(con, "SELECT `날짜` d, `티커` t, `수정종가` a FROM us_price WHERE `티커` IN ('TLT','IEF','SPY')")
    df["d"] = pd.to_datetime(df["d"])
    df["a"] = pd.to_numeric(df["a"], errors="coerce")
    return df.pivot_table(index="d", columns="t", values="a").sort_index()


def _putcall():
    out = {}
    for f, name in (("totalpc", "PC_TOTAL"), ("equitypc", "PC_EQUITY"), ("indexpc", "PC_INDEX")):
        fn = RAW / f"{f}.csv"
        if not fn.exists():
            continue
        x = pd.read_csv(fn, skiprows=2)
        x.columns = [c.strip() for c in x.columns]
        x["DATE"] = pd.to_datetime(x["DATE"].astype(str).str.strip(), format="%m/%d/%Y", errors="coerce")
        x = x.dropna(subset=["DATE"]).set_index("DATE").sort_index()
        r = pd.to_numeric(x["P/C Ratio"], errors="coerce")
        out[name] = r[~r.index.duplicated(keep="last")]
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 미국 시장 폭
def us_breadth(refresh=False, log=print):
    if US_BREADTH.exists() and not refresh:
        return pd.read_pickle(US_BREADTH)
    con = connect()
    tk = _q(con, "SELECT DISTINCT `티커` t FROM us_ticker WHERE `ETF`='N'")["t"].tolist()
    log(f"미국 개별 종목 후보 {len(tk):,}개 (us_ticker ETF=N)")
    tkset = set(tk)
    parts = []
    t0 = time.time()
    for y in range(int(START[:4]), 2027):
        df = _q(con, "SELECT `날짜` d, `티커` t, `종가` c, `수정종가` a, `거래량` v FROM us_price "
                     "WHERE `날짜`>=%s AND `날짜`<%s", (f"{y}-01-01", f"{y + 1}-01-01"))
        df = df[df["t"].isin(tkset)]
        df["d"] = pd.to_datetime(df["d"])
        for k in ("c", "a", "v"):
            df[k] = pd.to_numeric(df[k], errors="coerce").astype("float32")
        parts.append(df)
        log(f"  us_price {y}: {len(df):,}행 ({time.time() - t0:.0f}초)")
    con.close()
    L = pd.concat(parts, ignore_index=True)
    del parts
    A = L.pivot(index="d", columns="t", values="a").sort_index()
    C = L.pivot(index="d", columns="t", values="c").reindex_like(A)
    V = L.pivot(index="d", columns="t", values="v").reindex_like(A)
    del L
    A = A.where(A > 0)
    ret = A / A.shift(1) - 1
    ok = (C.shift(1) >= MIN_PRICE) & ret.notna()
    dollar = (C * V).where(ok)
    up = (ret > 0) & ok
    dn = (ret < 0) & ok
    hi52 = A.rolling(252, min_periods=240).max()
    lo52 = A.rolling(252, min_periods=240).min()
    has = ok & hi52.notna()
    out = pd.DataFrame({
        "n": ok.sum(axis=1),
        "adv": up.sum(axis=1),
        "dec": dn.sum(axis=1),
        "upvol": dollar.where(up).sum(axis=1),
        "dnvol": dollar.where(dn).sum(axis=1),
        "newhi": ((A >= hi52) & has).sum(axis=1),
        "newlo": ((A <= lo52) & has).sum(axis=1),
        "n52": has.sum(axis=1),
    })
    out = out[out["n"] > 0]
    out.to_pickle(US_BREADTH)
    return out


# ---------------------------------------------------------------- 국내 시장 폭 (상장폐지 포함)
def kr_breadth(refresh=False, log=print):
    if KR_BREADTH.exists() and not refresh:
        return pd.read_pickle(KR_BREADTH)
    import ohlc_panel  # 국내 일봉은 이 입구로만
    d = ohlc_panel.load(log=log)
    C = d["c"].astype("float64")
    AMT = d["amt"].astype("float64")
    C = C.where(C > 0)
    ret = C / C.shift(1) - 1
    ok = ret.notna()
    up = (ret > 0) & ok
    dn = (ret < 0) & ok
    hi52 = C.rolling(252, min_periods=240).max()
    lo52 = C.rolling(252, min_periods=240).min()
    has = ok & hi52.notna()
    out = pd.DataFrame({
        "n": ok.sum(axis=1),
        "adv": up.sum(axis=1),
        "dec": dn.sum(axis=1),
        "upvol": AMT.where(up).sum(axis=1),
        "dnvol": AMT.where(dn).sum(axis=1),
        "newhi": ((C >= hi52) & has).sum(axis=1),
        "newlo": ((C <= lo52) & has).sum(axis=1),
        "n52": has.sum(axis=1),
    })
    out = out[out["n"] > 0]
    out.to_pickle(KR_BREADTH)
    return out


# ---------------------------------------------------------------- 합치기
def build(refresh=False, log=print):
    con = connect()
    px = _prices(con)
    fred = _fred(con)
    bonds = _bonds(con)
    con.close()
    pc = _putcall()
    usb = us_breadth(refresh=refresh, log=log)
    krb = kr_breadth(refresh=refresh, log=log)

    us_days = px["^GSPC"].dropna().index
    us_days = us_days[us_days >= START]
    kr_days = px["^KS11"].dropna().index
    kr_days = kr_days[kr_days >= START]

    def align(s, days):
        return s.reindex(days.union(s.dropna().index)).ffill().reindex(days)

    us = pd.DataFrame(index=us_days)
    for t, k in (("^GSPC", "spx"), ("^NDX", "ndx"), ("^RUT", "rut"), ("^VIX", "vix"), ("^VIX3M", "vix3m"),
                 ("HG=F", "copper")):
        s = px[t].dropna()
        us[k] = s.reindex(us_days) if k in ("spx",) else align(s, us_days)
        us[k + "_raw"] = s.reindex(us_days)   # 그날 실제 값(없으면 NaN) - 점검용
    for k in FRED_IDS:
        us[k] = align(fred[k], us_days)
    for k in ("TLT", "IEF"):
        us[k.lower()] = align(bonds[k], us_days)
        us[k.lower() + "_raw"] = bonds[k].reindex(us_days)
    for k in pc.columns:
        us[k] = pc[k].reindex(us_days)
    us = us.join(usb.add_prefix("b_"), how="left")

    fred_lagged = us[FRED_IDS].shift(1)   # 발표 시차 1거래일

    kr = pd.DataFrame(index=kr_days)
    kr["kospi"] = px["^KS11"].reindex(kr_days)
    kr = kr.join(krb.add_prefix("b_"), how="left")
    # 국내 현금 금리 대용: 미국 DFF가 아닌 국내 금리가 필요하면 이후 단계에서 따로(여기서는 DFF만 정렬)
    kr["DFF"] = align(fred["DFF"], kr_days)

    out = {"us": us, "kr": kr, "fred_lagged": fred_lagged, "putcall": pc,
           "made": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
    pd.to_pickle(out, BASE)
    return out


def load(log=print):
    if BASE.exists():
        return pd.read_pickle(BASE)
    return build(log=log)


# ---------------------------------------------------------------- 점검
def check(d, log=print):
    us, kr = d["us"], d["kr"]
    lines = []
    a = us.loc["2007":]
    lines.append(f"미국 날짜 {a.index[0].date()}~{a.index[-1].date()} {len(a):,}거래일")
    for k in ("spx", "ndx", "vix", "vix3m", "copper", "BAA10Y", "DFF", "DGS10", "tlt", "ief"):
        s = a[k]
        raw = a.get(k + "_raw")
        miss = int(raw.isna().sum()) if raw is not None else int(s.isna().sum())
        lines.append(f"  {k}: 첫값 {s.first_valid_index().date() if s.first_valid_index() is not None else '-'}, "
                     f"끝 {s.last_valid_index().date() if s.last_valid_index() is not None else '-'}, 그날 값 없음 {miss}일")
    r = a["spx"].pct_change().abs()
    lines.append(f"  S&P500 하루 변동 10% 초과 {int((r > 0.10).sum())}일, 최대 {r.max():.1%} ({r.idxmax().date()})")
    lines.append(f"  풋/콜(전체) 값 있는 날 {int(a['PC_TOTAL'].notna().sum()):,} "
                 f"({a['PC_TOTAL'].first_valid_index().date()}~{a['PC_TOTAL'].last_valid_index().date()})")
    b = a[[c for c in a.columns if c.startswith("b_")]]
    lines.append(f"  미국 시장 폭: 종목 수(전날 5달러 이상) 2007-01 {int(b['b_n'].iloc[:20].mean()):,} → "
                 f"최근 {int(b['b_n'].iloc[-20:].mean()):,}, 시장 폭 없는 날 {int(b['b_n'].isna().sum())}")
    k = kr.loc["2007":]
    lines.append(f"국내 날짜 {k.index[0].date()}~{k.index[-1].date()} {len(k):,}거래일, 종목 수 2007-01 "
                 f"{int(k['b_n'].iloc[:20].mean()):,} → 최근 {int(k['b_n'].iloc[-20:].mean()):,}, "
                 f"시장 폭 없는 날 {int(k['b_n'].isna().sum())}")
    # 상승비율과 지수 수익 부호 일치율 (시장 폭 데이터가 맞는지)
    ar = a["b_adv"] / (a["b_adv"] + a["b_dec"])
    agree = ((ar > 0.5) == (a["spx"].pct_change() > 0)).mean()
    lines.append(f"  미국 상승비율>50%와 S&P500 상승일 일치율 {agree:.1%}")
    kr_ar = k["b_adv"] / (k["b_adv"] + k["b_dec"])
    agree2 = ((kr_ar > 0.5) == (k["kospi"].pct_change() > 0)).mean()
    lines.append(f"  국내 상승비율>50%와 코스피 상승일 일치율 {agree2:.1%}")
    for s in lines:
        log(s)
    return lines


if __name__ == "__main__":
    CDIR.mkdir(parents=True, exist_ok=True)
    d = build(refresh="--refresh" in sys.argv)
    check(d)
