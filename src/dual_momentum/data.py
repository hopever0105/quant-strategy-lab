# -*- coding: utf-8 -*-
"""듀얼 모멘텀 - 데이터 로드 (KRX 요청 없음. 로컬 캐시·MySQL stock_db 만 사용)

국내
- 일봉 : quant/ohlc_panel.py 의 load() (1999-01~2026-10, 상장폐지 포함, 액면분할·감자 단절 보정, 단독 급등 보정·검사)
- 종목명: quant/cache/larry/listing_info_v4.csv (스팩 제외용. 상장폐지 종목 일부는 이름 없음)
- 코스피: quant/cache/kullamaggie/KS11.csv
- 무위험: FRED 한국 3개월 금리(IR3TIB01KRM156N, 월별 연 %)

미국
- 일봉 : MySQL us_price (수정종가·종가·거래량, ETF 제외). 바이앤홀드 연구에서 만든 같은 쿼리 결과 캐시가 있으면 그것을 읽는다.
         ※ us_price 는 지금 살아 있는 종목 위주라 상장폐지 종목이 빠져 있음(생존편향) → 미국 결과는 '방향 확인'용, 판정은 BRAIN 에서.
- SPY  : us_price 의 SPY 수정종가
- 무위험: FRED 3개월 국채(DTB3, 일별 연 %)
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
JOB = next((p for p in HERE.parents if (p / "quant" / "krx_guard.py").exists()), None)
if JOB is None:   # 실제 위치(04_포트폴리오_작업원본)에서 실행할 때
    JOB = Path(os.environ.get("QUANT_HOME", "quant")).parent
QUANT = JOB / "quant"
CACHE = QUANT / "cache"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
sys.path.insert(0, str(QUANT))
sys.path.insert(0, str(QUANT / "backfill"))


# ---------------------------------------------------------------- 국내
def load_kr():
    """반환: dict(c=수정종가, r=일간수익률, amt=거래대금(원), breaks=보정내역, lim=가격제한폭, names=종목명)"""
    fn = WORK / "kr.pkl"
    import ohlc_panel
    o = ohlc_panel.load(log=print)                 # 단절·단독 급등 보정, 남은 오류 있으면 PriceDataError
    if fn.exists():
        d = pd.read_pickle(fn)
        if d.get("src_rows") == o["c"].shape:
            return d
    c = o["c"].astype("float64")
    c = c.where(c > 0)
    cf = c.ffill()
    r = (cf / cf.shift(1) - 1).fillna(0.0)          # 거래정지 구간은 0, 재개일에 누적 변화 반영
    r = r.where(c.notna() | c.ffill().notna(), 0.0)
    amt = o["amt"].astype("float64").reindex_like(c).fillna(0.0)
    L = pd.read_csv(CACHE / "larry" / "listing_info_v4.csv", dtype=str).drop_duplicates("code").set_index("code")
    d = dict(c=c, r=r, amt=amt, breaks=o["breaks"], lim=o["lim"], names=L["name"], src_rows=o["c"].shape)
    pd.to_pickle(d, fn)
    return d


def load_mcap_kr(dates):
    """월말 시가총액(원) 날짜×종목코드. MySQL 에 이미 쌓인 값만 사용(KRX 요청 없음).
    우선순위: krx_stock_daily(2010~) > kor_ohlcv_raw(1999~2018-07) > kor_price_delisted(상장폐지 종목)"""
    fn = WORK / "mcap_kr.pkl"
    dates = pd.DatetimeIndex(dates)
    if fn.exists():
        m = pd.read_pickle(fn)
        if dates.isin(m.index).all():
            return m.reindex(dates)
    from bf_common import connect
    con = connect()
    ds = [x.strftime("%Y-%m-%d") for x in dates]
    parts = []
    for i in range(0, len(ds), 40):
        ch = ds[i:i + 40]
        ph = ",".join(["%s"] * len(ch))
        a = pd.read_sql(f"SELECT BAS_DD d, ISU_CD code, MKTCAP v FROM krx_stock_daily WHERE BAS_DD IN ({ph})", con, params=ch)
        a["p"] = 1
        b = pd.read_sql(f"SELECT 날짜 d, 종목코드 code, 시가총액 v FROM kor_ohlcv_raw WHERE 날짜 IN ({ph})", con, params=ch)
        b["p"] = 2
        c = pd.read_sql(f"SELECT 날짜 d, 종목코드 code, 시가총액 v FROM kor_price_delisted WHERE 날짜 IN ({ph})", con, params=ch)
        c["p"] = 3
        parts += [a, b, c]
        print("시가총액", i, len(ds), flush=True)
    L = pd.concat(parts, ignore_index=True)
    L["d"] = pd.to_datetime(L["d"])
    L["v"] = pd.to_numeric(L["v"], errors="coerce")
    L = L[L["v"] > 0].sort_values("p").drop_duplicates(["d", "code"])
    m = L.pivot(index="d", columns="code", values="v").reindex(dates)
    pd.to_pickle(m, fn)
    return m


def load_kospi():
    s = pd.read_csv(CACHE / "kullamaggie" / "KS11.csv", index_col=0, parse_dates=True)["c"]
    return s.sort_index()


def load_rf_kr(dates):
    """일별 무위험 수익률(연 % / 100 / 252). 월 값을 그달 전체에. 1999~2000 공백은 첫 값으로"""
    r = pd.read_csv(CACHE / "larry" / "FRED_IR3TIB01KRM156N.csv", index_col=0, parse_dates=True).iloc[:, 0]
    r = pd.to_numeric(r, errors="coerce").dropna()
    d = r.reindex(pd.DatetimeIndex(dates).union(r.index)).ffill().bfill().reindex(dates)
    return d / 100.0 / 252.0


# ---------------------------------------------------------------- 미국
def load_us():
    """반환: dict(adj, raw, vol, r) 날짜×티커. ETF 제외 보통주."""
    fn = WORK / "us.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    src = QUANT / "strategies" / "buyhold_winners" / "work" / "us_panel.pkl"   # 같은 쿼리(ETF='N', 1997~) 결과
    if src.exists():
        u = pd.read_pickle(src)
        adj, raw, vol = u["adj"], u["raw"], u["vol"]
    else:
        from bf_common import connect
        con = connect()
        tk = pd.read_sql("SELECT DISTINCT 티커 FROM us_ticker WHERE ETF='N'", con)["티커"].tolist()
        parts = []
        q = "SELECT 날짜, 티커, 종가, 수정종가, 거래량 FROM us_price WHERE 날짜 >= '1997-01-01' AND 티커 IN ({})"
        for i in range(0, len(tk), 400):
            ch = tk[i:i + 400]
            parts.append(pd.read_sql(q.format(",".join(["%s"] * len(ch))), con, params=ch))
        L = pd.concat(parts, ignore_index=True)
        L["날짜"] = pd.to_datetime(L["날짜"])
        adj = L.pivot_table(index="날짜", columns="티커", values="수정종가")
        raw = L.pivot_table(index="날짜", columns="티커", values="종가")
        vol = L.pivot_table(index="날짜", columns="티커", values="거래량")
    adj = adj.astype("float64")
    adj = adj.where(adj > 0)
    raw = raw.astype("float64").reindex_like(adj)
    vol = vol.astype("float64").reindex_like(adj)
    af = adj.ffill()
    r = af / af.shift(1) - 1
    bad = r.abs() >= 0.8                              # 가격제한 없는 시장 → ±80% 이상은 데이터 오류로 보고 0 처리
    nbad = int(bad.sum().sum())
    r = r.where(~bad, 0.0).fillna(0.0)
    d = dict(adj=adj, raw=raw, vol=vol, r=r, nbad=nbad)
    pd.to_pickle(d, fn)
    return d


def load_spy():
    fn = WORK / "spy.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    from bf_common import connect
    con = connect()
    s = pd.read_sql("SELECT 날짜, 수정종가 FROM us_price WHERE 티커='SPY' ORDER BY 날짜", con)
    s = pd.Series(s["수정종가"].astype(float).values, index=pd.to_datetime(s["날짜"]))
    s.to_pickle(fn)
    return s


def load_rf_us(dates):
    r = pd.read_csv(CACHE / "larry" / "FRED_DTB3.csv", index_col=0, parse_dates=True).iloc[:, 0]
    r = pd.to_numeric(r, errors="coerce").dropna()
    d = r.reindex(pd.DatetimeIndex(dates).union(r.index)).ffill().bfill().reindex(dates)
    return d / 100.0 / 252.0


def month_ends(index, start):
    idx = pd.DatetimeIndex(index)
    me = pd.Series(idx, index=idx).groupby(idx.to_period("M")).last()
    me = pd.DatetimeIndex(me.values)
    return me[me >= start]
