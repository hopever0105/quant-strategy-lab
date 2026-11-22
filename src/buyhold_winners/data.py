# -*- coding: utf-8 -*-
"""바이앤홀드 상위 종목 공통점 찾기 - 데이터 로드 (KRX 요청 없음, 캐시·로컬 파일만)

- 종가·거래대금 : quant/cache/ohlc_clean.pkl (1999~2026-10, 상장폐지 포함, 액면분할·감자 단절 보정 완료)
- 유니버스·특징 : quant/cache/larry/factor_panel_v2.pkl (매년 4월 마지막 거래일, 비금융·보통주, 상장 1년 이상, 상장폐지 포함)
- PER·배당      : quant/cache/larry/krx_fund/YYYYMMDD.csv (그날 KRX 공표 값)
- 연간 재무     : quant/cache/larry/dart_fs.csv (사업연도 2013~2025, 사업보고서는 3월 말까지 공시 → 4월 말 매수 시점에 직전 연도 사용 가능)
- 업종·시장     : quant/cache/larry/listing_info_v4.csv (WICS 10개로 묶음)
- 지수          : 코스피 KS11 (quant/cache/kullamaggie)
- 무위험금리    : 한국 3개월 금리(FRED IR3TIB01KRM156N, 월별 연 %)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
JOB = next((p for p in HERE.parents if (p / "quant" / "krx_guard.py").exists()), HERE.parents[1])
QUANT = JOB / "quant"
CACHE = QUANT / "cache"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
WORK = HERE / "work"          # 중간 계산 저장(재실행 시 그대로 사용, 같은 입력 → 같은 결과)
WORK.mkdir(exist_ok=True)

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("rr_data", QUANT / "strategies" / "risk_ratio_rank" / "data.py")
_rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rr)
SECTOR_MAP = _rr.SECTOR_MAP

HORIZONS = [1, 3, 5, 10]       # 보유 연수
MIN_AMT_EOK = 1.0              # 매수일 20일 평균 거래대금 1억 원 이상만 (실제로 살 수 있는 종목)


def load_prices():
    """ohlc_clean(단절 보정 완료) + 남은 제한폭 초과 상승 보정(quant/price_jump_fix.py). 보정 건수는 results/0_추가보정.csv"""
    sys.path.insert(0, str(QUANT))
    import ohlc_panel
    o = ohlc_panel.load()                      # 단독 급등 보정·검사 포함(VERSION 2)
    c = o["c"].astype("float64")
    c = c.where(c > 0)
    br = o["breaks"]
    br[br["kind"] != "제한폭초과"].to_csv(OUT / "0_추가보정.csv", index=False, encoding="utf-8-sig")
    amt = o["amt"].astype("float64")
    return c, amt


def load_kospi(dates):
    s = pd.read_csv(CACHE / "kullamaggie" / "KS11.csv", index_col=0, parse_dates=True)["c"]
    return s.reindex(dates).ffill()


def load_rf(dates):
    """일별 무위험 수익률 (연 % / 100 / 252). 월 값을 그달 전체에"""
    r = pd.read_csv(CACHE / "larry" / "FRED_IR3TIB01KRM156N.csv", index_col=0, parse_dates=True).iloc[:, 0]
    r = pd.to_numeric(r, errors="coerce").dropna()
    d = r.reindex(pd.DatetimeIndex(dates).union(r.index)).ffill().reindex(dates)
    return (d / 100.0 / 252.0).fillna(0.0)


def load_info():
    L = pd.read_csv(CACHE / "larry" / "listing_info_v4.csv", dtype=str).drop_duplicates("code").set_index("code")
    L["업종"] = L["sector"].map(SECTOR_MAP)
    return L


def load_panel():
    f = pd.read_pickle(CACHE / "larry" / "factor_panel_v2.pkl")
    f = f[f["거래대금억"] >= MIN_AMT_EOK].copy()
    f = f.rename(columns={"code": "종목코드", "year": "연도", "date": "매수일"})
    return f


def load_krx_fund(date):
    p = CACHE / "larry" / "krx_fund" / f"{date:%Y%m%d}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype={"code": str})
    return d.drop_duplicates("code").set_index("code")


def load_dart():
    d = pd.read_csv(CACHE / "larry" / "dart_fs.csv", dtype={"code": str})
    d["fy"] = d["fy"].astype(int)
    return d.drop_duplicates(["code", "fy"]).set_index(["code", "fy"]).sort_index()
