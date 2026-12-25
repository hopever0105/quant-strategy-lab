# -*- coding: utf-8 -*-
"""코스피 선행 지표 — 1) 데이터. MySQL stock_db(ecos_data·macro_series·macro_price)만 읽는다. KRX 요청 없음.
결과: data/raw_monthly.pkl (월말 기준 원자료, 발표 시차 적용 전), data/kospi_annual.pkl, data/exports_annual.pkl
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymysql

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)

ECOS = {  # 이름: (통계표, 항목1, 항목2)
    "수출_관세청": ("901Y118", "T002", ""),
    "수입_관세청": ("901Y118", "T004", ""),
    "수출_국제수지": ("301Y013", "110000", ""),
    "반도체수출지수": ("403Y001", "30911AA", ""),
    "선행지수순환변동치": ("901Y067", "I16E", ""),
    "선행종합지수": ("901Y067", "I16A", ""),
    "동행지수순환변동치": ("901Y067", "I16D", ""),
    "경제심리지수": ("513Y001", "E2000", ""),
    "제조업업황전망BSI": ("512Y014", "C0000", "BA"),
    "제조업재고율": ("901Y026", "I33A", ""),
    "국고3년": ("721Y001", "5020000", ""),
    "국고10년": ("721Y001", "5050000", ""),
    "CD91": ("721Y001", "2010000", ""),
    "회사채AA": ("721Y001", "7020000", ""),
    "회사채BBB": ("721Y001", "7030000", ""),
    "코스피종가_ECOS": ("901Y014", "1070000", ""),
    "코스피배당수익률": ("901Y014", "1100000", ""),
}
FRED = ["T10Y3M", "BAA10Y", "VIXCLS", "NFCI", "ICSA", "DGORDER", "UMCSENT", "CFNAI", "PCOPPUSDM",
        "USALOLITONOSTSAM", "CHNLOLITONOSTSAM", "KORLOLITONOSTSAM", "DEXKOUS", "XTEXVA01CNM667S", "XTEXVA01JPM667S"]
PRICE = {"코스피": "^KS11", "필라델피아반도체": "^SOX", "대만지수": "^TWII"}


def db():
    e = {}
    for l in open(QUANT / ".env", encoding="utf-8"):
        if "=" in l:
            k, v = l.strip().split("=", 1)
            e[k] = v
    return pymysql.connect(host=e["DB_HOST"], port=int(e.get("DB_PORT", 3306)), user=e["DB_USER"],
                           password=e["DB_PASSWORD"], db=e["DB_NAME"], charset="utf8mb4")


def ecos(c, stat, i1, i2, cycle="M"):
    q = f"select TIME, VALUE from ecos_data where STAT_CODE='{stat}' and CYCLE='{cycle}' and ITEM_CODE1='{i1}' and ITEM_CODE2='{i2}'"
    d = pd.read_sql(q, c)
    if d.empty:
        return pd.Series(dtype=float)
    fmt = "%Y%m" if cycle == "M" else "%Y"
    idx = pd.to_datetime(d["TIME"], format=fmt) + (pd.offsets.MonthEnd(0) if cycle == "M" else pd.offsets.YearEnd(0))
    return pd.Series(d["VALUE"].values, index=idx).sort_index()


def main():
    c = db()
    out = {}
    for nm, (s, i1, i2) in ECOS.items():
        out[nm] = ecos(c, s, i1, i2)
    for sid in FRED:
        d = pd.read_sql(f"select 날짜, 값 from macro_series where 지표ID='{sid}'", c)
        x = pd.Series(d["값"].values, index=pd.to_datetime(d["날짜"])).sort_index().dropna()
        if sid in ("ICSA",):
            m = x.resample("ME").mean()                 # 주간 → 월평균
        elif sid in ("T10Y3M", "BAA10Y", "VIXCLS", "NFCI", "DEXKOUS"):
            m = x.resample("ME").last()                 # 일·주간 시장값 → 월말
        else:
            m = x.copy()                                # 월간 통계(날짜 = 그 달 1일) → 그 달 말
            m.index = m.index + pd.offsets.MonthEnd(0)
            m = m.groupby(level=0).last()
        out[sid] = m
    for nm, t in PRICE.items():
        d = pd.read_sql(f"select 날짜, 종가 from macro_price where 티커='{t}'", c)
        x = pd.Series(d["종가"].values, index=pd.to_datetime(d["날짜"])).sort_index().dropna()
        out[nm] = x.resample("ME").last()
    ka = ecos(c, "901Y014", "1070000", "", "A")
    ea = ecos(c, "301Y013", "110000", "", "A")
    dya = ecos(c, "901Y014", "1100000", "", "A")
    c.close()
    M = pd.DataFrame(out).loc["1979-01-01":]
    M.to_pickle(DATA / "raw_monthly.pkl")
    pd.DataFrame({"코스피": ka, "상품수출": ea, "배당수익률": dya}).to_pickle(DATA / "annual.pkl")
    span = pd.DataFrame({k: [v.first_valid_index(), v.last_valid_index(), v.notna().sum()] for k, v in M.items()},
                        index=["시작", "끝", "개수"]).T
    span.to_csv(DATA / "series_span.csv", encoding="utf-8-sig")
    print(span.to_string())
    print("연간", ka.index.min().year, "~", ka.index.max().year)


if __name__ == "__main__":
    main()
