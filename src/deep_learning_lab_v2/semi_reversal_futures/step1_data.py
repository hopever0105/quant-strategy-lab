# -*- coding: utf-8 -*-
"""1단계 데이터: 주식선물(삼성전자·SK하이닉스) 최근월물 일봉 + 현물(ohlc_panel.load) + 미국 SOXX·SPY + 코스피.
KRX 요청 없음(이미 DB에 있는 krx_futures_daily 만 읽음). 결과: results/data.pkl"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from _db import q, QUANT
sys.path.insert(0, str(QUANT))
from ohlc_panel import load  # 국내 일봉 공용 입구

HERE = Path(__file__).resolve().parent
NAMES = {"005930": "삼성전자", "000660": "SK하이닉스"}
FUT_LIKE = {"005930": ["삼성전자 %%F %%"], "000660": ["SK하이닉스 F %%", "하이닉스 %%F %%"]}  # 이름 사이 공백 수가 다름, 2012-04-16 전은 '하이닉스'

def front_month(code):
    cond = " OR ".join(f"ISU_NM LIKE '{x}'" for x in FUT_LIKE[code])
    df = q(f"SELECT BAS_DD, ISU_CD, ISU_NM, ACC_TRDVOL, ACC_OPNINT_QTY, TDD_OPNPRC, TDD_HGPRC, TDD_LWPRC, TDD_CLSPRC, SETL_PRC, SPOT_PRC "
           f"FROM krx_futures_daily WHERE SRC='stkfut' AND ({cond}) AND ISU_NM NOT LIKE '%%SP%%'")
    df["BAS_DD"] = pd.to_datetime(df["BAS_DD"])
    df = df.drop_duplicates(["BAS_DD", "ISU_CD"])
    for c in ["ACC_TRDVOL", "TDD_OPNPRC", "TDD_HGPRC", "TDD_LWPRC", "TDD_CLSPRC", "SETL_PRC", "SPOT_PRC", "ACC_OPNINT_QTY"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df.TDD_OPNPRC > 0) & (df.TDD_CLSPRC > 0) & (df.ACC_TRDVOL > 0)]
    df["월물"] = df["ISU_NM"].str.extract(r"F (\d{6})")[0]
    # 그날 거래량 가장 많은 월물 = 최근월물(만기 직전엔 다음 월물로 자연히 넘어감)
    fm = df.sort_values(["BAS_DD", "ACC_TRDVOL"], ascending=[True, False]).drop_duplicates("BAS_DD").set_index("BAS_DD")
    # 전일 같은 월물 종가(갭 계산용)
    prev = df.set_index(["ISU_CD", "BAS_DD"])["TDD_CLSPRC"].sort_index()
    prev = prev.groupby(level=0).shift(1)
    fm["전일종가_같은월물"] = [prev.get((i, d), np.nan) for i, d in zip(fm.ISU_CD, fm.index)]
    return fm

out = {}
for code, nm in NAMES.items():
    fm = front_month(code)
    out[f"fut_{code}"] = fm
    print(f"[선물] {nm}: {fm.index.min().date()}~{fm.index.max().date()}, {len(fm)}일, 월물 수 {fm['월물'].nunique()}, "
          f"하루 평균 거래량(계약) 2010-14 {fm.loc[:'2014','ACC_TRDVOL'].mean():,.0f} / 2015-19 {fm.loc['2015':'2019','ACC_TRDVOL'].mean():,.0f} / 2020- {fm.loc['2020':,'ACC_TRDVOL'].mean():,.0f}")

d = load(log=lambda *a: None)
spot = {}
for code in NAMES:
    spot[code] = pd.DataFrame({"o": d["o"][code], "h": d["h"][code], "l": d["l"][code], "c": d["c"][code]}).dropna()
out["spot"] = spot
out["breaks"] = d["breaks"]
print(f"[현물] load() 수정주가 보정 건수(전체 패널) {len(d['breaks'])}, 두 종목 보정 {d['breaks'][d['breaks'].iloc[:,0].astype(str).isin(NAMES) if d['breaks'].shape[1] else []].shape[0] if len(d['breaks']) else 0}")
# 동일가중 시장(기준값 점검용)
cc = d["c"]; r = cc.pct_change(fill_method=None)
r = r.where(r.abs() < 0.31)
out["ew_mkt"] = r.mean(axis=1)

us = q("SELECT 날짜, 티커, 시가, 종가, 수정종가 FROM us_price WHERE 티커 IN ('SOXX','SPY','QQQ') AND 날짜>='2005-01-01'")
us["날짜"] = pd.to_datetime(us["날짜"]); us["px"] = us["수정종가"].fillna(us["종가"])
out["us_px"] = us.pivot(index="날짜", columns="티커", values="px").sort_index()
out["us_raw"] = us
mp = q("SELECT 날짜, 티커, 시가, 종가 FROM macro_price WHERE 티커 IN ('^KS11','^SOX') AND 날짜>='2005-01-01'")
mp["날짜"] = pd.to_datetime(mp["날짜"])
out["macro"] = mp
k200 = q("SELECT BAS_DD, ISU_NM, ACC_TRDVOL, TDD_OPNPRC, TDD_CLSPRC FROM krx_futures_daily WHERE ISU_NM LIKE '코스피200 F %%' AND ISU_NM NOT LIKE '%%미니%%'")
k200["BAS_DD"] = pd.to_datetime(k200["BAS_DD"])
for c in ["ACC_TRDVOL", "TDD_OPNPRC", "TDD_CLSPRC"]:
    k200[c] = pd.to_numeric(k200[c], errors="coerce")
k200 = k200[(k200.TDD_OPNPRC > 0) & (k200.ACC_TRDVOL > 0)].sort_values(["BAS_DD", "ACC_TRDVOL"], ascending=[True, False]).drop_duplicates("BAS_DD").set_index("BAS_DD")
out["k200f"] = k200
print(f"[코스피200 선물] {k200.index.min().date()}~{k200.index.max().date()} {len(k200)}일 / [미국] SOXX {out['us_px']['SOXX'].first_valid_index().date()}~{out['us_px']['SOXX'].last_valid_index().date()}")
pd.to_pickle(out, HERE / "results" / "data.pkl")
