# -*- coding: utf-8 -*-
"""0단계 데이터: Pershing Square(CIK 1336528) 13F 보유 표 만들기. 실제 매매 없음. KRX 요청 없음.

- 2011Q3~2026Q1: druckenmiller_13f/others13f.py 가 받아 둔 quant/cache/druck13f/raw_others/Pershing Square.csv 재사용(원본 수정 없음).
- 그 뒤 새 공시: SEC에서 새로 받아 quant/cache/ackman13f/raw/ 에 저장(있으면 다시 안 받음 → 이어받기).
- 옵션(PUT/CALL)·채권(PRN) 제외, 같은 분기 같은 CUSIP 합침.
- CUSIP → 티커: OpenFIGI(quant/cache/druck13f/figi.json 캐시 공유, 없는 것만 조회) + 수동 확인표(MANUAL).
- 시세: quant/cache/druck13f/px (야후 수정종가) 재사용, 없으면 quant/cache/ackman13f/px 에 새로 받기.
결과: results/holdings_stage0.csv (분기·공시일·CUSIP·티커·평가액·주식수)
"""
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from lxml import etree

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "druckenmiller_13f"))
from sec13f import parse_xml_table, parse_txt_table, strip_ns  # noqa: E402

QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
OLD = QUANT / "cache" / "druck13f" / "raw_others" / "Pershing Square.csv"
C = QUANT / "cache" / "ackman13f"
RAW = C / "raw"
PX_NEW = C / "px"
for _d in (RAW, PX_NEW):
    _d.mkdir(parents=True, exist_ok=True)
FIGI = QUANT / "cache" / "druck13f" / "figi.json"
PX_OLD = QUANT / "cache" / "druck13f" / "px"
RES = HERE / "results"
RES.mkdir(exist_ok=True)
LOG = QUANT / "logs" / "ackman13f.log"
H = {"User-Agent": "QuantResearch research-bot admin@example.com"}
CIK = 1336528
CIK_PARENT = 2026053  # 2026Q2부터 13F-NT: "보유는 상장 모회사(Pershing Square Inc.) 보고서에 포함" → 그 13F-HR 사용
# OpenFIGI가 못 찾거나 옛 CUSIP(합병·사명 변경)인 것: 13F 종목명으로 확인한 야후 티커 (1단계에서 채움)
#   값 None = 상장폐지·피인수로 야후 시세 없음(같은 티커를 다른 회사가 다시 쓰는 경우가 있어 일부러 비움 → 따라 사기에서 SPY로 대체하고 비중 기록)
MANUAL = {
    "014482103": "MATX",   # 옛 Alexander & Baldwin Inc → 2012 사명 Matson(MATX), 새 A&B 분리
    "014481105": "ALEX",   # Alexander & Baldwin Holdings (새 A&B)
    "13645T100": "CP",     # Canadian Pacific
    "50075N104": "MDLZ",   # Kraft Foods Inc → 2012 Mondelez
    "03748R101": "AIV",    # Apartment Investment & Management
    "72766Q105": "ESI",    # Platform Specialty → Element Solutions
    "91911K102": "BHC",    # Valeant → Bausch Health
    "G6564A105": "NOMD",   # Nomad
    "812215101": "SEG",    # Seaport Entertainment (옛 CUSIP)
    "307000109": None,     # Family Dollar (2015 피인수)
    "349631101": None,     # Fortune Brands Inc (2011 Beam으로 사명 변경)
    "073730103": None,     # Beam Inc (2014 피인수, 현 BEAM은 다른 회사)
    "370023103": None,     # General Growth Properties (2018 피인수)
    "121220107": None,     # Burger King Worldwide (2014 QSR로 합병, QSR 시세는 2014-12부터)
    "018490102": None,     # Allergan Inc (2015 피인수)
    "437306103": None,     # Home Properties (2015 피인수)
    "G0083B108": None,     # Actavis plc (뒤에 Allergan plc, 2020 피인수)
    "708160106": None,     # J.C. Penney (2020 상장폐지, FIGI가 다른 증권 JCPCHF로 연결해 버림)
    "913017109": "RTX",
    "H01301128": "ALC",    # Alcon (스위스, NYSE ALC)    # United Technologies → 2020 Raytheon Technologies(RTX), 야후 RTX가 UTX 이력 포함
}
FIX_TICKER = {"HHC*": "HHH", "HHC": "HHH"}  # Howard Hughes Corp → Howard Hughes Holdings(HHH)


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n")


def get(url, path=None):
    if path is not None and path.exists():
        return path.read_bytes()
    for k in range(4):
        try:
            r = requests.get(url, headers=H, timeout=60)
        except Exception as e:  # noqa
            log(f"오류 {url} {e}")
            time.sleep(5)
            continue
        time.sleep(0.2)
        if r.status_code == 200:
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.content)
            return r.content
        if r.status_code == 404:
            return None
        time.sleep(3 * (k + 1))
    return None


def filings():
    rows = []
    for cik in (CIK, CIK_PARENT):
        fn = RAW / (f"submissions_20261124.json" if cik == CIK else f"submissions_{cik}_20261124.json")
        j = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", fn))
        rec = j["filings"]["recent"]
        rows += [dict(form=f, filed=d, acc=a, period=rd, cik=cik) for f, d, a, rd in
                 zip(rec["form"], rec["filingDate"], rec["accessionNumber"], rec["reportDate"]) if f in ("13F-HR", "13F-HR/A")]
    return pd.DataFrame(rows).sort_values(["period", "filed"])


def fetch_one(acc, cik=CIK):
    accn = acc.replace("-", "")
    d = RAW / acc
    b = get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/index.json", d / "index.json")
    if not b:
        return [], ""
    items = [x["name"] for x in json.loads(b)["directory"]["item"]]
    at = ""
    for nm in items:
        if nm.lower() == "primary_doc.xml":
            pb = get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/{nm}", d / nm)
            try:
                at = (strip_ns(etree.fromstring(pb)).findtext(".//amendmentType") or "").strip().upper()
            except Exception:
                pass
    recs = []
    xmls = [x for x in items if x.lower().endswith(".xml") and x.lower() != "primary_doc.xml"]
    for nm in xmls:
        xb = get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/{nm}", d / nm)
        if xb and b"infoTable" in xb:
            recs += parse_xml_table(xb)
    if not xmls:
        for nm in [x for x in items if x.lower().endswith(".txt")]:
            tb = get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/{nm}", d / nm)
            if tb:
                recs += parse_txt_table(tb.decode("latin-1"))
                break
    return recs, at


def raw_holdings():
    old = pd.read_csv(OLD, dtype={"cusip": str})
    fl = filings()
    fl.to_csv(RES / "filings.csv", index=False, encoding="utf-8-sig")
    last = old["period"].max()
    new = fl[fl["period"] > last]
    chk = fl[fl["period"] == "2012-12-31"]  # 옛 표에 1종목만 있는 분기 → 원문 다시 확인
    per = {}
    for _, r in pd.concat([chk, new]).iterrows():
        recs, at = fetch_one(r["acc"], int(r["cik"]))
        df = pd.DataFrame(recs)
        print(f"  {r['period']} {r['form']} {r['filed']} {r['acc']} 행 {len(df)} 정정유형 '{at}'")
        if len(df) == 0:
            continue
        p = r["period"]
        if r["form"] == "13F-HR" or p not in per:
            per[p] = (df, r["filed"])
        elif at.startswith("NEW HOLDINGS") or (at == "" and len(df) < 0.5 * len(per[p][0])):
            # 텍스트 시대 정정은 유형 표시가 없음: 원래보다 훨씬 적은 행이면 '추가 보고'(비공개 승인 해제분)로 보고 더함
            per[p] = (pd.concat([per[p][0], df]), per[p][1])
        else:
            per[p] = (df, per[p][1])
    add = []
    for p, (df, f) in per.items():
        df = df.copy()
        df["period"], df["filed"], df["fund"] = p, f, "Pershing Square"
        add.append(df)
    h = old.copy()
    if add:
        A = pd.concat(add, ignore_index=True)
        h = h[~h["period"].isin(A["period"].unique())]
        h = pd.concat([h, A], ignore_index=True)
    return h, fl


def figi(cusips):
    cache = json.loads(FIGI.read_text()) if FIGI.exists() else {}
    todo = [c for c in cusips if c not in cache]
    for i in range(0, len(todo), 10):
        batch = todo[i:i + 10]
        r = None
        for k in range(5):
            r = requests.post("https://api.openfigi.com/v3/mapping",
                              json=[{"idType": "ID_CUSIP", "idValue": c} for c in batch], timeout=60)
            if r.status_code == 200:
                break
            time.sleep(15 * (k + 1))
        for c, x in zip(batch, r.json()):
            d = [y for y in x.get("data", []) if y.get("exchCode") == "US"] or x.get("data", [])
            cache[c] = d[0] if d else None
        FIGI.write_text(json.dumps(cache))
        time.sleep(2.6)
    return cache


def px_path(t):
    for d in (PX_OLD, PX_NEW):
        p = d / f"{t}.pkl"
        if p.exists():
            return p
    return None


def get_px(tickers):
    import yfinance as yf
    todo = [t for t in tickers if px_path(t) is None]
    for t in todo:
        try:
            x = yf.download(t, start="2009-01-01", auto_adjust=False, actions=False, progress=False)
            if isinstance(x.columns, pd.MultiIndex):
                x.columns = x.columns.get_level_values(0)
            df = pd.DataFrame({"adj": x["Adj Close"], "close": x["Close"], "vol": x["Volume"]}).dropna(subset=["close"])
        except Exception as e:  # noqa
            log(f"yf 실패 {t} {e}")
            df = pd.DataFrame(columns=["adj", "close", "vol"])
        df.to_pickle(PX_NEW / f"{t}.pkl")
        time.sleep(0.5)
    return todo


def main():
    h, fl = raw_holdings()
    h = h[(h["putcall"].fillna("") == "") & (h["sh_type"].fillna("SH") != "PRN")].copy()
    h["cusip"] = h["cusip"].str.upper().str.zfill(9)
    h["period"] = pd.to_datetime(h["period"])
    h["filed"] = pd.to_datetime(h["filed"])
    # 2022Q4 공시부터 SEC 13F 평가액 단위가 천 달러 → 달러 (분기 합계로 확인: 2022-09 7.9e6, 2022-12 8.8e9)
    h["value_usd"] = np.where(h["period"] >= "2022-12-31", h["value"], h["value"] * 1000)
    g = h.groupby(["period", "cusip"]).agg(name=("name", "first"), cls=("cls", "first"), filed=("filed", "min"),
                                           value=("value_usd", "sum"), shares=("shares", "sum")).reset_index()
    fm = figi(sorted(g["cusip"].unique()))
    g["ticker"] = [MANUAL[c] if c in MANUAL else ((fm.get(c) or {}).get("ticker")) for c in g["cusip"]]
    g["ticker"] = g["ticker"].replace(FIX_TICKER)
    g["sectype"] = [(fm.get(c) or {}).get("securityType2") or (fm.get(c) or {}).get("securityType") for c in g["cusip"]]
    g["yf"] = g["ticker"].str.replace("/", "-", regex=False)
    miss = g[g["yf"].isna()][["cusip", "name"]].drop_duplicates()
    print("티커 못 찾은 CUSIP:", len(miss))
    print(miss.to_string(index=False))
    new = get_px(sorted(g["yf"].dropna().unique()))
    print("새로 받은 시세:", new)
    nopx = [t for t in g["yf"].dropna().unique() if px_path(t) is None or pd.read_pickle(px_path(t)).empty]
    print("시세 없음:", nopx)
    g.to_csv(RES / "holdings_stage0.csv", index=False, encoding="utf-8-sig")
    print(g.groupby("period").agg(n=("cusip", "size"), v=("value", "sum"), filed=("filed", "first")).tail(8).to_string())
    print(g[["cusip", "name", "yf", "sectype"]].drop_duplicates("cusip").to_string(index=False))


if __name__ == "__main__":
    main()
