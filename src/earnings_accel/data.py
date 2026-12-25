# -*- coding: utf-8 -*-
"""이익 가속도 전략 — 1) 데이터 로드. 실제 주문·매매 없음. KRX 요청 없음.

한국: MySQL stock_db.dart_fs_raw (DART 정기보고서 손익) → 분기 영업이익·매출(연결 우선, 없으면 별도)
      시세: quant/ohlc_panel.load() (상장폐지 포함, 가격 단절 보정본)
      시가총액: cache/larry/factor_panel_v2.pkl(매년 4월) × 이후 종가 변화
미국: SEC XBRL 사실(cache/druck13f/fs/<CIK>.csv.gz) → 분기 영업이익·매출, 처음 공시된 값과 그 제출일
      시세: cache/druck13f/px (야후 수정종가), 구성종목: sp500_ticker_start_end.csv (빠진 종목 포함)
결과(data/): kr_q.pkl, kr_px.pkl(일별 종가), kr_mcap.pkl(월말), us_q.pkl, us_px.pkl, us_member.pkl
"""
import os
import gzip
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymysql

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
CA = QUANT / "cache"
D13 = CA / "druck13f"
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
sys.path.insert(0, str(QUANT))

OP_ID = ("dart_OperatingIncomeLoss", "ifrs-full_OperatingIncomeLoss", "ifrs_OperatingIncomeLoss")
REV_ID = ("ifrs-full_Revenue", "ifrs_Revenue")
REV_NM = ("매출액", "수익(매출액)", "영업수익", "매출", "Ⅰ.매출액", "I.매출액")
OP_NM = ("영업이익", "영업이익(손실)", "영업손익")
QMAP = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}


def env():
    e = {}
    for l in open(QUANT / ".env", encoding="utf-8"):
        if "=" in l:
            k, v = l.strip().split("=", 1)
            e[k] = v
    return e


def db():
    e = env()
    return pymysql.connect(host=e["DB_HOST"], port=int(e.get("DB_PORT", 3306)), user=e["DB_USER"],
                           password=e["DB_PASSWORD"], db=e["DB_NAME"], charset="utf8mb4")


# ───────────────────────── 한국 ─────────────────────────
def kr_fund():
    c = db()
    ids = ",".join(f"'{x}'" for x in OP_ID + REV_ID)
    nms = ",".join(f"'{x}'" for x in REV_NM + OP_NM)
    q = f"""select 종목코드, 사업연도, 보고서, 재무구분, 표구분, 순서, 계정ID, 계정명, 당기금액, 당기누적금액
            from dart_fs_raw where 표구분 in ('IS','CIS') and (계정ID in ({ids}) or 계정명 in ({nms}))"""
    d = pd.read_sql(q, c)
    corp = pd.read_sql("select 종목코드, acc_mt from dart_corp where 종목코드 is not null", c)
    c.close()
    dec = set(corp.loc[corp["acc_mt"] == "12", "종목코드"])
    d = d[d["종목코드"].isin(dec)]
    d["kind"] = np.where(d["계정ID"].isin(OP_ID) | d["계정명"].isin(OP_NM), "op", "rev")
    d.loc[d["계정ID"].isin(REV_ID), "kind"] = "rev"
    d["pri"] = np.where(d["계정ID"].isin(OP_ID + REV_ID), 0, 1)       # 표준계정 우선
    d["fsp"] = np.where(d["재무구분"] == "CFS", 0, 1)                    # 연결 우선
    d = d.sort_values(["fsp", "pri", "순서"]).drop_duplicates(["종목코드", "사업연도", "보고서", "kind"], keep="first")
    d["q"] = d["보고서"].map(QMAP)
    rows = []
    for (code, fy, kind), g in d.groupby(["종목코드", "사업연도", "kind"]):
        g = g.set_index("q")
        cur = g["당기금액"]
        cum = g["당기누적금액"]
        v = {}
        q1 = cur.get(1, np.nan)
        v[1] = q1
        # 2·3분기: 누적이 있으면 누적 차감, 없으면 당기(3개월) 값
        c2 = cum.get(2, np.nan)
        v[2] = c2 - q1 if np.isfinite(c2) and np.isfinite(q1) else cur.get(2, np.nan)
        c3 = cum.get(3, np.nan)
        if np.isfinite(c3) and np.isfinite(c2):
            v[3] = c3 - c2
        else:
            v[3] = cur.get(3, np.nan)
        cum9 = c3 if np.isfinite(c3) else (v[1] + v[2] + v[3])
        a = cur.get(4, np.nan)
        v[4] = a - cum9 if np.isfinite(a) and np.isfinite(cum9) else np.nan
        for k, x in v.items():
            rows.append((code, int(fy), k, kind, x))
    Q = pd.DataFrame(rows, columns=["code", "fy", "q", "kind", "v"])
    Q = Q.pivot_table(index=["code", "fy", "q"], columns="kind", values="v").reset_index()
    Q["qend"] = pd.to_datetime(Q["fy"].astype(str) + "-" + (Q["q"] * 3).astype(str) + "-01") + pd.offsets.MonthEnd(0)
    Q["avail"] = Q["qend"] + pd.to_timedelta(np.where(Q["q"] == 4, 95, 50), unit="D")
    Q = Q.rename(columns={"op": "op", "rev": "sales"})[["code", "qend", "avail", "op", "sales"]]
    Q = Q.dropna(subset=["op", "sales"]).sort_values(["code", "qend"])
    Q.to_pickle(DATA / "kr_q.pkl")
    print("한국 분기 재무", Q.shape, "종목", Q["code"].nunique(), Q["qend"].min().date(), "~", Q["qend"].max().date())
    return Q


def kr_px():
    from ohlc_panel import load
    o = load(log=lambda *a: None)
    c = o["c"].astype("float64").where(lambda x: x > 0)
    c = c.loc["2014-01-01":]
    L = pd.read_csv(CA / "larry" / "listing_info_v4.csv", dtype=str).drop_duplicates("code").set_index("code")
    nm = L["name"].reindex(c.columns).fillna("")
    fin = L["fin"].reindex(c.columns).fillna("False") == "True"
    keep = (c.columns.str[-1] == "0") & ~nm.str.contains("스팩|SPAC|기업인수목적|리츠", regex=True).values & ~fin.values
    c = c.loc[:, keep]
    c.to_pickle(DATA / "kr_px.pkl")
    # 시가총액: 매년 4월 값 × 이후 종가 변화
    fp = pd.read_pickle(CA / "larry" / "factor_panel_v2.pkl")[["code", "date", "mcap"]].dropna()
    A = fp.pivot_table(index="date", columns="code", values="mcap").reindex(columns=c.columns)
    me = c.resample("ME").last().index
    cm = c.ffill(limit=5).resample("ME").last()
    cf = c.ffill(limit=5)
    out = {}
    for t in me:
        ad = A.index[A.index <= t]
        if not len(ad) or ad[-1] < c.index[0]:
            continue
        ad = ad[-1]
        base = cf.loc[:ad].iloc[-1]
        out[t] = A.loc[ad] * (cm.loc[t] / base)
    M = pd.DataFrame(out).T
    M.to_pickle(DATA / "kr_mcap.pkl")
    ks = pd.read_csv(CA / "kullamaggie" / "KS11.csv", index_col=0, parse_dates=True)["c"]
    ks.to_pickle(DATA / "kr_index.pkl")
    print("한국 시세", c.shape, "시총 월", M.shape)


# ───────────────────────── 미국 ─────────────────────────
OPC = ["us-gaap:OperatingIncomeLoss"]
REVC = ["us-gaap:Revenues", "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", "us-gaap:SalesRevenueNet",
        "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax", "us-gaap:SalesRevenueGoodsNet"]


def _facts(cik):
    p = D13 / "fs" / f"{int(cik)}.csv.gz"
    if not p.exists():
        return None
    d = pd.read_csv(io.BytesIO(gzip.decompress(p.read_bytes())))
    if d.empty:
        return None
    d = d[d["form"].astype(str).str.match(r"^(10-K|10-Q|10-KT|10-QT)")]
    for k in ["filed", "end", "start"]:
        d[k] = pd.to_datetime(d[k], errors="coerce")
    d = d.dropna(subset=["filed", "end", "start", "val"])
    d = d[d["unit"] == "USD"]
    d["dur"] = (d["end"] - d["start"]).dt.days
    return d


def _quarters(d, concepts):
    """처음 공시된 값 기준 분기 값과 그 값을 알 수 있게 된 날(제출일)."""
    x = d[d["concept"].isin(concepts)].copy()
    if x.empty:
        return pd.DataFrame(columns=["v", "avail"])
    x["pri"] = x["concept"].map({c: i for i, c in enumerate(concepts)})
    x = x.sort_values("filed").drop_duplicates(["concept", "start", "end"], keep="first")   # 첫 공시값
    x = x.sort_values(["pri", "filed"]).drop_duplicates(["start", "end"], keep="first")
    q = {}
    for _, r in x[(x["dur"] >= 75) & (x["dur"] <= 105)].iterrows():
        q[r["end"]] = (r["val"], r["filed"])
    cum = x[(x["dur"] > 105) & (x["dur"] <= 380)].sort_values("end")
    for _, r in cum.iterrows():
        if r["end"] in q:
            continue
        same = x[(x["start"] == r["start"]) & (x["end"] < r["end"])]
        if len(same):
            p = same.sort_values("end").iloc[-1]
            if 75 <= (r["end"] - p["end"]).days <= 105:
                q[r["end"]] = (r["val"] - p["val"], max(r["filed"], p["filed"]))
                continue
        if 350 <= r["dur"] <= 380:
            ins = [k for k in q if r["start"] < k < r["end"]]
            if len(ins) == 3:
                q[r["end"]] = (r["val"] - sum(q[k][0] for k in ins), max([r["filed"]] + [q[k][1] for k in ins]))
    s = pd.DataFrame([(k, v, a) for k, (v, a) in q.items()], columns=["qend", "v", "avail"]).set_index("qend").sort_index()
    return s


def us_fund():
    S = pd.read_pickle(HERE.parent / "druckenmiller_13f" / "results" / "panel_ranked.pkl")
    m = S[["yf", "cik", "sector"]].dropna(subset=["yf", "cik"]).drop_duplicates("yf")
    m["cik"] = m["cik"].astype(int)
    rows = []
    for i, (t, cik, sec) in enumerate(m[["yf", "cik", "sector"]].itertuples(index=False)):
        d = _facts(cik)
        if d is None:
            continue
        o = _quarters(d, OPC)
        r = _quarters(d, REVC)
        if o.empty or r.empty:
            continue
        j = o.join(r, lsuffix="_op", rsuffix="_rev", how="inner")
        j["avail"] = j[["avail_op", "avail_rev"]].max(axis=1)
        j = j.rename(columns={"v_op": "op", "v_rev": "sales"})[["avail", "op", "sales"]].reset_index()
        j["code"], j["sector"] = t, sec
        rows.append(j)
        if i % 100 == 0:
            print("  미국 재무", i, "/", len(m))
    Q = pd.concat(rows, ignore_index=True).sort_values(["code", "qend"])
    Q.to_pickle(DATA / "us_q.pkl")
    m.to_pickle(DATA / "us_map.pkl")
    print("미국 분기 재무", Q.shape, "종목", Q["code"].nunique(), Q["qend"].min().date(), "~", Q["qend"].max().date())
    return Q


def us_px():
    sys.path.insert(0, str(HERE.parent / "druckenmiller_13f"))
    from features import load_px
    m = pd.read_pickle(DATA / "us_map.pkl")
    px = {}
    for t in list(m["yf"]) + ["SPY"]:
        d = load_px(t)
        if d is None:
            continue
        px[t] = d["adj"].astype(float)
    P = pd.DataFrame(px).loc["2009-01-01":]
    P.to_pickle(DATA / "us_px.pkl")
    sp = pd.read_csv(D13 / "sp500_ticker_start_end.csv")
    sp["start_date"] = pd.to_datetime(sp["start_date"])
    sp["end_date"] = pd.to_datetime(sp["end_date"]).fillna(pd.Timestamp("2100-01-01"))
    sp.to_pickle(DATA / "us_member.pkl")
    print("미국 시세", P.shape)


if __name__ == "__main__":
    what = sys.argv[1:] or ["kr_fund", "kr_px", "us_fund", "us_px"]
    for w in what:
        globals()[w]()
