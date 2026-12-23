# -*- coding: utf-8 -*-
"""S-004 시간대별 거래량 예측 - 데이터 (KRX 요청 없음)

- 시봉: quant/cache/hourly/h60_built.pkl (strategies/hourly_youtube/data_h.py 가 만든 것: 야후 60분봉 09~14시 6개 + 15:30 마감 동시호가 봉)
  마감 동시호가 봉 거래량 = 일봉 거래량 - 시봉 6개 합 (야후 14시 봉에 동시호가가 빠져 있어서)
- 구간 7개: 09, 10, 11, 12, 13, 14시 봉, 마감 동시호가
- 09시 봉 거래량 0 인 종목·날짜(야후 결측)는 뺀다: 0 이면 그 거래량이 동시호가 칸으로 잘못 넘어가 비율이 틀어짐
- 유니버스: 전날까지 20일 평균 거래대금 상위 200 (미래정보 없음, 상장폐지 종목도 그날 있으면 포함)
- 시장 변수: 코스피(^KS11) 전날 수익률, 나스닥(^IXIC) 전날 밤 수익률 (macro_price)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PORT = HERE.parents[2]          # 2_포트폴리오
QUANT = PORT / "quant"
sys.path.insert(0, str(QUANT))
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
RES = HERE / "results"
RES.mkdir(exist_ok=True)
BUCKETS = ["09시", "10시", "11시", "12시", "13시", "14시", "동시호가"]
TOPN = 200


def _db():
    import pymysql
    env = dict(l.split("=", 1) for l in (QUANT / ".env").read_text(encoding="utf-8").splitlines()
               if "=" in l and not l.startswith("#"))
    return pymysql.connect(host=env["DB_HOST"], port=int(env.get("DB_PORT", 3306)), user=env["DB_USER"],
                           password=env["DB_PASSWORD"], database=env["DB_NAME"], charset="utf8mb4")


def second_thursday(y, m):
    d = pd.Timestamp(y, m, 1)
    first_thu = d + pd.Timedelta(days=(3 - d.weekday()) % 7)
    return first_thu + pd.Timedelta(days=7)


def calendar(days):
    days = pd.DatetimeIndex(days)
    s = pd.Series(days, index=days)
    cal = pd.DataFrame(index=days)
    exp = {second_thursday(y, m) for y in range(2023, 2027) for m in (3, 6, 9, 12)}
    mexp = {second_thursday(y, m) for y in range(2023, 2027) for m in range(1, 13)}
    # 만기일이 휴장이면 그 전 거래일
    def snap(ds):
        out = set()
        for d in ds:
            c = days[days <= d]
            if len(c) and (d - c[-1]).days < 5:
                out.add(c[-1])
        return out
    exp, mexp = snap(exp), snap(mexp)
    # MSCI 분기 정기변경: 2·5·8·11월 마지막 거래일 (근사 — 실제 발효일은 달마다 다를 수 있음)
    msci = set()
    for y in range(2023, 2027):
        for m in (2, 5, 8, 11):
            c = days[(days.year == y) & (days.month == m)]
            if len(c):
                msci.add(c[-1])
    cal["동시만기"] = [int(d in exp) for d in days]
    cal["월만기"] = [int(d in mexp) for d in days]
    cal["MSCI"] = [int(d in msci) for d in days]
    nxt = s.shift(-1)
    prv = s.shift(1)
    cal["월말"] = (nxt.dt.month != s.dt.month).astype(int).values
    cal["연휴전"] = ((nxt - s).dt.days >= 4).fillna(False).astype(int).values
    cal["연휴후"] = ((s - prv).dt.days >= 4).fillna(False).astype(int).values
    cal["요일"] = days.weekday
    return cal


def build(refresh=False):
    fn = CACHE / "panel_v.pkl"
    if fn.exists() and not refresh:
        return pd.read_pickle(fn)
    H = pd.read_pickle(QUANT / "cache" / "hourly" / "h60_built.pkl")
    h = H["H"]
    check_src = H["check"]
    del H
    h = h[["t", "d", "code", "h", "l", "c", "v"]]
    hr = h.t.dt.hour.values
    b = np.where(hr == 15, 6, hr - 9)
    h = h.assign(b=b)
    h = h[(h.b >= 0) & (h.b <= 6)]
    h["px"] = np.where(h.b == 6, h.c, (h.h + h.l + h.c) / 3)
    V = h.pivot_table(index=["d", "code"], columns="b", values="v", aggfunc="sum")
    P = h.pivot_table(index=["d", "code"], columns="b", values="px", aggfunc="last")
    del h
    V = V.reindex(columns=range(7))
    P = P.reindex(columns=range(7))
    n0 = len(V)
    ok = V.notna().all(axis=1) & (V[0] > 0) & (V.sum(axis=1) > 0) & P.notna().all(axis=1)
    dropped = dict(전체_종목일=int(n0), 칸빠짐=int((~V.notna().all(axis=1)).sum()),
                   시09_거래량0=int((V[0] == 0).sum()), 남은_종목일=int(ok.sum()))
    V, P = V[ok], P[ok]
    value = (V * P).sum(axis=1)
    days = sorted(V.index.get_level_values(0).unique())
    codes = sorted(V.index.get_level_values(1).unique())
    D, C = len(days), len(codes)
    di = pd.Index(days).get_indexer(V.index.get_level_values(0))
    ci = pd.Index(codes).get_indexer(V.index.get_level_values(1))
    vol = np.full((D, C, 7), np.nan)
    px = np.full((D, C, 7), np.nan)
    vol[di, ci] = V.values
    px[di, ci] = P.values
    val = np.full((D, C), np.nan)
    val[di, ci] = value.values
    # 유니버스: 전날까지 20일 평균 거래대금 상위 200 (빈 날은 0 으로 보지 않고 평균에서 제외, 최소 15일)
    vdf = pd.DataFrame(val, index=days, columns=codes)
    avg = vdf.rolling(20, min_periods=15).mean().shift(1)
    rank = avg.rank(axis=1, ascending=False)
    uni = (rank <= TOPN).values & ~np.isnan(val)
    # 시장 변수
    c = _db()
    try:
        m = pd.read_sql("SELECT `날짜` d, `티커` tk, `종가` c FROM macro_price WHERE `티커` IN ('^KS11','^IXIC') "
                        "AND `날짜` >= '2023-09-01'", c)
    except Exception:
        cols = pd.read_sql("SHOW COLUMNS FROM macro_price", c)
        raise RuntimeError(f"macro_price 열 이름 확인: {list(cols.Field)}")
    finally:
        c.close()
    m["d"] = pd.to_datetime(m.d)
    mp = m.pivot(index="d", columns="tk", values="c").sort_index()
    ks = mp["^KS11"].dropna().pct_change()
    nq = mp["^IXIC"].dropna().pct_change()
    dd = pd.DatetimeIndex(days)
    # 코스피 전날 수익률 (그날 아침에 앎)
    ks_prev = ks.reindex(dd.union(ks.index)).shift(1).reindex(dd)
    # 나스닥: 한국 날짜 d 의 아침에 아는 것 = 미국 날짜 d-1 이하 마지막 종가 수익률
    nq_prev = pd.Series([nq[nq.index < d].iloc[-1] if (nq.index < d).any() else np.nan for d in dd], index=dd)
    cal = calendar(days)
    out = dict(days=dd, codes=codes, vol=vol, px=px, val=val, uni=uni, ks_prev=ks_prev.values,
               nq_prev=nq_prev.values, cal=cal, check_src=check_src, dropped=dropped,
               ks_level=mp["^KS11"])
    pd.to_pickle(out, fn)
    return out


def checks(Pn):
    vol, uni = Pn["vol"], Pn["uni"]
    tot = np.nansum(vol, axis=2)
    sh = vol / tot[..., None]
    U = uni & np.isfinite(tot)
    rows = {}
    rows["기간"] = f"{Pn['days'][0].date()} ~ {Pn['days'][-1].date()} ({len(Pn['days'])}일)"
    rows["종목"] = len(Pn["codes"])
    rows["유니버스_종목일"] = int(U.sum())
    rows["하루_평균_유니버스_종목수"] = float(U.sum(1)[U.sum(1) > 0].mean())
    for k, v in Pn["check_src"].items():
        rows[f"원자료_{k}"] = v
    for k, v in Pn["dropped"].items():
        rows[f"뺀것_{k}"] = v
    avg = np.array([np.nanmean(sh[..., b][U]) for b in range(7)])
    for b in range(7):
        rows[f"평균비율_{BUCKETS[b]}"] = round(float(avg[b]) * 100, 2)
    auc = sh[..., 6][U]
    rows["동시호가비율_음수또는0_비율"] = float((auc <= 0).mean())
    rows["동시호가비율_50pct초과_비율"] = float((auc > 0.5).mean())
    # 시장 전체 거래량 상·하위 5일
    mv = pd.Series(np.where(U, tot, 0).sum(1), index=Pn["days"])
    mv = mv[mv > 0]
    rows["시장거래량_상위5일"] = "; ".join(f"{d.date()} {v/1e6:,.0f}백만주" for d, v in mv.nlargest(5).items())
    rows["시장거래량_하위5일"] = "; ".join(f"{d.date()} {v/1e6:,.0f}백만주" for d, v in mv.nsmallest(5).items())
    cal = Pn["cal"]
    for k in ["동시만기", "월만기", "MSCI", "월말", "연휴전", "연휴후"]:
        rows[f"달력_{k}_일수"] = int(cal[k].sum())
    return rows


def baseline_check():
    """규칙 9 기준값 점검: load() 동일가중 시장 vs 코스피 연수익(시봉 기간)."""
    import ohlc_panel
    d = ohlc_panel.load(log=lambda *a: None)
    c = d["c"].loc["2023-11-14":"2026-10-22"]
    r = c.pct_change().clip(-0.3, 0.3)
    ew = r.mean(axis=1).fillna(0)
    yrs = len(ew) / 252
    ew_cagr = (1 + ew).prod() ** (1 / yrs) - 1
    Pn = build()
    ks = Pn["ks_level"].loc["2023-11-14":"2026-10-22"].dropna()
    ks_cagr = (ks.iloc[-1] / ks.iloc[0]) ** (252 / (len(ks) - 1)) - 1
    return dict(동일가중_연수익=round(float(ew_cagr) * 100, 2), 코스피_연수익=round(float(ks_cagr) * 100, 2),
                load_종목수=int(c.shape[1]), 비용점검="1,000만원 × 0.0010 = 10,000원 (이 항목은 거래비용 대신 VWAP 차이를 쓴다)")


if __name__ == "__main__":
    Pn = build(refresh="--refresh" in sys.argv)
    rows = checks(Pn)
    rows.update({f"기준값_{k}": v for k, v in baseline_check().items()})
    s = pd.Series(rows)
    s.to_csv(RES / "데이터검사.csv", encoding="utf-8-sig", header=["값"])
    for k, v in rows.items():
        print(f"{k}: {v}")
