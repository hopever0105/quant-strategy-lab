# -*- coding: utf-8 -*-
"""꾸준 성장주 - 공용 모듈

시세·유니버스·백테스트·요인은 oneil_canslim(cs_lib·cs_lib2) → dual_momentum(data·engine·setup) 그대로 재사용(원본 수정 없음).
- 한국: quant/ohlc_panel.load() 수정주가(상장폐지 포함), 월말 시총 상위 500(60일 평균 거래대금 1억 원 이상) / 전 종목(시총 상위 5,000).
- 미국: us_price, 거래대금 상위 1,000·$5 이상(상장폐지 빠짐 → 생존편향).

재무(연간, 공시 이후만)
- 한국 dart_fs: 매출(sales)·영업이익(op)·순이익(ni), 사업연도 2013~2025, 다음 해 4월 1일부터 사용(사업보고서 3월 말 기한).
- 미국 us_fs 10-K 1년(350~380일) 값: 매출(Revenues → RevenueFromContractWithCustomerExcludingAssessedTax → SalesRevenueNet →
  RevenueFromContractWithCustomerIncludingAssessedTax 순서로 그 회계연도에 있는 첫 태그), 영업이익 OperatingIncomeLoss, 순이익 NetIncomeLoss.
  같은 (티커, 태그, 종료)는 처음 제출된 값, 사용 가능일 = 그 회계연도 값이 처음 제출된 날 + 1일.

신호 (리밸런싱 전날 s 에 사용 가능한 최근 회계연도들)
- '꾸준 성장' N년: 최근 N+1개 연속 회계연도(간격 340~390일)에서 매출이 매년 증가 and 영업이익이 매년 증가 and 영업이익 모두 흑자.
- 낮은 변동성: 60일 일간 변동성이 유니버스 안 하위 50%.
- 기본: N = 3, 꾸준 성장 + 낮은 변동성 통과 종목 동일가중(최대 제한 없음), 월말 리밸런싱, 비용 편도 한국 0.25%·미국 0.10%.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "oneil_canslim"))
import cs_lib as L  # noqa: E402
import cs_lib2 as L2  # noqa: E402

E, D, F = L.E, L.D, L.F
RES = HERE / "results"
CH = HERE / "charts"
WORK = HERE / "work"
for _d in (RES, CH, WORK):
    _d.mkdir(exist_ok=True)

START = {"KR": "2017-04-01", "KRALL": "2017-04-01", "US": "2012-01-01"}


def touch_queue(stage):
    import re
    from datetime import datetime
    q = STRAT.parent / "run_queue.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-15 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/steady_growth |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")


def log(msg):
    from datetime import datetime
    with open(HERE / "진행기록.md", "a", encoding="utf-8") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {msg}\n")


# ------------------------------------------------------------------ 재무
def kr_annual():
    """code, fy, pend, sales, op, ni, avail"""
    fn = WORK / "kr_annual_sg.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    con = F._con()
    A = pd.read_sql("SELECT 종목코드, 계정, 기준일, 값 FROM dart_fs WHERE 계정 IN ('sales','op','ni','equity')", con)
    A["기준일"] = pd.to_datetime(A["기준일"])
    A["fy"] = A["기준일"].dt.year
    A = A.pivot_table(index=["종목코드", "fy"], columns="계정", values="값", aggfunc="first").reset_index()
    A = A.rename(columns={"종목코드": "code"})
    A["code"] = A["code"].astype(str)
    A["pend"] = pd.to_datetime(A["fy"].astype(int).astype(str) + "-12-31")
    A["avail"] = pd.to_datetime((A["fy"] + 1).astype(str) + "-04-01")
    A = A[["code", "fy", "pend", "sales", "op", "ni", "equity", "avail"]]
    pd.to_pickle(A, fn)
    return A


US_REV = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
          "RevenueFromContractWithCustomerIncludingAssessedTax"]


def us_annual():
    fn = WORK / "us_annual_sg.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    con = F._con()
    tags = US_REV + ["OperatingIncomeLoss", "NetIncomeLoss"]
    q = ("SELECT 티커, 태그, 시작, 종료, 값, 제출일 FROM us_fs WHERE 단위='USD' AND 태그 IN ({}) "
         "AND 양식 IN ('10-K','10-K/A') AND 제출일 >= '2009-01-01'").format(",".join(["%s"] * len(tags)))
    L_ = pd.read_sql(q, con, params=tags)
    for c in ("시작", "종료", "제출일"):
        L_[c] = pd.to_datetime(L_[c], errors="coerce")
    L_ = L_.dropna(subset=["티커", "시작", "종료", "제출일"])
    L_ = L_[(L_["종료"] - L_["시작"]).dt.days.between(350, 380)]
    L_ = L_.sort_values("제출일").drop_duplicates(["티커", "태그", "종료"], keep="first")
    pr = {t: i for i, t in enumerate(US_REV)}
    R = L_[L_["태그"].isin(US_REV)].copy()
    R["pr"] = R["태그"].map(pr)
    R = R.sort_values("pr").drop_duplicates(["티커", "종료"], keep="first")[["티커", "종료", "값", "제출일"]].rename(
        columns={"값": "sales", "제출일": "sub_s"})
    O = L_[L_["태그"] == "OperatingIncomeLoss"][["티커", "종료", "값", "제출일"]].rename(columns={"값": "op", "제출일": "sub_o"})
    N = L_[L_["태그"] == "NetIncomeLoss"][["티커", "종료", "값", "제출일"]].rename(columns={"값": "ni", "제출일": "sub_n"})
    A = R.merge(O, on=["티커", "종료"], how="outer").merge(N, on=["티커", "종료"], how="outer")
    A["avail"] = A[["sub_s", "sub_o", "sub_n"]].max(axis=1) + pd.Timedelta(days=1)
    A = A.rename(columns={"티커": "code", "종료": "pend"})[["code", "pend", "sales", "op", "ni", "avail"]]
    A = A[A["pend"] < A["avail"]].reset_index(drop=True)
    pd.to_pickle(A, fn)
    return A


def growth_at(A, dates, nmax=6):
    """신호일마다 사용 가능한 최근 연속 회계연도(최대 nmax+1개)로:
    - s_run: 매출이 연속으로 증가한 햇수(최근부터 거꾸로), o_run: 영업이익(흑자 유지 + 증가) 연속 햇수
    - s_g1·o_g1: 최근 1년 증가율, s_cagr3·o_cagr3: 3년 연평균(4개 연도, 둘 다 양수일 때), s_sd3: 최근 3년 매출 증가율 표준편차
    반환 dict(name -> DataFrame date×code)"""
    keys = ("s_run", "o_run", "s_g1", "o_g1", "s_cagr3", "o_cagr3", "s_sd3", "n_years")
    out = {k: {} for k in keys}
    A = A.dropna(subset=["sales", "op"]).sort_values(["code", "pend"])
    for code, g in A.groupby("code"):
        pend, av = g["pend"].values, g["avail"].values
        sv, ov = g["sales"].values.astype(float), g["op"].values.astype(float)
        for t in dates:
            tt = np.datetime64(t)
            idx = np.where(av <= tt)[0]
            if len(idx) == 0:
                continue
            idx = idx[np.argsort(pend[idx])][::-1][:nmax + 1]          # 최근부터
            # 연속(간격 340~390일)인 앞부분만
            keep = [idx[0]]
            for a, b in zip(idx[:-1], idx[1:]):
                d = (pend[a] - pend[b]).astype("timedelta64[D]").astype(int)
                if 340 <= d <= 390:
                    keep.append(b)
                else:
                    break
            k = np.array(keep)
            s, o = sv[k], ov[k]
            out["n_years"][(t, code)] = len(k)
            # 연속 햇수
            sr = 0
            for j in range(len(k) - 1):
                if s[j] > s[j + 1] and s[j + 1] > 0:
                    sr += 1
                else:
                    break
            orr = 0
            for j in range(len(k) - 1):
                if o[j] > o[j + 1] and o[j + 1] > 0:
                    orr += 1
                else:
                    break
            out["s_run"][(t, code)] = sr
            out["o_run"][(t, code)] = orr
            if len(k) >= 2:
                if s[1] > 0:
                    out["s_g1"][(t, code)] = s[0] / s[1] - 1
                if o[1] != 0:
                    out["o_g1"][(t, code)] = (o[0] - o[1]) / abs(o[1])
            if len(k) >= 4:
                if s[3] > 0 and s[0] > 0:
                    out["s_cagr3"][(t, code)] = (s[0] / s[3]) ** (1 / 3) - 1
                if o[3] > 0 and o[0] > 0:
                    out["o_cagr3"][(t, code)] = (o[0] / o[3]) ** (1 / 3) - 1
                if (s[1:4] > 0).all():
                    gg = s[0:3] / s[1:4] - 1
                    out["s_sd3"][(t, code)] = float(np.std(gg))
    res = {}
    for k, d in out.items():
        ser = pd.Series(d, dtype=float)
        if len(ser):
            ser.index = pd.MultiIndex.from_tuples(ser.index)
            res[k] = ser.unstack()
        else:
            res[k] = pd.DataFrame()
    return res


def fund(c, mkt):
    fn = WORK / f"growth2011_{mkt}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    rebal = pd.DatetimeIndex(c["rebal"])
    rebal = rebal[rebal >= pd.Timestamp("2011-01-01")]
    sdays = L.signal_days(c, rebal)
    A = kr_annual() if mkt.startswith("KR") else us_annual()
    A = A[A["code"].isin(set(c["c"].columns))]
    out = growth_at(A, sdays)
    m = dict(zip(sdays, rebal))
    for k, v in out.items():
        v.index = v.index.map(m)
        out[k] = v.reindex(index=rebal, columns=c["c"].columns)
    pd.to_pickle(out, fn)
    return out


# ------------------------------------------------------------------ 선택
def lowvol_pct(c, rebal):
    T = L.tech(c)
    v = L.at_s(T["vol60"], c, rebal)
    out = pd.DataFrame(index=pd.DatetimeIndex(rebal), columns=v.columns, dtype=float)
    for t in rebal:
        u = c["uni"][t]
        out.loc[t, u] = v.loc[t, u].rank(pct=True)
    return out


def pick(c, rebal, mask, score=None, maxn=None, regime=None):
    """mask: bool DataFrame(rebal×code). score 가 있으면 높은 순 maxn 개. regime: Series(bool) False 면 현금. 동일가중."""
    W, npick = {}, {}
    for t in pd.DatetimeIndex(rebal):
        u = c["uni"][t]
        ok = mask.loc[t].reindex(u).fillna(False).astype(bool)
        names = ok[ok].index
        if score is not None and maxn:
            names = score.loc[t, names].astype(float).dropna().nlargest(maxn).index
        elif maxn and len(names) > maxn:
            names = names[:maxn]
        npick[t] = len(names)
        if regime is not None and not bool(regime.loc[t]):
            W[t] = pd.Series(dtype=float)
            continue
        W[t] = pd.Series(1.0 / len(names), index=names) if len(names) else pd.Series(dtype=float)
    return W, pd.Series(npick)


def regime(c, rebal, ma=200):
    mk = L.index_regime(c, ma).reindex(L.signal_days(c, rebal)).fillna(False)
    mk.index = pd.DatetimeIndex(rebal)
    return mk
