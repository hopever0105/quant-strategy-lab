# -*- coding: utf-8 -*-
"""윌리엄 오닐 CAN SLIM - 재무 자료 (KRX 요청 없음, MySQL stock_db 만)

순이익을 EPS 대신 쓴다(주식 수 변화 무시). 이유: 미국 us_fs 의 EPS 는 처음 공시된 값이라 이후 액면분할이 반영되지 않아
분할 전후 비교가 크게 틀어짐. 순이익은 분할과 무관. 한국 DART 도 같은 기준(지배주주 순이익)으로 맞춤.

한국 분기 (2018~)
- dart_fs_raw: 보고서 11013(1분기)·11012(반기)·11014(3분기)·11011(사업). 연결(CFS) 우선, 없으면 별도(OFS).
- 계정: 지배주주 순이익(ProfitLossAttributableToOwnersOfParent) 우선, 없으면 당기순이익(ProfitLoss). 손익계산서(IS) 우선, 없으면 포괄손익(CIS).
- 분기 값: 1·2·3분기는 당기금액(3개월), 4분기 = 사업보고서 당기금액(1년) − 1~3분기 합.
- 12월 결산 법인만(dart_corp acc_mt = 12).
- 사용 가능일: 이 표는 정정 공시가 원래 공시를 덮어써 접수일이 늦게 찍힌 것이 많음 →
  사용 가능일 = min(접수일, 법정 기한) + 1일. 법정 기한 = 분기말 + 45일, 사업연도말 + 90일.
  (정정된 값이 원래 기한에 알려졌다고 보는 셈 — 한계에 적음)
한국 연간 (2013~2025)
- dart_fs (사업연도 순이익 ni·자본 equity, 억 원 단위 아님 — 원 그대로 비율만 씀). 사용 가능일 = 다음 해 4월 1일.
미국 (2009~)
- us_fs: NetIncomeLoss(없으면 ProfitLoss), 단위 USD. 같은 (티커, 시작, 종료) 는 처음 제출된 값.
  3개월(80~100일) 값은 그대로, 4분기 = 1년(350~380일) − 9개월 누계(260~290일, 같은 시작일).
  사용 가능일 = 그 기간 값이 처음 제출된 날 + 1일. 연간 = 1년 값, 사용 가능일 = 처음 제출일 + 1일.
  자본: StockholdersEquity (회계연도 말, 10-K).
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
JOB = Path(os.environ.get("QUANT_HOME", "quant")).parent
QUANT = JOB / "quant"
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
sys.path.insert(0, str(QUANT / "backfill"))


def _con():
    from bf_common import connect
    return connect()


# ------------------------------------------------------------------ 한국 분기
def kr_quarterly():
    fn = WORK / "kr_q.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    con = _con()
    acc = ("ifrs_ProfitLoss", "ifrs-full_ProfitLoss",
           "ifrs_ProfitLossAttributableToOwnersOfParent", "ifrs-full_ProfitLossAttributableToOwnersOfParent")
    q = ("SELECT 종목코드, 사업연도, 보고서, 재무구분, 표구분, 계정ID, 당기금액, 접수일 FROM dart_fs_raw "
         "WHERE 표구분 IN ('IS','CIS') AND 계정ID IN ({})").format(",".join(["%s"] * len(acc)))
    L = pd.read_sql(q, con, params=list(acc))
    corp = pd.read_sql("SELECT 종목코드, acc_mt FROM dart_corp", con)
    dec = set(corp.loc[corp["acc_mt"].astype(str).str.strip().isin(["12", "012"]), "종목코드"].astype(str))
    L["종목코드"] = L["종목코드"].astype(str)
    n_all = L["종목코드"].nunique()
    L = L[L["종목코드"].isin(dec)]
    L["당기금액"] = pd.to_numeric(L["당기금액"], errors="coerce")
    L = L.dropna(subset=["당기금액"])
    L["parent"] = L["계정ID"].str.contains("OwnersOfParent")
    # 우선순위: CFS > OFS, 지배주주 > 전체, IS > CIS
    L["pr"] = (L["재무구분"] != "CFS") * 4 + (~L["parent"]) * 2 + (L["표구분"] != "IS") * 1
    L = L.sort_values("pr")
    # 같은 (종목, 연도, 보고서)에서 재무구분이 섞이지 않도록: 그 종목·연도에서 가장 좋은 재무구분·계정 조합을 고름
    best = L.groupby(["종목코드", "사업연도", "보고서"]).head(1)
    best = best[["종목코드", "사업연도", "보고서", "당기금액", "접수일", "재무구분", "parent"]]
    W = best.pivot_table(index=["종목코드", "사업연도"], columns="보고서", values="당기금액", aggfunc="first")
    A = best.pivot_table(index=["종목코드", "사업연도"], columns="보고서", values="접수일", aggfunc="first")
    FS = best.pivot_table(index=["종목코드", "사업연도"], columns="보고서", values="재무구분", aggfunc="first")
    rows = []
    code_map = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}
    for (code, fy), r in W.iterrows():
        fy = int(fy)
        fs = FS.loc[(code, fy)]
        for rep, qn in code_map.items():
            if rep not in W.columns or pd.isna(r.get(rep)):
                continue
            if qn < 4:
                v = r[rep]
            else:
                parts = [r.get(x) for x in ("11013", "11012", "11014")]
                if any(pd.isna(x) for x in parts):
                    continue
                if len(set(fs.dropna().values)) > 1:      # 연결·별도가 섞이면 4분기 계산 안 함
                    continue
                v = r[rep] - sum(parts)
            pend = pd.Timestamp(fy, 3 * qn, 1) + pd.offsets.MonthEnd(0)
            dl = pend + pd.Timedelta(days=90 if qn == 4 else 45)
            rc = pd.to_datetime(A.loc[(code, fy), rep])
            av = min(rc, dl) if pd.notna(rc) else dl
            rows.append((code, pend, fy, qn, float(v), av + pd.Timedelta(days=1), rc))
    Q = pd.DataFrame(rows, columns=["code", "pend", "fy", "q", "ni", "avail", "rcept"])
    Q.attrs["n_all"] = n_all
    Q.attrs["n_dec"] = len(dec & set(L["종목코드"]))
    pd.to_pickle(Q, fn)
    return Q


# ------------------------------------------------------------------ 한국 연간
def kr_annual():
    fn = WORK / "kr_a.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    con = _con()
    L = pd.read_sql("SELECT 종목코드, 계정, 기준일, 값 FROM dart_fs WHERE 계정 IN ('ni','equity','sales')", con)
    L["기준일"] = pd.to_datetime(L["기준일"])
    L["fy"] = L["기준일"].dt.year
    W = L.pivot_table(index=["종목코드", "fy"], columns="계정", values="값", aggfunc="first").reset_index()
    W = W.rename(columns={"종목코드": "code"})
    W["code"] = W["code"].astype(str)
    W["avail"] = pd.to_datetime((W["fy"] + 1).astype(str) + "-04-01")
    pd.to_pickle(W, fn)
    return W


# ------------------------------------------------------------------ 미국
def _us_raw():
    fn = WORK / "us_fs_raw.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    con = _con()
    tags = ["NetIncomeLoss", "ProfitLoss", "StockholdersEquity"]
    q = ("SELECT 티커, 태그, 시작, 종료, 값, 양식, 제출일 FROM us_fs WHERE 단위='USD' AND 태그 IN ({}) "
         "AND 양식 IN ('10-Q','10-K','10-Q/A','10-K/A') AND 제출일 >= '2009-01-01'").format(",".join(["%s"] * len(tags)))
    L = pd.read_sql(q, con, params=tags)
    for c in ("시작", "종료", "제출일"):
        L[c] = pd.to_datetime(L[c], errors="coerce")
    L = L.dropna(subset=["티커", "종료", "제출일"])
    pd.to_pickle(L, fn)
    return L


def us_quarterly():
    fn = WORK / "us_q.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    L = _us_raw()
    L = L[L["태그"].isin(["NetIncomeLoss", "ProfitLoss"])].dropna(subset=["시작"]).copy()
    L["dur"] = (L["종료"] - L["시작"]).dt.days
    L["pr"] = (L["태그"] != "NetIncomeLoss").astype(int)
    # 같은 티커·기간에 두 태그가 있으면 NetIncomeLoss. 같은 기간은 처음 제출된 값
    L = L.sort_values(["pr", "제출일"])
    tagpick = L.groupby("티커")["pr"].min()       # 티커마다 한 태그로 고정(섞임 방지)
    L = L[L["pr"] == L["티커"].map(tagpick)]
    L = L.sort_values("제출일").drop_duplicates(["티커", "시작", "종료"], keep="first")
    q3 = L[L["dur"].between(80, 100)][["티커", "시작", "종료", "값", "제출일"]]
    m9 = L[L["dur"].between(260, 290)][["티커", "시작", "종료", "값", "제출일"]]
    fy = L[L["dur"].between(350, 380)][["티커", "시작", "종료", "값", "제출일"]]
    # 4분기 = 1년 − 9개월(같은 시작)
    j = fy.merge(m9, on=["티커", "시작"], suffixes=("_fy", "_9m"))
    j = j[(j["종료_fy"] - j["종료_9m"]).dt.days.between(80, 100)]
    q4 = pd.DataFrame({"티커": j["티커"], "시작": j["종료_9m"] + pd.Timedelta(days=1), "종료": j["종료_fy"],
                       "값": j["값_fy"] - j["값_9m"], "제출일": j[["제출일_fy", "제출일_9m"]].max(axis=1)})
    Q = pd.concat([q3.assign(src="3M"), q4.assign(src="FY-9M")], ignore_index=True)
    # 같은 종료일(±10일)에 직접 3개월 값이 있으면 그것을 우선
    Q = Q.sort_values(["티커", "종료", "src"]).drop_duplicates(["티커", "종료"], keep="first")
    Q = Q.rename(columns={"티커": "code", "종료": "pend", "값": "ni"})
    Q["avail"] = Q["제출일"] + pd.Timedelta(days=1)
    Q = Q[["code", "pend", "ni", "avail", "src"]].reset_index(drop=True)
    pd.to_pickle(Q, fn)
    return Q


def us_annual():
    fn = WORK / "us_a.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    L = _us_raw()
    N = L[L["태그"].isin(["NetIncomeLoss", "ProfitLoss"])].dropna(subset=["시작"]).copy()
    N["dur"] = (N["종료"] - N["시작"]).dt.days
    N["pr"] = (N["태그"] != "NetIncomeLoss").astype(int)
    tagpick = N.groupby("티커")["pr"].min()
    N = N[(N["pr"] == N["티커"].map(tagpick)) & N["dur"].between(350, 380)]
    N = N.sort_values("제출일").drop_duplicates(["티커", "종료"], keep="first")
    E = L[(L["태그"] == "StockholdersEquity") & L["양식"].str.startswith("10-K")]
    E = E.sort_values("제출일").drop_duplicates(["티커", "종료"], keep="first")[["티커", "종료", "값"]]
    A = N[["티커", "종료", "값", "제출일"]].merge(E, on=["티커", "종료"], how="left", suffixes=("", "_eq"))
    A = A.rename(columns={"티커": "code", "종료": "pend", "값": "ni", "값_eq": "equity"})
    A["avail"] = A["제출일"] + pd.Timedelta(days=1)
    A = A[["code", "pend", "ni", "equity", "avail"]].reset_index(drop=True)
    pd.to_pickle(A, fn)
    return A


# ------------------------------------------------------------------ 시점별 재무 지표
def quarterly_at(Q, dates, codes=None):
    """각 날짜 t(신호일)에 사용 가능한(avail ≤ t) 가장 최근 분기와 1년 전 같은 분기(종료일 차 350~380일),
    직전 분기의 1년 전 비교까지. 반환 dict(name -> DataFrame date×code)
    - qg  : 최근 분기 순이익 증가율 (q − q_4)/|q_4|
    - qpos: q > 0 and q_4 > 0
    - qg2 : 직전 분기 증가율(가속 확인용)
    - qage: 최근 분기 종료일로부터 지난 날 수(오래된 자료 걸러내기)
    """
    Q = Q.sort_values(["code", "pend"]).copy()
    if codes is not None:
        Q = Q[Q["code"].isin(set(codes))]
    out = {k: {} for k in ("qg", "qpos", "qg2", "qage", "q_ni")}
    # 종목별로 (pend, avail, ni) 시퀀스 → 날짜별 최신 분기 찾기
    for code, g in Q.groupby("code"):
        g = g.sort_values("pend")
        pend = g["pend"].values
        ni = g["ni"].values
        av = g["avail"].values
        # 1년 전 같은 분기 인덱스
        prev = np.full(len(g), -1)
        for i in range(len(g)):
            d = (pend[i] - pend[:i]).astype("timedelta64[D]").astype(int) if i else np.array([])
            k = np.where((d >= 350) & (d <= 380))[0]
            if len(k):
                prev[i] = k[-1]
        # t 시점에 알려진 분기: avail ≤ t 인 것 중 pend 가 가장 늦은 것. 그 분기의 1년 전 값도 avail ≤ t 여야 함
        for t in dates:
            tt = np.datetime64(t)
            ok = av <= tt
            if not ok.any():
                continue
            idx = np.where(ok)[0]
            i = idx[np.argmax(pend[idx])]
            j = prev[i]
            out["qage"][(t, code)] = (tt - pend[i]).astype("timedelta64[D]").astype(int)
            out["q_ni"][(t, code)] = ni[i]
            if j >= 0 and av[j] <= tt:
                b = ni[j]
                out["qpos"][(t, code)] = float(ni[i] > 0 and b > 0)
                out["qg"][(t, code)] = (ni[i] - b) / abs(b) if b != 0 else np.nan
                # 직전 분기
                before = idx[pend[idx] < pend[i]]
                if len(before):
                    i2 = before[np.argmax(pend[before])]
                    j2 = prev[i2]
                    if j2 >= 0 and av[j2] <= tt and ni[j2] != 0:
                        out["qg2"][(t, code)] = (ni[i2] - ni[j2]) / abs(ni[j2])
    res = {}
    for k, d in out.items():
        s = pd.Series(d, dtype=float)
        if len(s):
            s.index = pd.MultiIndex.from_tuples(s.index)
            res[k] = s.unstack()
        else:
            res[k] = pd.DataFrame()
    return res


def annual_at(A, dates, codes=None, nyears=4):
    """t 에 사용 가능한 최근 연간 nyears 개(연속 회계연도) 순이익 →
    - a_up : 매년 증가(ni0>ni1>...>ni_{n-1}) and 모두 > 0
    - a_cagr: (ni0/ni_{n-1})^(1/(n-1)) − 1 (둘 다 > 0일 때)
    - a_g1 : 최근 1년 증가율
    - roe  : ni0 / equity0
    """
    A = A.sort_values(["code", "pend" if "pend" in A.columns else "fy"]).copy()
    if "pend" not in A.columns:
        A["pend"] = pd.to_datetime(A["fy"].astype(int).astype(str) + "-12-31")
    if codes is not None:
        A = A[A["code"].isin(set(codes))]
    out = {k: {} for k in ("a_up", "a_cagr", "a_g1", "roe")}
    for code, g in A.groupby("code"):
        g = g.dropna(subset=["ni"]).sort_values("pend")
        pend, ni, av = g["pend"].values, g["ni"].values, g["avail"].values
        eq = g["equity"].values if "equity" in g else np.full(len(g), np.nan)
        for t in dates:
            tt = np.datetime64(t)
            idx = np.where(av <= tt)[0]
            if len(idx) == 0:
                continue
            idx = idx[np.argsort(pend[idx])][::-1][:nyears]      # 최근부터
            if len(idx) == 0:
                continue
            i0 = idx[0]
            if eq[i0] and not np.isnan(eq[i0]) and eq[i0] > 0:
                out["roe"][(t, code)] = ni[i0] / eq[i0]
            if len(idx) >= 2:
                d = (pend[idx[0]] - pend[idx[1]]).astype("timedelta64[D]").astype(int)
                if 340 <= d <= 390 and ni[idx[1]] != 0:
                    out["a_g1"][(t, code)] = (ni[idx[0]] - ni[idx[1]]) / abs(ni[idx[1]])
            if len(idx) < nyears:
                continue
            gaps = np.diff(pend[idx][::-1]).astype("timedelta64[D]").astype(int)
            if not ((gaps >= 340) & (gaps <= 390)).all():
                continue
            v = ni[idx][::-1]       # 오래된 → 최근
            up = bool((v > 0).all() and (np.diff(v) > 0).all())
            out["a_up"][(t, code)] = float(up)
            if v[0] > 0 and v[-1] > 0:
                out["a_cagr"][(t, code)] = (v[-1] / v[0]) ** (1 / (nyears - 1)) - 1
    res = {}
    for k, d in out.items():
        s = pd.Series(d, dtype=float)
        if len(s):
            s.index = pd.MultiIndex.from_tuples(s.index)
            res[k] = s.unstack()
        else:
            res[k] = pd.DataFrame()
    return res


if __name__ == "__main__":
    import time
    t0 = time.time()
    Q = kr_quarterly()
    print("한국 분기", len(Q), "종목", Q["code"].nunique(), "기간", Q["pend"].min().date(), Q["pend"].max().date(),
          "| 전체 종목", Q.attrs.get("n_all"), "12월 결산", Q.attrs.get("n_dec"), f"{time.time() - t0:.0f}s")
    late = (Q["rcept"] > Q["avail"]).mean()
    print(f"  접수일이 법정 기한보다 늦은 비율(정정·지연 → 기한으로 대체) {late:.1%}")
    A = kr_annual()
    print("한국 연간", len(A), "종목", A["code"].nunique(), A["fy"].min(), A["fy"].max())
    UQ = us_quarterly()
    print("미국 분기", len(UQ), "종목", UQ["code"].nunique(), UQ["pend"].min().date(), UQ["pend"].max().date(),
          UQ["src"].value_counts().to_dict(), f"{time.time() - t0:.0f}s")
    UA = us_annual()
    print("미국 연간", len(UA), "종목", UA["code"].nunique(), UA["pend"].min().date(), UA["pend"].max().date())
