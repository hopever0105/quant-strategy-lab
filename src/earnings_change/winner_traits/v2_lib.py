# -*- coding: utf-8 -*-
"""
상위종목 공통점 재개(목록 2-25) 공용 코드. 기존 features.py·analyze.py 는 고치지 않음.
- 분기 실적: MySQL dart_fs_raw(OpenDART 전체 재무제표 일괄 수집분) → 종목·분기별 3개월 영업이익·매출과 공시 접수일
    1분기(11013)·반기(11012)·3분기(11014) 보고서의 당기금액 = 그 분기 3개월 값
    4분기 = 사업보고서(11011) 당기금액 − 3분기 보고서 당기누적금액 (누적 없으면 1~3분기 합)
    쓸 수 있는 날 = 그 보고서 접수일 다음 날부터 (4분기는 사업보고서 접수일)
- asof(t): t 이전(접수일 < t)에 공시된 가장 최근 분기와 전년 같은 분기 비교 특징
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
RES = HERE / "results_v2"
CH = HERE / "charts_v2"
for p in (WORK, RES, CH):
    p.mkdir(exist_ok=True)
QUANT = HERE.parents[3] / "quant"
sys.path.insert(0, str(QUANT))
sys.path.insert(0, str(HERE.parent / "dual_momentum"))
sys.path.insert(0, str(HERE.parent / "ae_pairs"))

OP_IDS = ("dart_OperatingIncomeLoss",)
REV_IDS = ("ifrs-full_Revenue", "ifrs_Revenue", "dart_Revenue")


def sql(q):
    import ap_lib as A
    return A.sql(q)


def load_quarters(refresh=False):
    fn = WORK / "quarters.pkl"
    if fn.exists() and not refresh:
        return pd.read_pickle(fn)
    ids = ", ".join(repr(x) for x in OP_IDS + REV_IDS)
    raw = sql("SELECT 종목코드, 사업연도, 보고서, 재무구분, 표구분, 계정ID, 당기금액, 당기누적금액, 접수일 FROM dart_fs_raw "
              f"WHERE 표구분 IN ('IS', 'CIS') AND 계정ID IN ({ids})")
    raw["항목"] = np.where(raw["계정ID"].isin(OP_IDS), "op", "rev")
    raw["접수일"] = pd.to_datetime(raw["접수일"])
    # 같은 보고서 안 IS·CIS·계정ID 여러 줄 → 연결(CFS) 먼저, 손익계산서(IS) 먼저, 값 있는 첫 줄
    raw["_o"] = (raw["재무구분"] != "CFS").astype(int) * 2 + (raw["표구분"] != "IS").astype(int)
    raw = raw.sort_values(["종목코드", "사업연도", "보고서", "항목", "_o"])
    raw = raw.dropna(subset=["당기금액"]).drop_duplicates(["종목코드", "사업연도", "보고서", "항목"])
    rows = []
    for (code, y, item), g in raw.groupby(["종목코드", "사업연도", "항목"]):
        g = g.set_index("보고서")
        get = lambda r, c="당기금액": float(g.loc[r, c]) if r in g.index and pd.notna(g.loc[r, c]) else np.nan
        dte = lambda r: g.loc[r, "접수일"] if r in g.index else pd.NaT
        q1, q2, q3 = get("11013"), get("11012"), get("11014")
        cum3 = get("11014", "당기누적금액")
        if np.isnan(cum3) and not any(np.isnan([q1, q2, q3])):
            cum3 = q1 + q2 + q3
        ann = get("11011")
        q4 = ann - cum3 if not (np.isnan(ann) or np.isnan(cum3)) else np.nan
        for q, v, d in ((1, q1, dte("11013")), (2, q2, dte("11012")), (3, q3, dte("11014")), (4, q4, dte("11011"))):
            if not np.isnan(v):
                rows.append((code, int(y), q, item, v, d))
    Q = pd.DataFrame(rows, columns=["code", "y", "q", "item", "val", "filed"])
    Q = Q.pivot_table(index=["code", "y", "q"], columns="item", values=["val", "filed"], aggfunc="first")
    Q.columns = [f"{a}_{b}" for a, b in Q.columns]
    Q = Q.reset_index()
    Q["filed"] = Q[["filed_op", "filed_rev"]].min(axis=1) if "filed_rev" in Q else Q["filed_op"]
    Q["qi"] = Q["y"] * 4 + Q["q"] - 1           # 분기 번호
    Q = Q.rename(columns={"val_op": "op", "val_rev": "rev"})[["code", "y", "q", "qi", "op", "rev", "filed"]]
    # 전년 같은 분기
    prev = Q[["code", "qi", "op", "rev"]].copy()
    prev["qi"] = prev["qi"] + 4
    Q = Q.merge(prev.rename(columns={"op": "op_py", "rev": "rev_py"}), on=["code", "qi"], how="left")
    # 최근 4분기 합(TTM)과 1년 전 TTM
    Q = Q.sort_values(["code", "qi"])
    Q["op_ttm"] = Q.groupby("code")["op"].transform(lambda s: s.rolling(4, min_periods=4).sum())
    Q.to_pickle(fn)
    return Q


def asof(Q, t, codes=None):
    """t 이전(접수일 < t) 공시된 가장 최근 분기 기준 특징. 반환 index=종목코드"""
    t = pd.Timestamp(t)
    x = Q[Q["filed"] < t]
    if codes is not None:
        x = x[x["code"].isin(codes)]
    x = x.sort_values(["code", "qi"]).groupby("code").tail(1).set_index("code")
    out = pd.DataFrame(index=x.index)
    out["분기"] = x["y"].astype(str) + "Q" + x["q"].astype(str)
    out["분기나이일"] = (t - x["filed"]).dt.days
    out["분기영업이익증가율"] = np.where(x["op_py"] > 0, x["op"] / x["op_py"] - 1, np.nan)
    out["분기흑자전환"] = np.where(x["op"].notna() & x["op_py"].notna(), ((x["op_py"] <= 0) & (x["op"] > 0)).astype(float), np.nan)
    out["분기적자전환"] = np.where(x["op"].notna() & x["op_py"].notna(), ((x["op_py"] > 0) & (x["op"] <= 0)).astype(float), np.nan)
    out["분기매출증가율"] = np.where(x["rev_py"] > 0, x["rev"] / x["rev_py"] - 1, np.nan)
    out["분기영업이익변화_매출"] = (x["op"] - x["op_py"]) / x["rev_py"].where(x["rev_py"] > 0)
    out["분기영업이익률"] = x["op"] / x["rev"].where(x["rev"] > 0)
    out["_op"] = x["op"]
    out["_op_py"] = x["op_py"]
    out["_qi"] = x["qi"]
    return out


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def md(df, pct=(), digits=3):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([str(df.index.name or "")] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = []
        for c, v in zip(df.columns, row.values):
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("-")
                elif pct == "all" or c in pct:
                    cells.append(f"{v * 100:.2f}%")
                elif float(v).is_integer() and abs(v) >= 1:
                    cells.append(f"{int(v):,}")
                else:
                    cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)
