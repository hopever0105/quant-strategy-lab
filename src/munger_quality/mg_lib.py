# -*- coding: utf-8 -*-
"""찰리 멍거 공용 모듈. 실제 매매 없음. KRX 요청 없음.

재사용: ../ackman_13f/ack_lib.py (S&P500 분기 패널 읽기, 장부 → 일별 시뮬레이션 follow(), 성과·6요인, 한국 cs_lib 엔진).
미국: S&P500 그 시점 구성종목 분기 패널(druckenmiller_13f/results/panel_ranked.pkl, 재무는 공시일 ≤ 분기말 값만).
  ROIC = 영업이익(최근 4분기) × (1 − 21%) ÷ 투하자본(자본 + 장기부채 + 단기부채 − 현금), 투하자본 > 0 일 때만.
  3년 평균 ROIC = 그 분기·4분기 전·8분기 전 ROIC 평균(그 시점들에 S&P500 안이었던 값만, 2개 이상).
  부채/자본, 이익수익률(순이익/시총), 시총 백분위.
한국: 시총 상위 500(cs_lib, quant/ohlc_panel.load(), 상장폐지 포함) 중 시총 상위 200, DART dart_fs 연간(다음 해 4월 1일부터).
  ROIC = 영업이익 × (1 − 22%) ÷ (자본 + 장기차입(ltd)), 3년 평균 = 최근 3개 사업연도 평균, 부채비율 = 부채/자본, 이익수익률 = 순이익/시총.
"""
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "ackman_13f"))
import ack_lib as A  # noqa: E402

RES = HERE / "results"
CH = HERE / "charts"
WORK = HERE / "work"
for _d in (RES, CH, WORK):
    _d.mkdir(exist_ok=True)
plt = A.plt


def touch_queue(stage):
    q = STRAT.parent / "run_queue.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-17 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/munger_quality |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")


def log(msg):
    with open(HERE / "진행기록.md", "a", encoding="utf-8") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {msg}\n")


class Out(A.Out):
    def save(self, name):
        (RES / name).write_text("\n".join(self.lines), encoding="utf-8")


# ------------------------------------------------------------------ 미국 패널
def us_panel():
    fn = WORK / "us_panel.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    P = pd.read_pickle(A.DR / "results" / "panel_ranked.pkl")
    S = P[P["src"] == "S&P500"].copy()
    S["t0"] = pd.to_datetime(S["t0"])
    S = S.drop_duplicates(["t0", "yf"])
    bad = (S["mcap"] > 5e12) | (S["mcap"] < 1e8)
    S.loc[bad, ["mcap", "pr_mcap"]] = np.nan
    debt = S[["debt", "debtc"]].sum(axis=1, min_count=1).fillna(0.0)
    ic = S["eq"] + debt - S["cash"].fillna(0.0)
    S["roic"] = (S["op_ttm"] * 0.79 / ic).where((ic > 0) & S["eq"].notna() & S["op_ttm"].notna())
    S.loc[S["roic"].abs() > 3, "roic"] = np.nan  # 투하자본이 아주 작은 경우(분모 이상) 제외
    S = S.sort_values(["yf", "t0"])
    # 3년 평균: 같은 종목의 t0, t0−1년, t0−2년 값
    key = S.set_index(["yf", "t0"])["roic"]
    def lagv(yrs):
        idx = list(zip(S["yf"], S["t0"] - pd.DateOffset(years=yrs)))
        # 분기말 날짜 맞추기
        idx = [(a, (b + pd.offsets.QuarterEnd(0)).normalize()) for a, b in idx]
        return np.array([key.get(k, np.nan) for k in idx])
    r0, r1, r2 = S["roic"].values, lagv(1), lagv(2)
    M = np.vstack([r0, r1, r2])
    cnt = np.isfinite(M).sum(axis=0)
    S["roic3"] = np.where(cnt >= 2, np.nanmean(np.where(np.isfinite(M), M, np.nan), axis=0), np.nan)
    S["roic_min3"] = np.where(cnt >= 2, np.nanmin(np.where(np.isfinite(M), M, np.nan), axis=0), np.nan)
    for c in ["roic", "roic3", "roic_min3", "ey", "debt_equity", "mcap", "op_margin", "fcf_yield"]:
        S["p_" + c] = S.groupby("t0")[c].rank(pct=True) * 100
    keep = ["t0", "yf", "name", "sector", "mcap", "p_mcap", "roic", "p_roic", "roic3", "p_roic3", "roic_min3", "p_roic_min3",
            "ey", "p_ey", "debt_equity", "p_debt_equity", "op_margin", "fcf_yield", "p_fcf_yield", "beta", "r12m", "vol60", "pr_vol60"]
    S = S[keep].reset_index(drop=True)
    S.to_pickle(fn)
    return S


UDEF = dict(mcap=50, q="p_roic3", qmin=70, de=50, ey=30, n=15, hold_keep=30, months=(3,), need_de=False, sector_ex=())


def us_books(S, P=None):
    """신호 분기말 t0(months 에 든 달만) → 다음 거래일 종가 진입. 보유 종목은 품질 순위 hold_keep 안이면 계속 보유(장기 보유).
    반환 books {t0: (진입일, {'멍거': Series}, 선택표)}"""
    P = {**UDEF, **(P or {})}
    spy = A.adj("SPY")
    out, prev = {}, []
    for t0, g in S.groupby("t0"):
        if t0.month not in P["months"]:
            continue
        g = g.set_index("yf")
        if P["sector_ex"]:
            g = g[~g["sector"].isin(P["sector_ex"])]
        base = (g["p_mcap"] >= P["mcap"]) & (g[P["q"].replace("p_", "")] > 0)
        de_ok = g["p_debt_equity"] <= P["de"]
        if not P["need_de"]:
            de_ok = de_ok | g["p_debt_equity"].isna()
        ok = (base & de_ok & (g["p_ey"] >= P["ey"])).fillna(False)
        rank = g.loc[ok, P["q"]].sort_values(ascending=False)
        top = rank[rank >= P["qmin"]]
        picks = [t for t in prev if t in rank.index[:P["hold_keep"]]]
        for t in top.index:
            if len(picks) >= P["n"]:
                break
            if t not in picks:
                picks.append(t)
        nxt = spy.index[spy.index > t0]
        if len(nxt) == 0:
            continue
        out[t0] = (nxt[0], {"멍거": pd.Series(1.0, index=picks) if picks else pd.Series(dtype=float)},
                   g.loc[picks] if picks else None)
        prev = picks
    return out


# ------------------------------------------------------------------ 한국
def kr_fin():
    fn = WORK / "kr_fin_mg.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    sys.path.insert(0, str(STRAT / "oneil_canslim"))
    import cs_data as F  # noqa: E402
    X = pd.read_sql("SELECT 종목코드, 계정, 기준일, 값 FROM dart_fs WHERE 계정 IN "
                    "('sales','op','ni','cfo','capex','equity','liab','assets','ltd')", F._con())
    X["기준일"] = pd.to_datetime(X["기준일"])
    X["fy"] = X["기준일"].dt.year
    X = X.pivot_table(index=["종목코드", "fy"], columns="계정", values="값", aggfunc="first").reset_index()
    X = X.rename(columns={"종목코드": "code"})
    X["code"] = X["code"].astype(str)
    X["avail"] = pd.to_datetime((X["fy"] + 1).astype(str) + "-04-01")
    ic = X["equity"] + X["ltd"].fillna(0.0)
    X["roic"] = (X["op"] * 0.78 / ic).where((ic > 0) & (X["equity"] > 0))
    X.loc[X["roic"].abs() > 3, "roic"] = np.nan
    X = X.sort_values(["code", "fy"])
    g = X.groupby("code")["roic"]
    X["roic3"] = g.transform(lambda s: s.rolling(3, min_periods=2).mean())
    X["roic_min3"] = g.transform(lambda s: s.rolling(3, min_periods=2).min())
    X.to_pickle(fn)
    return X


def kr_signals(c, rebal, fin):
    L, _ = A.kr_ctx()
    sdays = L.signal_days(c, rebal)
    rows = []
    for t, s in zip(pd.DatetimeIndex(rebal), sdays):
        u = c["uni"][t]
        f = fin[(fin["avail"] <= s) & fin["code"].isin(set(u))].groupby("code").tail(1).set_index("code")
        f = f[f["fy"] >= s.year - 2]
        size = c["size"]
        mc = size.loc[size.index[size.index <= t][-1]].reindex(u)
        g = pd.DataFrame(index=pd.Index(u, name="code"))
        g["mcap"] = mc
        for k in ("roic", "roic3", "roic_min3"):
            g[k] = f[k].reindex(u)
        eq = f["equity"].reindex(u).where(f["equity"].reindex(u) > 0)
        g["de"] = f["liab"].reindex(u) / eq
        g["ey"] = f["ni"].reindex(u) * 1e8 / g["mcap"]
        g["t"] = t
        rows.append(g.reset_index())
    return pd.concat(rows, ignore_index=True)


KDEF = dict(top=200, q="roic3", qmin=70, de=50, ey=30, n=15, hold_keep=30, months=(4,), sec_ex=(), sec=None)


def kr_pick(G, P=None):
    P = {**KDEF, **(P or {})}
    W, recs, prev = {}, [], []
    for t, g in G.groupby("t"):
        if t.month not in P["months"]:
            continue
        g = g.set_index("code")
        g = g[g["mcap"].rank(ascending=False) <= P["top"]].copy()
        if P["sec_ex"] and P["sec"] is not None:
            g = g[~g.index.map(P["sec"]).isin(P["sec_ex"])]
        for k in ("roic", "roic3", "roic_min3", "ey", "de", "combo", "combo1"):
            if k in g.columns:
                g["p_" + k] = g[k].rank(pct=True) * 100
        ok = (g[P["q"]] > 0) & (g["p_de"] <= P["de"]) & (g["p_ey"] >= P["ey"])
        rank = g.loc[ok.fillna(False), "p_" + P["q"]].sort_values(ascending=False)
        top = rank[rank >= P["qmin"]]
        picks = [x for x in prev if x in rank.index[:P["hold_keep"]]]
        for x in top.index:
            if len(picks) >= P["n"]:
                break
            if x not in picks:
                picks.append(x)
        W[t] = pd.Series(1.0 / len(picks), index=picks) if picks else pd.Series(dtype=float)
        recs.append(dict(t=t, n_pass=int(ok.sum()), n=len(picks), picks=",".join(picks)))
        prev = picks
    return W, pd.DataFrame(recs)
