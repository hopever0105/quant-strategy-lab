# -*- coding: utf-8 -*-
"""캐시 우드 공용 모듈. 실제 매매 없음. KRX 요청 없음.

재사용(원본 수정 없음):
 - ../ackman_13f/ack_lib.py : 야후 수정종가 adj(), 분기 장부 → 일별 시뮬레이션 follow()(시세 없는 비중은 SPY 대체·기록),
                               metrics(), ff_alpha()(Fama-French 6요인), ff6(), rf_daily(), kr_fin()(DART 연간 재무).
 - ../druckenmiller_13f/results/panel_ranked.pkl : S&P500 그 시점 구성종목 분기 패널(재무는 공시일 ≤ 분기말 값만, R&D 포함).
 - ../oneil_canslim/cs_lib.py : 한국 시총 상위 500(quant/ohlc_panel.load(), 상장폐지 포함) 월말 엔진 ctx()/run().
금리: quant/cache/druck13f/fred/DGS10.csv(미국 10년), cache/larry/FRED_IRLTLT01KRM156N 없으면 druck13f/fred/IRLTLT01KRM156N.csv(한국 장기).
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

QUANT = A.QUANT
RES = HERE / "results"
CH = HERE / "charts"
WORK = HERE / "work"
for _d in (RES, CH, WORK):
    _d.mkdir(exist_ok=True)
plt = A.plt
INNOV = ("IT", "헬스케어", "커뮤니케이션")


def touch_queue(stage):
    q = STRAT.parent / "run_queue.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-19 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/innovation_growth |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")


def log(msg):
    with open(HERE / "진행기록.md", "a", encoding="utf-8") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {msg}\n")


class Out:
    def __init__(self):
        self.lines = []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.lines.append(s)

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
    S.loc[bad, ["mcap", "ps"]] = np.nan
    S["rnd_sales"] = S["rnd_sales"].where(S["rnd_sales"] >= 0)
    S["innov"] = S["sector"].isin(INNOV) | ((S["sector"] == "미분류") & (S["rnd_sales"] > 0.05))
    for c in ["rev_g_ttm", "rnd_sales", "ps", "mcap", "gross_margin", "op_margin", "r12m"]:
        S["p_" + c] = S.groupby("t0")[c].rank(pct=True) * 100
    keep = ["t0", "yf", "name", "sector", "innov", "mcap", "p_mcap", "rev_g_ttm", "p_rev_g_ttm", "rnd_sales", "p_rnd_sales",
            "ps", "p_ps", "gross_margin", "p_gross_margin", "op_margin", "p_op_margin", "profitable", "r12m", "p_r12m", "beta", "vol60"]
    S = S[[c for c in keep if c in S.columns]].reset_index(drop=True)
    S.to_pickle(fn)
    return S


UDEF = dict(rev=70, rnd=70, innov=True, ps_max=None, prof=False, n=None, mcap=None, name="캐시우드")


def us_books(S, P=None, extra=None):
    """분기말 t0 신호(재무는 공시일 ≤ t0) → 다음 거래일 종가 진입, 다음 분기 진입일까지 동일가중 보유.
    조건: 혁신 업종(IT·헬스케어·커뮤니케이션, 미분류는 R&D/매출 > 5%) + 매출 성장(최근 4분기, 전년 대비) 백분위 ≥ rev
          + R&D/매출 백분위 ≥ rnd (rnd=None 이면 조건 없음). n 이 있으면 두 백분위 평균 상위 n."""
    P = {**UDEF, **(P or {})}
    spy = A.adj("SPY")
    out = {}
    for t0, g in S.groupby("t0"):
        g = g.set_index("yf")
        m = pd.Series(True, index=g.index)
        if P["innov"]:
            m &= g["innov"]
        if P["rev"] is not None:
            m &= g["p_rev_g_ttm"] >= P["rev"]
        if P["rnd"] is not None:
            m &= g["p_rnd_sales"] >= P["rnd"]
        if P["ps_max"] is not None:
            m &= g["p_ps"] <= P["ps_max"]
        if P["prof"]:
            m &= g["op_margin"] > 0
        if P["mcap"] is not None:
            m &= g["p_mcap"] >= P["mcap"]
        if extra is not None:
            m &= extra(g)
        m = m.fillna(False)
        sc = g.loc[m, ["p_rev_g_ttm", "p_rnd_sales"]].mean(axis=1).sort_values(ascending=False)
        picks = list(sc.index if P["n"] is None else sc.index[:P["n"]])
        nxt = spy.index[spy.index > t0]
        if len(nxt) == 0:
            continue
        out[t0] = (nxt[0], {P["name"]: pd.Series(1.0, index=picks) if picks else pd.Series(dtype=float)},
                   g.loc[picks] if picks else None)
    return out


def us_random_books(S, counts, seed, pool=None):
    """같은 분기·같은 종목 수 무작위(pool(g) 안에서)"""
    rng = np.random.default_rng(seed)
    spy = A.adj("SPY")
    out = {}
    for t0, g in S.groupby("t0"):
        g = g.set_index("yf")
        cand = g.index[pool(g).fillna(False).values] if pool is not None else g.index
        k = int(counts.get(t0, 0))
        picks = list(rng.choice(cand, size=min(k, len(cand)), replace=False)) if k > 0 else []
        nxt = spy.index[spy.index > t0]
        if len(nxt) == 0:
            continue
        out[t0] = (nxt[0], {"무작위": pd.Series(1.0, index=picks) if picks else pd.Series(dtype=float)}, None)
    return out


def bench_us(idx):
    d = {}
    for t in ("SPY", "RSP", "QQQ"):
        s = A.adj(t)
        d[t] = s.reindex(idx).ffill().pct_change().fillna(0.0) if s is not None else None
    return d


def rate_regime_us(idx, lb=252):
    """10년 국채 금리의 1년 변화(그날까지 아는 값, 하루 늦춤). 1 = 상승기, 0 = 하락기"""
    r = pd.read_csv(QUANT / "cache" / "druck13f" / "fred" / "DGS10.csv", index_col=0, parse_dates=True).iloc[:, 0]
    r = pd.to_numeric(r, errors="coerce").dropna()
    ch = (r - r.shift(lb)).shift(1)
    lvl = r.shift(1)
    return (ch.reindex(idx, method="ffill") > 0).astype(float), lvl.reindex(idx, method="ffill"), ch.reindex(idx, method="ffill")


# ------------------------------------------------------------------ 한국
def kr_ctx():
    sys.path.insert(0, str(STRAT / "oneil_canslim"))
    import cs_lib as L  # noqa: E402
    return L, L.ctx("KR")


def kr_growth(fin):
    f = fin.sort_values(["code", "fy"]).copy()
    f["sales_prev"] = f.groupby("code")["sales"].shift(1)
    f["fy_prev"] = f.groupby("code")["fy"].shift(1)
    ok = (f["fy_prev"] == f["fy"] - 1) & (f["sales_prev"] > 0) & (f["sales"] > 0)
    f["sg"] = (f["sales"] / f["sales_prev"] - 1).where(ok)
    f["opm"] = (f["op"] / f["sales"]).where(f["sales"] > 0)
    return f


def kr_sector():
    fn = WORK / "kr_sector.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    sys.path.insert(0, str(STRAT / "oneil_canslim"))
    import cs_data as F  # noqa: E402
    x = pd.read_sql("SELECT CMP_CD code, IDX_CD idx, SEC_NM_KOR sec FROM kor_sector WHERE 기준일 = (SELECT MAX(기준일) FROM kor_sector)",
                    F._con())
    s = x.drop_duplicates("code").set_index("code")["idx"]
    s.to_pickle(fn)
    return s


KDEF = dict(top=500, sg=80, n=20, months=(4, 7, 10, 1), innov=False, prof=False, opm_min=None)


def kr_weights(c, fin, P=None, sector=None):
    """리밸런싱일 t(신호일 s = 전날, 재무는 avail ≤ s, 2년 넘게 묵은 재무 제외): 시총 상위 top 중 매출 성장 백분위 ≥ sg,
    성장률 높은 순 n개 동일가중. innov=True 면 지금 업종표의 IT(G45)·헬스케어(G35)·커뮤니케이션(G50)만(생존편향 있음)."""
    L, _ = kr_ctx()
    P = {**KDEF, **(P or {})}
    rebal = [t for t in c["rebal"] if t.month in P["months"] and t >= pd.Timestamp("2015-04-01")]
    sdays = L.signal_days(c, rebal)
    W, recs = {}, []
    for t, s in zip(rebal, sdays):
        u = list(c["uni"][t])
        size = c["size"]
        mc = size.loc[size.index[size.index <= t][-1]].reindex(u)
        u = list(mc.sort_values(ascending=False).index[:P["top"]])
        f = fin[(fin["avail"] <= s) & fin["code"].isin(set(u))].groupby("code").tail(1).set_index("code")
        f = f[f["fy"] >= s.year - 2]
        g = f.reindex(u)
        g["p_sg"] = g["sg"].rank(pct=True) * 100
        m = g["p_sg"] >= P["sg"]
        if P["innov"]:
            m &= pd.Series(g.index.map(lambda x: sector.get(x, "") in ("G45", "G35", "G50")), index=g.index)
        if P["prof"]:
            m &= g["op"] > 0
        m = m.fillna(False)
        picks = list(g.loc[m, "sg"].sort_values(ascending=False).index[:P["n"]])
        W[t] = pd.Series(1.0 / len(picks), index=picks) if picks else pd.Series(dtype=float)
        recs.append(dict(t=t, n=len(picks), n_fin=int(g["sg"].notna().sum())))
    return W, pd.DataFrame(recs)
