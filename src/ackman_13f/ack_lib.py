# -*- coding: utf-8 -*-
"""빌 애크먼 공용 모듈. 실제 매매 없음. KRX 요청 없음.

(가) 13F 따라 사기: results/holdings_stage0.csv(ack_data.py) → 분기별 장부 → 공시일(또는 분기말, 참고용) 종가 진입 일별 시뮬레이션.
    시세: 야후 수정종가(quant/cache/druck13f/px, 없으면 quant/cache/ackman13f/px). 시세 없는 종목(상장폐지·피인수)은 SPY로 대체하고 비중 기록.
    운용사 자기 회사 주식(Pershing Square Inc. PS, Pershing Square USA PSUS)은 종목 선택이 아니라 제외.
(나) '그 사람 없이' 프로필: S&P500 그 시점 구성종목 분기 패널(druckenmiller_13f/results/panel_ranked.pkl) — prof_* 함수.
(다) 한국: oneil_canslim/cs_lib(quant/ohlc_panel.load(), 시총 상위 500, 월말 엔진) — kr_* 함수.
성과지표·요인 알파: druckenmiller_13f/rule_bt.metrics·ff_factors·alpha 재사용(원본 수정 없음).
"""
import os
import re
import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
DR = STRAT / "druckenmiller_13f"
sys.path.insert(0, str(DR))
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
PX_DIRS = [QUANT / "cache" / "druck13f" / "px", QUANT / "cache" / "ackman13f" / "px"]
RES = HERE / "results"
CH = HERE / "charts"
WORK = HERE / "work"
for _d in (RES, CH, WORK):
    _d.mkdir(exist_ok=True)
SELF = {"PS", "PSUS"}  # 운용사 자기 회사·자기 펀드
COST = 0.001           # 미국 편도 0.10%
SEG = {"전체": ("2011-11-01", "2026-12-31"), "앞(2011-11~2018)": ("2011-11-01", "2018-12-31"),
       "뒤(2019~2026)": ("2019-01-01", "2026-12-31"), "2025 제외": None}

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


# ------------------------------------------------------------------ 진행 기록(규칙 8)
def touch_queue(stage):
    q = STRAT.parent / "run_queue.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-16 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/ackman_13f |", ln)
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


# ------------------------------------------------------------------ 시세
_PX = {}


def px(t):
    """야후 데이터프레임(adj, close, vol) 또는 None"""
    if t in _PX:
        return _PX[t]
    d = None
    if isinstance(t, str):
        for dd in PX_DIRS:
            p = dd / f"{t}.pkl"
            if p.exists():
                x = pd.read_pickle(p)
                if len(x):
                    x.index = pd.to_datetime(x.index).tz_localize(None)
                    d = x[~x.index.duplicated()].sort_index().astype(float)
                break
    _PX[t] = d
    return d


def adj(t):
    d = px(t)
    return None if d is None else d["adj"]


def rf_daily(idx):
    irx = px("^IRX")
    if irx is None:
        return pd.Series(0.0, index=idx)
    return (irx["close"] / 100 / 252).reindex(idx).ffill().fillna(0.0)


# ------------------------------------------------------------------ 13F 장부
def holdings():
    g = pd.read_csv(RES / "holdings_stage0.csv", dtype={"cusip": str}, parse_dates=["period", "filed"])
    g = g[~g["yf"].isin(SELF)].copy()
    g["px13f"] = g["value"] / g["shares"]
    tot = g.groupby("period")["value"].transform("sum")
    g["weight"] = g["value"] / tot
    # 같은 회사 두 종류 주식(GOOG·GOOGL)은 하나로(행동 판단용 키)
    g["key"] = g["yf"].fillna(g["cusip"]).replace({"GOOGL": "GOOG"})
    rows = []
    ps = sorted(g["period"].unique())
    prev = None
    for p in ps:
        cur = g[g["period"] == p].groupby("key").agg(name=("name", "first"), yf=("yf", "first"), filed=("filed", "first"),
                                                       value=("value", "sum"), shares=("shares", "sum"),
                                                       weight=("weight", "sum"))
        cur["px13f"] = cur["value"] / cur["shares"]
        for k, r in cur.iterrows():
            act, chg, split = "유지", np.nan, 1.0
            if prev is None:
                act = "첫 분기"
            elif k not in prev.index:
                act = "신규"
            else:
                sp, pp = prev.at[k, "shares"], prev.at[k, "px13f"]
                ratio = r["shares"] / sp
                # 분할: 주식수 k배(정수에 가까움) + 13F 가격 1/k 근처
                for kk in (2, 3, 4, 5, 10, 15, 20, 50):
                    if abs(ratio / kk - 1) < 0.25 and abs(r["px13f"] * kk / pp - 1) < 0.5:
                        split = kk
                        break
                chg = r["shares"] / (sp * split) - 1
                act = "확대" if chg > 0.10 else ("축소" if chg < -0.10 else "유지")
            rows.append(dict(period=p, filed=r["filed"], key=k, name=r["name"], yf=r["yf"], value=r["value"],
                             weight=r["weight"], shares=r["shares"], chg=chg, split=split, action=act))
        if prev is not None:
            for k in prev.index.difference(cur.index):
                rows.append(dict(period=p, filed=cur["filed"].iloc[0], key=k, name=prev.at[k, "name"], yf=prev.at[k, "yf"],
                                 value=0.0, weight=0.0, shares=0.0, chg=-1.0, split=1.0, action="청산"))
        prev = cur
    T = pd.DataFrame(rows)
    return T


def books(T):
    """분기 → (공시일, {장부이름: Series(티커 또는 '__NA__:키' → 목표 비중)})"""
    out = {}
    for p, g in T.groupby("period"):
        h = g[g["shares"] > 0].copy()
        h["tk"] = h["yf"].where(h["yf"].notna(), "__NA__:" + h["key"].astype(str))
        f = g["filed"].iloc[0]
        b = {}
        b["A1 전체 복제(평가액 비중)"] = h.groupby("tk")["weight"].sum()
        b["A2 동일가중"] = pd.Series(1.0, index=h["tk"].unique())
        top = h.sort_values("weight", ascending=False)
        b["A3 상위 3"] = pd.Series(1.0, index=top["tk"].head(3).unique())
        b["A4 상위 5"] = pd.Series(1.0, index=top["tk"].head(5).unique())
        out[p] = (f, b, h)
    return out


def new_buy_books(T, hold_q=4, min_w=0.0):
    """신규 편입 종목만: 공시일 진입 후 hold_q 분기(공시 4번) 동안 보유, 동일가중. min_w 이상 비중으로 신규인 것만"""
    ps = sorted(T["period"].unique())
    nb = {p: T[(T["period"] == p) & (T["action"] == "신규") & (T["weight"] >= min_w)] for p in ps}
    out = {}
    for i, p in enumerate(ps):
        names = []
        for k in range(hold_q):
            if i - k >= 0:
                x = nb[ps[i - k]]
                names += list(x["yf"].where(x["yf"].notna(), "__NA__:" + x["key"].astype(str)))
        names = list(dict.fromkeys(names))
        f = T.loc[T["period"] == p, "filed"].iloc[0]
        out[p] = (f, {"신규": pd.Series(1.0, index=names) if names else pd.Series(dtype=float)}, None)
    return out


# ------------------------------------------------------------------ 따라 사기 시뮬레이션
def follow(bk, name, start_key="filed", cost=COST, end=None, missing="spy", lag_days=0):
    """bk: books() 결과. start_key 'filed'(공시일 종가 진입) / 'period'(분기말, 불가능·참고).
    missing: 'spy' 시세 없는 비중을 SPY로 / 'drop' 빼고 나머지로 재가중.
    lag_days: 공시일 뒤 며칠 더 늦게 진입(지연 민감도).
    반환: 일별 수익률 Series, 기록 DataFrame(분기·진입일·종목 수·SPY 대체 비중·회전율)"""
    spy = adj("SPY")
    end = spy.index[-1] if end is None else pd.Timestamp(end)
    keys = sorted(bk)
    daily, rec = [], []
    prev_w = pd.Series(dtype=float)
    for i, p in enumerate(keys):
        f, b, _ = bk[p]
        w = b[name].copy()
        w = w[w > 0]
        t0 = pd.Timestamp(f if start_key == "filed" else p) + pd.Timedelta(days=lag_days)
        if i + 1 < len(keys):
            nf = bk[keys[i + 1]][0]
            t1 = pd.Timestamp(nf if start_key == "filed" else keys[i + 1]) + pd.Timedelta(days=lag_days)
        else:
            t1 = end
        t1 = min(t1, end)
        idx = spy[(spy.index > t0) & (spy.index <= t1)].index
        if len(idx) == 0:
            continue
        if len(w) == 0:
            r = pd.Series(0.0, index=idx)
            r.iloc[0] -= prev_w.abs().sum() * cost
            daily.append(r)
            prev_w = pd.Series(dtype=float)
            rec.append(dict(period=p, t0=t0, n=0, spy_sub=0.0, turnover=prev_w.abs().sum(), trades=len(prev_w)))
            continue
        w = w / w.sum()
        series, miss = {}, 0.0
        for t, wt in w.items():
            s = adj(t) if not str(t).startswith("__NA__") else None
            ok = s is not None and len(s[:t0]) > 0 and (t0 - s[:t0].index[-1]).days <= 7 and len(s[s.index > t0]) > 0
            if not ok:
                miss += wt
                continue
            series[t] = s
        if missing == "drop" and miss < 1.0:
            w = w.drop([t for t in w.index if t not in series])
            w = w / w.sum()
        elif miss > 0:
            ww = w.drop([t for t in w.index if t not in series])
            ww["SPY"] = ww.get("SPY", 0.0) + miss
            w = ww
            series["SPY"] = spy
        val = pd.DataFrame(index=idx)
        for t, wt in w.items():
            s = series[t]
            base = s[:t0].iloc[-1]
            # 보유 중 상장폐지되면 마지막 가격 유지(현금화)
            val[t] = s[(s.index > t0) & (s.index <= t1)].reindex(idx).ffill().fillna(s[:t1].iloc[-1]) / base * wt
        v = val.sum(axis=1)
        r = v.pct_change()
        r.iloc[0] = v.iloc[0] - 1
        allk = w.index.union(prev_w.index)
        dw = (w.reindex(allk, fill_value=0) - prev_w.reindex(allk, fill_value=0)).abs()
        to = dw.sum()
        r.iloc[0] -= to * cost
        ev = val.iloc[-1]
        prev_w = ev / ev.sum()
        daily.append(r)
        rec.append(dict(period=p, t0=t0, n=len(w), spy_sub=miss, turnover=to, trades=int((dw > 0.005).sum())))
    return pd.concat(daily).sort_index(), pd.DataFrame(rec)


# ------------------------------------------------------------------ 성과
def seg_slice(r, seg):
    if seg == "2025 제외":
        return r[r.index.year != 2025]
    a, b = SEG[seg]
    return r[a:b]


def metrics(r, rf, bench=None):
    r = r.dropna()
    if len(r) < 60:
        return {}
    rfx = rf.reindex(r.index).fillna(0)
    yrs = len(r) / 252
    nav = (1 + r).cumprod()
    out = {"CAGR": nav.iloc[-1] ** (1 / yrs) - 1, "변동성": r.std() * np.sqrt(252),
           "샤프": (r - rfx).mean() / r.std() * np.sqrt(252), "MDD": (nav / nav.cummax() - 1).min()}
    if bench is not None:
        b = bench.reindex(r.index).fillna(0)
        nb = (1 + b).cumprod()
        out["벤치CAGR"] = nb.iloc[-1] ** (1 / yrs) - 1
        out["초과CAGR"] = out["CAGR"] - out["벤치CAGR"]
        yr = (1 + r).groupby(r.index.year).prod() - (1 + b).groupby(b.index.year).prod()
        out["이긴 해"] = f"{int((yr > 0).sum())}/{len(yr)}"
    return out


def ff_alpha(r, ff, a=None, b=None):
    d = pd.concat([r.rename("r"), ff], axis=1, join="inner")
    if a is not None:
        d = d[a:b]
    d = d.dropna()
    if len(d) < 60:
        return {}
    y = d["r"] - d["RF"]
    out = {}
    for nm, cols in [("CAPM", ["Mkt-RF"]), ("FF6", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"])]:
        m = sm.OLS(y, sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        out[f"{nm}알파"] = m.params["const"] * 252
        out[f"{nm}t"] = m.tvalues["const"]
        if nm == "FF6":
            for c in cols:
                out[f"β{c}"] = m.params[c]
                out[f"t{c}"] = m.tvalues[c]
    return out


def ff6():
    return pd.read_pickle(QUANT / "cache" / "druck13f" / "ff6_daily.pkl")


def yearly(d):
    return pd.DataFrame({k: (1 + v).groupby(v.index.year).prod() - 1 for k, v in d.items()})


def fmt_row(m):
    o = []
    for k in ["CAGR", "벤치CAGR", "초과CAGR", "MDD", "샤프", "변동성", "회전율", "거래 수", "이긴 해", "CAPM알파", "CAPMt", "FF6알파", "FF6t"]:
        v = m.get(k)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        if isinstance(v, str):
            o.append(f"{k} {v}")
        elif k in ("샤프", "CAPMt", "FF6t"):
            o.append(f"{k} {v:+.2f}")
        elif k == "거래 수":
            o.append(f"{k} {int(v)}")
        else:
            o.append(f"{k} {v:+.1%}")
    return " | ".join(o)


# ------------------------------------------------------------------ (나) 미국 프로필: S&P500 그 시점 구성종목 분기 패널
PDEF = dict(mcap=50, fcfm=60, roe=50, de=60, fy=40, n=10, buffer=0, score=("pr_fcf_margin", "pr_roe", "pr_fcf_yield", "inv_de"),
            need_de=False)


def sp_panel():
    fn = WORK / "sp_panel.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    P = pd.read_pickle(DR / "results" / "panel_ranked.pkl")
    S = P[P["src"] == "S&P500"].copy()
    S["t0"] = pd.to_datetime(S["t0"])
    bad = (S["mcap"] > 5e12) | (S["mcap"] < 1e8)
    S.loc[bad, ["mcap", "pr_mcap", "fcf_yield", "pr_fcf_yield"]] = np.nan
    S["inv_de"] = 100 - S["pr_debt_equity"]
    keep = ["t0", "yf", "name", "sector", "mcap", "pr_mcap", "fcf_margin", "pr_fcf_margin", "roe", "pr_roe", "debt_equity",
            "pr_debt_equity", "inv_de", "fcf_yield", "pr_fcf_yield", "op_margin", "pr_op_margin", "rev_g_ttm", "pr_rev_g_ttm",
            "beta", "vol60", "pr_vol60", "r12m", "pr_r12m", "vs200", "ey", "bm", "pr_bm", "gross_margin", "pr_gross_margin",
            "fs_age_days", "cik"]
    S = S[[c for c in keep if c in S.columns]].drop_duplicates(["t0", "yf"])
    S.to_pickle(fn)
    return S


def prof_mask(g, P):
    m = (g["pr_mcap"] >= P["mcap"]) & (g["fcf_margin"] > 0) & (g["pr_fcf_margin"] >= P["fcfm"]) \
        & (g["roe"] > 0) & (g["pr_roe"] >= P["roe"]) & (g["pr_fcf_yield"] >= P["fy"])
    de_ok = g["pr_debt_equity"] <= P["de"]
    if not P["need_de"]:
        de_ok = de_ok | g["pr_debt_equity"].isna()   # 부채 태그 없음(무차입 많음) 허용
    return (m & de_ok).fillna(False)


def prof_score(g, P):
    cols = list(P["score"])
    x = g[cols].copy()
    if "inv_de" in cols:
        x["inv_de"] = x["inv_de"].fillna(75.0)
    return x.mean(axis=1, skipna=True)


def prof_us_books(S, P=None, extra_mask=None):
    """t0(분기말) 신호 → 다음 거래일 종가 진입. 반환 books 형식 {t0: (진입일, {'프로필': Series}, 선택표)}"""
    P = {**PDEF, **(P or {})}
    spy = adj("SPY")
    out, prev = {}, []
    for t0, g in S.groupby("t0"):
        g = g.set_index("yf")
        m = prof_mask(g, P)
        if extra_mask is not None:
            m &= extra_mask(g).reindex(g.index).fillna(False)
        sc = prof_score(g[m], P).sort_values(ascending=False)
        picks = list(sc.index[:P["n"]])
        if P["buffer"] and prev:
            keep = [t for t in prev if t in sc.index[:P["buffer"]]]
            picks = keep + [t for t in sc.index if t not in keep][:max(P["n"] - len(keep), 0)]
        nxt = spy.index[spy.index > t0]
        if len(nxt) == 0:
            continue
        out[t0] = (nxt[0], {"프로필": pd.Series(1.0, index=picks) if picks else pd.Series(dtype=float)},
                   g.loc[picks] if picks else None)
        prev = picks
    return out


# ------------------------------------------------------------------ (다) 한국 프로필
def kr_ctx():
    sys.path.insert(0, str(STRAT / "oneil_canslim"))
    import cs_lib as L  # noqa: E402
    return L, L.ctx("KR")


def kr_fin():
    """DB dart_fs 연간: sales op ni cfo capex equity liab assets, 사업연도 다음 해 4월 1일부터 사용"""
    fn = WORK / "kr_fin.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    sys.path.insert(0, str(STRAT / "oneil_canslim"))
    import cs_data as F  # noqa: E402
    con = F._con()
    A_ = pd.read_sql("SELECT 종목코드, 계정, 기준일, 값 FROM dart_fs WHERE 계정 IN "
                     "('sales','op','ni','cfo','capex','equity','liab','assets')", con)
    A_["기준일"] = pd.to_datetime(A_["기준일"])
    A_["fy"] = A_["기준일"].dt.year
    A_ = A_.pivot_table(index=["종목코드", "fy"], columns="계정", values="값", aggfunc="first").reset_index()
    A_ = A_.rename(columns={"종목코드": "code"})
    A_["code"] = A_["code"].astype(str)
    A_["avail"] = pd.to_datetime((A_["fy"] + 1).astype(str) + "-04-01")
    A_.to_pickle(fn)
    return A_


KDEF = dict(top=200, fcfm=60, roe=50, de=60, fy=40, n=10, months=(1, 4, 7, 10), buffer=0,
            score=("p_fcfm", "p_roe", "p_fy", "inv_de"))


def kr_signals(c, rebal, fin):
    """리밸런싱일 t 마다(신호일 s = 전날, 재무는 avail <= s): 시총·FCF 이익률·ROE·부채비율·FCF 수익률"""
    L, _ = kr_ctx()
    sdays = L.signal_days(c, rebal)
    rows = []
    fin = fin.sort_values("fy")
    for t, s in zip(pd.DatetimeIndex(rebal), sdays):
        u = c["uni"][t]
        f = fin[(fin["avail"] <= s) & fin["code"].isin(set(u))].groupby("code").tail(1).set_index("code")
        f = f[f["fy"] >= s.year - 2]  # 2년 넘게 묵은 재무 제외
        size = c["size"]
        mc = size.loc[size.index[size.index <= t][-1]].reindex(u)
        g = pd.DataFrame(index=pd.Index(u, name="code"))
        g["mcap"] = mc
        capex = f["capex"].abs().reindex(u).fillna(0.0)
        fcf = f["cfo"].reindex(u) - capex
        g["fcfm"] = fcf / f["sales"].reindex(u).where(f["sales"].reindex(u) > 0)
        eq = f["equity"].reindex(u).where(f["equity"].reindex(u) > 0)
        g["roe"] = f["ni"].reindex(u) / eq
        g["de"] = f["liab"].reindex(u) / eq
        g["fy"] = fcf * 1e8 / g["mcap"]   # dart_fs 단위 억 원 → 원
        g["opm"] = f["op"].reindex(u) / f["sales"].reindex(u).where(f["sales"].reindex(u) > 0)
        g["t"] = t
        rows.append(g.reset_index())
    G = pd.concat(rows, ignore_index=True)
    return G


def kr_pick(G, P=None):
    P = {**KDEF, **(P or {})}
    W, recs, prev = {}, [], []
    for t, g in G.groupby("t"):
        if t.month not in P["months"]:
            continue
        g = g.set_index("code")
        g = g[g["mcap"].rank(ascending=False) <= P["top"]].copy()
        for k in ("fcfm", "roe", "fy", "de", "opm"):
            g["p_" + k] = g[k].rank(pct=True) * 100
        g["inv_de"] = (100 - g["p_de"]).fillna(50.0)
        m = (g["fcfm"] > 0) & (g["p_fcfm"] >= P["fcfm"]) & (g["roe"] > 0) & (g["p_roe"] >= P["roe"]) \
            & (g["p_fy"] >= P["fy"]) & (g["p_de"] <= P["de"])
        sc = g.loc[m.fillna(False), list(P["score"])].mean(axis=1).sort_values(ascending=False)
        picks = list(sc.index[:P["n"]])
        if P["buffer"] and prev:
            keep = [x for x in prev if x in sc.index[:P["buffer"]]]
            picks = keep + [x for x in sc.index if x not in keep][:max(P["n"] - len(keep), 0)]
        W[t] = pd.Series(1.0 / len(picks), index=picks) if picks else pd.Series(dtype=float)
        recs.append(dict(t=t, n_pass=int(m.sum()), n=len(picks), picks=",".join(picks)))
        prev = picks
    return W, pd.DataFrame(recs)
