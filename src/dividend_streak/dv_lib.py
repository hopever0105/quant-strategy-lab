# -*- coding: utf-8 -*-
"""장기 고배당주 공용 모듈. 실제 매매 없음. KRX 요청 없음(이미 쌓인 DB만).

재사용: ../ackman_13f/ack_lib.py (야후 시세 캐시 px/adj, follow() 엔진, 성과·6요인, 한국 cs_lib 엔진·kr_fin),
        ../fcf_focus_value/gb_lib.py (시총 고친 S&P500 패널 us_panel(fixed=True) — 이익·시총·업종).
미국 배당: 야후 '수정종가 ÷ 종가' 비율이 배당락일에 바뀌는 것으로 주당 배당을 복원
  r_t = adj_t / close_t,  배당락일 t 의 주당 배당 D_t = close_{t−1} × (1 − r_{t−1} / r_t)   (close 는 분할 반영 종가라 분할과 무관)
  → 최근 1년 주당 배당 합 ÷ t0 종가 = 배당수익률, 달력 연도별 주당 배당 합 = 연간 주당 배당(DPS).
한국 배당: DB dart_div_raw '현금배당금총액(백만원)'(사업보고서 당기·전기·전전기, 2013~2025 사업연도), 사업연도 y 배당은 y+1년 4월 1일부터 사용
  (quant/backfill/job_value.py div_events 와 같은 규칙: 같은 연도는 가장 최근 보고서의 당기 값을 우선). 배당수익률 = 배당총액 ÷ 신호일 시총.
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
sys.path.insert(0, str(STRAT / "fcf_focus_value"))
import ack_lib as A  # noqa: E402
import gb_lib as GB  # noqa: E402

RES = HERE / "results"
CH = HERE / "charts"
WORK = HERE / "work"
for _d in (RES, CH, WORK):
    _d.mkdir(exist_ok=True)
plt = A.plt
QID = "2-21"
KEY = "배당"


def touch_queue(stage):
    q = STRAT.parent / "run_queue.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith(f"| {QID} |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/dividend_streak |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")


def log(msg):
    with open(HERE / "진행기록.md", "a", encoding="utf-8") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {msg}\n")


class Out(A.Out):
    def save(self, name):
        (RES / name).write_text("\n".join(self.lines), encoding="utf-8")


# ------------------------------------------------------------------ 미국 배당 복원
def us_divs(t):
    """배당락일별 주당 배당(분할 반영 기준) Series. 시세 없으면 None"""
    d = A.px(t)
    if d is None or len(d) < 300:
        return None
    r = (d["adj"] / d["close"]).replace([np.inf, -np.inf], np.nan).dropna()
    x = r.shift(1) / r
    m = (x < 0.99995) & (x > 0.5)
    D = (d["close"].shift(1).reindex(r.index) * (1 - x))[m]
    return D[D > 0]


def us_div_panel(S):
    """S(패널)의 (t0, yf)마다: 최근 1년 주당 배당 합, t0 종가, 배당수익률, 직전 달력연도들의 DPS 와 연속 유지·증가 햇수"""
    fn = WORK / "us_div_panel.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    rows = []
    for t, g in S.groupby("yf"):
        d = A.px(t)
        D = us_divs(t)
        if d is None or D is None:
            continue
        first_year = d.index[0].year + (0 if d.index[0] <= pd.Timestamp(d.index[0].year, 1, 10) else 1)
        dps = D.groupby(D.index.year).sum()
        for t0 in g["t0"]:
            c = d["close"][:t0]
            if len(c) == 0:
                continue
            ttm = D[(D.index > t0 - pd.Timedelta(days=365)) & (D.index <= t0)].sum()
            y0 = t0.year - 1
            # 연속 유지·증가 햇수: y0 부터 거꾸로, DPS_y > 0 이고 DPS_y >= 0.98 × DPS_{y−1}
            streak = 0
            y = y0
            while y - 1 >= first_year:
                a, b = dps.get(y, 0.0), dps.get(y - 1, 0.0)
                if a > 0 and b > 0 and a >= 0.98 * b:
                    streak += 1
                    y -= 1
                else:
                    break
            pay_years = 0
            y = y0
            while y >= first_year and dps.get(y, 0.0) > 0:
                pay_years += 1
                y -= 1
            g5 = dps.get(y0, np.nan) / dps.get(y0 - 5, np.nan) - 1 if dps.get(y0 - 5, 0) > 0 else np.nan
            rows.append(dict(t0=t0, yf=t, div_ttm=ttm, close=c.iloc[-1], dy=ttm / c.iloc[-1] if c.iloc[-1] > 0 else np.nan,
                             streak=streak, pay_years=pay_years, dps_y0=dps.get(y0, 0.0), dps_g5=g5,
                             hist_ok=(y0 - first_year)))
    R = pd.DataFrame(rows)
    R.to_pickle(fn)
    return R


def us_panel():
    fn = WORK / "us_panel_div.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    S = GB.us_panel(True)
    P = pd.read_pickle(A.DR / "results" / "panel_ranked_mcapfix.pkl")
    P = P[P["src"] == "S&P500"].drop_duplicates(["t0", "yf"])[["t0", "yf", "ni_ttm", "ni_g_ttm"]]
    P["t0"] = pd.to_datetime(P["t0"])
    S = S.merge(P, on=["t0", "yf"], how="left")
    R = us_div_panel(S)
    S = S.merge(R, on=["t0", "yf"], how="left")
    S.loc[S["dy"] > 0.25, "dy"] = np.nan          # 25% 넘는 배당수익률은 자료 이상·특별배당으로 보고 제외
    S["payout"] = (S["dy"] / S["ey"]).where(S["ey"] > 0)
    S["p_dy"] = S.groupby("t0")["dy"].rank(pct=True) * 100
    S.to_pickle(fn)
    return S


UDEF = dict(n=20, hold_keep=40, months=(3,), streak=3, trap="ni_growth", payout_max=1.0, mcap=0, sector_ex=(), dy_cap=None,
            score="dy", hist_need=True)


def us_mask(g, P):
    m = (g["dy"] > 0) & (g["streak"] >= P["streak"]) & (g["p_mcap"] >= P["mcap"])
    if P["hist_need"]:
        m &= g["hist_ok"] >= P["streak"]            # 시세가 짧아 연속 햇수를 판정할 수 없는 종목 제외
    if P["trap"] == "ni_growth":                    # 이익 감소 함정 필터: 순이익 > 0, 최근 4분기 순이익 전년 대비 ≥ 0, 배당성향 ≤ payout_max
        m &= (g["ni_ttm"] > 0) & (g["ni_g_ttm"].fillna(-1) >= 0) & (g["payout"] <= P["payout_max"])
    elif P["trap"] == "ni_pos":
        m &= (g["ni_ttm"] > 0) & (g["payout"] <= P["payout_max"])
    if P["sector_ex"]:
        m &= ~g["sector"].isin(P["sector_ex"])
    if P["dy_cap"] is not None:
        m &= g["dy"] <= P["dy_cap"]
    return m.fillna(False)


def us_books(S, P=None):
    P = {**UDEF, **(P or {})}
    spy = A.adj("SPY")
    out, prev = {}, []
    for t0, g in S.groupby("t0"):
        if t0.month not in P["months"]:
            continue
        g = g.set_index("yf")
        ok = us_mask(g, P)
        sc = g.loc[ok, "dy"] if P["score"] == "dy" else g.loc[ok, P["score"]]
        rank = sc.dropna().sort_values(ascending=False)
        picks = [t for t in prev if t in rank.index[:P["hold_keep"]]] if P["hold_keep"] else []
        for t in rank.index:
            if len(picks) >= P["n"]:
                break
            if t not in picks:
                picks.append(t)
        nxt = spy.index[spy.index > t0]
        if len(nxt) == 0:
            continue
        out[t0] = (nxt[0], {KEY: pd.Series(1.0, index=picks) if picks else pd.Series(dtype=float)},
                   g.loc[picks].assign(n_pass=int(ok.sum())) if picks else None)
        prev = picks
    return out


# ------------------------------------------------------------------ 한국
def kr_div():
    fn = WORK / "kr_div.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    sys.path.insert(0, str(STRAT / "oneil_canslim"))
    import cs_data as F  # noqa: E402
    d = pd.read_sql("SELECT `종목코드` code, `보고서연도` y, thstrm, frmtrm, lwfr FROM dart_div_raw WHERE se='현금배당금총액(백만원)'", F._con())

    def num(s):
        try:
            return float(str(s).replace(",", ""))
        except ValueError:
            return np.nan

    rows = {}
    for r in d.itertuples():
        for yy, val, pri in ((r.y, r.thstrm, 0), (r.y - 1, r.frmtrm, 1), (r.y - 2, r.lwfr, 2)):
            v = num(val)
            if np.isnan(v):
                continue
            k = (str(r.code), int(yy))
            if k not in rows or rows[k][1] > pri:
                rows[k] = (v * 1e6, pri)
    out = pd.DataFrame([(c, y, v) for (c, y), (v, _) in rows.items()], columns=["code", "fy", "div"])
    out.to_pickle(fn)
    return out


def kr_G(KR, rebal):
    """리밸런싱일마다: 시총, 배당수익률(최근 사업연도 배당총액 ÷ 시총), 연속 유지·증가 햇수, 순이익·전년 순이익, 배당성향"""
    fn = WORK / "kr_G2.pkl"   # kr_G.pkl(기본 실행)은 배당수익률 단위가 1억 배 작았음(순위·결과는 같음)
    if fn.exists():
        return pd.read_pickle(fn)
    L, _ = A.kr_ctx()
    dv = kr_div()
    piv = dv.pivot_table(index="code", columns="fy", values="div", aggfunc="first")
    fin = A.kr_fin()
    nip = fin.pivot_table(index="code", columns="fy", values="ni", aggfunc="first")
    sdays = L.signal_days(KR, rebal)
    rows = []
    for t, s in zip(pd.DatetimeIndex(rebal), sdays):
        y0 = s.year - 1 if s >= pd.Timestamp(s.year, 4, 1) else s.year - 2   # 그 시점에 쓸 수 있는 최근 사업연도
        u = KR["uni"][t]
        size = KR["size"]
        mc = size.loc[size.index[size.index <= t][-1]].reindex(u)
        g = pd.DataFrame(index=pd.Index(u, name="code"))
        g["mcap"] = mc
        d0 = piv[y0].reindex(u) if y0 in piv.columns else pd.Series(np.nan, index=u)
        g["div"] = d0
        g["dy"] = d0 / g["mcap"]                  # 시총 단위 원(cs_lib size), 배당총액 원
        st = pd.Series(0, index=u)
        alive = pd.Series(True, index=u)
        for k in range(1, 9):
            a = piv[y0 - k + 1].reindex(u) if (y0 - k + 1) in piv.columns else pd.Series(np.nan, index=u)
            b = piv[y0 - k].reindex(u) if (y0 - k) in piv.columns else pd.Series(np.nan, index=u)
            ok = (a > 0) & (b > 0) & (a >= 0.98 * b)
            alive &= ok.fillna(False)
            st += alive.astype(int)
        g["streak"] = st
        g["hist"] = y0 - int(piv.columns.min())      # 판정 가능한 최대 햇수(자료 시작 2013)
        g["ni"] = nip[y0].reindex(u) if y0 in nip.columns else np.nan
        g["ni_prev"] = nip[y0 - 1].reindex(u) if (y0 - 1) in nip.columns else np.nan
        g["payout"] = (g["div"] / (g["ni"] * 1e8)).where(g["ni"] > 0)   # dart_fs 단위 억 원
        g["y0"] = y0
        g["t"] = t
        rows.append(g.reset_index())
    G = pd.concat(rows, ignore_index=True)
    G.to_pickle(fn)
    return G


KDEF = dict(top=200, n=20, hold_keep=40, months=(4,), streak=3, trap="ni_growth", payout_max=1.0, sector_ex=(), dy_cap=None)


def kr_pick(G, sec=None, P=None):
    P = {**KDEF, **(P or {})}
    W, recs, prev = {}, [], []
    for t, g in G.groupby("t"):
        if t.month not in P["months"]:
            continue
        g = g.set_index("code")
        g = g[g["mcap"].rank(ascending=False) <= P["top"]].copy()
        if P["sector_ex"] and sec is not None:
            g = g[~g.index.map(lambda c: sec.get(c, "분류 없음")).isin(P["sector_ex"])]
        ok = (g["dy"] > 0) & (g["streak"] >= P["streak"])
        if P["trap"] == "ni_growth":
            ok &= (g["ni"] > 0) & (g["ni"] >= g["ni_prev"]) & (g["payout"] <= P["payout_max"])
        elif P["trap"] == "ni_pos":
            ok &= (g["ni"] > 0) & (g["payout"] <= P["payout_max"])
        if P["dy_cap"] is not None:
            ok &= g["dy"] <= P["dy_cap"]
        ok = ok.fillna(False)
        rank = g.loc[ok, "dy"].sort_values(ascending=False)
        picks = [x for x in prev if x in rank.index[:P["hold_keep"]]] if P["hold_keep"] else []
        for x in rank.index:
            if len(picks) >= P["n"]:
                break
            if x not in picks:
                picks.append(x)
        W[t] = pd.Series(1.0 / len(picks), index=picks) if picks else pd.Series(dtype=float)
        recs.append(dict(t=t, n_pass=int(ok.sum()), n=len(picks), picks=",".join(picks)))
        prev = picks
    return W, pd.DataFrame(recs)


def us_bench(tk, idx):
    """us_price 수정종가로 ETF 일간 수익(배당 포함)"""
    fn = WORK / f"bench_{tk}.pkl"
    if fn.exists():
        x = pd.read_pickle(fn)
    else:
        sys.path.insert(0, str(STRAT / "oneil_canslim"))
        import cs_data as F  # noqa: E402
        x = pd.read_sql(f"SELECT 날짜, 수정종가 FROM us_price WHERE 티커='{tk}' ORDER BY 날짜", F._con())
        x = x.set_index(pd.to_datetime(x["날짜"]))["수정종가"].astype(float)
        x.to_pickle(fn)
    return x.pct_change().reindex(idx)
