# -*- coding: utf-8 -*-
"""글렌 그린버그 공용 모듈. 실제 매매 없음. KRX 요청 없음.

재사용: ../ackman_13f/ack_lib.py (S&P500 분기 패널 원본 경로, follow() 엔진, 성과·6요인, 한국 cs_lib 엔진·한국 재무 kr_fin·kr_signals).
미국: S&P500 그 시점 구성종목 분기 패널(druckenmiller_13f/results/panel_ranked.pkl, 재무는 공시일 ≤ 분기말 값만).
  FCF 수익률 = (영업현금흐름 − 설비투자, 최근 4분기) ÷ 시총 (패널 fcf_yield). |값| > 50%는 자료 오류로 보고 제외.
  ROE = 순이익(최근 4분기) ÷ 자본 (패널 roe, 자본 > 0일 때만), 부채/자본(패널 debt_equity).
  FCF 3년 연속 양(+): 그 분기·1년 전·2년 전 FCF 수익률이 모두 > 0 (1년 전·2년 전 값이 없으면 판정 불가 = NaN).
한국: 시총 상위 500(cs_lib, quant/ohlc_panel.load(), 상장폐지 포함) 중 시총 상위 200, DART dart_fs 연간(다음 해 4월 1일부터).
  FCF 수익률 = (영업현금흐름 − |설비투자|) × 1억 ÷ 시총, ROE = 순이익 ÷ 자본, 부채비율 = 부채 ÷ 자본 (ack_lib.kr_signals).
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
QID = "2-20"


def touch_queue(stage):
    q = STRAT.parent / "run_queue.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith(f"| {QID} |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/fcf_focus_value |", ln)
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
def us_panel(fixed=True):
    """fixed=True: druckenmiller_13f/panel_mcap_fix.py 로 시총을 고친 패널(panel_ranked_mcapfix.pkl) + 설비투자 계정 없는 행 FCF 제외
    + 거래대금/시총이 그 분기 중앙의 4배 넘는 행(시총 과소 의심) FCF·이익수익률 제외. fixed=False: 기본 실행에 쓴 원래 패널."""
    fn = WORK / ("us_panel_fix2.pkl" if fixed else "us_panel.pkl")
    if fn.exists():
        return pd.read_pickle(fn)
    P = pd.read_pickle(A.DR / "results" / ("panel_ranked_mcapfix.pkl" if fixed else "panel_ranked.pkl"))
    S = P[P["src"] == "S&P500"].copy()
    S["t0"] = pd.to_datetime(S["t0"])
    S = S.drop_duplicates(["t0", "yf"])
    bad = (S["mcap"] > 5e12) | (S["mcap"] < 1e8)
    S.loc[bad, ["mcap", "pr_mcap", "fcf_yield", "ey", "bm"]] = np.nan
    S["susp"] = False
    if fixed:
        S.loc[S["capex_ttm"].isna(), "fcf_yield"] = np.nan
        to = S["dollar_vol"] / S["mcap"]
        S["susp"] = (to / to.groupby(S["t0"]).transform("median")) > 4
        S.loc[S["susp"], ["fcf_yield", "ey", "bm"]] = np.nan
    S.loc[S["fcf_yield"].abs() > 0.5, "fcf_yield"] = np.nan
    S["roe"] = S["roe"].where(S["eq"] > 0)
    S.loc[S["roe"].abs() > 5, "roe"] = np.nan
    S["fcf"] = S["cfo_ttm"] - S["capex_ttm"].abs()
    S = S.sort_values(["yf", "t0"])
    key = S.set_index(["yf", "t0"])["fcf_yield"]

    def lagv(yrs):
        idx = [(a, (b - pd.DateOffset(years=yrs) + pd.offsets.QuarterEnd(0)).normalize()) for a, b in zip(S["yf"], S["t0"])]
        return np.array([key.get(k, np.nan) for k in idx])

    S["fy_l1"], S["fy_l2"] = lagv(1), lagv(2)
    have = S["fcf_yield"].notna() & np.isfinite(S["fy_l1"]) & np.isfinite(S["fy_l2"])
    S["fcf_pos3"] = np.where(have, ((S["fcf_yield"] > 0) & (S["fy_l1"] > 0) & (S["fy_l2"] > 0)).astype(float), np.nan)
    S["fy_avg3"] = np.where(have, (S["fcf_yield"] + S["fy_l1"] + S["fy_l2"]) / 3, np.nan)
    for c in ["mcap", "fcf_yield", "roe", "debt_equity", "ey", "bm", "fy_avg3", "fcf_margin"]:
        S["p_" + c] = S.groupby("t0")[c].rank(pct=True) * 100
    S["p_fy_sec"] = S.groupby(["t0", "sector"])["fcf_yield"].rank(pct=True) * 100
    keep = ["t0", "yf", "name", "sector", "mcap", "p_mcap", "fcf_yield", "p_fcf_yield", "fy_avg3", "p_fy_avg3", "fcf_pos3",
            "roe", "p_roe", "debt_equity", "p_debt_equity", "ey", "p_ey", "bm", "p_bm", "fcf_margin", "p_fcf_margin",
            "beta", "r12m", "vol60", "susp", "p_fy_sec"]
    S = S[keep].reset_index(drop=True)
    S.to_pickle(fn)
    return S


UDEF = dict(mcap=50, roe=50, de=50, n=15, hold_keep=30, months=(3,), need_de=False, sector_ex=("금융",),
            score="fy", fy_min=0.0, pos3=False, wscore=0.5, qmin=0, fy_cap=None, spike=None)


def us_score(g, P):
    """score: 'fy' FCF 수익률 순위 / 'fy3' 3년 평균 FCF 수익률 / 'combo' FCF 수익률 순위·ROE 순위 가중합(wscore = FCF 무게)"""
    if P["score"] == "fy":
        return g["p_fcf_yield"]
    if P["score"] == "fy3":
        return g["p_fy_avg3"]
    if P["score"] == "combo":
        return P["wscore"] * g["p_fcf_yield"] + (1 - P["wscore"]) * g["p_roe"]
    if P["score"] == "ey":
        return g["p_ey"]
    if P["score"] == "roe":
        return g["p_roe"]
    if P["score"] == "fy_sec":   # 업종 안 FCF 수익률 순위(통과 종목 기준 아님, 그 분기 S&P500 전체 업종 안)
        return g["p_fy_sec"]
    raise ValueError(P["score"])


def us_mask(g, P):
    base = (g["p_mcap"] >= P["mcap"]) & (g["fcf_yield"] > P["fy_min"]) & (g["roe"] > 0) & (g["p_roe"] >= P["roe"])
    de_ok = g["p_debt_equity"] <= P["de"]
    if not P["need_de"]:
        de_ok = de_ok | g["p_debt_equity"].isna()
    m = base & de_ok
    if P["sector_ex"]:
        m &= ~g["sector"].isin(P["sector_ex"])
    if P["pos3"]:
        m &= g["fcf_pos3"] == 1
    if P["fy_cap"] is not None:          # 너무 싼(경기 고점 이익·자료 이상) 종목 제외
        m &= g["fcf_yield"] <= P["fy_cap"]
    if P["spike"] is not None:           # 이번 FCF 수익률이 3년 평균의 spike 배 넘으면(일시 급등) 제외, 3년 자료 없으면 통과
        m &= ~(g["fcf_yield"] > P["spike"] * g["fy_avg3"].where(g["fy_avg3"] > 0))
    return m.fillna(False)


def us_books(S, P=None, key="그린버그"):
    """신호 분기말 t0(months 에 든 달만) → 다음 거래일 종가 진입(follow 'filed' = 진입일).
    보유 종목은 조건 통과 + 점수 순위 hold_keep 안이면 계속 보유(장기 보유). 반환 {t0: (진입일, {key: Series}, 선택표)}"""
    P = {**UDEF, **(P or {})}
    spy = A.adj("SPY")
    out, prev = {}, []
    for t0, g in S.groupby("t0"):
        if t0.month not in P["months"]:
            continue
        g = g.set_index("yf")
        ok = us_mask(g, P)
        rank = us_score(g[ok], P).dropna().sort_values(ascending=False)
        rank = rank[rank >= P["qmin"]]
        picks = [t for t in prev if t in rank.index[:P["hold_keep"]]] if P["hold_keep"] else []
        for t in rank.index:
            if len(picks) >= P["n"]:
                break
            if t not in picks:
                picks.append(t)
        nxt = spy.index[spy.index > t0]
        if len(nxt) == 0:
            continue
        out[t0] = (nxt[0], {key: pd.Series(1.0, index=picks) if picks else pd.Series(dtype=float)},
                   g.loc[picks].assign(n_pass=int(ok.sum())) if picks else None)
        prev = picks
    return out


# ------------------------------------------------------------------ 한국
def kr_sector():
    sys.path.insert(0, str(STRAT / "oneil_canslim"))
    import cs_data as F  # noqa: E402
    sec = pd.read_sql("SELECT CMP_CD, SEC_NM_KOR, 기준일 FROM kor_sector", F._con()).sort_values("기준일") \
        .drop_duplicates("CMP_CD", keep="last").set_index("CMP_CD")["SEC_NM_KOR"]
    nm = pd.read_sql("SELECT DISTINCT CMP_CD, CMP_KOR FROM kor_sector", F._con()).drop_duplicates("CMP_CD").set_index("CMP_CD")["CMP_KOR"]
    return sec, nm


def kr_G(KR, rebal):
    fn = WORK / "kr_G.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    fin = A.kr_fin()
    G = A.kr_signals(KR, rebal, fin)
    # 3년 평균 FCF 수익률·3년 연속 FCF 양(+): 그 시점에 쓸 수 있는 최근 3개 사업연도 FCF ÷ 현재 시총
    fin = fin.sort_values(["code", "fy"]).copy()
    fin["fcf"] = fin["cfo"] - fin["capex"].abs().fillna(0.0)
    g = fin.groupby("code")["fcf"]
    fin["fcf_avg3"] = g.transform(lambda s: s.rolling(3, min_periods=3).mean())
    fin["fcf_min3"] = g.transform(lambda s: s.rolling(3, min_periods=3).min())
    L, _ = A.kr_ctx()
    sdays = L.signal_days(KR, rebal)
    extra = []
    for t, s in zip(pd.DatetimeIndex(rebal), sdays):
        u = KR["uni"][t]
        f = fin[(fin["avail"] <= s) & fin["code"].isin(set(u))].groupby("code").tail(1).set_index("code")
        f = f[f["fy"] >= s.year - 2]
        extra.append(pd.DataFrame(dict(code=f.index, t=t, fcf_avg3=f["fcf_avg3"].values, fcf_min3=f["fcf_min3"].values)))
    E = pd.concat(extra, ignore_index=True)
    G = G.merge(E, on=["code", "t"], how="left")
    G["fy3"] = G["fcf_avg3"] * 1e8 / G["mcap"]
    G["pos3"] = np.where(G["fcf_min3"].notna(), (G["fcf_min3"] > 0).astype(float), np.nan)
    G.to_pickle(fn)
    return G


KDEF = dict(top=200, roe=50, de=50, n=15, hold_keep=30, months=(4,), sector_ex=("금융",), score="fy", pos3=False,
            wscore=0.5, fy_min=0.0, fy_cap=None, spike=None)


def kr_pick(G, sec, P=None):
    P = {**KDEF, **(P or {})}
    W, recs, prev = {}, [], []
    for t, g in G.groupby("t"):
        if t.month not in P["months"]:
            continue
        g = g.set_index("code")
        g = g[g["mcap"].rank(ascending=False) <= P["top"]].copy()
        if P["sector_ex"]:
            g = g[~g.index.map(lambda c: sec.get(c, "분류 없음")).isin(P["sector_ex"])]
        for k in ("fy", "roe", "de", "fy3"):
            g["p_" + k] = g[k].rank(pct=True) * 100
        ok = (g["fy"] > P["fy_min"]) & (g["roe"] > 0) & (g["p_roe"] >= P["roe"]) & ((g["p_de"] <= P["de"]) | (P["de"] >= 100))
        if P["pos3"]:
            ok &= g["pos3"] == 1
        if P["fy_cap"] is not None:
            ok &= g["fy"] <= P["fy_cap"]
        if P["spike"] is not None:
            ok &= ~(g["fy"] > P["spike"] * g["fy3"].where(g["fy3"] > 0))
        ok = ok.fillna(False)
        if P["score"] == "fy":
            sc = g.loc[ok, "p_fy"]
        elif P["score"] == "fy3":
            sc = g.loc[ok, "p_fy3"]
        elif P["score"] == "combo":
            sc = P["wscore"] * g.loc[ok, "p_fy"] + (1 - P["wscore"]) * g.loc[ok, "p_roe"]
        elif P["score"] == "roe":
            sc = g.loc[ok, "p_roe"]
        else:
            raise ValueError(P["score"])
        rank = sc.dropna().sort_values(ascending=False)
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
