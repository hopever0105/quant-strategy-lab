# -*- coding: utf-8 -*-
"""이익 가속도 전략 — 3) 백테스트 엔진. 실제 주문 없음.

월말 t에 종목을 고르고 다음 달 동일가중 매수·보유(그 달 안에서는 비중 그대로 흘러감).
상장폐지·시세 끊김: 마지막 가격 이후 수익 0(현금화). 비용 = 회전율(매수+매도 비중 변화 합) × 편도 비용.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COST = {"kr": 0.0025, "us": 0.001}
START = {"kr": "2018-05-31", "us": "2011-05-31"}
US_BAD = ["CPWR", "EP", "PARA"]


class Market:
    def __init__(self, mk, lag_m=0):
        self.mk = mk
        px = pd.read_pickle(DATA / f"{mk}_px.pkl")
        if mk == "us":
            self.bench_px = px["SPY"].dropna()
            px = px.drop(columns="SPY")
        else:
            self.bench_px = pd.read_pickle(DATA / "kr_index.pkl").reindex(px.index).ffill()
        self.fixes = {}
        if mk == "us":
            # 야후 티커 재사용: 옛 회사(Compuware·El Paso·Paramount) 자리에 다른 회사 시세가 섞여 있음 → 제외
            bad = [t for t in US_BAD if t in px.columns]
            px = px.drop(columns=bad)
            self.fixes["티커재사용제외"] = bad
        self.px = px
        self.R = px.pct_change(fill_method=None)
        if mk == "us":
            # S&P500 대형주의 하루 +50% 초과 상승은 분할·분사 보정 오류로 보고 0으로(하락은 실제 사건이라 둠: PG&E·OXY 등)
            jump = self.R > 0.5
            self.fixes["하루50%초과상승_0처리"] = int(jump.sum().sum())
            self.R = self.R.mask(jump, 0.0)
        self.days = px.index
        pf = px.ffill(limit=5)
        self.me = pf.resample("ME").last()
        lastday = px.index.to_series().resample("ME").last()
        self.me.index = pd.DatetimeIndex(lastday.values)        # 월말 = 그 달 마지막 거래일
        self.me = self.me[self.me.index >= START[mk]]
        sig = pd.read_pickle(DATA / f"{mk}_sig_lag{lag_m}.pkl")
        sig["t"] = sig["t"].map(lambda x: lastday.get(x, pd.NaT))
        sig = sig.dropna(subset=["t"])
        self.sig = sig
        self.panel = self._universe()

    def _mcap(self):
        if self.mk == "kr":
            M = pd.read_pickle(DATA / "kr_mcap.pkl") * 1e8          # 억원 → 원
            lastday = self.px.index.to_series().resample("ME").last()
            M.index = pd.DatetimeIndex([lastday.get(x, pd.NaT) for x in M.index])
            return M[M.index.notna()]
        qp = pd.read_pickle(HERE.parent / "druckenmiller_13f" / "results" / "combo" / "qpanel_us.pkl")
        A = qp.pivot_table(index="t0", columns="code", values="mcap")
        out = {}
        for t in self.me.index:
            a = A.index[A.index <= t]
            if not len(a):
                continue
            a = a[-1]
            p0 = self.px.ffill(limit=5).loc[:a].iloc[-1]
            out[t] = A.loc[a] * (self.me.loc[t] / p0.reindex(A.columns)).reindex(A.columns)
        return pd.DataFrame(out).T

    def _universe(self):
        S = self.sig.copy()
        M = self._mcap().stack().rename("mcap").reset_index()
        M.columns = ["t", "code", "mcap"]
        S = S.merge(M, on=["t", "code"], how="left")
        # 그 달 말 가격이 있어야(최근 5거래일 안) 매수 가능
        live = self.me.stack().rename("p").reset_index()
        live.columns = ["t", "code", "p"]
        S = S.merge(live, on=["t", "code"], how="inner")
        # 모멘텀 12-1
        m12 = (self.me.shift(1) / self.me.shift(12) - 1).stack().rename("mom").reset_index()
        m12.columns = ["t", "code", "mom"]
        S = S.merge(m12, on=["t", "code"], how="left")
        S = S.dropna(subset=["acc", "cyc", "mcap"])
        S = S[S["mcap"] > 0]
        if self.mk == "us":
            mem = pd.read_pickle(DATA / "us_member.pkl")
            ok = []
            for t, g in S.groupby("t"):
                m = mem[(mem["start_date"] <= t) & (mem["end_date"] > t)]["ticker"]
                ok.append(g[g["code"].isin(set(m))])
            S = pd.concat(ok)
        else:
            S = S.sort_values("mcap", ascending=False).groupby("t").head(300)
        S["ey"] = S["op_ttm"] / S["mcap"]
        S["size"] = np.log(S["mcap"])
        S["cyc_t"] = S.groupby("t")["cyc"].transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=[1, 2, 3]).astype(int))
        return S.reset_index(drop=True)

    # ───────── 포트폴리오 ─────────
    def run(self, picks, cost_mult=1.0):
        """picks {t: [codes]} → 일별 수익(비용 차감), 월별 회전율, 월별 종목 수."""
        ts = sorted(t for t in picks if t in self.me.index)
        nxt = {ts[i]: (ts[i + 1] if i + 1 < len(ts) else self.days[-1]) for i in range(len(ts))}
        daily, turns, ns = [], {}, {}
        prev = pd.Series(dtype=float)
        c = COST[self.mk] * cost_mult
        for t in ts:
            names = [x for x in picks[t] if x in self.R.columns]
            d = self.R.loc[(self.R.index > t) & (self.R.index <= nxt[t])]
            if len(d) == 0:
                continue
            if not names:
                r = pd.Series(0.0, index=d.index)
                w = pd.Series(dtype=float)
            else:
                v = (1 + d[names].fillna(0)).cumprod()
                val = v.mean(axis=1)
                r = val / val.shift(1).fillna(1.0) - 1
                w = pd.Series(1 / len(names), index=names)
            allk = w.index.union(prev.index)
            to = (w.reindex(allk, fill_value=0) - prev.reindex(allk, fill_value=0)).abs().sum()
            r.iloc[0] -= to * c
            daily.append(r)
            turns[t], ns[t] = to, len(names)
            if names:
                drift = v.iloc[-1] / v.iloc[-1].sum()
                prev = drift
            else:
                prev = w
        return pd.concat(daily), pd.Series(turns), pd.Series(ns)

    def sort_picks(self, col, group=None, q=3, which=None):
        """그룹(cyc_t) 안에서 col 분위. which=분위 번호(1=낮음)."""
        out = {}
        for t, g in self.panel.groupby("t"):
            if group is not None:
                g = g[g["cyc_t"].isin(group if isinstance(group, (list, tuple)) else [group])]
            g = g.dropna(subset=[col])
            if len(g) < q * 5:
                out[t] = []
                continue
            b = pd.qcut(g[col].rank(method="first"), q, labels=False) + 1
            out[t] = g.loc[b == which, "code"].tolist()
        return out

    def filter_picks(self, cond, group=None):
        out = {}
        for t, g in self.panel.groupby("t"):
            if group is not None:
                g = g[g["cyc_t"].isin(group if isinstance(group, (list, tuple)) else [group])]
            out[t] = g.loc[cond(g), "code"].tolist()
        return out


# ───────── 지표 ─────────
def metrics(r, bench=None, turns=None, ns=None):
    r = r.dropna()
    nav = (1 + r).cumprod()
    yrs = len(r) / 252
    out = dict(CAGR=nav.iloc[-1] ** (1 / yrs) - 1, 변동성=r.std() * np.sqrt(252),
               샤프=r.mean() / r.std() * np.sqrt(252), MDD=(nav / nav.cummax() - 1).min())
    if turns is not None:
        out["연회전율"] = turns.mean() * 12
        out["평균종목수"] = ns.mean()
        out["거래수"] = int(round((turns * ns.clip(lower=1)).sum() / 2))
    if bench is not None:
        a = alpha(r, bench)
        out.update(a)
    return out


def monthly(r):
    return (1 + r).resample("ME").prod() - 1


def nw_t(y, X, lags=3):
    """OLS + Newey-West t."""
    X = np.column_stack([np.ones(len(y)), X]) if X is not None else np.ones((len(y), 1))
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n = len(y)
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b, b / np.sqrt(np.diag(V))


def alpha(r, bench):
    m = monthly(r)
    b = monthly(bench.reindex(r.index).fillna(0))
    j = pd.concat([m, b], axis=1).dropna()
    bb, tt = nw_t(j.iloc[:, 0].values, j.iloc[:, 1].values)
    return dict(월알파=bb[0], 알파t=tt[0], 베타=bb[1])


def yearly(r):
    return (1 + r).groupby(r.index.year).prod() - 1
