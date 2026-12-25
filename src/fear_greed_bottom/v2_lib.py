# -*- coding: utf-8 -*-
"""v2 공용 함수 (대기열 2-3: 12단계 강건성 + 3회 보완). 기존 common.py·data.py 를 그대로 가져다 쓴다(덮어쓰지 않음).

- 신호는 모두 그날 종가(또는 전날 발표 FRED 값)로 정하고, C.backtest 가 하루 밀어 다음 거래일부터 적용한다.
- 코스피 적용: 미국 신호 날짜 t 의 값은 한국 날짜 D > t (달력상 다음 날 이후)부터 알 수 있다고 보고 매핑,
  그 뒤 C.backtest 가 한국 거래일 하루를 더 민다(보수적).
- 국내 현금 금리: FRED IR3TIB01KRM156N(한국 3개월 금리, 월). m월 값은 m+2월 1일부터 쓴다(발표 시차 보수적).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import data  # noqa: E402

RES = HERE / "results"
CH = HERE / "charts"
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
EXTRA = QUANT / "cache" / "fear_greed" / "v2_extra.pkl"

PERIODS = {"전체": ("2007-01-01", "2026-12-31"), "2007~2015": ("2007-01-01", "2015-12-31"),
           "2016~": ("2016-01-01", "2026-12-31"), "2025 이후 제외": ("2007-01-01", "2024-12-31")}


# ---------------------------------------------------------------- 데이터
def _extra():
    """한국 3개월 금리(월), Fama-French 3요인+모멘텀(일), SPY 수정종가. 캐시."""
    if EXTRA.exists():
        return pd.read_pickle(EXTRA)
    from bf_common import connect  # data.py 가 경로를 넣어 둠
    con = connect()
    q = data._q
    ids = ["IR3TIB01KRM156N", "FF3_Mkt-RF", "FF3_SMB", "FF3_HML", "FF3_RF", "MOM_Mom"]
    ph = ",".join(["%s"] * len(ids))
    df = q(con, f"SELECT `지표ID` s, `날짜` d, `값` v FROM macro_series WHERE `지표ID` IN ({ph}) AND `날짜`>=%s",
           ids + ["2000-01-01"])
    spy = q(con, "SELECT `날짜` d, `수정종가` a FROM us_price WHERE `티커`='SPY' AND `날짜`>=%s", ["2000-01-01"])
    con.close()
    df["d"] = pd.to_datetime(df["d"])
    df["v"] = pd.to_numeric(df["v"], errors="coerce")
    w = df.pivot_table(index="d", columns="s", values="v").sort_index()
    spy["d"] = pd.to_datetime(spy["d"])
    spy = spy.set_index("d")["a"].astype(float).sort_index()
    out = {"kr3m": w["IR3TIB01KRM156N"].dropna(), "ff": w[ids[1:]].dropna(how="all"), "spy": spy}
    pd.to_pickle(out, EXTRA)
    return out


def load_all():
    d = data.load()
    fg = pd.read_csv(RES / "02_fg_index.csv", index_col=0, parse_dates=True, encoding="utf-8-sig")
    ex = _extra()
    kr = d["kr"]
    m = ex["kr3m"].copy()
    m.index = m.index + pd.offsets.MonthBegin(2)   # m월 값 → m+2월 1일부터
    kr_rate = m.reindex(kr.index.union(m.index)).ffill().reindex(kr.index)
    ff = ex["ff"].copy()
    # FF 값 단위 점검: 일수익률이 % 단위면 100으로 나눔
    if ff["FF3_Mkt-RF"].abs().median() > 0.05:
        ff = ff / 100
    return {"d": d, "us": d["us"], "fl": d["fred_lagged"], "kr": kr, "fg": fg,
            "kr_rate": kr_rate, "ff": ff, "spy": ex["spy"]}


def us_to_kr(sig_us, kr_index):
    """미국 날짜 t 신호 → 한국 날짜 D(> t)부터 적용 가능한 값으로."""
    s = sig_us.dropna().copy()
    s.index = s.index + pd.Timedelta(days=1)
    return s.reindex(kr_index.union(s.index)).ffill().reindex(kr_index)


# ---------------------------------------------------------------- 신호
def sig_vix_term(us, th=1.0, confirm=1):
    """VIX÷VIX3M < th 이면 주식(1). confirm 일 연속 조건이 바뀌어야 전환."""
    ratio = us["vix"] / us["vix3m"]
    raw = (ratio < th).astype(float).where(ratio.notna())
    if confirm <= 1:
        return raw
    run = raw.groupby((raw != raw.shift()).cumsum()).cumcount() + 1
    s = raw.where(run >= confirm)
    return s.ffill()


def sig_credit(fl, q=0.90, win=252):
    sp = fl["BAA10Y"]
    qq = sp.rolling(win, min_periods=int(win * 0.8)).quantile(q)
    return (sp < qq).astype(float).where(qq.notna())


def conditions(d, ad_win=50, cr_win=63, cu_win=200, ff_lag=63, breadth="us"):
    us, fl = d["us"], d["fred_lagged"]
    c = pd.DataFrame(index=us.index)
    ad = (us["b_adv"] - us["b_dec"]).fillna(0).cumsum()
    c["시장 폭 하락"] = ad < ad.rolling(ad_win, min_periods=int(ad_win * 0.9)).mean()
    sp = fl["BAA10Y"]
    c["신용 확대"] = sp > sp.rolling(cr_win, min_periods=int(cr_win * 0.87)).mean()
    cu = us["copper"]
    c["구리 200일선 아래"] = cu < cu.rolling(cu_win, min_periods=int(cu_win * 0.9)).mean()
    ff = fl["DFF"]
    c["기준금리 상승"] = ff > ff.shift(ff_lag)
    return c


def monthly_on(sig_daily, offset=0):
    """매달 (마지막 거래일 - offset) 거래일의 값을 다음 판단일까지 유지. offset=0 이면 마지막 거래일."""
    s = sig_daily.copy()
    idx = s.index.to_series()
    per = s.index.to_period("M")
    rank_from_end = idx.groupby(per).rank(ascending=False, method="first") - 1
    pick = rank_from_end == offset
    return s.where(pick.values).ffill()


def sig_checklist(d, k=3, offset=0, freq="M", **kw):
    cnt = conditions(d, **kw).sum(axis=1)
    raw = (cnt < k).astype(float)
    if freq == "D":
        return raw
    if freq == "W":
        idx = raw.index.to_series()
        last = idx.groupby(raw.index.to_period("W-FRI")).transform("max") == idx
        return raw.where(last.values).ffill()
    return monthly_on(raw, offset)


# ---------------------------------------------------------------- 실행·지표
def run(sig, px, rate, start, end, cost=C.COST):
    """sig: 그날 정한 주식 비중(0/1), px: 가격, rate: 현금 연%. start~end 구간만."""
    ar = px.ffill().pct_change().loc[start:end]
    s = sig.reindex(ar.index).ffill().fillna(1)
    rr = rate.reindex(ar.index).ffill()
    r, pos = C.backtest(s, ar, rr, cost=cost)
    bh = ar.copy()
    bh.iloc[0] -= cost
    return r, pos, bh, rr


def met(r, bench, rate, pos=None):
    m = C.metrics(r, bench, rate, pos)
    return m


def factor_reg(r, rate, ff, nw_lag=5):
    """초과수익 ~ Mkt-RF + SMB + HML + Mom (+ Treynor-Mazuy 제곱항 따로). Newey-West t."""
    ex = (r - rate.shift(1).reindex(r.index).fillna(0) / 100 / 252)
    X = ff[["FF3_Mkt-RF", "FF3_SMB", "FF3_HML", "MOM_Mom"]].reindex(r.index)
    m = pd.concat([ex.rename("y"), X], axis=1).dropna()
    y = m["y"].values
    Xs = np.column_stack([np.ones(len(m)), m.iloc[:, 1:].values])
    out = {}
    for name, XX in (("4요인", Xs), ("4요인+시장제곱", np.column_stack([Xs, m["FF3_Mkt-RF"].values ** 2]))):
        b, *_ = np.linalg.lstsq(XX, y, rcond=None)
        e = y - XX @ b
        n, kk = XX.shape
        XtXi = np.linalg.inv(XX.T @ XX)
        S = (XX * e[:, None]).T @ (XX * e[:, None])
        for L in range(1, nw_lag + 1):
            w = 1 - L / (nw_lag + 1)
            G = (XX[L:] * e[L:, None]).T @ (XX[:-L] * e[:-L, None])
            S += w * (G + G.T)
        V = XtXi @ S @ XtXi
        t = b / np.sqrt(np.diag(V))
        out[name] = {"연 알파": b[0] * 252, "알파 t": t[0], "시장 베타": b[1], "규모": b[2], "가치": b[3], "모멘텀": b[4],
                     "규모 t": t[2], "가치 t": t[3], "모멘텀 t": t[4], "n": n}
        if XX.shape[1] == 6:
            out[name]["시장제곱"] = b[5]
            out[name]["시장제곱 t"] = t[5]
    return out


def fmt(m):
    s = f"CAGR {m['CAGR']:.1%}, MDD {m['MDD']:.1%}, 샤프 {m['샤프']:.2f}, 변동성 {m['변동성']:.1%}"
    if "연 회전율" in m and pd.notna(m.get("연 회전율")):
        s += f", 회전율 {m['연 회전율']:.1f}회/년, 거래 {int(m['거래 수'])}, 비중 {m['주식 비중 평균']:.0%}"
    if "알파 t값" in m:
        s += f", 알파 {m['연 알파']:.1%}(t {m['알파 t값']:.2f})"
    return s
