# -*- coding: utf-8 -*-
"""더블 볼린저 + RSI (유튜브 전략.txt 167줄) - 데이터·지표·거래 생성·포트폴리오 공용 모듈

데이터 (KRX 요청 없음)
- 유니버스·종가: bollinger_meanrev/bb_lib.market() 재사용 (dual_momentum setup)
  · 국내: quant/ohlc_panel.load() 수정주가(상장폐지 포함), 월말 시가총액 상위 500(60일 평균 거래대금 1억 원 이상), 다음 달 사용
  · 미국: us_price 보통주, 60일 평균 거래대금 상위 1,000·$5 이상 (상장폐지 종목 빠짐 → 생존편향)
- 시가·고가·저가: 국내 ohlc_panel.load()의 o·h·l, 미국 us_price 시가·고가·저가 × (수정종가 ÷ 종가) — 캐시 quant/cache/double_bollinger/

매매법 3개 (신호는 t일 종가까지 아는 값만, 체결은 t+1일)
- M1 더블 볼린저 눌림 돌파: 내부 밴드(20, 0.5σ). t일 조건: 종가 > 내부 상단, 20일선 5일 전보다 높음(상승 유지),
  직전 5일 중 종가가 내부 상단 이하인 날 있음(눌림). 기준가 = 최근 10일 최고가(직전 고점).
  t+1일 고가 > 기준가면 매수(체결가 = max(시가, 기준가)). 손절 = t일 20일선(중심선). 손절폭 2배에서 절반 익절.
  종가가 내부 상단 아래로 들어오면 다음 날 시가에 나머지 청산.
- M2 RSI 상승 다이버전스 + 외부 밴드(20, 2σ): t일 종가가 외부 하단 위인데 t일 저가 또는 t−1일 종가가 외부 하단 아래(터치 후 복귀),
  최근 5일 최저가 < 그 전(t−30~t−10) 최저가이고, 그 두 저점 날 RSI(14)는 최근 쪽이 더 높음. t+1일 시가 매수.
  손절 = t일 외부 하단, 목표 = 손절폭 2배(전량). 최대 보유 60거래일(영상에 없음, 무한 보유 방지).
- M3 BBRSI 0선: BBRSI = (RSI14 − RSI의 20일 평균) ÷ RSI의 20일 표준편차 (영상의 '동적 RSI 0선'을 RSI 볼린저 위치로 근사).
  t일 BBRSI > 0, 최근 3일 안에 0 위로 교차, 종가 > 직전 20일 최고 종가(전고점 돌파) → t+1일 시가 매수.
  BBRSI가 0 아래로 내려간 날 다음 날 시가에 전량 청산. 손절 없음.

체결 가정(일봉 근사)
- 진입일: 저가 ≤ 손절가면 진입일에 손절가로 청산(보수적: 진입 뒤 밀렸다고 봄). 목표가는 다음 날부터.
- 다음 날부터: 시가 ≤ 손절가면 시가, 저가 ≤ 손절가면 손절가, 그다음 고가 ≥ 목표가면 목표가(시가가 이미 위면 시가).
  같은 날 손절·목표가 모두 닿으면 손절로 본다(보수).
- 청산 신호는 종가로 확인 → 다음 날 시가. 자료가 끝나면(상장폐지) 마지막 종가.
- 국내: 체결가가 상한가(전일 종가 × (1+가격제한폭))의 99.5% 이상이면 매수 못 함.
- 비용 편도 국내 0.25%, 미국 0.10%.
포트폴리오: 자리 K개(기본 20), 진입 때 자본의 1/K, 빈자리는 현금(무위험 금리). 같은 날 후보가 많으면 M1·M3는 63일 수익률 높은 순,
M2는 RSI 낮은 순.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
sys.path.insert(0, str(QUANT))
sys.path.insert(0, str(QUANT / "backfill"))
sys.path.insert(0, str(STRAT / "bollinger_meanrev"))
sys.path.insert(0, str(STRAT / "kullamaggie_breakout"))
import bb_lib as BB  # noqa: E402
from backtest import perf, alpha_t, mean_t, yearly  # noqa: E402  (쿨라마기 공용 성과 함수)

CACHE = QUANT / "cache" / "double_bollinger"
CACHE.mkdir(parents=True, exist_ok=True)
RES = HERE / "results"
CH = HERE / "charts"
ANN = 252


# ---------------------------------------------------------------- 데이터
def _us_ohlc(cols, idx):
    fn = CACHE / "us_ohlc.pkl"
    if fn.exists():
        d = pd.read_pickle(fn)
        if set(cols) <= set(d["o"].columns):
            return {k: v.reindex(index=idx, columns=cols) for k, v in d.items()}
    from bf_common import connect
    con = connect()
    parts = []
    q = "SELECT 날짜, 티커, 시가, 고가, 저가, 종가, 수정종가 FROM us_price WHERE 날짜 >= '1999-01-01' AND 티커 IN ({})"
    cols = list(cols)
    for i in range(0, len(cols), 300):
        ch = cols[i:i + 300]
        parts.append(pd.read_sql(q.format(",".join(["%s"] * len(ch))), con, params=ch))
    con.close()
    Lg = pd.concat(parts, ignore_index=True)
    Lg["날짜"] = pd.to_datetime(Lg["날짜"])
    for c in ("시가", "고가", "저가", "종가", "수정종가"):
        Lg[c] = pd.to_numeric(Lg[c], errors="coerce")
    f = (Lg["수정종가"] / Lg["종가"]).where(Lg["종가"] > 0)
    out = {}
    for k, c in (("o", "시가"), ("h", "고가"), ("l", "저가")):
        Lg[k] = (Lg[c] * f).where(Lg[c] > 0)
        out[k] = Lg.pivot_table(index="날짜", columns="티커", values=k)
    pd.to_pickle(out, fn)
    return {k: v.reindex(index=idx, columns=cols) for k, v in out.items()}


def market(name):
    """bb_lib.market + 시가·고가·저가·가격제한폭"""
    mk = BB.market(name)
    idx, cols = mk["C"].index, mk["C"].columns
    if name == "KR":
        import ohlc_panel as OP
        d = OP.load(log=lambda *a: None)
        O = d["o"].reindex(index=idx, columns=cols)
        H = d["h"].reindex(index=idx, columns=cols)
        Lw = d["l"].reindex(index=idx, columns=cols)
        lim = pd.Series(np.where(idx < "2015-06-15", 0.15, 0.30), index=idx)
        mk["n_breaks"] = len(d["breaks"])
    else:
        x = _us_ohlc(cols, idx)
        O, H, Lw = x["o"], x["h"], x["l"]
        lim = pd.Series(10.0, index=idx)      # 가격제한 없음
    C = mk["C"].astype("float64")
    # 시가·고가·저가가 없거나 이상하면(종가 범위 밖) 종가로 채움
    O = O.where(O > 0).fillna(C)
    H = H.where(H > 0).fillna(C)
    Lw = Lw.where(Lw > 0).fillna(C)
    H = np.maximum(H, np.maximum(O, C))
    Lw = np.minimum(Lw, np.minimum(O, C))
    mk.update(O=O.where(C.notna()), H=H.where(C.notna()), L=Lw.where(C.notna()), C=C, lim=lim)
    return mk


# ---------------------------------------------------------------- 지표
def rsi(C, n=14):
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def indicators(mk, n=20):
    C = mk["C"].ffill()
    ma = C.rolling(n, min_periods=n).mean()
    sd = C.rolling(n, min_periods=n).std()
    R = rsi(C)
    rma = R.rolling(20, min_periods=20).mean()
    rsd = R.rolling(20, min_periods=20).std()
    return dict(Cf=C, ma=ma, sd=sd, rsi=R, bbrsi=(R - rma) / rsd.replace(0, np.nan), mom63=C / C.shift(63) - 1)


def setup_m1(mk, I, inner=0.5, pull=5, hi=10, slope=5):
    C, ma, sd = I["Cf"], I["ma"], I["sd"]
    iu = ma + inner * sd
    trend = (C > iu) & (ma > ma.shift(slope))
    pulled = (C <= iu).shift(1).rolling(pull, min_periods=1).max().fillna(0).astype(bool)
    level = mk["H"].ffill().rolling(hi, min_periods=hi).max()
    setup = trend & pulled & mk["U"].reindex(C.index).fillna(False) & mk["C"].notna()
    exit_sig = C < iu
    return dict(setup=setup, level=level, stop=ma, exit=exit_sig, tpR=2.0, frac=0.5, maxhold=0, prio=I["mom63"],
                trigger=True)


def setup_m2(mk, I, outer=2.0, recent=5, prev=(10, 30), tpR=2.0, maxhold=60, rsi_prev_max=None):
    C, ma, sd, R = I["Cf"], I["ma"], I["sd"], I["rsi"]
    Lw = mk["L"].ffill()
    lo = ma - outer * sd
    touch = (Lw <= lo) | (C.shift(1) < lo.shift(1))
    back = C > lo
    # 최근 저점과 이전 저점(가격·그날 RSI)
    Lv = Lw.values
    Rv = R.values
    T, N = Lv.shape
    rl = np.full((T, N), np.nan)
    rr = np.full((T, N), np.nan)
    pl = np.full((T, N), np.nan)
    pr = np.full((T, N), np.nan)
    a, b = prev
    for t in range(b, T):
        w1 = Lv[t - recent + 1:t + 1]
        w2 = Lv[t - b:t - a + 1]
        r1 = Rv[t - recent + 1:t + 1]
        r2 = Rv[t - b:t - a + 1]
        ok1 = ~np.isnan(w1).all(axis=0)
        ok2 = ~np.isnan(w2).all(axis=0)
        ok = ok1 & ok2
        if not ok.any():
            continue
        cols = np.where(ok)[0]
        i1 = np.nanargmin(w1[:, cols], axis=0)
        i2 = np.nanargmin(w2[:, cols], axis=0)
        rl[t, cols] = w1[i1, cols]
        rr[t, cols] = r1[i1, cols]
        pl[t, cols] = w2[i2, cols]
        pr[t, cols] = r2[i2, cols]
    div = (rl < pl) & (rr > pr)
    if rsi_prev_max is not None:
        div &= pr < rsi_prev_max
    div = pd.DataFrame(div, index=C.index, columns=C.columns)
    setup = touch & back & div & mk["U"].reindex(C.index).fillna(False) & mk["C"].notna()
    return dict(setup=setup, level=None, stop=lo, exit=None, tpR=tpR, frac=1.0, maxhold=maxhold, prio=-R,
                trigger=False)


def setup_m3(mk, I, cross_win=3, hi=20):
    C, B = I["Cf"], I["bbrsi"]
    crossed = ((B > 0) & (B.shift(1) <= 0)).rolling(cross_win, min_periods=1).max().fillna(0).astype(bool)
    brk = C > C.shift(1).rolling(hi, min_periods=hi).max()
    setup = (B > 0) & crossed & brk & mk["U"].reindex(C.index).fillna(False) & mk["C"].notna()
    return dict(setup=setup, level=None, stop=None, exit=B < 0, tpR=np.nan, frac=1.0, maxhold=0, prio=I["mom63"],
                trigger=False)


# ---------------------------------------------------------------- 거래 생성
@njit(cache=True)
def _gen(O, H, L, C, setup, level, stop0, exitm, lim, use_trigger, tpR, frac, maxhold):
    T, N = C.shape
    cap = 2000000
    out = np.full((cap, 10), np.nan)
    m = 0
    for n in range(N):
        t = 1
        while t < T:
            if not setup[t - 1, n] or np.isnan(O[t, n]) or np.isnan(C[t, n]):
                t += 1
                continue
            if use_trigger:
                lev = level[t - 1, n]
                if np.isnan(lev) or not (H[t, n] > lev):
                    t += 1
                    continue
                fill = max(O[t, n], lev)
            else:
                fill = O[t, n]
            pc = C[t - 1, n]
            if not np.isnan(pc) and fill >= pc * (1 + lim[t]) * 0.995:
                t += 1
                continue
            st = stop0[t - 1, n]
            if not np.isnan(st) and st >= fill:
                t += 1
                continue
            tp = np.nan
            if not np.isnan(st) and not np.isnan(tpR):
                tp = fill + tpR * (fill - st)
            t_part, p_part, t_exit, p_exit, op = -1, np.nan, -1, np.nan, 0
            if not np.isnan(st) and L[t, n] <= st:
                t_exit, p_exit = t, st
            else:
                pend = exitm[t, n]
                last = t
                s = t + 1
                days = 1
                done = False
                while s < T:
                    if np.isnan(O[s, n]) or np.isnan(C[s, n]):
                        # 거래 없는 날: 다음 거래일까지 기다림. 자료 끝이면 마지막 종가
                        s += 1
                        continue
                    days += 1
                    if pend:
                        t_exit, p_exit = s, O[s, n]
                        done = True
                        break
                    if not np.isnan(st) and O[s, n] <= st:
                        t_exit, p_exit = s, O[s, n]
                        done = True
                        break
                    if not np.isnan(st) and L[s, n] <= st:
                        t_exit, p_exit = s, st
                        done = True
                        break
                    if not np.isnan(tp) and t_part < 0 and H[s, n] >= tp:
                        px = max(O[s, n], tp)
                        if frac >= 1.0:
                            t_exit, p_exit = s, px
                            done = True
                            break
                        t_part, p_part = s, px
                    if maxhold > 0 and days >= maxhold:
                        t_exit, p_exit = s, C[s, n]
                        done = True
                        break
                    pend = exitm[s, n]
                    last = s
                    s += 1
                if not done:
                    t_exit, p_exit, op = last, C[last, n], 1
            if m >= cap:
                return out[:m]
            out[m, 0] = n
            out[m, 1] = t
            out[m, 2] = fill
            out[m, 3] = st
            out[m, 4] = t_part
            out[m, 5] = p_part
            out[m, 6] = t_exit
            out[m, 7] = p_exit
            out[m, 8] = op
            out[m, 9] = frac
            m += 1
            t = t_exit + 1
    return out[:m]


def gen_trades(mk, S, start=None, end=None):
    idx = mk["C"].index
    C = mk["C"].values
    O, H, L = mk["O"].values, mk["H"].values, mk["L"].values
    setup = S["setup"].reindex(index=idx, columns=mk["C"].columns).fillna(False).values
    if start is not None or end is not None:
        msk = np.ones(len(idx), bool)
        if start is not None:
            msk &= idx >= pd.Timestamp(start)
        if end is not None:
            msk &= idx <= pd.Timestamp(end)
        setup = setup & msk[:, None]
    level = S["level"].values if S["level"] is not None else np.full(C.shape, np.nan)
    stop0 = S["stop"].values if S["stop"] is not None else np.full(C.shape, np.nan)
    exitm = S["exit"].fillna(False).values if S["exit"] is not None else np.zeros(C.shape, bool)
    arr = _gen(O, H, L, C, setup, level.astype(np.float64), stop0.astype(np.float64), exitm.astype(np.bool_),
               mk["lim"].values.astype(np.float64), bool(S["trigger"]), float(S["tpR"]), float(S["frac"]),
               int(S["maxhold"]))
    df = pd.DataFrame(arr, columns=["n", "t", "fill", "stop", "t_part", "p_part", "t_exit", "p_exit", "open", "frac"])
    for c in ("n", "t", "t_part", "t_exit", "open"):
        df[c] = df[c].astype(int)
    df["date"] = idx[df.t.values]
    df["exit_date"] = idx[df.t_exit.values]
    df["code"] = mk["C"].columns[df.n.values]
    pr = S["prio"].values
    df["prio"] = pr[df.t.values - 1, df.n.values]
    return df


def trade_returns(tr, cost):
    part = tr.t_part >= 0
    gross = np.where(part, (tr.p_part * tr.frac + tr.p_exit * (1 - tr.frac)) / tr.fill, tr.p_exit / tr.fill)
    tr = tr.copy()
    tr["ret"] = gross * (1 - cost) / (1 + cost) - 1
    tr["hold"] = tr.t_exit - tr.t + 1
    risk = (tr.fill - tr.stop) / tr.fill
    tr["R"] = tr.ret / risk.where(risk > 0)
    return tr


# ---------------------------------------------------------------- 포트폴리오
def portfolio(tr, mk, K=20, cost=None, start=None, end=None):
    """거래 목록 → 일간 수익률(자리 K개, 진입 때 자본의 1/K). 반환 (ret Series, stats dict, taken)"""
    cost = mk["cost"] if cost is None else cost
    idx = mk["C"].index
    C = mk["C"].values
    rf = mk["rf"].reindex(idx).fillna(0.0).values
    tr = tr.reset_index(drop=True)
    T = len(idx)
    by_entry = {}
    for i in tr.sort_values(["t", "prio"], ascending=[True, False]).index:
        by_entry.setdefault(int(tr.at[i, "t"]), []).append(i)
    tv = tr[["n", "t", "fill", "t_part", "p_part", "t_exit", "p_exit", "frac"]].to_numpy()
    taken = np.zeros(len(tr), bool)
    cash, E_prev = 1.0, 1.0
    pos = {}
    eq = np.empty(T)
    expo = np.empty(T)
    traded = 0.0
    for d in range(T):
        cash *= 1 + rf[d]
        for i in [i for i in pos if tv[i, 5] == d]:          # 시가·장중 청산(진입일 손절 포함, 진입은 아래에서)
            sh = pos[i][0]
            cash += sh * tv[i, 6] * (1 - cost)
            traded += sh * tv[i, 6]
            del pos[i]
        for i in by_entry.get(d, []):
            if len(pos) >= K:
                break
            amt = min(E_prev / K, cash / (1 + cost))
            if amt < 0.2 * E_prev / K:
                continue
            sh = amt / tv[i, 2]
            cash -= amt * (1 + cost)
            traded += amt
            pos[i] = [sh, tv[i, 2]]
            taken[i] = True
            if tv[i, 5] == d:                                 # 진입일 손절
                cash += sh * tv[i, 6] * (1 - cost)
                traded += sh * tv[i, 6]
                del pos[i]
        for i in list(pos):
            if tv[i, 3] == d and tv[i, 3] >= 0:               # 절반 익절
                sh = pos[i][0] * tv[i, 7]
                cash += sh * tv[i, 4] * (1 - cost)
                traded += sh * tv[i, 4]
                pos[i][0] -= sh
        val = 0.0
        for i, p in pos.items():
            px = C[d, int(tv[i, 0])]
            if not np.isnan(px):
                p[1] = px
            val += p[0] * p[1]
        E = cash + val
        eq[d] = E
        expo[d] = val / E if E > 0 else 0
        E_prev = E
    eq = pd.Series(eq, index=idx)
    r = eq.pct_change().fillna(0.0)
    if start is not None:
        r = r.loc[start:]
    if end is not None:
        r = r.loc[:end]
    yrs = len(r) / ANN
    st = dict(회전율=traded / 2 / eq.mean() / (T / ANN), 평균투자비중=float(expo.mean()), 실행거래=int(taken.sum()),
              후보거래=len(tr))
    return r, st, taken


def summarize(r, mk, st=None, tr=None, taken=None):
    rf = mk["rf"]
    b = mk["bench"].reindex(r.index).fillna(0)
    p = perf(r, rf)
    a, t, beta = alpha_t(r, b, rf)
    out = dict(CAGR=p["CAGR"], MDD=p["MDD"], 샤프=p["샤프"], 변동성=p["변동성"], 연알파=a, 알파t=t, 베타=beta)
    pb = perf(b, rf)
    out.update(벤치CAGR=pb["CAGR"], 벤치MDD=pb["MDD"], 벤치샤프=pb["샤프"])
    if st:
        out.update(회전율=st["회전율"], 투자비중=st["평균투자비중"], 실행거래=st["실행거래"], 후보거래=st["후보거래"])
    if tr is not None and len(tr):
        x = tr[taken] if taken is not None else tr
        m, tt = mean_t(x.ret)
        out.update(거래평균=m, 거래t=tt, 승률=(x.ret > 0).mean(), 평균보유=x.hold.mean())
    return out


def fmt(o):
    s = (f"CAGR {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 변동성 {o['변동성']:.1%}, 알파 {o['연알파']:.1%}(t {o['알파t']:.2f}), "
         f"베타 {o['베타']:.2f}")
    if "회전율" in o:
        s += f", 회전율 {o['회전율']:.1f}, 비중 {o['투자비중']:.0%}, 거래 {o['실행거래']}/{o['후보거래']}"
    if "거래평균" in o:
        s += f", 거래당 {o['거래평균']:.2%}(t {o['거래t']:.2f}), 승률 {o['승률']:.0%}, 보유 {o['평균보유']:.1f}일"
    return s
