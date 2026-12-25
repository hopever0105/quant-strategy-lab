# -*- coding: utf-8 -*-
"""공개 영상 컨플루언스(추세 + 볼린저 하단 + MACD) 평균 회귀 매매법 (공개 영상 목록 172줄 둘째 영상) - 공용 모듈

데이터(KRX 요청 없음)·포트폴리오·평가는 stage2_breakout(ms_lib) → pitbull_ema → macd_elder → cardwell_rsi → bollinger_upgrade·kathy_lien_bb 그대로.
한국 quant/ohlc_panel.load() 수정주가(상장폐지 포함), 유니버스 시총 상위 500 / 미국 us_price(수정), 거래대금 상위 1,000·$5 이상(생존편향).
거래 생성기는 cardwell_rsi/cr_lib._gen을 복사해 두 가지만 더함(원본 수정 없음):
  stop_pct  : 손절가 = 체결가 × (1 − stop_pct) (진입가 기준 고정 손절, 영상 −2%)
  be        : 1차 절반 익절 뒤 남은 물량의 손절가를 진입가(본전)로 올림 — 영상 '본전 청산'

지표 (t일 종가까지 아는 값만)
- EMA200(ewm adjust=False, 앞 200일 버림), 볼린저(20일, 2σ): 중심선 ma, 하단 lb, 상단 ub.
- MACD(12-26-9): 선 = EMA12 − EMA26, 신호선 = EMA9, 히스토그램 = 선 − 신호선(me_lib.macd).
매매 (체결은 t+1일 시가, 보완에서 종가 진입)
- 매수: 종가 > EMA200 + 최근 10일(t−9~t) 안에 저가 ≤ 볼린저 하단(터치 또는 이탈) + t일 MACD 골든크로스(히스토그램 t−1일 ≤ 0 < t일).
- 손절: 체결가 −2% 고정(장중 닿으면 손절가, 시가가 아래면 시가).
- 1차 매도(영상에 정의 없음 → 평균 회귀의 첫 목표인 볼린저 중심선으로 근사): 고가가 신호일 중심선에 닿으면 절반. 그 뒤 손절가를 본전(체결가)으로.
- 최종 매도: 추세와 모멘텀이 모두 꺾임 = MACD 히스토그램 < 0 이고 종가 < 20일 중심선 → 다음 날 시가 잔량 전량.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "breakout_confluence_rules/stage2_breakout"))
import ms_lib as MS  # noqa: E402

PB, ME, CR, K, R2, BU = MS.PB, MS.ME, MS.CR, MS.K, MS.R2, MS.BU
QUANT = MS.QUANT
RES = HERE / "results"
CH = HERE / "charts"
RES.mkdir(exist_ok=True)
CH.mkdir(exist_ok=True)

market = MS.market
uni = MS.uni
date_stats = MS.date_stats
key = MS.key
index_regime = MS.index_regime
ema = MS.ema
_S = MS._S


def ind(mk):
    I = BU.ind(mk)          # C,O,H,L(ffill), ma(20), sd, ub, lb, vw, eng, mom63
    C = I["C"]
    ok = mk["C"].ffill().notna()
    m, s, h = ME.macd(C)
    I.update(macd=m.where(ok), sig=s.where(ok), hist=h.where(ok), e200=ema(C, 200), e50=ema(C, 50),
             vol60=np.log(C).diff().rolling(60, min_periods=40).std(), rsi=K.rsi(C, 14).where(ok))
    return I


def touched(I, win=10, kind="low"):
    """최근 win일(t−win+1~t) 안에 볼린저 하단 터치: 'low' 저가 ≤ 하단 / 'close' 종가 < 하단(이탈 후 회복)"""
    x = (I["L"] <= I["lb"]) if kind == "low" else (I["C"] < I["lb"])
    return x.astype(float).rolling(win, min_periods=1).max() == 1


def setup_cf(mk, I, win=10, touch="low", need_trend=True, need_bb=True, cross="hist", stop_pct=0.02, tp="mid", frac=0.5,
              be=True, exit_kind="both", maxhold=0, regime=None, extra=None):
    """cross: 'hist' MACD 골든크로스 / 'hist_neg' 골든크로스 + 0선 아래에서 / 'none' 조건 없음
    tp: 'mid' 신호일 중심선 / 'ub' 신호일 상단 / None
    exit_kind: 'both' 히스토그램 < 0 그리고 종가 < 중심선 / 'hist' 히스토그램 < 0 / 'mid' 종가 < 중심선 / None"""
    C = I["C"]
    sig = pd.DataFrame(True, index=C.index, columns=C.columns)
    if need_trend:
        sig &= C > I["e200"]
    if need_bb:
        sig &= touched(I, win, touch)
    h = I["hist"]
    if cross in ("hist", "hist_neg"):
        sig &= (h.shift(1) <= 0) & (h > 0)
        if cross == "hist_neg":
            sig &= I["macd"] < 0
    if extra is not None:
        sig &= extra
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    tpl = I["ma"] if tp == "mid" else I["ub"] if tp == "ub" else None
    if exit_kind == "both":
        ex = (h < 0) & (C < I["ma"])
    elif exit_kind == "hist":
        ex = h < 0
    elif exit_kind == "mid":
        ex = C < I["ma"]
    else:
        ex = None
    S = _S(uni(mk, sig), tplev=tpl, exit=ex, frac=frac if tpl is not None else 1.0, maxhold=maxhold, prio=-I["mom63"])
    S["stop_pct"] = stop_pct
    S["be"] = be
    return S


# ---------------------------------------------------------------- 거래 생성 (cr_lib._gen 복사 + stop_pct·be)
@njit(cache=True)
def _gen2(O, H, L, C, setup, stop0, tplev, exitm, partm, lim, tpR, frac, maxhold, ent_close, stop_pct, be):
    T, N = C.shape
    cap = 6000000
    out = np.full((cap, 10), np.nan)
    m = 0
    for n in range(N):
        t = 1
        while t < T:
            if not setup[t - 1, n] or np.isnan(O[t, n]) or np.isnan(C[t, n]):
                t += 1
                continue
            fill = C[t, n] if ent_close else O[t, n]
            pc = C[t - 1, n]
            if not np.isnan(pc) and fill >= pc * (1 + lim[t]) * 0.995:
                t += 1
                continue
            st = stop0[t - 1, n]
            if stop_pct > 0:
                st = fill * (1 - stop_pct)
            if not np.isnan(st) and st >= fill:
                t += 1
                continue
            st_orig = st
            tp = tplev[t - 1, n]
            if np.isnan(tp) and not np.isnan(st) and not np.isnan(tpR):
                tp = fill + tpR * (fill - st)
            if not np.isnan(tp) and tp <= fill:
                tp = np.nan
            t_part, p_part, t_exit, p_exit, op = -1, np.nan, -1, np.nan, 0
            if not ent_close and not np.isnan(st) and L[t, n] <= st:
                t_exit, p_exit = t, st
            else:
                pend = exitm[t, n]
                ppart = partm[t, n]
                last = t
                s = t + 1
                days = 1
                done = False
                while s < T:
                    if np.isnan(O[s, n]) or np.isnan(C[s, n]):
                        s += 1
                        continue
                    days += 1
                    if pend:
                        t_exit, p_exit = s, O[s, n]
                        done = True
                        break
                    if ppart and t_part < 0:
                        t_part, p_part = s, O[s, n]
                        if be:
                            st = fill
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
                        if be:
                            st = fill          # 다음 날부터 본전 손절
                    if maxhold > 0 and days >= maxhold:
                        t_exit, p_exit = s, C[s, n]
                        done = True
                        break
                    pend = exitm[s, n]
                    ppart = partm[s, n] and t_part < 0
                    last = s
                    s += 1
                if not done:
                    t_exit, p_exit, op = last, C[last, n], 1
            if m >= cap:
                return out[:m]
            out[m, 0] = n
            out[m, 1] = t
            out[m, 2] = fill
            out[m, 3] = st_orig
            out[m, 4] = t_part
            out[m, 5] = p_part
            out[m, 6] = t_exit
            out[m, 7] = p_exit
            out[m, 8] = op
            out[m, 9] = frac
            m += 1
            t = t_exit + 1
    return out[:m]


def gen_trades(mk, S, start="2000-02-01", end=None):
    idx = mk["C"].index
    cols = mk["C"].columns
    C = mk["C"].values.astype(np.float64)
    sh = C.shape
    setup = S["setup"].reindex(index=idx, columns=cols).fillna(False).values
    msk = np.ones(len(idx), bool)
    if start is not None:
        msk &= idx >= pd.Timestamp(start)
    if end is not None:
        msk &= idx <= pd.Timestamp(end)
    setup = setup & msk[:, None]
    f = lambda x: np.full(sh, np.nan) if x is None else x.reindex(index=idx, columns=cols).values.astype(np.float64)
    b = lambda x: np.zeros(sh, np.bool_) if x is None else x.reindex(index=idx, columns=cols).fillna(False).values.astype(np.bool_)
    arr = _gen2(mk["O"].values.astype(np.float64), mk["H"].values.astype(np.float64), mk["L"].values.astype(np.float64), C,
                setup, f(S["stop"]), f(S["tplev"]), b(S["exit"]), b(S["part"]), mk["lim"].values.astype(np.float64),
                float(S["tpR"]), float(S["frac"]), int(S["maxhold"]), bool(S.get("ent_close", False)),
                float(S.get("stop_pct", 0.0) or 0.0), bool(S.get("be", False)))
    df = pd.DataFrame(arr, columns=["n", "t", "fill", "stop", "t_part", "p_part", "t_exit", "p_exit", "open", "frac"])
    for c in ("n", "t", "t_part", "t_exit", "open"):
        df[c] = df[c].astype(int)
    df["date"] = idx[df.t.values]
    df["exit_date"] = idx[df.t_exit.values]
    df["code"] = cols[df.n.values]
    df["prio"] = S["prio"].reindex(index=idx, columns=cols).values[df.t.values - 1, df.n.values]
    return df


def touch_queue(stage):
    """대기열 2-12 상태 칸의 '마지막 기록' 시각 갱신(규칙 8)"""
    import re
    from datetime import datetime
    q = STRAT.parent / "이틀_일괄실행_대기열.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-12 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/bb_macd_confluence |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")
