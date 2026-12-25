# -*- coding: utf-8 -*-
"""랜스 브라이트스타인 VWAP·다이나믹 앵커 밴드 매매법 (유튜브 전략.txt 171줄 셋째 영상) - 공용 모듈

데이터(KRX 요청 없음)·거래 생성기·포트폴리오·평가는 ma_range_engulfing(pb_lib) → macd_variants(me_lib) → rsi_trend_range(cr_lib)
→ band_upgrade(bu_lib) → double_bollinger_rsi(kl_lib) 그대로.
한국 quant/ohlc_panel.load() 수정주가(상장폐지 포함) 시가·고가·저가·종가, 거래량 = 거래대금 ÷ 수정 종가, 유니버스 시총 상위 500 /
미국 us_price(수정), 거래대금 상위 1,000·$5 이상(생존편향).

지표 (t일 종가까지 아는 값만)
- 대표가격 P = (고가 + 저가 + 종가) ÷ 3 (트레이딩뷰 VWAP 기본값).
- 앵커 VWAP(달력 앵커: 'W' 주·'M' 달·'Q' 분기·'Y' 연): 앵커 첫 거래일부터 t일까지 ΣP·V ÷ ΣV.
  밴드 = VWAP ± k × 거래량 가중 표준편차, 거래량 가중 분산 = ΣP²·V ÷ ΣV − VWAP². 앵커 시작 뒤 거래일 수 < 최소 봉(기본 5)이면 신호 없음.
  weight='equal'이면 V = 1(거래량 무시, 대조용).
- 이동 창 VWAP(rolling n): 최근 n일 ΣP·V ÷ ΣV, 같은 방식의 분산.
- 다이나믹 앵커(스윙 앵커, 원본 지표 근사): s일 저가가 s−k ~ s+k 중 가장 낮으면 스윙 저점, 고가가 가장 높으면 스윙 고점.
  s+k일 종가에 확정되면(미래정보 없음) 그날부터 앵커를 s일로 옮기고 s~t의 VWAP·밴드를 다시 계산. 색 = 마지막 앵커가 스윙 저점이면 +1(빨강·상승),
  스윙 고점이면 −1(파랑·하락). 같은 날 둘 다 확정되면 앵커를 옮기지 않음.
- 장악형 양봉(몸통): t−1일 음봉, t일 양봉, t일 시가 ≤ t−1일 종가, t일 종가 ≥ t−1일 시가(bu_lib eng, 2-5·2-6과 같음). 장악형 음봉은 반대.

매매법 (체결은 t+1일 시가)
- V1 하단 밴드 반전(영상 기본): 달 앵커 VWAP, t일 저가 ≤ 하단 밴드(VWAP − 2σ) + t일 장악형 양봉 → 매수.
  손절 = min(t−1일 저가, t일 저가)(가까운 저점). 목표 = t일 VWAP(중심선), 전량. 최대 60일(영상에 없음).
- V1s 공매도 쌍: t일 고가 ≥ 상단 밴드 + 장악형 음봉 → 매도, 손절 = max(t−1·t일 고가), 목표 = VWAP. 거래 단위만 집계.
- V2 다이나믹 앵커 눌림(개선형): 스윙 앵커 색 +1(스윙 저점 앵커) + t일 저가 ≤ 앵커 VWAP × 1.01 + t일 종가 ≥ 앵커 VWAP + 장악형 양봉 → 매수.
  손절 = min(t−1·t일 저가). 목표 = t일 상단 밴드(앵커 VWAP + 2σ). 종가 < 앵커 VWAP 이면 다음 날 시가 청산. 최대 60일.
체결 가정: cr_lib._gen 그대로 — 진입일 저가 ≤ 손절가면 손절가로 그날 청산, 다음 날부터 시가 ≤ 손절가면 시가, 저가 ≤ 손절가면 손절가,
그다음 고가 ≥ 목표가면 목표가(시가가 위면 시가). 같은 날 둘 다면 손절. 한국 상한가 99.5% 이상이면 매수 못 함. 자료 끝이면 마지막 종가.
공매도는 가격 부호를 뒤집어 같은 생성기를 씀(손절·목표 판정이 위아래 바뀜), 수익 = (매도 금액 × (1 − 비용) − 환매 금액 × (1 + 비용)) ÷ 매도 금액.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "moving_average_vwap_rules/ma_range_engulfing"))
import pb_lib as PB  # noqa: E402

ME, CR, K, R2, BU = PB.ME, PB.CR, PB.K, PB.R2, PB.BU
QUANT = PB.QUANT
RES = HERE / "results"
CH = HERE / "charts"
RES.mkdir(exist_ok=True)
CH.mkdir(exist_ok=True)

market = PB.market
uni = PB.uni
gen_trades = PB.gen_trades
date_stats = PB.date_stats
key = PB.key
index_regime = PB.index_regime
ema = PB.ema
_S = PB._S
QID = "2-10"


# ---------------------------------------------------------------- 지표
def base_ind(mk):
    I = PB.ind(mk)          # C,O,H,L(ffill), ma(20), sd, vw(20), eng(몸통 장악형), mom63, e5·e20·e200, green, vol60, ma200 ...
    C, O = I["C"], I["O"]
    I["beng"] = (C.shift(1) > O.shift(1)) & (C < O) & (O >= C.shift(1)) & (C <= O.shift(1))     # 장악형 음봉
    live = mk["C"].notna()
    I["live"] = live
    I["P"] = ((I["H"] + I["L"] + C) / 3).where(live)
    I["Vz"] = mk["V"].where(live).fillna(0.0)
    I["up200"] = (C > I["ma200"]) & (I["ma200"] > I["ma200"].shift(20))
    return I


def avwap(I, anchor="M", k=2.0, weight="volume", min_bars=5):
    """달력 앵커 VWAP·밴드. anchor: 'W','M','Q','Y'"""
    P = I["P"]
    V = I["Vz"] if weight == "volume" else I["live"].astype(float)
    V = V.where(P.notna(), 0.0)
    Pz = P.fillna(0.0)
    keyp = P.index.to_period(anchor)
    pv = (Pz * V).groupby(keyp).cumsum()
    p2v = (Pz * Pz * V).groupby(keyp).cumsum()
    vv = V.groupby(keyp).cumsum()
    nb = (V > 0).astype(float).groupby(keyp).cumsum()
    vw = pv / vv.replace(0, np.nan)
    var = (p2v / vv.replace(0, np.nan) - vw ** 2).clip(lower=0)
    sd = np.sqrt(var)
    ok = (nb >= min_bars) & P.notna()
    vw, sd = vw.where(ok), sd.where(ok)
    return dict(vw=vw, sd=sd, ub=vw + k * sd, lb=vw - k * sd, nb=nb)


def rvwap(I, n=20, k=2.0, weight="volume"):
    """이동 창 VWAP·밴드(대조)"""
    P = I["P"]
    V = I["Vz"] if weight == "volume" else I["live"].astype(float)
    V = V.where(P.notna(), 0.0)
    Pz = P.fillna(0.0)
    pv = (Pz * V).rolling(n, min_periods=n).sum()
    p2v = (Pz * Pz * V).rolling(n, min_periods=n).sum()
    vv = V.rolling(n, min_periods=n).sum()
    vw = pv / vv.replace(0, np.nan)
    sd = np.sqrt((p2v / vv.replace(0, np.nan) - vw ** 2).clip(lower=0))
    vw, sd = vw.where(P.notna()), sd.where(P.notna())
    return dict(vw=vw, sd=sd, ub=vw + k * sd, lb=vw - k * sd, nb=pd.DataFrame(n, index=P.index, columns=P.columns))


@njit(cache=True)
def _swing(P, V, H, L, k):
    T, N = P.shape
    vw = np.full((T, N), np.nan)
    sd = np.full((T, N), np.nan)
    col = np.zeros((T, N))
    age = np.full((T, N), -1.0)
    for n in range(N):
        anc = -1
        typ = 0
        spv = 0.0
        sp2v = 0.0
        sv = 0.0
        for t in range(T):
            s = t - k
            moved = False
            if s - k >= 0 and not np.isnan(L[s, n]) and not np.isnan(H[s, n]):
                islo = True
                ishi = True
                for j in range(s - k, t + 1):
                    if j == s:
                        continue
                    lj = L[j, n]
                    hj = H[j, n]
                    if np.isnan(lj) or np.isnan(hj):
                        islo = False
                        ishi = False
                        break
                    if j < s:
                        if lj < L[s, n]:
                            islo = False
                        if hj > H[s, n]:
                            ishi = False
                    else:
                        if lj <= L[s, n]:
                            islo = False
                        if hj >= H[s, n]:
                            ishi = False
                if islo != ishi:
                    anc = s
                    typ = 1 if islo else -1
                    moved = True
                    spv = 0.0
                    sp2v = 0.0
                    sv = 0.0
                    for j in range(s, t + 1):
                        p = P[j, n]
                        v = V[j, n]
                        if not np.isnan(p) and v > 0:
                            spv += p * v
                            sp2v += p * p * v
                            sv += v
            if anc >= 0 and not moved:
                p = P[t, n]
                v = V[t, n]
                if not np.isnan(p) and v > 0:
                    spv += p * v
                    sp2v += p * p * v
                    sv += v
            if anc >= 0 and sv > 0 and not np.isnan(P[t, n]):
                m = spv / sv
                vr = sp2v / sv - m * m
                vw[t, n] = m
                sd[t, n] = np.sqrt(vr) if vr > 0 else 0.0
                col[t, n] = typ
                age[t, n] = t - anc
    return vw, sd, col, age


def swing_vwap(I, k=10, kb=2.0, weight="volume"):
    P = I["P"]
    V = I["Vz"] if weight == "volume" else I["live"].astype(float)
    a = _swing(P.values.astype(np.float64), V.values.astype(np.float64), I["H"].where(I["live"]).values.astype(np.float64),
               I["L"].where(I["live"]).values.astype(np.float64), int(k))
    f = lambda x: pd.DataFrame(x, index=P.index, columns=P.columns)
    vw, sd = f(a[0]), f(a[1])
    return dict(vw=vw, sd=sd, ub=vw + kb * sd, lb=vw - kb * sd, color=f(a[2]), age=f(a[3]))


# ---------------------------------------------------------------- 신호
def _reg(sig, regime):
    if regime is not None:
        sig = sig & regime.reindex(sig.index).fillna(False).values[:, None]
    return sig


def setup_v1(mk, I, B, candle="eng", touch="low", regime=None, extra=None, tgt="vw", maxhold=60, stop="low2", exit=None):
    """candle: 'eng' 몸통 장악형 양봉 / 'bull' 양봉 / 'none' 캔들 조건 없음.
    touch: 'low' 저가 ≤ 하단 / 'close' 종가 ≤ 하단(닫힘)"""
    lb = B["lb"]
    sig = (I["L"] <= lb) if touch == "low" else (I["C"] <= lb)
    sig &= lb.notna() & (B["sd"] > 0)
    if candle == "eng":
        sig &= I["eng"]
    elif candle == "bull":
        sig &= I["C"] > I["O"]
    if extra is not None:
        sig &= extra
    sig = _reg(sig, regime)
    st = np.minimum(I["L"], I["L"].shift(1)) if stop == "low2" else None
    tp = B["vw"] if tgt == "vw" else (B["ub"] if tgt == "ub" else None)
    return _S(uni(mk, sig), stop=st, tplev=tp, exit=exit, maxhold=maxhold, prio=-(I["C"] - B["vw"]) / B["sd"].replace(0, np.nan))


def setup_v1_short(mk, I, B, maxhold=60):
    ub = B["ub"]
    sig = (I["H"] >= ub) & ub.notna() & (B["sd"] > 0) & I["beng"]
    st = np.maximum(I["H"], I["H"].shift(1))
    return _S(uni(mk, sig), stop=st, tplev=B["vw"], maxhold=maxhold, prio=I["mom63"])


def setup_v2(mk, I, SW, near=0.01, candle="eng", need_color=True, tgt="ub", exit_below=True, regime=None, extra=None, maxhold=60):
    vw = SW["vw"]
    sig = (I["L"] <= vw * (1 + near)) & (I["C"] >= vw) & vw.notna()
    if need_color:
        sig &= SW["color"] > 0
    if candle == "eng":
        sig &= I["eng"]
    elif candle == "bull":
        sig &= I["C"] > I["O"]
    if extra is not None:
        sig &= extra
    sig = _reg(sig, regime)
    st = np.minimum(I["L"], I["L"].shift(1))
    tp = SW["ub"] if tgt == "ub" else None
    ex = (I["C"] < vw) if exit_below else None
    return _S(uni(mk, sig), stop=st, tplev=tp, exit=ex, maxhold=maxhold, prio=I["mom63"])


# ---------------------------------------------------------------- 공매도 거래
def gen_short(mk, S, cost):
    """가격 부호를 뒤집어 cr_lib 생성기 재사용"""
    mk2 = dict(mk)
    mk2["O"], mk2["H"], mk2["L"], mk2["C"] = -mk["O"], -mk["L"], -mk["H"], -mk["C"]
    mk2["lim"] = pd.Series(-2.0, index=mk["C"].index)
    neg = lambda x: None if x is None else -x
    S2 = dict(S, stop=neg(S["stop"]), tplev=neg(S["tplev"]))
    tr = CR.gen_trades(mk2, S2)
    tr["fill"], tr["p_exit"], tr["stop"] = -tr.fill, -tr.p_exit, -tr.stop
    return CR.short_returns(tr, cost)


def touch_queue(stage):
    """대기열 2-10 상태 칸의 '마지막 기록' 시각 갱신(규칙 8)"""
    import re
    from datetime import datetime
    q = STRAT.parent / "이틀_일괄실행_대기열.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith(f"| {QID} |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage} strategies/vwap_bands) |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")
