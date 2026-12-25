# -*- coding: utf-8 -*-
"""마크 민노비니 2단계 성장주 돌파 매매법 (공개 영상 목록 172줄 첫 영상) - 공용 모듈

데이터(KRX 요청 없음)·거래 생성기(손절·2R 절반 익절·종가 확인 청산)·포트폴리오·평가는
pitbull_ema(pb_lib) → macd_elder(me_lib) → cardwell_rsi(cr_lib) → bollinger_upgrade·kathy_lien_bb 그대로.
한국 quant/ohlc_panel.load() 수정주가(상장폐지 포함), 유니버스 시총 상위 500 / 미국 us_price(수정), 거래대금 상위 1,000·$5 이상(생존편향).

지표 (t일 종가까지 아는 값만)
- EMA 50(pandas ewm adjust=False, 앞 50일 버림), RSI(14, 와일더).
- 전고점 = t−look~t−1(기본 20일) 고가 최고값, 그 고점이 며칠 전인지(age).
- 눌림 = 전고점이 5일 이상 전(age ≥ 5)이고, 고점 이후 t−1일까지 저가가 전고점보다 3% 이상 내려간 적 있음(하락 추세선 근사).
- 가장 가까운 저점 = t−9~t 열흘 저가 최저값(손절가).
매매 (체결은 t+1일 시가, 보완에서 종가 진입)
- 매수: 종가 > EMA50 + RSI(t) ≥ 60 + t일 종가가 전고점 돌파(t−1일 종가 ≤ 전고점 < t일 종가) + 양봉(종가 > 시가) + 눌림.
- 손절: 가장 가까운 저점(장중 닿으면 손절가, 시가가 아래면 시가). 1차 익절: 진입가 + 손절폭 × 2에 닿으면 절반.
- 최종 청산: 종가 < EMA50 → 다음 날 시가 잔량 전량. 최대 보유 없음.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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


def _roll_max_age(H, look):
    """t−look~t−1 최고값과 그 날이 t로부터 며칠 전인지(1~look)"""
    A = H.values.astype(np.float64)
    T, N = A.shape
    mx = np.full((T, N), np.nan)
    age = np.full((T, N), np.nan)
    B = np.where(np.isnan(A), -np.inf, A)
    from numpy.lib.stride_tricks import sliding_window_view
    W = sliding_window_view(B, look, axis=0)          # (T−look+1, N, look): 행 i = i~i+look−1
    am = W.argmax(axis=2)
    mv = np.take_along_axis(W, am[:, :, None], axis=2)[:, :, 0]
    # 행 i 창의 끝이 i+look−1 → t = i+look 에서 쓰임
    mx[look:] = mv[:-1]
    age[look:] = look - am[:-1]
    mx[np.isinf(mx)] = np.nan
    f = lambda x: pd.DataFrame(x, index=H.index, columns=H.columns)
    return f(mx), f(age)


def _low_since(L, age, look):
    """전고점 날(t−age) 다음 날부터 t−1일까지 저가 최저값"""
    A = L.values.astype(np.float64)
    T, N = A.shape
    ag = age.values
    out = np.full((T, N), np.nan)
    B = np.where(np.isnan(A), np.inf, A)
    for k in range(2, look + 1):          # age=k → t−k+1 ~ t−1 (k−1일)
        m = ag == k
        if not m.any():
            continue
        r = pd.DataFrame(B).rolling(k - 1, min_periods=1).min().values   # 행 s = s−k+2~s
        sh = np.full((T, N), np.inf)
        sh[1:] = r[:-1]                                                   # t 에서 t−k+1~t−1
        out[m] = sh[m]
    out[np.isinf(out)] = np.nan
    return pd.DataFrame(out, index=L.index, columns=L.columns)


def ind(mk, look=20):
    I = BU.ind(mk)          # C,O,H,L(ffill), ma(20), sd, vw(20 VWMA), eng, mom63
    C, O, H, L = I["C"], I["O"], I["H"], I["L"]
    ok = mk["C"].ffill().notna()
    e50 = ema(C, 50)
    R = K.rsi(C, 14).where(ok)
    ma50 = C.rolling(50, min_periods=50).mean()
    ma150 = C.rolling(150, min_periods=150).mean()
    ma200 = C.rolling(200, min_periods=200).mean()
    hi252 = H.rolling(252, min_periods=200).max()
    lo252 = L.rolling(252, min_periods=200).min()
    # 민노비니 추세 템플릿(2단계): 종가 > 150·200일선, 150 > 200, 200일선 22일 전보다 높음, 50 > 150, 종가 > 50일선,
    # 52주 저점보다 30% 이상 위, 52주 고점의 75% 이상
    tt = (C > ma150) & (C > ma200) & (ma150 > ma200) & (ma200 > ma200.shift(22)) & (ma50 > ma150) & (C > ma50) & \
         (C >= 1.3 * lo252) & (C >= 0.75 * hi252)
    vol60 = np.log(C).diff().rolling(60, min_periods=40).std()
    I.update(e50=e50, rsi=R, ma50=ma50, ma150=ma150, ma200=ma200, hi252=hi252, lo252=lo252, tt=tt, vol60=vol60,
             bull=C > O, bbl=I["ma"] - 2 * I["sd"])
    I["piv"], I["age"] = {}, {}
    for lk in sorted({look, 10, 20, 50}):
        I["piv"][lk], I["age"][lk] = _roll_max_age(H, lk)
    I["low10"] = L.rolling(10, min_periods=5).min()
    return I


def pullback(I, look=20, min_age=5, depth=0.03):
    piv, age = I["piv"][look], I["age"][look]
    ok = age >= min_age
    if depth is None or depth <= 0:
        return ok
    key_ = ("lowsince", look)
    if key_ not in I:
        I[key_] = _low_since(I["L"], age, look)
    return ok & (I[key_] <= piv * (1 - depth))


def breakout(I, look=20):
    piv = I["piv"][look]
    C = I["C"]
    return (C > piv) & (C.shift(1) <= piv)


def setup_mv(mk, I, look=20, rsi_min=60.0, min_age=5, depth=0.03, need_bull=True, need_ema=True, need_break=True,
             stop="low", tpR=2.0, frac=0.5, exit_kind="ema", base=None, regime=None, extra=None, maxhold=0, tt=False):
    """stop: 'low' 열흘 저점 / 'bb' 볼린저 하단(20, 2σ) / None 손절 없음
    exit_kind: 'ema' 종가 < EMA50 / None 규칙 청산 없음(maxhold로)
    frac: 2R 도달 시 파는 비율(1.0이면 2R 전량, tpR=nan이면 익절 없음)"""
    b = I["e50"] if base is None else base
    sig = pd.DataFrame(True, index=I["C"].index, columns=I["C"].columns)
    if need_ema:
        sig &= I["C"] > b
    if rsi_min is not None:
        sig &= I["rsi"] >= rsi_min
    if need_break:
        sig &= breakout(I, look)
        if min_age:
            sig &= pullback(I, look, min_age, depth)
    if need_bull:
        sig &= I["bull"]
    if tt:
        sig &= I["tt"]
    if extra is not None:
        sig &= extra
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    st = I["low10"] if stop == "low" else I["bbl"] if stop == "bb" else None
    ex = (I["C"] < b) if exit_kind == "ema" else None
    return _S(uni(mk, sig), stop=st, tpR=tpR, exit=ex, frac=frac, maxhold=maxhold, prio=I["mom63"])


def touch_queue(stage):
    """대기열 2-11 상태 칸의 '마지막 기록' 시각 갱신(규칙 8)"""
    import re
    from datetime import datetime
    q = STRAT.parent / "이틀_일괄실행_대기열.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-11 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/stage2_breakout |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")
