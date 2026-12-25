# -*- coding: utf-8 -*-
"""이동평균선 매매법 (유튜브 전략.txt 171줄 둘째 영상) - 공용 모듈

데이터(KRX 요청 없음)·거래 생성기·포트폴리오·평가는 macd_variants(me_lib) → rsi_trend_range(cr_lib) → band_upgrade·double_bollinger_rsi 그대로.
한국 quant/ohlc_panel.load() 수정주가(상장폐지 포함), 유니버스 시총 상위 500 / 미국 us_price(수정), 거래대금 상위 1,000·$5 이상(생존편향).

지표 (t일 종가까지 아는 값만)
- EMA 5·20·200(pandas ewm adjust=False, 앞 n일 버림). 20일 거래량 가중 이동평균(VWMA, '기준선' 근사) = bu_lib.ind의 vw.
- 그린라이트: 종가 > EMA200, EMA200 > 20일 전 EMA200.
- 횡보(10봉): t−10~t−1 열흘 동안 종가가 모두 EMA20 ±3% 안, 그리고 열흘 모두 |EMA5 ÷ EMA20 − 1| ≤ 2%.
- 상승 장악형(바깥 봉): t−1일 음봉(종가 < 시가), t일 양봉, t일 고가 ≥ t−1일 고가, t일 저가 ≤ t−1일 저가, t일 종가 ≥ t−1일 시가.
매매 (체결은 t+1일 시가, 보완에서 종가 진입)
- 매수: 그린라이트 + 횡보(10봉) + t일 종가 > EMA20 + t일 상승 장악형.
- 청산: 3연속 음봉(t−2·t−1·t일 모두 종가 < 시가) 또는 종가 < EMA20 → 다음 날 시가 전량. 손절·최대 보유 없음.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "oscillator_rules/macd_variants"))
import me_lib as ME  # noqa: E402

CR, K, R2, BU = ME.CR, ME.K, ME.R2, ME.BU
QUANT = ME.QUANT
RES = HERE / "results"
CH = HERE / "charts"
RES.mkdir(exist_ok=True)
CH.mkdir(exist_ok=True)

market = ME.market
uni = ME.uni
gen_trades = ME.gen_trades
date_stats = ME.date_stats
key = ME.key
index_regime = ME.index_regime
ema = ME.ema
_S = ME._S


def ind(mk):
    I = BU.ind(mk)          # C,O,H,L(ffill), ma(20), sd, vw(20 VWMA), eng(몸통 장악형), mom63
    C, O, H, L = I["C"], I["O"], I["H"], I["L"]
    e5, e20, e200 = ema(C, 5), ema(C, 20), ema(C, 200)
    green = (C > e200) & (e200 > e200.shift(20))
    bear = C < O
    bull = C > O
    outside = bear.shift(1, fill_value=False) & bull & (H >= H.shift(1)) & (L <= L.shift(1)) & (C >= O.shift(1))
    vol60 = np.log(C).diff().rolling(60, min_periods=40).std()
    I.update(e5=e5, e20=e20, e200=e200, green=green, bear=bear, bull=bull, outside=outside, vol60=vol60,
             ma200=C.rolling(200, min_periods=200).mean())
    return I


def consol(I, n=10, band=0.03, tangle=0.02, base=None):
    """t−n~t−1 열흘 동안 종가가 기준선 ±band 안 + EMA5·EMA20 차이 ±tangle 안"""
    b = I["e20"] if base is None else base
    near = ((I["C"] / b - 1).abs() <= band)
    tg = ((I["e5"] / I["e20"] - 1).abs() <= tangle) if tangle is not None else pd.DataFrame(True, index=b.index, columns=b.columns)
    ok = (near & tg).astype(float)
    return (ok.shift(1).rolling(n, min_periods=n).min() == 1)


def setup_pb(mk, I, n=10, band=0.03, tangle=0.02, candle="outside", need_consol=True, need_green=True, base=None,
             exit_kind="both", regime=None, extra=None, maxhold=0):
    """candle: 'outside' 바깥 장악형 / 'body' 몸통 장악형(bu_lib eng) / 'bull' 양봉 / 'none'
    exit_kind: 'both' 3연속 음봉 또는 기준선 이탈 / 'line' 기준선 이탈만 / 'three' 3연속 음봉만"""
    b = I["e20"] if base is None else base
    sig = I["C"] > b
    if need_green:
        sig &= I["green"]
    if need_consol:
        sig &= consol(I, n, band, tangle, base)
    if candle == "outside":
        sig &= I["outside"]
    elif candle == "body":
        sig &= I["eng"]
    elif candle == "bull":
        sig &= I["bull"]
    if extra is not None:
        sig &= extra
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    three = I["bear"] & I["bear"].shift(1, fill_value=False) & I["bear"].shift(2, fill_value=False)
    below = I["C"] < b
    ex = (three | below) if exit_kind == "both" else below if exit_kind == "line" else three
    return _S(uni(mk, sig), exit=ex, maxhold=maxhold, prio=I["mom63"])


def touch_queue(stage):
    """대기열 2-9 상태 칸의 '마지막 기록' 시각 갱신(규칙 8)"""
    import re
    from datetime import datetime
    q = STRAT.parent / "이틀_일괄실행_대기열.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-9 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")
