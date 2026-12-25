# -*- coding: utf-8 -*-
"""MACD 히스토그램·엘더 임펄스·제로 래그 MACD (유튜브 전략.txt 171줄 첫 영상) - 공용 모듈

데이터(KRX 요청 없음): rsi_trend_range/cr_lib.market() = band_upgrade/bu_lib.market() 그대로 —
한국 quant/ohlc_panel.load() 수정주가(상장폐지 포함) 시가·고가·저가·종가·거래량, 유니버스 시총 상위 500 /
미국 us_price(수정), 거래대금 상위 1,000·$5 이상(생존편향).
거래 생성기(종가 확인 → 다음 날 시가 청산, 절반 익절 신호, 종가 진입 선택)·자리 K 포트폴리오·후보 전체 동일가중·무작위 대조는
rsi_trend_range(cr_lib·step0_base) → double_bollinger_rsi·band_upgrade 엔진 그대로.

지표 (t일 종가까지 아는 값만)
- EMA(n): 지수이동평균, 평활 2/(n+1), 첫 값부터 재귀(pandas ewm adjust=False), 앞 n개는 버림.
- MACD = EMA12 − EMA26, 신호선 = MACD의 EMA9, 히스토그램 = MACD − 신호선.
- 제로 래그 EMA(n) = 2 × EMA(n) − EMA(EMA(n)) (지연 상쇄, DEMA 방식). 제로 래그 MACD = ZLEMA12 − ZLEMA26, 신호선 = MACD의 ZLEMA9.
- 엘더 임펄스: 초록 = EMA13(t) > EMA13(t−1) 이고 히스토그램(t) > 히스토그램(t−1). 빨강 = 둘 다 내림. 나머지 파랑.

매매법 (체결은 t+1일 시가)
- M0 일반 MACD 교차(비교 기준): 히스토그램이 0을 상향 돌파(t−1일 ≤ 0 < t일) → 매수. 하향 돌파(t일 < 0) → 다음 날 시가 청산.
- M1 히스토그램 골: t−1일 히스토그램 < 0이고 최근 10일(t−10~t−1) 중 가장 깊음, t일 히스토그램 > t−1일(줄기 시작) → 매수.
  청산(영상에 없음): 양수 히스토그램이 줄기 시작(t일 > 0, t일 < t−1일) 또는 히스토그램이 골보다 더 깊어짐(실패) → 다음 날 시가. 최대 60일.
- M2 엘더 임펄스: 초록 첫날(t−1일 초록 아님, t일 초록) → 매수. 빨강이 되면 다음 날 시가 청산.
  공매도 쌍: 빨강 첫날 → 매도, 초록이 되면 다음 날 시가 환매(거래 단위만 집계).
- M3 제로 래그 MACD: 제로 래그 히스토그램이 0 위에 2일 연속(t−2일 ≤ 0 < t−1일, t일 > 0 — 잔신호 필터) → 매수.
  2일 연속 0 아래(t−1일 < 0, t일 < 0, t−2일 ≥ 0) → 다음 날 시가 청산.
체결 가정: cr_lib._gen과 같음 — 한국 상한가 99.5% 이상이면 매수 못 함, 자료 끝이면 마지막 종가.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "oscillator_rules/rsi_trend_range"))
import cr_lib as CR  # noqa: E402

K, R2, BU = CR.K, CR.R2, CR.BU
QUANT = CR.QUANT
RES = HERE / "results"
CH = HERE / "charts"
RES.mkdir(exist_ok=True)
CH.mkdir(exist_ok=True)

market = CR.market
uni = CR.uni
gen_trades = CR.gen_trades
short_returns = CR.short_returns
date_stats = CR.date_stats
key = CR.key
index_regime = CR.index_regime
_S = CR._S


# ---------------------------------------------------------------- 지표
def ema(df, n):
    out = df.ewm(span=n, adjust=False, min_periods=n).mean()
    return out


def zlema(df, n):
    e1 = ema(df, n)
    e2 = e1.ewm(span=n, adjust=False, min_periods=n).mean()
    return 2 * e1 - e2


def macd(C, fast=12, slow=26, sig=9, zero=False):
    f = zlema if zero else ema
    m = f(C, fast) - f(C, slow)
    s = f(m, sig)
    return m, s, m - s


def ind(mk, fast=12, slow=26, sig=9, ema_n=13):
    I = BU.ind(mk)          # C,O,H,L(ffill), ma(20), sd, vw, eng, mom63
    C = I["C"]
    ok = mk["C"].ffill().notna()
    m, s, h = macd(C, fast, slow, sig)
    zm, zs, zh = macd(C, fast, slow, sig, zero=True)
    e13 = ema(C, ema_n)
    ma200 = C.rolling(200, min_periods=200).mean()
    green = (e13 > e13.shift(1)) & (h > h.shift(1))
    red = (e13 < e13.shift(1)) & (h < h.shift(1))
    I.update(macd=m.where(ok), sig=s.where(ok), hist=h.where(ok), zmacd=zm.where(ok), zsig=zs.where(ok), zhist=zh.where(ok),
             e13=e13, green=green, red=red, ma200=ma200,
             up=(C > ma200) & (ma200 > ma200.shift(20)))
    return I


def impulse(I):
    """1 초록, −1 빨강, 0 파랑"""
    return I["green"].astype(int) - I["red"].astype(int)


# ---------------------------------------------------------------- 신호
def _reg(sig, regime):
    if regime is not None:
        sig = sig & regime.reindex(sig.index).fillna(False).values[:, None]
    return sig


def setup_m0(mk, I, hist=None, regime=None, extra=None, maxhold=0, exit_kind="cross"):
    h = I["hist"] if hist is None else hist
    sig = (h.shift(1) <= 0) & (h > 0)
    if extra is not None:
        sig &= extra
    sig = _reg(sig, regime)
    ex = h < 0
    return _S(uni(mk, sig), exit=ex, maxhold=maxhold, prio=I["mom63"])


def setup_m1(mk, I, look=10, regime=None, extra=None, maxhold=60, exit_kind="peak", hist=None):
    """exit_kind: 'peak' 양수 히스토그램이 줄기 시작 / 'cross' 히스토그램 0 하향(일반 교차 청산)"""
    h = I["hist"] if hist is None else hist
    h1 = h.shift(1)
    trough = (h1 < 0) & (h1 <= h1.rolling(look, min_periods=look).min()) & (h > h1)
    if extra is not None:
        trough &= extra
    sig = _reg(trough, regime)
    # 실패: 골(진입 신호 전날 값)보다 더 깊어짐 — 신호일 기준 골 값을 앞으로 채워 비교
    floor = h1.where(trough).ffill()
    fail = h < floor
    if exit_kind == "peak":
        ex = ((h > 0) & (h < h1)) | fail
    else:
        ex = (h < 0) & (h1 >= 0) | fail
    return _S(uni(mk, sig), exit=ex, maxhold=maxhold, prio=-I["mom63"])


def setup_m2(mk, I, regime=None, extra=None, exit_kind="red", maxhold=0):
    G, Rd = I["green"], I["red"]
    sig = G & ~G.shift(1, fill_value=False)
    if extra is not None:
        sig &= extra
    sig = _reg(sig, regime)
    ex = Rd if exit_kind == "red" else ~G
    return _S(uni(mk, sig), exit=ex, maxhold=maxhold, prio=I["mom63"])


def setup_m2_short(mk, I, maxhold=0):
    G, Rd = I["green"], I["red"]
    sig = Rd & ~Rd.shift(1, fill_value=False)
    return _S(uni(mk, sig), exit=G, maxhold=maxhold, prio=-I["mom63"])


def setup_m3(mk, I, confirm=2, regime=None, extra=None, maxhold=0, hist=None):
    h = I["zhist"] if hist is None else hist
    if confirm == 2:
        sig = (h.shift(2) <= 0) & (h.shift(1) > 0) & (h > 0)
        ex = (h.shift(2) >= 0) & (h.shift(1) < 0) & (h < 0)
    else:
        sig = (h.shift(1) <= 0) & (h > 0)
        ex = h < 0
    if extra is not None:
        sig &= extra
    sig = _reg(sig, regime)
    return _S(uni(mk, sig), exit=ex, maxhold=maxhold, prio=I["mom63"])


def touch_queue(stage):
    """대기열 2-8 상태 칸의 '마지막 기록' 시각 갱신(규칙 8)"""
    import re
    from datetime import datetime
    q = STRAT.parent / "이틀_일괄실행_대기열.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-8 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")
