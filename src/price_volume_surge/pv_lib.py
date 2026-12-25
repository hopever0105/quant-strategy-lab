# -*- coding: utf-8 -*-
"""주가와 거래량 동시상승 - 공용 모듈

데이터 (KRX 요청 없음)
- 한국 '전 종목': dual_momentum/setup.kr_ctx() (quant/ohlc_panel.load() 수정주가, 상장폐지 포함, 우선주·스팩 제외)에서
  유니버스 크기만 500 → 5,000(사실상 전부)으로 바꿈 — 월말 기준 60일 평균 거래대금 1억 원 이상인 보통주 전부, 다음 달 사용.
  시가·고가·저가·거래대금은 ohlc_panel.load()의 o·h·l·amt. 거래량 = 거래대금 ÷ 종가(수정주가 기준 주식 수 근사).
- 미국: 2-4~2-12와 같은 us_price 거래대금 상위 1,000·$5 이상(상장폐지 빠짐 → 생존편향). 거래량은 분할 보정 거래량.
  (미국 전 종목은 열 수가 커서 메모리 부담 — 상위 1,000으로 둠, 결과기록에 적음)
- 한국 시총 상위 500 유니버스(기존)도 같은 신호로 돌려 '전 종목 vs 대형' 비교에 씀.

지표 (t일 종가까지 아는 값만)
- 연속 상승 일수: 종가가 전날 종가보다 오른 날이 t일까지 며칠 연속인지.
- 거래량 배수: t일 거래량 ÷ 직전 20일(t−20~t−1) 평균 거래량.
- N일 수익: 종가(t) ÷ 종가(t−N) − 1.
기본 신호: t일까지 3일 연속 상승 + t일 거래량 배수 ≥ 3 → t+1일 시가 매수, 20거래일 보유 뒤 종가 청산(손절·익절 없음).
- 한국: 체결가가 상한가의 99.5% 이상이면 못 삼. 비용 편도 한국 0.25%·미국 0.10%.
- 포트폴리오: 자리 20(진입 때 자본의 1/20, 같은 날 후보가 많으면 거래량 배수 큰 순)과 후보 전체 동일가중.
거래 생성기·포트폴리오·평가는 breakout_confluence_rules/bb_macd_confluence/tc_lib(→ oscillator_rules/rsi_trend_range·bollinger_chart_rules/double_bollinger_rsi 엔진) 그대로.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "breakout_confluence_rules/bb_macd_confluence"))
import tc_lib as T  # noqa: E402

K, R2, BU, MS = T.K, T.R2, T.BU, T.MS
QUANT = T.QUANT
RES = HERE / "results"
CH = HERE / "charts"
WORK = HERE / "work"
for _d in (RES, CH, WORK):
    _d.mkdir(exist_ok=True)

gen_trades = T.gen_trades
date_stats = T.date_stats
key = T.key
index_regime = T.index_regime
uni = T.uni
_S = T._S
TOP_ALL_KR = 5000


def market(name, scope="all"):
    """scope: 'all' 한국 전 종목(거래대금 1억 이상) / 'top' 기존 유니버스(한국 시총 상위 500, 미국 거래대금 상위 1,000)"""
    if scope == "top" or name == "US":
        mk = BU.market(name)                  # 기존 유니버스 + O·H·L·lim·V
        mk["scope"] = "top"
        return mk
    fn = WORK / "mk_KR_all.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    sys.path.insert(0, str(STRAT / "dual_momentum"))
    import engine as E  # noqa: E402
    import setup as S  # noqa: E402
    ctx = S.kr_ctx()
    uni_ = E.universe(ctx["c"], ctx["amt"], ctx["rebal"], TOP_ALL_KR, lookback=252,
                      exclude=ctx["exclude"], extra=ctx["extra"], size=ctx.get("size"), min_adv=ctx.get("min_adv", 0.0))
    cols = sorted(set().union(*[set(u) for u in uni_.values()]))
    start = ctx["rebal"][0]
    idx = ctx["c"].index
    idx = idx[idx >= start - pd.Timedelta(days=400)]
    C = ctx["c"].loc[idx, cols].astype("float64")
    R = ctx["r"].loc[idx, cols].astype("float32")
    U = pd.DataFrame(False, index=idx, columns=cols)
    rb = list(ctx["rebal"]) + [idx[-1] + pd.Timedelta(days=1)]
    nU = []
    for a, b in zip(rb[:-1], rb[1:]):
        m = (idx > a) & (idx <= b)
        U.loc[m, list(uni_[a])] = True
        nU.append(len(uni_[a]))
    U = U.loc[idx > start]
    import ohlc_panel as OP
    d = OP.load(log=lambda *a: None)
    O = d["o"].reindex(index=idx, columns=cols).astype("float64")
    H = d["h"].reindex(index=idx, columns=cols).astype("float64")
    Lw = d["l"].reindex(index=idx, columns=cols).astype("float64")
    amt = d["amt"].reindex(index=idx, columns=cols).astype("float64")
    O = O.where(O > 0).fillna(C)
    H = H.where(H > 0).fillna(C)
    Lw = Lw.where(Lw > 0).fillna(C)
    H = np.maximum(H, np.maximum(O, C))
    Lw = np.minimum(Lw, np.minimum(O, C))
    V = (amt / C).where(amt > 0)
    lim = pd.Series(np.where(idx < "2015-06-15", 0.15, 0.30), index=idx)
    mk = dict(name="KR", scope="all", C=C, R=R, U=U, O=O.where(C.notna()), H=H.where(C.notna()), L=Lw.where(C.notna()), V=V, lim=lim,
              rf=ctx["rf_d"].reindex(idx).fillna(0.0), bench=ctx["bench"].reindex(idx).fillna(0.0), idx=ctx["idx"].reindex(idx).ffill(),
              cost=ctx["cost"], bench_name=ctx["bench_name"], n_breaks=len(ctx["breaks"]), n_uni_mean=float(np.mean(nU)),
              n_uni_min=int(np.min(nU)), n_uni_max=int(np.max(nU)), amt=amt)
    pd.to_pickle(mk, fn)
    return mk


def ind(mk):
    C = mk["C"].ffill()
    ok = mk["C"].notna()
    V = mk["V"].where(ok)
    up = (C > C.shift(1)) & ok
    # 연속 상승 일수
    A = up.values.astype(np.int16)
    run = np.zeros_like(A)
    for t in range(1, A.shape[0]):
        run[t] = (run[t - 1] + 1) * A[t]
    run[0] = A[0]
    streak = pd.DataFrame(run, index=C.index, columns=C.columns)
    vavg = V.shift(1).rolling(20, min_periods=15).mean()
    vr = V / vavg
    r1 = C / C.shift(1) - 1
    O = mk["O"].ffill()
    return dict(C=C, O=O, streak=streak, vr=vr, r1=r1, r3=C / C.shift(3) - 1, r5=C / C.shift(5) - 1, r20=C / C.shift(20) - 1,
                mom63=C / C.shift(63) - 1, ma200=C.rolling(200, min_periods=200).mean(), vol20=np.log(C).diff().rolling(20, min_periods=15).std(),
                vr5=V.rolling(5, min_periods=4).mean() / vavg.shift(4))


def setup_pv(mk, I, n_up=3, vmult=3.0, hold=20, need_up=True, need_vol=True, ret_min=None, extra=None, regime=None, prio="vr"):
    sig = pd.DataFrame(True, index=I["C"].index, columns=I["C"].columns)
    if need_up:
        sig &= I["streak"] >= n_up
    if ret_min is not None:
        sig &= I["r3"] >= ret_min
    if need_vol:
        sig &= I["vr"] >= vmult
    if extra is not None:
        sig &= extra
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    pr = I["vr"] if prio == "vr" else -I["vr"] if prio == "-vr" else I[prio]
    S = _S(uni(mk, sig), maxhold=hold, prio=pr)
    S["stop_pct"] = 0.0
    S["be"] = False
    return S


def touch_queue(stage):
    """실행 목록 2-13 상태 칸의 '마지막 기록' 시각 갱신(규칙 8)"""
    import re
    from datetime import datetime
    q = STRAT.parent / "run_queue.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-13 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/price_volume_surge |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")
