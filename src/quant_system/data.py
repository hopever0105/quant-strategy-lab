# -*- coding: utf-8 -*-
"""데이터 읽기.

1) laptop  : 노트북의 quant/ohlc_panel.py load() (상장폐지 포함 수정주가 패널, 단절 보정·급등 검사 포함)
             + MySQL 시가총액(krx_stock_daily > kor_ohlcv_raw > kor_price_delisted, 이미 쌓인 값만, KRX 요청 없음)
2) synthetic : 엔진 시험용 가짜 데이터(효과를 일부러 심어 두고 엔진이 찾는지, 미래정보가 새는지 확인)

반환: Panel(c, h, l, amt, mcap) — 모두 날짜 × 종목코드 넓은 표. mcap 은 일부 날짜만 있어도 됨.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config as C


@dataclass
class Panel:
    c: pd.DataFrame
    h: pd.DataFrame
    l: pd.DataFrame
    amt: pd.DataFrame
    mcap: pd.DataFrame
    source: str = ""

    def check(self):
        """기본 점검: 날짜 정렬, 같은 모양, 음수 가격 없음, 하루 ±60% 넘는 움직임 개수(가격제한폭 30%라 거의 없어야 함)."""
        for k in ("h", "l", "amt"):
            assert getattr(self, k).shape == self.c.shape, k
        assert self.c.index.is_monotonic_increasing
        v = self.c.to_numpy(dtype=float)
        assert not (v[~np.isnan(v)] <= 0).any(), "0 이하 가격"
        r = self.c.ffill().pct_change(fill_method=None)
        big = int((r.abs() > 0.6).sum().sum())
        return {"날짜": len(self.c), "종목": self.c.shape[1], "시작": self.c.index[0].date(),
                "끝": self.c.index[-1].date(), "하루 ±60% 초과": big}


# ---------------------------------------------------------------- laptop
def _wide(d, key):
    if hasattr(d, "keys") and key in d.keys():
        return d[key]
    raise KeyError(key)


def load_laptop(quant_home: Path | None = None, start: str = C.START) -> Panel:
    q = Path(quant_home or C.QUANT_HOME)
    sys.path.insert(0, str(q))
    import ohlc_panel  # noqa: E402  (노트북에만 있음)

    d = ohlc_panel.load(log=lambda *a, **k: None)
    if isinstance(d, pd.DataFrame) and {"d", "code", "c"} <= set(d.columns):   # 긴 표로 오면 넓게
        d = {k: d.pivot(index="d", columns="code", values=k) for k in ("c", "h", "l", "amt") if k in d.columns}
    c = _wide(d, "c").loc[start:]
    h = _wide(d, "h").reindex_like(c)
    l = _wide(d, "l").reindex_like(c)
    amt = _wide(d, "amt").reindex_like(c)
    c.index = pd.DatetimeIndex(c.index)
    for x in (h, l, amt):
        x.index = c.index
    reb = rebalance_dates(c.index)
    mcap = load_mcap_mysql(q, reb, list(c.columns))
    return Panel(c, h, l, amt, mcap, source="laptop")


def _connect(q: Path):
    import pymysql
    env = dict(l.split("=", 1) for l in (q / ".env").read_text(encoding="utf-8").splitlines()
               if "=" in l and not l.startswith("#"))
    return pymysql.connect(host=env["DB_HOST"], user=env["DB_USER"], password=env["DB_PASSWORD"],
                           database=env["DB_NAME"], charset="utf8mb4")


def load_mcap_mysql(q: Path, dates, codes) -> pd.DataFrame:
    """리밸런싱 날짜의 시가총액(원). 캐시: 05_운용시스템/cache/mcap.pkl"""
    cache = C.SYSTEM_HOME / "cache" / "mcap.pkl"
    cache.parent.mkdir(exist_ok=True)
    dates = pd.DatetimeIndex(dates)
    if cache.exists():
        m = pd.read_pickle(cache)
        if dates.isin(m.index).all():
            return m.reindex(index=dates, columns=codes)
    con = _connect(q)
    parts = []
    for fmt in ("%Y-%m-%d", "%Y%m%d"):           # krx_stock_daily 날짜 형식이 둘 중 하나
        ds = [x.strftime(fmt) for x in dates]
        for i in range(0, len(ds), 40):
            ch = ds[i:i + 40]
            ph = ",".join(["%s"] * len(ch))
            try:
                a = pd.read_sql(f"SELECT BAS_DD d, ISU_CD code, MKTCAP v FROM krx_stock_daily WHERE BAS_DD IN ({ph})", con, params=ch)
                a["p"] = 1
                parts.append(a)
            except Exception as e:  # 테이블이 없거나 형식이 다르면 다음 출처로
                print("krx_stock_daily 건너뜀:", e)
                break
            if fmt == "%Y-%m-%d":
                b = pd.read_sql(f"SELECT 날짜 d, 종목코드 code, 시가총액 v FROM kor_ohlcv_raw WHERE 날짜 IN ({ph})", con, params=ch)
                b["p"] = 2
                c = pd.read_sql(f"SELECT 날짜 d, 종목코드 code, 시가총액 v FROM kor_price_delisted WHERE 날짜 IN ({ph})", con, params=ch)
                c["p"] = 3
                parts += [b, c]
    con.close()
    L = pd.concat(parts, ignore_index=True)
    L["d"] = pd.to_datetime(L["d"].astype(str), errors="coerce")
    L["v"] = pd.to_numeric(L["v"], errors="coerce")
    L = L.dropna(subset=["d"])
    L = L[L["v"] > 0].sort_values("p").drop_duplicates(["d", "code"])
    m = L.pivot(index="d", columns="code", values="v").reindex(dates)
    pd.to_pickle(m, cache)
    return m.reindex(columns=codes)


# ---------------------------------------------------------------- 공통 날짜
def rebalance_dates(idx: pd.DatetimeIndex, hold_weeks: int = C.HOLD_WEEKS) -> pd.DatetimeIndex:
    """매주 마지막 거래일 중 hold_weeks 마다 하나. 시장 전체가 쉰 주는 자동으로 빠진다."""
    s = pd.Series(idx, index=idx)
    wk = s.groupby(idx.to_period("W-FRI")).last()
    return pd.DatetimeIndex(wk.values[::hold_weeks])


# ---------------------------------------------------------------- synthetic
def make_synthetic(n=500, start="2003-01-01", end="2026-11-30", seed=0,
                   vol_effect=-0.04, turn_effect=-0.03, ma_effect=0.0, delist_rate=0.015, holidays=True) -> Panel:
    """가짜 시장. 효과(연율)를 심는다:
    vol_effect  : 변동성이 높은 종목일수록 연 기대수익이 낮아지는 정도(표준화 1단위당)
    turn_effect : 회전율이 높은 종목일수록 낮아지는 정도
    효과를 0으로 두면 어떤 신호도 유니버스 동일가중을 꾸준히 이기면 안 된다(미래정보 검사용).
    상장폐지(마지막 가격 이후 NaN)와 신규 상장(앞쪽 NaN), 시장 전체 휴장 주를 넣는다."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    if holidays:   # 추석 같은 연휴: 매년 9월 셋째 주 3일을 전 종목 휴장
        hol = [d for d in idx if d.month == 9 and 15 <= d.day <= 17]
        idx = idx.drop(hol)
    T = len(idx)
    sig = np.clip(rng.lognormal(np.log(0.38), 0.30, n), 0.15, 0.85)   # 종목별 연 변동성
    turn = rng.lognormal(np.log(0.004), 0.7, n)                # 종목별 하루 회전율(거래대금/시총)
    zs = (np.log(sig) - np.log(sig).mean()) / np.log(sig).std()
    zt = (np.log(turn) - np.log(turn).mean()) / np.log(turn).std()
    mu = 0.07 + vol_effect * zs + turn_effect * zt              # 연 기대수익
    beta = rng.normal(1.0, 0.25, n)
    mkt = rng.standard_t(5, T) * 0.012 / np.sqrt(5 / 3) + 0.0002
    idio_sd = np.sqrt(np.maximum(sig ** 2 / 252 - (beta * 0.012) ** 2, (0.005) ** 2))
    eps = rng.standard_t(4, (T, n)) / np.sqrt(2) * idio_sd
    r = mkt[:, None] * beta + eps + mu / 252          # 단순수익률 평균이 mu (효과 0이면 종목 간 같음)
    r = np.clip(r, -0.3, 0.3)                                   # 가격제한폭
    price = 10000 * np.exp(np.cumsum(np.log1p(r), axis=0))
    # 신규 상장·상장폐지
    born = np.where(rng.random(n) < 0.35, rng.integers(0, T // 2, n), 0)
    dies = np.full(n, T)
    for j in range(n):
        if rng.random() < delist_rate * (T / 252) / 3:
            dies[j] = rng.integers(born[j] + 300, T) if born[j] + 300 < T else T
            if dies[j] < T:   # 망하기 전 60일 동안 −80% 쪽으로 미끄러짐
                a = max(born[j], dies[j] - 60)
                price[a:dies[j], j] *= np.linspace(1, 0.2, dies[j] - a)
    shares = rng.lognormal(np.log(2e7), 1.0, n)
    mask = (np.arange(T)[:, None] >= born[None, :]) & (np.arange(T)[:, None] < dies[None, :])
    c = pd.DataFrame(np.where(mask, price, np.nan), index=idx, columns=[f"S{j:04d}" for j in range(n)])
    noise = np.exp(rng.normal(0, 0.15, (T, n)))
    h = c * (1 + np.abs(rng.normal(0, 0.01, (T, n))))
    l = c * (1 - np.abs(rng.normal(0, 0.01, (T, n))))
    mc = c * shares
    amt = mc * turn * rng.lognormal(0, 0.5, (T, n)) * noise
    reb = rebalance_dates(c.index)
    mcap = mc.reindex(reb)
    return Panel(c, h, l, amt, mcap, source=f"synthetic(seed={seed}, vol={vol_effect}, turn={turn_effect})")
