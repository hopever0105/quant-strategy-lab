# -*- coding: utf-8 -*-
"""매수·매도 거래량 근사 B (한국 60분봉, 2023-11-14 ~ 2026-10-22) — KRX 요청 없음, hourly_youtube/data_h.build() 캐시 사용

체결 단위 매수·매도 구분 자료가 없어서 시봉으로 근사한다.
- B1 시봉 틱 규칙: 각 시봉(09~14시 6봉 + 15:30 종가 봉)의 종가가 직전 봉 종가(첫 봉은 전날 마지막 봉)보다 오르면 그 봉 거래량을 매수,
  내리면 매도, 같으면 반반. 하루 매수 비율 = 매수 ÷ (매수 + 매도).
- B2 시봉 종가 위치: 각 시봉 거래량 × (봉 종가 − 봉 저가) ÷ (봉 고가 − 봉 저가)를 매수로 더함(고가 = 저가면 반반).
  15:30 종가 봉은 가격이 하나라 B2에서는 반반.
반환: dict(B1=날짜×종목 매수 비율, B2=같은 형태, check=검사 숫자)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
CACHE = QUANT / "cache" / "volume_basis_mvwap"
CACHE.mkdir(parents=True, exist_ok=True)


def build(refresh=False):
    fn = CACHE / "buy_ratio_hourly.pkl"
    if fn.exists() and not refresh:
        return pd.read_pickle(fn)
    sys.path.insert(0, str(STRAT / "hourly_youtube"))
    import data_h as DH
    H = DH.build()["H"].sort_values(["code", "t"]).reset_index(drop=True)
    prev = H.groupby("code").c.shift(1)
    dc = np.sign(H.c - prev)
    v = H.v.fillna(0).clip(lower=0)
    H["b1"] = np.where(dc > 0, v, np.where(dc < 0, 0.0, 0.5 * v))
    rng = (H.h - H.l)
    frac = ((H.c - H.l) / rng.where(rng > 0)).fillna(0.5).clip(0, 1)
    H["b2"] = v * frac
    H["vv"] = v
    g = H.groupby(["d", "code"]).agg(b1=("b1", "sum"), b2=("b2", "sum"), vv=("vv", "sum"), nb=("vv", "size"))
    g["r1"] = (g.b1 / g.vv).where(g.vv > 0)
    g["r2"] = (g.b2 / g.vv).where(g.vv > 0)
    B1 = g.r1.unstack("code")
    B2 = g.r2.unstack("code")
    h9 = H[H.t.dt.hour == 9]
    check = dict(종목일=int(len(g)), 종목=int(g.index.get_level_values(1).nunique()),
                 거래량0_종목일=float((g.vv <= 0).mean()), 봉수_중앙값=float(g.nb.median()),
                 B1평균=float(np.nanmean(B1.values)), B2평균=float(np.nanmean(B2.values)),
                 B1_B2_상관=float(pd.Series(B1.values.ravel()).corr(pd.Series(B2.values.ravel()))),
                 시봉09시_거래량0비율=float((h9.v.fillna(0) == 0).mean()))
    out = dict(B1=B1, B2=B2, check=check)
    pd.to_pickle(out, fn)
    return out


if __name__ == "__main__":
    o = build(refresh=True)
    print(o["check"])
