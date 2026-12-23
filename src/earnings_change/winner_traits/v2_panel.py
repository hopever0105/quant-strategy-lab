# -*- coding: utf-8 -*-
"""
기존 features.py 의 '연초 특징 패널'을 같은 정의로 다시 만들되 가격만 quant/ohlc_panel.load() 로 읽음(규칙: 국내 일봉은 load() 로만).
기존 features.py 는 ohlc_clean.pkl 을 직접 읽었음(11-13, 보정 2차 전). 결과는 work/panel.pkl (기존 results/panel.pkl 은 그대로 둠).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_lib as V  # noqa: E402,F401  (경로 설정)
import features as Fm  # noqa: E402
import ohlc_panel  # noqa: E402


def load_prices_v2():
    o = ohlc_panel.load(log=lambda *a: None)
    c, amt = o["c"].astype("float64"), o["amt"].astype("float64")
    c = c.where(c > 0)
    print(f"ohlc_panel.load(): 수정주가 보정 {len(o['breaks']):,}건, {c.shape}", flush=True)
    return c, amt


Fm.load_prices = load_prices_v2
Fm.OUT = V.WORK
if __name__ == "__main__":
    Fm.main()
