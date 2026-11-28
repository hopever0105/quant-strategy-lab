# -*- coding: utf-8 -*-
"""최종 설정(체크리스트 21조각) 포트폴리오 일수익 데이터 검사: 상·하위 5일, 변동성 ÷ 지수 변동성, 현재 비중"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_lib as L
from v2_step14_r2 import tranche
A = L.load_all()
us = A["us"]
cnt = L.conditions(A["d"]).sum(axis=1)
s = tranche((cnt < 3).astype(float))
lines = []
for iname, k in (("S&P500", "spx"), ("나스닥100", "ndx")):
    r, pos, bh, rr = L.run(s, us[k], us["DFF"], "2007-01-01", "2026-12-31")
    srt = r.sort_values()
    lines.append(f"[{iname}] 전략 일수익 하위 5일: " + ", ".join(f"{d.date()} {v:.1%}(비중 {pos[d]:.0%})" for d, v in srt.head(5).items()))
    lines.append(f"[{iname}] 전략 일수익 상위 5일: " + ", ".join(f"{d.date()} {v:.1%}(비중 {pos[d]:.0%})" for d, v in srt.tail(5)[::-1].items()))
    lines.append(f"[{iname}] 변동성 전략 {r.std()*np.sqrt(252):.1%} / 지수 {bh.std()*np.sqrt(252):.1%} (배수 {r.std()/bh.std():.2f}), 지수 하루 ±10% 초과 {int((bh.abs()>0.10).sum())}일")
c = L.conditions(A["d"]).iloc[-1]
lines.append(f"마지막 날({cnt.index[-1].date()}) 조건: " + ", ".join(f"{k} {'참' if v else '거짓'}" for k, v in c.items()) + f" → 조건 수 {int(cnt.iloc[-1])}, 21조각 비중 {s.iloc[-1]:.0%}")
(HERE / "results" / "v2_16_final_check.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
