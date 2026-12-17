# -*- coding: utf-8 -*-
"""기본·보완 1: 기록기를 1-20 의 panel.pkl(독립 구현)과 대조. 신호·금액·수익이 같은지."""
import numpy as np, pandas as pd
from lib_ref import ref_signal
df = pd.read_pickle("results/build_full.pkl")
ref = ref_signal()
m = df.merge(ref, on=["date", "code"], suffixes=("", "_ref"), how="inner")
print(f"겹치는 행 {len(m)} (기록기 {len(df)}행·1-20 패널 {len(ref)}행), 기간 {m.date.min().date()}~{m.date.max().date()}")
print(f"확률 백분위 최대 차이 {np.abs(m.pct - m.pct_ref).max():.2e}, 평균 {np.abs(m.pct - m.pct_ref).mean():.2e}")
print(f"신호 불일치 {int((m.signal != m.signal_ref).sum())}건 / 신호 일 {int(m.signal.sum())} vs {int(m.signal_ref.sum())}")
print(f"금액 최대 차이 {np.abs(m.weight - m.weight_ref).max():.2e}")
print(f"비용 0.10% 일별 수익 최대 차이 {np.abs(m.net_10bp - m.net_ref).max():.2e}")
mm = m[m.signal != m.signal_ref]
print(mm[["date", "code", "pct", "pct_ref", "vol20", "vol_thr", "vol_hi", "signal", "signal_ref"]].head(15).to_string())
m.to_pickle("results/replay_merge.pkl")
only = df[~df.set_index(["date", "code"]).index.isin(ref.set_index(["date", "code"]).index)]
print("기록기에만 있는 행:", len(only), only.date.min(), only.date.max())
