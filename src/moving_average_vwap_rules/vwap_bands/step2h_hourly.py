# -*- coding: utf-8 -*-
"""보완 2 (시봉): 일봉 보완 1에서 손실의 주원인이 '가까운 저점 손절'이었으므로 시봉에서도 같은 질문
1) H1 손절 없음(목표 VWAP, 최대 35봉) / H1d 하루 앵커 손절 없음 / H2 손절 없음
2) 같은 풀(봉 저가 ≤ 주 앵커 하단 밴드) 무작위 진입(씨앗 0·1·2) + 기본 청산 / + 손절 없음 청산
3) 3σ 밴드 / 지수 국면 / 오후(14시 봉 이후) 장악형만 — 장부 3장 시봉 재검증의 '오후 장악형'과 같은 질문
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vw_lib as M  # noqa: E402

K = M.K


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


H0 = _load("vw_step0h", HERE / "step0h_hourly.py")
p = H0.p


def go(mh, S, tag, cost, reg):
    tr = K.trade_returns(M.gen_trades(mh, S, start=None), cost)
    tr = H0.hstats(mh, tr, tag, cost, reg)
    if tr is not None:
        tr.to_pickle(M.RES / f"2h_trades_{M.key(tag)}.pkl")
    return tr


def main():
    mk_kr, mh, reg = H0.hourly_market()
    cost = mk_kr["cost"]
    I = M.base_ind(mh)
    Bw = M.avwap(I, "W", min_bars=5)
    Bd = M.avwap(I, "D", min_bars=3)
    SW = M.swing_vwap(I, 7)
    p("\n--- 1) 손절 없음 ---")
    S1 = M.setup_v1(mh, I, Bw, maxhold=35)
    go(mh, dict(S1, stop=None), "H1 손절 없음", cost, reg)
    go(mh, dict(M.setup_v1(mh, I, Bd, maxhold=35), stop=None), "H1d 손절 없음", cost, reg)
    go(mh, dict(M.setup_v2(mh, I, SW, maxhold=35), stop=None), "H2 손절 없음", cost, reg)
    H0.save("보완 2 시봉 손절", "2h")
    p("\n--- 2) 같은 풀 무작위 진입 ---")
    pool = M.uni(mh, (I["L"] <= Bw["lb"]) & Bw["lb"].notna() & (Bw["sd"] > 0))
    n_sig = float(S1["setup"].values.sum())
    n_pool = float(pool.values.sum())
    p(f"    풀 {n_pool:,.0f}봉, 신호 {n_sig:,.0f}건")
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        r = pd.DataFrame(rng.random(pool.shape) < n_sig / n_pool, index=pool.index, columns=pool.columns)
        go(mh, dict(S1, setup=pool & r), f"대조 풀 무작위 기본 청산 씨앗{seed}", cost, reg)
        go(mh, dict(S1, setup=pool & r, stop=None), f"대조 풀 무작위 손절 없음 씨앗{seed}", cost, reg)
        H0.save("보완 2 시봉 무작위", "2h")
    p("\n--- 3) 3σ·국면·오후 장악형 ---")
    go(mh, M.setup_v1(mh, I, M.avwap(I, "W", k=3.0, min_bars=5), maxhold=35), "H1 3σ", cost, reg)
    go(mh, M.setup_v1(mh, I, Bw, regime=reg, maxhold=35), "H1 국면", cost, reg)
    late = pd.DataFrame(np.repeat((mh["C"].index.hour >= 14)[:, None], mh["C"].shape[1], axis=1), index=mh["C"].index, columns=mh["C"].columns)
    go(mh, M.setup_v1(mh, I, Bw, extra=late, maxhold=35), "H1 오후 장악형", cost, reg)
    go(mh, dict(M.setup_v1(mh, I, Bw, extra=late, regime=reg, maxhold=35), stop=None), "H1 오후 장악형 국면 손절 없음", cost, reg)
    H0.save("보완 2 시봉 끝", "2h")


if __name__ == "__main__":
    main()
