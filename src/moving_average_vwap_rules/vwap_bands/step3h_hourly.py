# -*- coding: utf-8 -*-
"""보완 3 (시봉): 보완 2에서 유일하게 무작위 대비 플러스였던 '오후 장악형 + 국면 + 손절 없음'(+0.31%, t 2.42) 확인
1) 같은 풀(14시 이후 봉 + 지수 200일선 위 + 봉 저가 ≤ 주 앵커 하단 밴드) 안 무작위 진입 5개 + 같은 청산(손절 없음, 목표 VWAP, 최대 35봉)
2) 하루 앵커(세션 VWAP)로 같은 규칙 — 앵커를 바꿔도 남는지
3) 연도(2023-11~2024 / 2025~2026-10) 나눠 보기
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
        tr.to_pickle(M.RES / f"3h_trades_{M.key(tag)}.pkl")
    return tr


def main():
    mk_kr, mh, reg = H0.hourly_market()
    cost = mk_kr["cost"]
    I = M.base_ind(mh)
    Bw = M.avwap(I, "W", min_bars=5)
    Bd = M.avwap(I, "D", min_bars=3)
    late = pd.DataFrame(np.repeat((mh["C"].index.hour >= 14)[:, None], mh["C"].shape[1], axis=1), index=mh["C"].index, columns=mh["C"].columns)
    regm = pd.DataFrame(np.repeat(reg.values[:, None], mh["C"].shape[1], axis=1), index=mh["C"].index, columns=mh["C"].columns)
    S = dict(M.setup_v1(mh, I, Bw, extra=late, regime=reg, maxhold=35), stop=None)
    tr = go(mh, S, "H1 오후 장악형 국면 손절 없음", cost, reg)
    pool = M.uni(mh, late & regm & (I["L"] <= Bw["lb"]) & Bw["lb"].notna() & (Bw["sd"] > 0))
    n_sig = float(S["setup"].values.sum())
    n_pool = float(pool.values.sum())
    p(f"    풀 {n_pool:,.0f}봉, 신호 {n_sig:,.0f}건")
    for seed in range(5):
        rng = np.random.default_rng(seed)
        r = pd.DataFrame(rng.random(pool.shape) < n_sig / n_pool, index=pool.index, columns=pool.columns)
        go(mh, dict(S, setup=pool & r), f"대조 오후·국면·하단 풀 무작위 씨앗{seed}", cost, reg)
        H0.save("보완 3 시봉 무작위", "3h")
    go(mh, dict(M.setup_v1(mh, I, Bd, extra=late, regime=reg, maxhold=35), stop=None), "H1d 하루 앵커 오후 장악형 국면 손절 없음", cost, reg)
    if tr is not None:
        for a, b, nm in (("2023-11-01", "2024-12-31", "2023-11~2024"), ("2025-01-01", "2026-12-31", "2025~2026-10")):
            x = tr[(tr.date >= a) & (tr.date <= b)]
            m, t = K.mean_t(x.ret) if len(x) > 2 else (np.nan, np.nan)
            p(f"    [오후 장악형 국면 손절 없음 {nm}] 후보 {len(x):,}, 비용 뒤 거래당 {m:+.2%}(t {t:.2f})")
            H0.HR.append({"설정": f"H1 오후 장악형 국면 손절 없음 {nm}", "후보": len(x), "비용뒤": m, "비용전t": t})
    H0.save("보완 3 시봉 끝", "3h")


if __name__ == "__main__":
    main()
