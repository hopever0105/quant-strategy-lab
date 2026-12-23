# -*- coding: utf-8 -*-
"""보완 회차 공통 실행기: 설정 하나 = 시도 1회. 학습 구간(2017~2021) 지표만 돌려줌(검증은 마지막 step).
cfg 키: feats, target('rk5'|'rk'), every(리밸런싱 주 간격), buffer, filt(나쁜 공시 거름 열 목록 또는 None), seeds, prm
"""
import time

import numpy as np
import pandas as pd

import ds_lib as S

TR = ("2017-01-01", "2022-01-01")
_PRED = {}


def key(cfg):
    return (tuple(cfg["feats"]), cfg.get("target", "rk5"), tuple(cfg.get("seeds", (0,))), str(cfg.get("prm")))


def predict(df, cfg):
    k = key(cfg)
    if k not in _PRED:
        _PRED[k] = S.wf5(df, cfg["feats"], target=cfg.get("target", "rk5"), seeds=cfg.get("seeds", (0,)), prm=cfg.get("prm"))
    return _PRED[k]


def run(df, tag, cfg, seg=TR, cost_mult=1.0):
    t0 = time.time()
    pr = predict(df, cfg)
    if cfg.get("filt"):
        pr = S.apply_filter(pr, df, cfg["filt"])
    m, r = S.evaluate(pr, tag, q=cfg.get("q", 0.1), buffer=cfg.get("buffer"), every=cfg.get("every", 1), seg=seg,
                      cost_mult=cost_mult)
    tgt = "ret5" if cfg.get("target", "rk5") == "rk5" else "ret"
    prs = pr[(pr["d"] >= seg[0]) & (pr["d"] < seg[1]) & (pr["p"] > -1e8)]
    if cfg.get("every", 1) > 1:
        ds = sorted(pr["d"].unique())[::cfg["every"]]
        prs = prs[prs["d"].isin(ds)]
    ic = S.week_ic(prs, tgt)
    m["IC"], m["IC t"] = S.ic_stats(ic)
    m["초"] = round(time.time() - t0)
    return m, r, ic


def line(m):
    return (f"{m['설정']:34s} IC {m['IC']:.4f}(t {m['IC t']:.1f}) 연 {m['연수익(CAGR)']:+.1%} 샤프 {m['샤프']:.3f} "
            f"낙폭 {m['최대낙폭']:.0%} EW대비 {m['동일가중 대비 알파']:+.1%}(t {m['동일가중 대비 t']:.2f}) 회전 {m['연 회전율(편도)']:.1f}")
