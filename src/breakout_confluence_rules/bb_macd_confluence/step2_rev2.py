# -*- coding: utf-8 -*-
"""보완 2 (보완 1 결과를 보고 떠오른 보완점 전부)
1) 요인 회귀(한국 시장·규모·12-1 모멘텀·1개월 반전 + 저변동 / 미국 Fama-French 5 + 모멘텀 + 1개월 반전 + 저변동)와 변동성 맞춘 무작위:
   기본·종가 진입·손절 없음·20일 보유만 — 남은 플러스(미국 20일 보유 5.7%)가 단기반전·시장 노출인지.
2) MACD 골든크로스 타이밍의 몫: 같은 청산 + '200 EMA 위 + 최근 10일 하단 터치' 종목일 안 무작위 진입(진입 수 맞춤, 씨앗 0·1·2) — 영상 청산·20일 보유 두 가지.
3) 하단 터치(눌림)의 몫: '200 EMA 위' 종목일 안 무작위 진입 + 20일 보유 — 눌림 매수가 상승 추세 종목 아무 날 보유보다 나은지(장부 4장 20번).
4) 결합(보완 1에서 좋았던 것 모으기, 모두 종가 진입 + 지수 국면 + 터치 창 5일): 손절 없음(1차·본전·영상 청산 유지) / 20일 보유 / 손절 6%.
5) 한국 비용 편도 0.15%(결합).
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tc_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("tc_step0", HERE / "step0_base.py")
CR2 = _load("cr_step2", M.STRAT / "oscillator_rules/rsi_trend_range" / "step2_rev2.py")
CR2.M = M
PB2 = _load("pb_step2", M.STRAT / "moving_average_vwap_rules/ma_range_engulfing" / "step2_rev2.py")
KF = CR2.KF
OUT = []
FAC, RV = CR2.FAC, CR2.RV
BASE = S0.BASE


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "2_rev2_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FAC).drop_duplicates().to_csv(M.RES / "2_rev2_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(RV).drop_duplicates().to_csv(M.RES / "2_rev2_randvol.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "2_rev2_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def facs(name, mk, tag, pre, f, cols, rv=True):
    n0 = len(CR2.OUT)
    CR2.facs(name, mk, tag, pre, f, cols)
    if rv:
        CR2.randvol(name, mk, tag, pre)
    OUT.extend(CR2.OUT[n0:])
    del CR2.OUT[n0:]


def run(name, mk, S, tag, cost, f=None, cols=None, rv=False):
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    n0 = len(S0.OUT)
    S0.evaluate(name, mk, tr, tag, cost, "2")
    OUT.extend(S0.OUT[n0:])
    if f is not None:
        facs(name, mk, tag, "2", f, cols, rv)
    return tr


def rnd_entry(name, mk, S, pool, tag, cost, seeds=(0, 1, 2)):
    n_sig = float(S["setup"].values.sum())
    n_pool = float(pool.values.sum())
    p(f"    [{tag}] 풀 종목일 {n_pool:,.0f}, 신호 {n_sig:,.0f} → 뽑는 확률 {n_sig / n_pool:.3%}")
    for seed in seeds:
        rng = np.random.default_rng(seed)
        r = pd.DataFrame(rng.random(pool.shape) < n_sig / n_pool, index=pool.index, columns=pool.columns)
        run(name, mk, dict(S, setup=pool & r), f"{tag} 씨앗{seed}", cost)


def main():
    del S0.ROWS[:]
    del S0.OUT[:]
    for name in ("KR", "US"):
        mk = M.market(name)
        cost = mk["cost"]
        I = M.ind(mk)
        reg = M.index_regime(mk)
        f, cols = KF.kr_factors(mk) if name == "KR" else KF.us_factors(mk)
        f["LVOL"] = PB2.lvol_factor(mk).reindex(f.index)
        cols = cols + ["LVOL"]
        f.to_pickle(M.RES / f"2_factors_{name}.pkl")
        p(f"\n===================== {name} =====================")
        p("\n--- 1) 요인 회귀·변동성 맞춘 무작위 ---")
        for tag, pre in ((BASE, "0"), ("CF 종가 진입", "1"), ("CF 손절 없음", "1"), ("CF 20일 보유만", "1")):
            facs(name, mk, tag, pre, f, cols)
            save(f"보완 2 {name} 요인")
        p("\n--- 2) MACD 골든크로스 타이밍의 몫: '200 EMA 위 + 10일 안 하단 터치' 안 무작위 진입 ---")
        pool = M.uni(mk, (I["C"] > I["e200"]) & M.touched(I))
        S = M.setup_cf(mk, I)
        rnd_entry(name, mk, S, pool, "대조 추세·터치 안 무작위 진입 영상 청산", cost)
        Sh = M.setup_cf(mk, I, stop_pct=0.0, be=False, tp=None, exit_kind=None, maxhold=20)
        rnd_entry(name, mk, Sh, pool, "대조 추세·터치 안 무작위 진입 20일 보유", cost)
        save(f"보완 2 {name} 무작위 진입")
        p("\n--- 3) 하단 터치의 몫: '200 EMA 위' 안 무작위 진입 + 20일 보유 ---")
        pool2 = M.uni(mk, I["C"] > I["e200"])
        rnd_entry(name, mk, Sh, pool2, "대조 200 EMA 위 무작위 진입 20일 보유", cost)
        save(f"보완 2 {name} 추세 대조")
        p("\n--- 4) 결합 ---")
        Sa = dict(M.setup_cf(mk, I, win=5, regime=reg, stop_pct=0.0, be=False), ent_close=True)
        run(name, mk, Sa, "결합 종가 국면 창5 손절 없음", cost, f, cols, rv=True)
        Sb = dict(M.setup_cf(mk, I, win=5, regime=reg, stop_pct=0.0, be=False, tp=None, exit_kind=None, maxhold=20), ent_close=True)
        run(name, mk, Sb, "결합 종가 국면 창5 20일 보유", cost, f, cols, rv=True)
        Sc = dict(M.setup_cf(mk, I, win=5, regime=reg, stop_pct=0.06), ent_close=True)
        run(name, mk, Sc, "결합 종가 국면 창5 손절 6%", cost, f, cols, rv=True)
        save(f"보완 2 {name} 결합")
        if name == "KR":
            p("\n--- 5) 비용 0.15% ---")
            for tag, SS in (("결합 종가 국면 창5 손절 없음", Sa), ("결합 종가 국면 창5 20일 보유", Sb), ("결합 종가 국면 창5 손절 6%", Sc)):
                run(name, mk, SS, tag + " 비용0.15", 0.0015)
            save(f"보완 2 {name} 비용 0.15")
    save("보완 2 계산 끝")


if __name__ == "__main__":
    main()
