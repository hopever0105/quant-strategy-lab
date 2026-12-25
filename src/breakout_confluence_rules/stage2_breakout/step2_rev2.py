# -*- coding: utf-8 -*-
"""보완 2 (보완 1 결과를 보고 떠오른 보완점 전부)
1) 요인 회귀(한국 시장·규모·12-1 모멘텀·1개월 반전 + 저변동 / 미국 Fama-French 5 + 모멘텀 + 1개월 반전 + 저변동)와 변동성 맞춘 무작위:
   기본·종가 진입·추세 템플릿 국면·60일 보유만·RSI 70.
2) 돌파 타이밍의 몫: 같은 손절·익절·청산 + '종가 > EMA50·RSI ≥ 60' 종목일 안 무작위 진입(진입 수 맞춤, 씨앗 0·1·2).
3) 추세 템플릿의 몫: '추세 템플릿 + 지수 국면 + 종가 > EMA50·RSI ≥ 60' 안 무작위 진입 / '추세 템플릿 + 국면'만(RSI 없음) 안 무작위 진입
   → 보완 1의 템플릿 효과가 돌파 타이밍인지 종목 선별인지.
4) 결합(보완 1에서 좋았던 것 모으기): 추세 템플릿 + 국면 + 종가 진입 / + 손절·익절 없이 50 EMA 이탈만 / + RSI 70 / + 60일 보유.
5) 한국 비용 편도 0.15%(결합).
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ms_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("ms_step0", HERE / "step0_base.py")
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
    pd.DataFrame(FAC).to_csv(M.RES / "2_rev2_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(RV).to_csv(M.RES / "2_rev2_randvol.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "2_rev2_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def _fwd(n0):
    for s in CR2.OUT[n0:]:
        print(s, flush=True)
    OUT.extend(CR2.OUT[n0:])
    del CR2.OUT[n0:]


def facs(name, mk, tag, pre, f, cols, rv=True):
    n0 = len(CR2.OUT)
    CR2.facs(name, mk, tag, pre, f, cols)
    if rv:
        CR2.randvol(name, mk, tag, pre)
    _fwd(n0)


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
        regm = pd.DataFrame(np.repeat(reg.reindex(I["C"].index).fillna(False).values[:, None], I["C"].shape[1], axis=1),
                            index=I["C"].index, columns=I["C"].columns)
        f, cols = KF.kr_factors(mk) if name == "KR" else KF.us_factors(mk)
        f["LVOL"] = PB2.lvol_factor(mk).reindex(f.index)
        cols = cols + ["LVOL"]
        f.to_pickle(M.RES / f"2_factors_{name}.pkl")
        p(f"\n===================== {name} =====================")
        p(f"저변동 요인(LVOL) 연평균 {f['LVOL'].mean() * 252:+.1%}, 변동성 {f['LVOL'].std() * np.sqrt(252):.1%}, 표본 {f['LVOL'].notna().sum():,}일")
        p("\n--- 1) 요인 회귀·변동성 맞춘 무작위 ---")
        for tag, pre in ((BASE, "0"), ("MV 종가 진입", "1"), ("MV 추세 템플릿 국면", "1"), ("MV 60일 보유만", "1"), ("MV RSI 70", "1")):
            facs(name, mk, tag, pre, f, cols)
            save(f"보완 2 {name} 요인")
        p("\n--- 2) 돌파 타이밍의 몫: 'EMA50 위·RSI ≥ 60' 안 무작위 진입 ---")
        S = M.setup_mv(mk, I)
        pool = M.uni(mk, (I["C"] > I["e50"]) & (I["rsi"] >= 60))
        rnd_entry(name, mk, S, pool, "대조 EMA50·RSI60 안 무작위 진입", cost)
        save(f"보완 2 {name} 무작위 진입")
        p("\n--- 3) 추세 템플릿의 몫 ---")
        St = M.setup_mv(mk, I, tt=True, regime=reg)
        poolt = M.uni(mk, I["tt"] & regm & (I["C"] > I["e50"]) & (I["rsi"] >= 60))
        rnd_entry(name, mk, St, poolt, "대조 템플릿 국면 RSI60 안 무작위 진입", cost)
        poolt2 = M.uni(mk, I["tt"] & regm)
        rnd_entry(name, mk, St, poolt2, "대조 템플릿 국면 안 무작위 진입", cost)
        save(f"보완 2 {name} 템플릿 대조")
        p("\n--- 4) 결합 ---")
        Sa = dict(M.setup_mv(mk, I, tt=True, regime=reg), ent_close=True)
        run(name, mk, Sa, "결합 템플릿 국면 종가", cost, f, cols, rv=True)
        Sb = dict(M.setup_mv(mk, I, tt=True, regime=reg, stop=None, tpR=np.nan), ent_close=True)
        run(name, mk, Sb, "결합 템플릿 국면 종가 50EMA만", cost, f, cols, rv=True)
        Sc = dict(M.setup_mv(mk, I, tt=True, regime=reg, rsi_min=70.0), ent_close=True)
        run(name, mk, Sc, "결합 템플릿 국면 종가 RSI70", cost, f, cols, rv=True)
        Sd = dict(M.setup_mv(mk, I, tt=True, regime=reg, stop=None, tpR=np.nan, exit_kind=None, maxhold=60), ent_close=True)
        run(name, mk, Sd, "결합 템플릿 국면 종가 60일 보유", cost, f, cols, rv=True)
        save(f"보완 2 {name} 결합")
        if name == "KR":
            p("\n--- 5) 비용 0.15% ---")
            for tag, SS in (("결합 템플릿 국면 종가", Sa), ("결합 템플릿 국면 종가 50EMA만", Sb),
                            ("결합 템플릿 국면 종가 60일 보유", Sd)):
                run(name, mk, SS, tag + " 비용0.15", 0.0015)
            save(f"보완 2 {name} 비용 0.15")
    save("보완 2 계산 끝")


if __name__ == "__main__":
    main()
