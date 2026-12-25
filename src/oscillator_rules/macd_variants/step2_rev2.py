# -*- coding: utf-8 -*-
"""보완 2 (보완 1 결과를 보고 떠오른 보완점 전부)
1) 요인 회귀(자리20·동일가중): 한국(시장·규모·12-1 모멘텀·1개월 반전), 미국(FF5 + 모멘텀 + 1개월 반전) — double_bollinger_rsi/step3_rev3 kr_factors·us_factors.
   대상: 기본 4개 + M0 24-52-18 + M1 청산 일반 교차.
2) 변동성 맞춘 무작위 대조(band_upgrade step1 random_vol): 같은 날·비슷한 변동성 종목과 비교.
3) 같은 청산 + 무작위 진입 대조: '느린 MACD 히스토그램이 양수인 종목에서 아무 날이나 진입 + 같은 청산'(진입 수 맞춤, 씨앗 0·1·2)
   → 느린 MACD가 좋아진 것이 교차 타이밍 때문인지, 양수 구간을 들고 있기 때문인지.
4) 더 느린 MACD(36-78-27, 48-104-36)와 '보유 규칙'으로 보기: 느린 MACD 히스토그램 > 0 동안 보유 vs 같은 틀의 '종가 > 200일선 동안 보유'(MACD 없이 단순 추세).
5) 좋은 설정 결합: M0 24-52-18 + 국면 + 종가 진입 / M1 청산 일반 교차 + 국면 + 종가 진입 / 일반 MACD 2일 확인 + 국면 + 종가 진입.
6) 한국 비용 편도 0.15% 민감도(결합 설정).
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import me_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("me_step0", HERE / "step0_base.py")
CR2 = _load("cr_step2", M.STRAT / "oscillator_rules/rsi_trend_range" / "step2_rev2.py")   # freg·facs·randvol, KF(kr/us_factors), BS1
CR2.M = M
KF = CR2.KF
OUT = []
FAC, RV = CR2.FAC, CR2.RV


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
    OUT.extend(CR2.OUT[n0:])
    for s in CR2.OUT[n0:]:
        print(s, flush=True)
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


def hist_of(I, mk, a, b, c):
    _, _, h = M.macd(I["C"], a, b, c)
    return h.where(mk["C"].ffill().notna())


def main():
    del S0.ROWS[:]
    del S0.OUT[:]
    for name in ("KR", "US"):
        mk = M.market(name)
        cost = mk["cost"]
        I = M.ind(mk)
        reg = M.index_regime(mk)
        f, cols = KF.kr_factors(mk) if name == "KR" else KF.us_factors(mk)
        f.to_pickle(M.RES / f"2_factors_{name}.pkl")
        p(f"\n===================== {name} =====================")
        p("\n--- 1)·2) 요인 회귀·변동성 맞춘 무작위 ---")
        for tag, pre in (("M0 일반 MACD 교차", "0"), ("M1 히스토그램 골", "0"), ("M2 엘더 임펄스", "0"), ("M3 제로 래그 MACD", "0"),
                         ("M0 MACD 24-52-18", "1"), ("M1 청산 일반 교차", "1")):
            facs(name, mk, tag, pre, f, cols)
            save(f"보완 2 {name} 요인")
        hs = hist_of(I, mk, 24, 52, 18)
        p("\n--- 3) 느린 MACD 양수 구간 안 무작위 진입 + 같은 청산 ---")
        S1 = M.setup_m0(mk, I, hist=hs)
        n_sig = float(S1["setup"].values.sum())
        pos = M.uni(mk, hs > 0)
        n_pos = float(pos.values.sum())
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            rnd = pd.DataFrame(rng.random(pos.shape) < n_sig / n_pos, index=pos.index, columns=pos.columns)
            run(name, mk, dict(S1, setup=pos & rnd), f"M0 24-52-18 대조 양수 구간 무작위 진입 씨앗{seed}", cost)
            save(f"보완 2 {name} 무작위 진입")
        p("\n--- 4) 더 느린 MACD, 보유 규칙 비교 ---")
        for a, b, c in ((36, 78, 27), (48, 104, 36)):
            run(name, mk, M.setup_m0(mk, I, hist=hist_of(I, mk, a, b, c)), f"M0 MACD {a}-{b}-{c}", cost, f, cols, rv=True)
            save(f"보완 2 {name} 느린 MACD")
        ma200 = I["ma200"]
        above = I["C"] > ma200
        S200 = M._S(M.uni(mk, above & ~above.shift(1, fill_value=False)), exit=~above, maxhold=0, prio=I["mom63"])
        run(name, mk, S200, "대조 200일선 돌파 보유", cost, f, cols, rv=True)
        save(f"보완 2 {name} 200일선")
        p("\n--- 5) 좋은 설정 결합 ---")
        Sa = dict(M.setup_m0(mk, I, hist=hs, regime=reg), ent_close=True)
        run(name, mk, Sa, "결합 M0 24-52-18 국면 종가", cost, f, cols, rv=True)
        Sb = dict(M.setup_m1(mk, I, exit_kind="cross", regime=reg), ent_close=True)
        run(name, mk, Sb, "결합 M1 교차청산 국면 종가", cost, f, cols, rv=True)
        Sc = dict(M.setup_m3(mk, I, hist=I["hist"], regime=reg), ent_close=True)
        run(name, mk, Sc, "결합 일반 MACD 2일확인 국면 종가", cost, f, cols, rv=True)
        save(f"보완 2 {name} 결합")
        if name == "KR":
            p("\n--- 6) 결합 설정 비용 0.15% ---")
            for tag, S in (("결합 M0 24-52-18 국면 종가", Sa), ("결합 M1 교차청산 국면 종가", Sb),
                           ("결합 일반 MACD 2일확인 국면 종가", Sc)):
                run(name, mk, S, tag + " 비용0.15", 0.0015)
            save(f"보완 2 {name} 비용 0.15")
    save("보완 2 계산 끝")


if __name__ == "__main__":
    main()
