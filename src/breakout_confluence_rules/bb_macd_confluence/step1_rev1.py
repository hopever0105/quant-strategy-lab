# -*- coding: utf-8 -*-
"""보완 1 (기본 결과를 보고 떠오른 보완점 전부)
1) t+1일 종가 진입: 한국 진입일 하루 −0.18% vs 무작위 −0.04% — 골든크로스 다음 날 시가 되밀림 분리.
2) 같은 거래로 비용 0·2배, 자리 순서 무작위·반대.
3) 손절 대조: −2% 손절이 1차 전 손절 77%·62%(한국 당일 손절 45%) → −4%·−6%·손절 없음·볼린저 하단(신호일) 손절.
4) 1차 매도·본전 대조: 1차 없음 / 본전 손절 없음 / 1차를 상단 밴드로 — 골든크로스 날 이미 종가가 중심선 위라 1차가 거의 없어짐.
5) 진입 조건 대조: MACD 골든크로스 없음(200 EMA 위 + 하단 터치 다음 날 아무 때나 = 하단 터치 당일 종가) / 하단 터치 없음(200 EMA 위 + 골든크로스) /
   200 EMA 없음 / 터치 창 5·20일 / 종가 이탈 후 회복 / 골든크로스를 MACD 0선 아래에서만.
6) 청산 대조: 히스토그램 < 0만 / 종가 < 중심선만 / 손절·익절·청산 없이 10일·20일 보유.
7) 지수 200일선 위에서만 신규 진입.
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
CR1 = _load("cr_step1", M.STRAT / "oscillator_rules/rsi_trend_range" / "step1_rev1.py")
CR1.M = M
OUT, QK = [], CR1.QK
BASE = S0.BASE


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "1_rev1_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(QK).to_csv(M.RES / "1_rev1_quick.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "1_rev1_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def comp(tr):
    if not len(tr):
        return ""
    stp = ((tr.p_exit <= tr.stop * 1.0001) & (tr.t_part < 0)).mean()
    return f"    청산 구성: 1차 {(tr.t_part >= 0).mean():.0%}, 1차 전 손절 {stp:.0%}, 당일 손절 {(tr.t_exit == tr.t).mean():.0%}, 보유 {tr.hold.mean():.1f}일"


def run(name, mk, S, tag, cost):
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    n0 = len(S0.OUT)
    S0.evaluate(name, mk, tr, tag, cost, "1")
    OUT.extend(S0.OUT[n0:])
    p(comp(tr))
    return tr


def main():
    del S0.ROWS[:]
    del S0.OUT[:]
    for name in ("KR", "US"):
        mk = M.market(name)
        cost = mk["cost"]
        I = M.ind(mk)
        reg = M.index_regime(mk)
        p(f"\n===================== {name} =====================")
        p("\n--- 2) 비용 0·2배, 자리 순서 ---")
        tr = pd.read_pickle(M.RES / f"0_trades_{name}_{M.key(BASE)}.pkl")
        n0 = len(CR1.OUT)
        CR1.quick(name, mk, tr, BASE, cost)
        OUT.extend(CR1.OUT[n0:])
        save(f"보완 1 {name} 비용")
        p("\n--- 1) 종가 진입 ---")
        run(name, mk, dict(M.setup_cf(mk, I), ent_close=True), "CF 종가 진입", cost)
        p("\n--- 3) 손절 ---")
        run(name, mk, M.setup_cf(mk, I, stop_pct=0.04), "CF 손절 4%", cost)
        run(name, mk, M.setup_cf(mk, I, stop_pct=0.06), "CF 손절 6%", cost)
        run(name, mk, M.setup_cf(mk, I, stop_pct=0.0, be=False), "CF 손절 없음", cost)
        run(name, mk, dict(M.setup_cf(mk, I, stop_pct=0.0), stop=I["lb"]), "CF 손절 볼린저 하단", cost)
        save(f"보완 1 {name} 손절")
        p("\n--- 4) 1차·본전 ---")
        run(name, mk, M.setup_cf(mk, I, tp=None), "CF 1차 없음", cost)
        run(name, mk, M.setup_cf(mk, I, be=False), "CF 본전 손절 없음", cost)
        run(name, mk, M.setup_cf(mk, I, tp="ub"), "CF 1차 상단 밴드", cost)
        save(f"보완 1 {name} 1차 본전")
        p("\n--- 5) 진입 조건 ---")
        run(name, mk, M.setup_cf(mk, I, cross="none", win=1), "CF 골든크로스 없음(하단 터치 당일)", cost)
        run(name, mk, M.setup_cf(mk, I, need_bb=False), "CF 하단 터치 없음", cost)
        run(name, mk, M.setup_cf(mk, I, need_trend=False), "CF 200 EMA 없음", cost)
        run(name, mk, M.setup_cf(mk, I, win=5), "CF 터치 창 5일", cost)
        run(name, mk, M.setup_cf(mk, I, win=20), "CF 터치 창 20일", cost)
        run(name, mk, M.setup_cf(mk, I, touch="close"), "CF 종가 이탈 후 회복", cost)
        run(name, mk, M.setup_cf(mk, I, cross="hist_neg"), "CF 0선 아래 골든크로스", cost)
        save(f"보완 1 {name} 진입 조건")
        p("\n--- 6) 청산 ---")
        run(name, mk, M.setup_cf(mk, I, exit_kind="hist"), "CF 청산 히스토그램만", cost)
        run(name, mk, M.setup_cf(mk, I, exit_kind="mid"), "CF 청산 중심선만", cost)
        run(name, mk, M.setup_cf(mk, I, stop_pct=0.0, be=False, tp=None, exit_kind=None, maxhold=10), "CF 10일 보유만", cost)
        run(name, mk, M.setup_cf(mk, I, stop_pct=0.0, be=False, tp=None, exit_kind=None, maxhold=20), "CF 20일 보유만", cost)
        save(f"보완 1 {name} 청산")
        p("\n--- 7) 국면 ---")
        run(name, mk, M.setup_cf(mk, I, regime=reg), "CF 국면", cost)
        save(f"보완 1 {name} 국면")
    save("보완 1 계산 끝")


if __name__ == "__main__":
    main()
