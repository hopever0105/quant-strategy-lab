# -*- coding: utf-8 -*-
"""보완 1 (기본 결과를 보고 떠오른 보완점 전부)
1) t+1일 종가 진입: 장악형 양봉 다음 날 시가 갭 효과 분리(한국 진입일 하루 +0.07% vs 무작위 −0.06%로 기본은 오히려 플러스 — 확인).
2) 같은 거래로 비용 0·2배, 자리 순서 무작위·반대.
3) 캔들 조건 대조: 몸통 장악형 / 양봉이면 아무거나 / 캔들 조건 없음(그린라이트 + 횡보 + 20 EMA 위인 날 아무 날이나) → 장악형 타이밍이 정보를 더하는지.
4) 횡보 조건 대조: 횡보 없음(그린라이트 + 장악형) / 횡보 폭 2%·5% / 횡보 기간 5봉·20봉 — 한국은 자리20 투자 비중 15%로 신호가 적음.
5) 청산 대조: 20 EMA 이탈만 / 3연속 음봉만 / 20일 보유만(규칙 청산 없음).
6) '기준선' 근사: 20 EMA 대신 20일 거래량 가중 이동평균(VWMA)을 횡보·진입·청산 기준선으로.
7) 지수 200일선 위에서만 신규 진입.
8) 그린라이트 없음(장기 추세 조건 빼기).
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pb_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("pb_step0", HERE / "step0_base.py")
CR1 = _load("cr_step1", M.STRAT / "oscillator_rules/rsi_trend_range" / "step1_rev1.py")
CR1.M = M
OUT, QK = [], CR1.QK
BASE = "PB 영상 규칙"


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "1_rev1_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(QK).to_csv(M.RES / "1_rev1_quick.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "1_rev1_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def run(name, mk, S, tag, cost):
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    n0 = len(S0.OUT)
    S0.evaluate(name, mk, tr, tag, cost, "1")
    OUT.extend(S0.OUT[n0:])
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
        run(name, mk, dict(M.setup_pb(mk, I), ent_close=True), "PB 종가 진입", cost)
        p("\n--- 3) 캔들 조건 대조 ---")
        run(name, mk, M.setup_pb(mk, I, candle="body"), "PB 몸통 장악형", cost)
        run(name, mk, M.setup_pb(mk, I, candle="bull"), "PB 양봉 아무거나", cost)
        run(name, mk, M.setup_pb(mk, I, candle="none"), "PB 캔들 조건 없음", cost)
        save(f"보완 1 {name} 캔들")
        p("\n--- 4) 횡보 조건 대조 ---")
        run(name, mk, M.setup_pb(mk, I, need_consol=False), "PB 횡보 없음", cost)
        run(name, mk, M.setup_pb(mk, I, band=0.02), "PB 횡보 폭 2%", cost)
        run(name, mk, M.setup_pb(mk, I, band=0.05), "PB 횡보 폭 5%", cost)
        run(name, mk, M.setup_pb(mk, I, n=5), "PB 횡보 5봉", cost)
        run(name, mk, M.setup_pb(mk, I, n=20), "PB 횡보 20봉", cost)
        save(f"보완 1 {name} 횡보")
        p("\n--- 5) 청산 대조 ---")
        run(name, mk, M.setup_pb(mk, I, exit_kind="line"), "PB 청산 20 EMA 이탈만", cost)
        run(name, mk, M.setup_pb(mk, I, exit_kind="three"), "PB 청산 3연속 음봉만", cost)
        S = M.setup_pb(mk, I)
        run(name, mk, dict(S, exit=None, maxhold=20), "PB 20일 보유만", cost)
        save(f"보완 1 {name} 청산")
        p("\n--- 6) 기준선 근사(20일 VWMA) ---")
        run(name, mk, M.setup_pb(mk, I, base=I["vw"]), "PB 기준선 VWMA20", cost)
        p("\n--- 7) 국면 ---")
        run(name, mk, M.setup_pb(mk, I, regime=reg), "PB 국면", cost)
        p("\n--- 8) 그린라이트 없음 ---")
        run(name, mk, M.setup_pb(mk, I, need_green=False), "PB 그린라이트 없음", cost)
        save(f"보완 1 {name} 기준선·국면")
    save("보완 1 계산 끝")


if __name__ == "__main__":
    main()
