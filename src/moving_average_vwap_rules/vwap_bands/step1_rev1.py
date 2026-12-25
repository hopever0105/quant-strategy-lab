# -*- coding: utf-8 -*-
"""보완 1 (기본 결과를 보고 떠오른 보완점 전부)
1) t+1일 종가 진입(장악형 다음 날 시가 갭 분리).
2) 비용 0·2배, 자리 순서 무작위·반대(rsi_trend_range step1 quick).
3) 캔들 대조: 양봉 아무거나 / 캔들 조건 없음(하단 밴드 닿은 날 아무 날이나) → 장악형 타이밍이 정보를 더하는지.
4) 앵커 대조: 주·분기·연 앵커, 이동 20·60일 VWAP, 스윙 앵커(k=10) 하단 밴드 → 영상의 '시작점' 문제.
5) 거래량 대조: 같은 달 앵커에서 거래량 가중 없이(단순 평균·표준편차) → 장부 4장 21번.
6) 밴드 배수 1.5·2.5·3 → 기본 달 앵커는 저가가 하단에 닿는 날이 21.6%(정규분포라면 2.3%)로 너무 흔함.
7) 앵커 시작 뒤 최소 봉 10·15(달 초 σ가 작아 밴드가 좁은 문제).
8) 목표·손절 대조: 목표 없음(20일 보유) / 상단 밴드 목표 / 손절 없음(목표·최대 60일만).
9) 터치 정의: 종가 ≤ 하단(닫힘).
10) 추세 조건: 종목 200일선 위·상승 / 지수 200일선 위(국면).
11) V2 대조: 색 조건 없음 / 캔들 조건 없음 / 목표 없음(앵커 VWAP 아래 닫히면 청산만) / 20일 보유만 / 스윙 k=5·20 / 단순 평균 앵커.
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vw_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("vw_step0", HERE / "step0_base.py")
CR1 = _load("cr_step1", M.STRAT / "oscillator_rules/rsi_trend_range" / "step1_rev1.py")
CR1.M = M
OUT, QK = [], CR1.QK
B1, B2 = "V1 달 앵커 하단 밴드 장악형", "V2 다이나믹 앵커 눌림 장악형"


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
        I = M.base_ind(mk)
        reg = M.index_regime(mk)
        B = M.avwap(I, "M")
        p(f"\n===================== {name} =====================")
        p("\n--- 2) 비용 0·2배, 자리 순서 ---")
        for tag in (B1, B2):
            tr = pd.read_pickle(M.RES / f"0_trades_{name}_{M.key(tag)}.pkl")
            n0 = len(CR1.OUT)
            CR1.quick(name, mk, tr, tag, cost)
            OUT.extend(CR1.OUT[n0:])
        save(f"보완 1 {name} 비용")
        p("\n--- 1) 종가 진입 ---")
        run(name, mk, dict(M.setup_v1(mk, I, B), ent_close=True), "V1 종가 진입", cost)
        p("\n--- 3) 캔들 조건 대조 ---")
        run(name, mk, M.setup_v1(mk, I, B, candle="bull"), "V1 양봉 아무거나", cost)
        run(name, mk, M.setup_v1(mk, I, B, candle="none"), "V1 캔들 조건 없음", cost)
        save(f"보완 1 {name} 캔들")
        p("\n--- 4) 앵커 대조 ---")
        for an, nm in (("W", "주"), ("Q", "분기"), ("Y", "연")):
            run(name, mk, M.setup_v1(mk, I, M.avwap(I, an)), f"V1 {nm} 앵커", cost)
        for n in (20, 60):
            run(name, mk, M.setup_v1(mk, I, M.rvwap(I, n)), f"V1 이동 {n}일 VWAP", cost)
        SW = M.swing_vwap(I, 10)
        run(name, mk, M.setup_v1(mk, I, SW), "V1 스윙 앵커 k10", cost)
        save(f"보완 1 {name} 앵커")
        p("\n--- 5) 거래량 가중 없음(단순 평균) ---")
        run(name, mk, M.setup_v1(mk, I, M.avwap(I, "M", weight="equal")), "V1 달 앵커 단순 평균", cost)
        run(name, mk, M.setup_v1(mk, I, M.rvwap(I, 20, weight="equal")), "V1 이동 20일 단순 평균(볼린저)", cost)
        p("\n--- 6) 밴드 배수 ---")
        for kk in (1.5, 2.5, 3.0):
            run(name, mk, M.setup_v1(mk, I, M.avwap(I, "M", k=kk)), f"V1 밴드 {kk}σ", cost)
        p("\n--- 7) 앵커 뒤 최소 봉 ---")
        for mb in (10, 15):
            run(name, mk, M.setup_v1(mk, I, M.avwap(I, "M", min_bars=mb)), f"V1 최소 {mb}봉", cost)
        save(f"보완 1 {name} 밴드")
        p("\n--- 8) 목표·손절 대조 ---")
        S = M.setup_v1(mk, I, B)
        run(name, mk, dict(S, tplev=None, maxhold=20), "V1 목표 없음 20일 보유", cost)
        run(name, mk, M.setup_v1(mk, I, B, tgt="ub"), "V1 상단 밴드 목표", cost)
        run(name, mk, dict(S, stop=None), "V1 손절 없음", cost)
        p("\n--- 9) 종가 ≤ 하단 ---")
        run(name, mk, M.setup_v1(mk, I, B, touch="close", candle="none"), "V1 종가 하단 아래 캔들 없음", cost)
        p("\n--- 10) 추세 조건 ---")
        run(name, mk, M.setup_v1(mk, I, B, extra=I["up200"]), "V1 종목 200일선 위", cost)
        run(name, mk, M.setup_v1(mk, I, B, regime=reg), "V1 국면", cost)
        save(f"보완 1 {name} 목표·추세")
        p("\n--- 11) V2 대조 ---")
        run(name, mk, M.setup_v2(mk, I, SW, need_color=False), "V2 색 조건 없음", cost)
        run(name, mk, M.setup_v2(mk, I, SW, candle="none"), "V2 캔들 조건 없음", cost)
        run(name, mk, M.setup_v2(mk, I, SW, tgt=None), "V2 목표 없음", cost)
        run(name, mk, dict(M.setup_v2(mk, I, SW), exit=None, tplev=None, maxhold=20), "V2 20일 보유만", cost)
        for kk in (5, 20):
            run(name, mk, M.setup_v2(mk, I, M.swing_vwap(I, kk)), f"V2 스윙 k{kk}", cost)
        run(name, mk, M.setup_v2(mk, I, M.swing_vwap(I, 10, weight="equal")), "V2 단순 평균 앵커", cost)
        run(name, mk, M.setup_v2(mk, I, SW, regime=reg), "V2 국면", cost)
        save(f"보완 1 {name} V2")
    save("보완 1 계산 끝")


if __name__ == "__main__":
    main()
