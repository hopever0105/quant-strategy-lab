# -*- coding: utf-8 -*-
"""보완 1 (기본 결과를 보고 떠오른 보완점 전부)
1) t+1일 종가 진입: 한국 진입일 하루(시가→종가)가 신호 −0.10~−0.16%로 무작위보다 나쁨 → 시가 갭 되밀림 분리. 네 방법 모두.
2) 같은 거래로 비용 0·2배, 자리 순서 무작위·반대: 마이너스가 비용·고르는 순서 때문인지.
3) 국면: 지수 200일선 위에서만 신규 진입(장부 4장 4번).
4) M1 히스토그램 골 보완: 청산을 일반 교차(히스토그램 0 하향)로 / 엘더 필터(골 다음 날 임펄스 초록 = EMA13도 상승) /
   종목 상승 추세(200일선 위·상승) 안에서만 / MACD선 < 0(충분히 내려온 뒤)만.
5) M2 엘더 임펄스를 영상 말대로 '방향 검증용 필터'로: M0 교차 + 그날 임펄스 초록 / M0 교차 + 그날 빨강 아님. 진입 신호로 쓸 때 청산을 '초록 아님'으로(더 엄격).
6) M3 분리: 제로 래그 1일 교차(필터 없음) / 일반 MACD에 2일 확인만 적용(빠른 선 효과와 확인 필터 효과 분리) / 제로 래그 + MACD선 > 0.
7) MACD 길이 주변값: (8,17,9) 빠르게, (19,39,9)·(24,52,18) 느리게 — M0.
8) M0 종목 상승 추세 안에서만(추세 추종 정석: 200일선 위 교차).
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
CR1 = _load("cr_step1", M.STRAT / "oscillator_rules/rsi_trend_range" / "step1_rev1.py")   # quick(비용·순서)
CR1.M = M
OUT, QK = [], CR1.QK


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
        base = {"M0 일반 MACD 교차": M.setup_m0(mk, I), "M1 히스토그램 골": M.setup_m1(mk, I),
                "M2 엘더 임펄스": M.setup_m2(mk, I), "M3 제로 래그 MACD": M.setup_m3(mk, I)}
        p(f"\n===================== {name} =====================")
        p("\n--- 2) 기본 거래의 비용 0·2배, 자리 순서 ---")
        for tag in base:
            tr = pd.read_pickle(M.RES / f"0_trades_{name}_{M.key(tag)}.pkl")
            n0 = len(CR1.OUT)
            CR1.quick(name, mk, tr, tag, cost)
            OUT.extend(CR1.OUT[n0:])
        save(f"보완 1 {name} 비용·순서")
        p("\n--- 1) t+1일 종가 진입 ---")
        for tag, S in base.items():
            run(name, mk, dict(S, ent_close=True), tag + " 종가 진입", cost)
            save(f"보완 1 {name} 종가 진입")
        p("\n--- 3) 지수 200일선 위에서만 진입 ---")
        for tag, fn in (("M0 일반 MACD 교차", lambda: M.setup_m0(mk, I, regime=reg)),
                        ("M1 히스토그램 골", lambda: M.setup_m1(mk, I, regime=reg)),
                        ("M2 엘더 임펄스", lambda: M.setup_m2(mk, I, regime=reg)),
                        ("M3 제로 래그 MACD", lambda: M.setup_m3(mk, I, regime=reg))):
            run(name, mk, fn(), tag + " 국면", cost)
            save(f"보완 1 {name} 국면")
        p("\n--- 4) M1 보완 ---")
        run(name, mk, M.setup_m1(mk, I, exit_kind="cross"), "M1 청산 일반 교차", cost)
        run(name, mk, M.setup_m1(mk, I, extra=I["green"]), "M1 엘더 초록 필터", cost)
        run(name, mk, M.setup_m1(mk, I, extra=I["up"]), "M1 종목 상승 추세", cost)
        run(name, mk, M.setup_m1(mk, I, extra=I["macd"] < 0), "M1 MACD선 0 아래", cost)
        save(f"보완 1 {name} M1")
        p("\n--- 5) 엘더 임펄스를 필터로 ---")
        run(name, mk, M.setup_m0(mk, I, extra=I["green"]), "M0 + 임펄스 초록", cost)
        run(name, mk, M.setup_m0(mk, I, extra=~I["red"]), "M0 + 임펄스 빨강 아님", cost)
        run(name, mk, M.setup_m2(mk, I, exit_kind="notgreen"), "M2 청산 초록 아님", cost)
        save(f"보완 1 {name} 임펄스 필터")
        p("\n--- 6) M3 분리 ---")
        run(name, mk, M.setup_m3(mk, I, confirm=1), "M3 제로 래그 1일 교차", cost)
        run(name, mk, M.setup_m3(mk, I, hist=I["hist"]), "M3 일반 MACD 2일 확인", cost)
        run(name, mk, M.setup_m3(mk, I, extra=I["zmacd"] > 0), "M3 제로 래그 MACD선 0 위", cost)
        save(f"보완 1 {name} M3")
        p("\n--- 7) MACD 길이 주변값(M0) ---")
        C = I["C"]
        ok = mk["C"].ffill().notna()
        for f_, s_, g_ in ((8, 17, 9), (19, 39, 9), (24, 52, 18)):
            _, _, h = M.macd(C, f_, s_, g_)
            run(name, mk, M.setup_m0(mk, I, hist=h.where(ok)), f"M0 MACD {f_}-{s_}-{g_}", cost)
        save(f"보완 1 {name} 길이")
        p("\n--- 8) M0 종목 상승 추세 안 ---")
        run(name, mk, M.setup_m0(mk, I, extra=I["up"]), "M0 종목 상승 추세", cost)
        save(f"보완 1 {name} 추세")
    save("보완 1 계산 끝")


if __name__ == "__main__":
    main()
