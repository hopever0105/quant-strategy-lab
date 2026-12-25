# -*- coding: utf-8 -*-
"""보완 1 (기본 결과를 보고 떠오른 보완점 전부)
1) 단순 규칙 대조 — 영상 조건이 정보를 더하는지:
   P1 장악형 없음 / P1 기준가 범위를 거래량과 무관한 '최근 120~5일 최저가 + 3%' 범위로 / P1 중심선을 단순 100일선으로 / P1 대칭 목표 없음
   P2 거래량 왜곡 없음(MVWAP 근처 음봉이면 모두) / P2 중심선 단순 100일선 / P2 왜곡 청산 없음 / P2 왜곡 청산 1번만
2) 파라미터 주변값: P2 MVWAP 50·200일, MVWAP 근처 3%·10%, P1 거래량 배수 1.5·3배
3) 변동성 맞춘 무작위 대조(같은 날 60일 변동성 5분위가 같은 종목, 종가 기준) — band_upgrade step1 random_vol 재사용
4) 국면(지수 200일선 위/아래)·시장 폭(같은 날 신호 수 ≥ 과거 중앙값)·2025 제외로 나눠 보기, 후보 전체 동일가중 비용 0·2배
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mb_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("mb_step0", HERE / "step0_base.py")
BS1 = _load("bu_step1", M.STRAT / "bollinger_chart_rules/band_upgrade" / "step1_rev1.py")
OUT = []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save():
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "1_rev1_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(BS1.ROWS).to_csv(M.RES / "1_rev1_split.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "1_rev1_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


def main():
    for name in ("KR", "US"):
        mk = M.market(name)
        I = M.ind(mk)
        cost = mk["cost"]
        idx = mk["C"].index
        ix = mk["idx"]
        regime = (ix > ix.rolling(200, min_periods=200).mean()).reindex(idx).fillna(False)
        p(f"\n===== {name} =====")
        lazy = {}

        def I_n(n=100, spike=2.0):
            k = (n, spike)
            if k not in lazy:
                lazy[k] = M.ind(mk, n=n, spike=spike)
            return lazy[k]

        variants = [
            ("P1 기본", lambda: M.setup_p1(mk, I)),
            ("P1 장악형 없음", lambda: M.setup_p1(mk, I, engulf=False)),
            ("P1 범위 거래량 무관", lambda: M.setup_p1(mk, I, zone="low")),
            ("P1 중심선 단순100일선", lambda: M.setup_p1(mk, I, center="sma100")),
            ("P1 대칭 목표 없음", lambda: M.setup_p1(mk, I, tgt=None)),
            ("P1 거래량 1.5배", lambda: M.setup_p1(mk, I_n(100, 1.5))),
            ("P1 거래량 3배", lambda: M.setup_p1(mk, I_n(100, 3.0))),
            ("P2 기본", lambda: M.setup_p2(mk, I)),
            ("P2 왜곡 없음", lambda: M.setup_p2(mk, I, need_dist=False)),
            ("P2 중심선 단순100일선", lambda: M.setup_p2(mk, I, center="sma100")),
            ("P2 왜곡 청산 없음", lambda: M.setup_p2(mk, I, exit_rule=None)),
            ("P2 왜곡 청산 1번", lambda: M.setup_p2(mk, I, exit_rule="dist1")),
            ("P2 MVWAP 50", lambda: M.setup_p2(mk, I_n(50))),
            ("P2 MVWAP 200", lambda: M.setup_p2(mk, I_n(200))),
            ("P2 근처 3%", lambda: M.setup_p2(mk, I, near=0.03)),
            ("P2 근처 10%", lambda: M.setup_p2(mk, I, near=0.10)),
        ]
        for tag, f in variants:
            S = f()
            tr = K.trade_returns(M.gen_trades(mk, S), cost)
            n0 = len(S0.OUT)
            row = S0.evaluate(name, mk, tr, tag, cost, "1")
            OUT.extend(S0.OUT[n0:])
            if row is not None:
                n1 = len(BS1.OUT)
                BS1.split_stats(name, tag, tr, S, mk, regime, cost)
                OUT.extend(BS1.OUT[n1:])
            save()


if __name__ == "__main__":
    main()
