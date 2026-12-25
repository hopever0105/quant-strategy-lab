# -*- coding: utf-8 -*-
"""보완 1 (기본 결과를 보고 떠오른 보완점 전부)
1) t+1일 종가 진입: 한국 진입일 하루(시가→종가) −0.30% vs 무작위 −0.06% — 돌파 다음 날 시가 되밀림 분리.
2) 같은 거래로 비용 0·2배, 자리 순서 무작위·반대(한국 자리20에 담긴 거래가 거래당 −1.41% — 63일 수익 높은 순 선택이 과열 종목을 고른 것인지).
3) 진입 조건 하나씩 빼기·바꾸기: RSI 조건 없음 / RSI 70 / 눌림 없음(전고점 돌파만) / 양봉 조건 없음 / 전고점 10일·50일.
4) 손절·익절 대조: 볼린저 하단 손절 / 손절 없음 / 익절 없음(50 EMA 이탈만) / 2R 전량 / 3R 절반.
5) 청산 대조: 손절·익절·50 EMA 없이 20일·60일 보유.
6) 민노비니 추세 템플릿(150·200일선 정배열·200일선 상승·52주 저점 +30%·52주 고점 75% 이상) 추가.
7) 지수 200일선 위에서만 신규 진입.
8) 한국 2026-03-04 자리20 −15.6%: 그날 코스피 수익·보유 종목 확인(데이터 오류 여부).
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


def run(name, mk, S, tag, cost):
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    n0 = len(S0.OUT)
    S0.evaluate(name, mk, tr, tag, cost, "1")
    OUT.extend(S0.OUT[n0:])
    if len(tr):
        p(f"    청산 구성: 2R(또는 목표) 도달 {(tr.t_part >= 0).mean():.0%}, 손절 {(tr.p_exit <= tr.stop * 1.0001).mean():.0%}, 평균 R {tr.R.mean():+.2f}")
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
        if name == "KR":
            p("\n--- 8) 2026-03-04 확인 ---")
            d = pd.Timestamp("2026-03-04")
            if d in mk["C"].index:
                b = mk["bench"].loc[d]
                Cd = mk["C"].ffill()
                rr = (Cd.loc[d] / Cd.shift(1).loc[d] - 1)
                U = mk["U"].reindex(mk["C"].index).fillna(False).loc[d]
                ew = rr[U[U].index].mean()
                held = tr[(tr.date <= d) & (tr.exit_date >= d)]
                hr = rr.reindex(held.code.values)
                p(f"2026-03-04 코스피 {b:+.1%}, 유니버스 동일가중 {ew:+.1%}, 그날 보유 후보 {len(held)}개의 하루 수익 평균 {hr.mean():+.1%}, "
                  f"최소 {hr.min():+.1%}, 최대 {hr.max():+.1%}, 가격제한폭 초과 {int((hr.abs() > 0.3).sum())}건")
        p("\n--- 1) 종가 진입 ---")
        run(name, mk, dict(M.setup_mv(mk, I), ent_close=True), "MV 종가 진입", cost)
        p("\n--- 3) 진입 조건 하나씩 ---")
        run(name, mk, M.setup_mv(mk, I, rsi_min=None), "MV RSI 조건 없음", cost)
        run(name, mk, M.setup_mv(mk, I, rsi_min=70.0), "MV RSI 70", cost)
        run(name, mk, M.setup_mv(mk, I, min_age=0), "MV 눌림 없음", cost)
        run(name, mk, M.setup_mv(mk, I, need_bull=False), "MV 양봉 조건 없음", cost)
        run(name, mk, M.setup_mv(mk, I, look=10), "MV 전고점 10일", cost)
        run(name, mk, M.setup_mv(mk, I, look=50), "MV 전고점 50일", cost)
        save(f"보완 1 {name} 진입 조건")
        p("\n--- 4) 손절·익절 ---")
        run(name, mk, M.setup_mv(mk, I, stop="bb"), "MV 손절 볼린저 하단", cost)
        run(name, mk, M.setup_mv(mk, I, stop=None), "MV 손절 없음", cost)
        run(name, mk, M.setup_mv(mk, I, tpR=np.nan), "MV 익절 없음", cost)
        run(name, mk, M.setup_mv(mk, I, frac=1.0), "MV 2R 전량", cost)
        run(name, mk, M.setup_mv(mk, I, tpR=3.0), "MV 3R 절반", cost)
        save(f"보완 1 {name} 손절 익절")
        p("\n--- 5) 기간 보유만 ---")
        run(name, mk, M.setup_mv(mk, I, stop=None, tpR=np.nan, exit_kind=None, maxhold=20), "MV 20일 보유만", cost)
        run(name, mk, M.setup_mv(mk, I, stop=None, tpR=np.nan, exit_kind=None, maxhold=60), "MV 60일 보유만", cost)
        save(f"보완 1 {name} 보유")
        p("\n--- 6) 추세 템플릿 ---")
        run(name, mk, M.setup_mv(mk, I, tt=True), "MV 추세 템플릿", cost)
        p("\n--- 7) 국면 ---")
        run(name, mk, M.setup_mv(mk, I, regime=reg), "MV 국면", cost)
        run(name, mk, M.setup_mv(mk, I, tt=True, regime=reg), "MV 추세 템플릿 국면", cost)
        save(f"보완 1 {name} 템플릿 국면")
    save("보완 1 계산 끝")


if __name__ == "__main__":
    main()
