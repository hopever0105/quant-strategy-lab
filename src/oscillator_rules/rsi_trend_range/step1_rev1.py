# -*- coding: utf-8 -*-
"""보완 1 (기본 결과를 보고 떠오른 보완점 전부)
1) 진입 시점: 한국은 진입일 하루(시가→종가)가 무작위보다 나쁨 → t+1일 종가 진입(시가 갭 효과 분리). 다섯 매매법 모두.
2) 비용 0·비용 2배: 마이너스가 비용 때문인지(같은 거래, 자리20·동일가중 CAGR만).
3) 자리 우선순위 무작위: 63일 수익 높은 순(모멘텀) 고르기가 한국을 망치는지(자리20 CAGR만).
4) 국면 필터: 지수 200일선 위에서만 신규 진입(장부 4장 4번 — 성과 차이 대부분이 국면이라는 예측).
5) 다이버전스에서 RSI 조건 빼기: C2a(저점 낮아짐 + 반등만)·C2b(저점 높아짐 + 반등만) → RSI가 정보를 더하는지.
6) 벡터 RSI(칼만) 대조: 같은 규칙을 원래 RSI(14)로 / 칼만 과정 잡음 0.01·0.2(더 매끄럽게·덜 매끄럽게) / 절반 익절 없이.
7) C3 신호선 길이 20·100(주변값), 20일선 필터 없이.
8) C1 청산 바꾸기: RSI < 30·< 45, 20일 보유만(다른 청산 없음), 추세 정의를 '200일선 위'만으로.
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cr_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("cr_step0", HERE / "step0_base.py")
OUT, QK = [], []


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


def quick(name, mk, tr_raw, tag, cost_base):
    """같은 거래로 비용 0·2배, 자리 우선순위 무작위"""
    row = {"시장": name, "설정": tag}
    for lab, c in (("비용0", 0.0), ("비용1배", cost_base), ("비용2배", 2 * cost_base)):
        trc = K.trade_returns(tr_raw, c)
        r20, st, _ = K.portfolio(trc, mk, K=20, cost=c, start="2000-02-01")
        rew, _ = R2.ew_port(tr_raw, mk, c)
        row[f"{lab}_자리20"] = K.perf(r20, mk["rf"])["CAGR"]
        row[f"{lab}_동일가중"] = K.perf(rew, mk["rf"])["CAGR"]
    rng = np.random.default_rng(0)
    trr = tr_raw.copy()
    trr["prio"] = rng.random(len(trr))
    trc = K.trade_returns(trr, cost_base)
    r20, st, _ = K.portfolio(trc, mk, K=20, cost=cost_base, start="2000-02-01")
    row["무작위순서_자리20"] = K.perf(r20, mk["rf"])["CAGR"]
    trr["prio"] = -tr_raw["prio"]
    trc = K.trade_returns(trr, cost_base)
    r20, st, _ = K.portfolio(trc, mk, K=20, cost=cost_base, start="2000-02-01")
    row["반대순서_자리20"] = K.perf(r20, mk["rf"])["CAGR"]
    QK.append(row)
    p(f"    [{tag}] 비용 0: 자리20 {row['비용0_자리20']:.1%}·동일가중 {row['비용0_동일가중']:.1%} / 1배 {row['비용1배_자리20']:.1%}·{row['비용1배_동일가중']:.1%}"
      f" / 2배 {row['비용2배_자리20']:.1%}·{row['비용2배_동일가중']:.1%} / 자리 순서 무작위 {row['무작위순서_자리20']:.1%}, 반대 순서 {row['반대순서_자리20']:.1%}")


def main():
    for name in ("KR", "US"):
        mk = M.market(name)
        cost = mk["cost"]
        I = M.ind(mk)
        LW = M.lows(I)
        reg = M.index_regime(mk)
        base = {"C1 RSI 50 되돌림": M.setup_c1(mk, I),
                "C2a 일반 다이버전스": M.setup_c2(mk, I, LW, "regular"),
                "C2b 히든 다이버전스": M.setup_c2(mk, I, LW, "hidden"),
                "C3 RSI 신호선 20일선": M.setup_c3(mk, I),
                "C4 벡터 RSI": M.setup_c4(mk, I)}
        p(f"\n===================== {name} =====================")
        p("\n--- 2)·3) 기본 거래의 비용 0·2배, 자리 순서 ---")
        for tag in base:
            tr = pd.read_pickle(M.RES / f"0_trades_{name}_{M.key(tag)}.pkl")
            quick(name, mk, tr, tag, cost)
        save(f"보완 1 {name} 비용·순서")
        p("\n--- 1) t+1일 종가 진입 ---")
        for tag, S in base.items():
            S2 = dict(S, ent_close=True)
            run(name, mk, S2, tag + " 종가 진입", cost)
            save(f"보완 1 {name} 종가 진입")
        p("\n--- 4) 지수 200일선 위에서만 진입 ---")
        for tag, fn in (("C1 RSI 50 되돌림", lambda: M.setup_c1(mk, I, regime=reg)),
                        ("C2a 일반 다이버전스", lambda: M.setup_c2(mk, I, LW, "regular", regime=reg)),
                        ("C2b 히든 다이버전스", lambda: M.setup_c2(mk, I, LW, "hidden", regime=reg)),
                        ("C3 RSI 신호선 20일선", lambda: M.setup_c3(mk, I, regime=reg)),
                        ("C4 벡터 RSI", lambda: M.setup_c4(mk, I, regime=reg))):
            run(name, mk, fn(), tag + " 국면", cost)
            save(f"보완 1 {name} 국면")
        p("\n--- 5) 다이버전스 RSI 조건 빼기 ---")
        run(name, mk, M.setup_c2(mk, I, LW, "regular", need_rsi=False), "C2a RSI 조건 없음", cost)
        run(name, mk, M.setup_c2(mk, I, LW, "hidden", need_rsi=False), "C2b RSI 조건 없음", cost)
        save(f"보완 1 {name} 다이버전스")
        p("\n--- 6) 벡터 RSI 대조 ---")
        run(name, mk, M.setup_c4(mk, I, V=I["rsi"]), "C4 원래 RSI 같은 규칙", cost)
        run(name, mk, M.setup_c4(mk, I, V=M.kalman(I["rsi"], 0.01)), "C4 칼만 q0.01", cost)
        run(name, mk, M.setup_c4(mk, I, V=M.kalman(I["rsi"], 0.2)), "C4 칼만 q0.2", cost)
        run(name, mk, M.setup_c4(mk, I, partial=False), "C4 절반 익절 없음", cost)
        save(f"보완 1 {name} 벡터 RSI")
        p("\n--- 7) C3 주변값 ---")
        run(name, mk, M.setup_c3(mk, I, sig_n=20), "C3 신호선 20", cost)
        run(name, mk, M.setup_c3(mk, I, sig_n=100), "C3 신호선 100", cost)
        run(name, mk, M.setup_c3(mk, I, use_ma=False), "C3 20일선 필터 없음", cost)
        save(f"보완 1 {name} C3")
        p("\n--- 8) C1 청산·추세 ---")
        run(name, mk, M.setup_c1(mk, I, ex_rsi=30.0), "C1 청산 RSI30", cost)
        run(name, mk, M.setup_c1(mk, I, ex_rsi=45.0), "C1 청산 RSI45", cost)
        S = M.setup_c1(mk, I)
        S20 = dict(S, exit=None, maxhold=20)
        run(name, mk, S20, "C1 20일 보유만", cost)
        run(name, mk, M.setup_c1(mk, I, trend="above"), "C1 추세 200일선 위만", cost)
        save(f"보완 1 {name} C1")
    save("보완 1 계산 끝")


if __name__ == "__main__":
    main()
