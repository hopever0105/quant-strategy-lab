# -*- coding: utf-8 -*-
"""보완 1 (기본 결과를 보고 떠오른 보완점 전부)
1) 신호일 종가 진입: 한국 진입일 하루(시가→종가) −0.63% vs 무작위 −0.08% — 다음 날 시가 갭·장중 되밀림 분리.
2) 같은 거래로 비용 0·2배, 자리 순서 무작위·반대(거래량 배수 작은 순) — 자리20이 동일가중보다 나쁜 이유가 '가장 과열된 종목 먼저'인지.
3) 보유 기간 1·5·10·60일 — 반전이 언제 일어나는지.
4) 조건 분리: 가격만(3일 연속 상승, 거래량 무관) / 거래량만(3배, 가격 무관) / 거래량 3배 + 3일 수익 −5% 이하(급증 + 하락, 대조).
5) 파라미터 주변: 연속 2·5일, 거래량 2·5·10배.
6) 과열 빼기: 신호일 하루 수익이 가격제한폭의 절반 이상인 날 제외 / 3일 수익 10% 이하(완만한 상승)만.
7) 지수 200일선 위에서만.
시장: 한국 전 종목(KRA)·미국(US) 전부, 한국 시총 500(KR)은 1)·3) 5일·4)·6)·7)만.
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("pv_step0", HERE / "step0_base.py")
OUT, QUICK = [], []
BASE = S0.BASE
LAB = S0.LAB


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "1_rev1_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(QUICK).to_csv(M.RES / "1_rev1_quick.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "1_rev1_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def run(name, mk, S, tag):
    cost = mk["cost"]
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    n0 = len(S0.OUT)
    S0.evaluate(name, mk, tr, tag, cost, "1")
    OUT.extend(S0.OUT[n0:])
    save(f"보완 1 {name} {tag}")
    return tr


def quick(name, mk, S):
    cost = mk["cost"]
    raw = M.gen_trades(mk, S)
    for cm, lab in ((0.0, "비용 0"), (1.0, "비용 1배"), (2.0, "비용 2배")):
        c = cost * cm
        tr = K.trade_returns(raw, c)
        r20, st, _ = K.portfolio(tr, mk, K=20, cost=c, start="2000-02-01")
        o = K.summarize(r20, mk, st)
        rew, _ = R2.ew_port(tr, mk, c)
        oe = K.summarize(rew, mk)
        QUICK.append({"시장": name, "설정": lab, "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"], "동일가중CAGR": oe["CAGR"], "동일가중MDD": oe["MDD"]})
        p(f"  [{LAB[name]} {lab}] 자리20 {o['CAGR']:.1%}·MDD {o['MDD']:.1%} / 동일가중 {oe['CAGR']:.1%}·MDD {oe['MDD']:.1%}")
    tr = K.trade_returns(raw, cost)
    for lab, pr in (("자리 순서 무작위", np.random.default_rng(0).random(len(tr))), ("자리 순서 반대(거래량 배수 작은 순)", -tr.prio.values)):
        t2 = tr.copy()
        t2["prio"] = pr
        r20, st, _ = K.portfolio(t2, mk, K=20, cost=cost, start="2000-02-01")
        o = K.summarize(r20, mk, st)
        QUICK.append({"시장": name, "설정": lab, "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"]})
        p(f"  [{LAB[name]} {lab}] 자리20 {o['CAGR']:.1%}·MDD {o['MDD']:.1%}")
    save(f"보완 1 {name} 비용·순서")


def main():
    del S0.ROWS[:]
    del S0.OUT[:]
    mks = S0.markets()
    for name in ("KRA", "US", "KR"):
        mk = mks[name]
        I = M.ind(mk)
        full = name != "KR"
        p(f"\n===================== {LAB[name]} =====================")
        if full:
            p("\n--- 2) 비용·자리 순서 ---")
            quick(name, mk, M.setup_pv(mk, I))
        p("\n--- 1) 종가 진입 ---")
        run(name, mk, dict(M.setup_pv(mk, I), ent_close=True), "PV 종가 진입")
        p("\n--- 3) 보유 기간 ---")
        for h in ((1, 5, 10, 60) if full else (5,)):
            run(name, mk, M.setup_pv(mk, I, hold=h), f"PV {h}일 보유")
        p("\n--- 4) 조건 분리 ---")
        run(name, mk, M.setup_pv(mk, I, need_vol=False), "PV 가격만(3일 연속 상승)")
        run(name, mk, M.setup_pv(mk, I, need_up=False), "PV 거래량만(3배)")
        run(name, mk, M.setup_pv(mk, I, need_up=False, extra=I["r3"] <= -0.05), "PV 대조 거래량 3배 + 3일 하락")
        if full:
            p("\n--- 5) 파라미터 주변 ---")
            for n in (2, 5):
                run(name, mk, M.setup_pv(mk, I, n_up=n), f"PV {n}일 연속 상승")
            for v in (2.0, 5.0, 10.0):
                run(name, mk, M.setup_pv(mk, I, vmult=v), f"PV 거래량 {int(v)}배")
        p("\n--- 6) 과열 빼기 ---")
        lim = mk["lim"]
        cool = I["r1"] < lim.reindex(I["r1"].index).values[:, None] * 0.5
        run(name, mk, M.setup_pv(mk, I, extra=cool), "PV 신호일 상승 가격제한폭 절반 미만")
        run(name, mk, M.setup_pv(mk, I, extra=I["r3"] <= 0.10), "PV 3일 수익 10% 이하")
        p("\n--- 7) 지수 국면 ---")
        run(name, mk, M.setup_pv(mk, I, regime=M.index_regime(mk)), "PV 국면")
    save("보완 1 계산 끝")


if __name__ == "__main__":
    main()
