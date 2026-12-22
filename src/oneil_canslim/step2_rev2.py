# -*- coding: utf-8 -*-
"""보완 2
(0) 손절 엔진 점검: 손절 100%(안 걸림) = 기본 엔진과 같은지
(1) 비중 중간값: 1/max(n,5)
(2) 점수형(조건 대신 백분위 평균, 항상 상위 20 → 분산): C·A·N·S·L / A·N·L / A 통과 + 상대강도 순 / M 없이
(3) 주변값(기본 비중 1/max(n,10)): A 연평균 10·15·35%, A 3개 연도, N 75·95%, L 70·90, C 15·40%, M 100일선, ROE 17% 이상(오닐), C 가속
(4) 오닐식 손절 −8% (기본·점수형)
(5) 요인 회귀: 한국 시장·규모·가치(이익수익률)·모멘텀, 미국 Fama-French 5요인 + 모멘텀
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cs_lib as L  # noqa: E402
import cs_lib2 as L2  # noqa: E402

E = L.E
t0 = time.time()
OUT, ROWS, FROWS = [], [], []
RET = {}


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def add(tag, key, m, bt=None):
    m = dict(m)
    m["실험"] = tag
    m["구분"] = key
    ROWS.append(m)
    if bt is not None:
        RET[(key, tag)] = bt["ret"]
    p(f"  {key:10s} {tag:26s} " + L.fmt(m) + (f" | 손절 비율 {m['손절 비율']:.1%}" if "손절 비율" in m else ""))


L.touch_queue("보완2 시작")
MK = {"KR": L.ctx("KR"), "US": L.ctx("US"), "KRALL": L.ctx("KRALL")}
FULL = ("C", "A", "N", "S", "L", "M")
LONG = ("A", "N", "S", "L", "M")
cases = [("KR", "KR", FULL), ("KR_LONG", "KR", LONG), ("US", "US", FULL), ("KRALL", "KRALL", FULL), ("KRALL_LONG", "KRALL", LONG)]
FAC = {"KR": L2.kr_factors(MK["KR"]), "KRALL": L2.kr_factors(MK["KRALL"]), "US": L2.us_factors()}
p(f"요인 준비 ({time.time() - t0:.0f}s)")

for key, mk, use in cases:
    c = MK[mk]
    rb = L.rebal_from(c, key)
    p(f"\n[{key}] {rb[0].date()}~{c['end'].date()}")
    cond, rsp, U = L.conditions(c, rb, {"use": FULL if "C" in use else LONG})
    W0, _ = L.select(c, rb, {"use": use}, cond, rsp, U)
    bt0, m0 = L.run(c, W0, name="기본")
    add("기본 1/max(n,10)", key, m0, bt0)
    # (0) 손절 엔진 점검
    btx, mx = L2.run_stop(c, W0, stop=1.0)
    diff = (btx["ret"] - bt0["ret"]).abs().max()
    p(f"  손절 엔진 점검(손절 100%): 기본과 일간 수익 최대 차이 {diff:.2e} → {'일치' if diff < 1e-10 else '불일치'}")
    # (1) 1/max(n,5)
    W, _ = L.select(c, rb, {"use": use, "minn": 5}, cond, rsp, U)
    add("1/max(n,5)", key, L.run(c, W)[1], L.run(c, W)[0])
    # (2) 점수형
    raw = L2.raw_parts(c, rb)
    sc_sets = {"점수 C·A·N·S·L 20": (("C", "A", "N", "S", "L"), None, True),
               "점수 A·N·L 20": (("A", "N", "L"), None, True),
               "점수 C·A·N·S·L 20 M없음": (("C", "A", "N", "S", "L"), None, False)}
    if "C" not in use:
        sc_sets = {"점수 A·N·S·L 20": (("A", "N", "S", "L"), None, True),
                   "점수 A·N·L 20": (("A", "N", "L"), None, True),
                   "점수 A·N·S·L 20 M없음": (("A", "N", "S", "L"), None, False)}
    for tag, (parts, need, reg) in sc_sets.items():
        W = L2.score_select(c, rb, parts, raw, need=need, n=20, regime=reg)
        bt, m = L.run(c, W, name=tag)
        add(tag, key, m, bt)
    # A 통과(4년 증가 + 3년 25%) 중 상대강도 순 20
    Ahard = (raw["A"] >= 0.25) & (raw["Aup"] == 1)
    W = L2.score_select(c, rb, ("L",), raw, n=20, regime=True, hard=[Ahard])
    bt, m = L.run(c, W, name="A통과+상대강도20")
    add("A통과 + 상대강도 상위20", key, m, bt)
    # (3) 주변값
    grid = [("A 연평균 10%", {"a_cagr": 0.10}), ("A 연평균 15%", {"a_cagr": 0.15}), ("A 연평균 35%", {"a_cagr": 0.35}),
            ("A 3개 연도", {"ny": 3}), ("A 증가만(연평균 0%)", {"a_cagr": 0.0}),
            ("N 75%", {"near": 0.75}), ("N 95%", {"near": 0.95}),
            ("L 70", {"rs_pct": 0.70}), ("L 90", {"rs_pct": 0.90}), ("M 100일선", {"ma": 100}),
            ("ROE 17% 이상", {"roe": 0.17})]
    if "C" in use:
        grid += [("C 15%", {"c_g": 0.15}), ("C 40%", {"c_g": 0.40}), ("C 가속", {"accel": True})]
    for tag, pp in grid:
        P = {"use": use, **pp}
        cd, rp, Uu = L.conditions(c, rb, P)
        W, npass = L.select(c, rb, P, cd, rp, Uu)
        bt, m = L.run(c, W, name=tag)
        m["통과 평균"] = float(npass.mean())
        add(tag, key, m, bt)
    # (4) 손절 −8%
    bt, m = L2.run_stop(c, W0, stop=0.08)
    add("기본 + 손절 8%", key, m, bt)
    Wsc = L2.score_select(c, rb, list(sc_sets.values())[0][0], raw, n=20, regime=True)
    bt, m = L2.run_stop(c, Wsc, stop=0.08)
    add(list(sc_sets)[0] + " + 손절 8%", key, m, bt)
    # (5) 요인 회귀
    if mk == "US":
        f, cols = FAC["US"], L2.US_COLS
    else:
        f, cols = FAC[mk], L2.KR_COLS
    for tag in ["기본 1/max(n,10)", list(sc_sets)[0], list(sc_sets)[1], "A통과 + 상대강도 상위20"]:
        row = L2.freg(RET[(key, tag)], f, cols)
        row.update({"구분": key, "대상": tag})
        FROWS.append(row)
        p(f"  요인 {tag}: " + L2.fstr(row, cols))
    L.touch_queue(f"보완2 {key} 끝")
    pd.DataFrame(ROWS).to_csv(L.RES / "2_rev2_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(FROWS).to_csv(L.RES / "2_rev2_factor.csv", index=False, encoding="utf-8-sig")

pd.to_pickle(RET, L.WORK / "ret2.pkl")
p(f"\n소요 {time.time() - t0:.0f}s")
(L.RES / "2_rev2_console.txt").write_text("\n".join(OUT), encoding="utf-8")
L.touch_queue("보완2까지")
L.log("보완 2 완료 → results/2_rev2_console.txt, 2_rev2_summary.csv, 2_rev2_factor.csv")
