# -*- coding: utf-8 -*-
"""보완 1
(1) 비중: 1/max(n,10)(기본, 빈자리 현금) vs 1/n(통과 종목에 다 투자, 최대 20)
(2) 글자 하나씩 빼기 + 가격만(N·L·M) + 재무만(C·A·M) + 상대강도 상위 20만(L) — 어느 조건이 성과를 만드는지
(3) 유니버스 확대: 한국 전 종목(60일 평균 거래대금 1억 원 이상)
(4) 무작위 대조: 같은 달 같은 종목 수를 유니버스에서 무작위로 100번
(5) 비용 2배, (6) 기간 앞/뒤 절반
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cs_lib as L  # noqa: E402

E = L.E
t0 = time.time()
OUT, ROWS = [], []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def add(tag, key, m, extra=None):
    m = dict(m)
    m["실험"] = tag
    m["구분"] = key
    if extra:
        m.update(extra)
    ROWS.append(m)
    p(f"  {key:10s} {tag:22s} " + L.fmt(m))


L.touch_queue("보완1 시작")
MK = {"KR": L.ctx("KR"), "US": L.ctx("US")}
MK["KRALL"] = L.ctx("KRALL")
p(f"한국 전 종목 유니버스: 종목 {MK['KRALL']['c'].shape[1]}, 월평균 {np.mean([len(u) for u in MK['KRALL']['uni'].values()]):.0f}종목 ({time.time() - t0:.0f}s)")
FULL = ("C", "A", "N", "S", "L", "M")
cases = [("KR", "KR", FULL), ("KR_LONG", "KR", ("A", "N", "S", "L", "M")), ("US", "US", FULL),
         ("KRALL", "KRALL", FULL), ("KRALL_LONG", "KRALL", ("A", "N", "S", "L", "M"))]
RET = {}
for key, mk, use in cases:
    c = MK[mk]
    rb = L.rebal_from(c, key)
    p(f"\n[{key}] {rb[0].date()}~{c['end'].date()}")
    allP = {"use": FULL if "C" in use else use}
    cond, rsp, U = L.conditions(c, rb, {"use": tuple(x for x in FULL if x != "C") if "C" not in use else FULL})
    # (1) 비중
    for tag, P in [("기본(1/max(n,10))", {"use": use}), ("1/n 다 투자", {"use": use, "minn": 1})]:
        W, npass = L.select(c, rb, P, cond, rsp, U)
        bt, m = L.run(c, W, name=tag)
        add(tag, key, m, {"통과 평균": npass.mean()})
        RET[(key, tag)] = bt["ret"]
        if tag == "1/n 다 투자":
            W1 = W
    # (2) 조건 빼기 (1/n 다 투자 기준 — 빈자리 현금이 섞이면 조건 효과가 현금 비중 효과와 섞임)
    sets = {f"−{x}": tuple(y for y in use if y != x) for x in use}
    sets["가격만 N·L·M"] = ("N", "L", "M")
    if "C" in use:
        sets["재무만 C·A·M"] = ("C", "A", "M")
    sets["L만(상대강도 상위20)"] = ("L",)
    sets["L·M"] = ("L", "M")
    for tag, u2 in sets.items():
        W, npass = L.select(c, rb, {"use": u2, "minn": 1}, cond, rsp, U)
        bt, m = L.run(c, W, name=tag)
        add(tag, key, m, {"통과 평균": npass.mean()})
        RET[(key, tag)] = bt["ret"]
    # (5) 비용 2배
    bt, m = L.run(c, W1, cost=c["cost"] * 2, name="비용2배")
    add("1/n 비용 2배", key, m)
    # (6) 앞/뒤 절반
    r = RET[(key, "1/n 다 투자")]
    mid = r.index[len(r) // 2]
    for tag, rr in [("1/n 앞 절반", r[r.index <= mid]), ("1/n 뒤 절반", r[r.index > mid])]:
        m = E.metrics(rr, c["rf_d"], c["bench"], name=tag)
        bi = c["bench"].reindex(rr.index)
        add(tag, key, m, {"지수 CAGR": (1 + bi).prod() ** (252 / len(bi)) - 1})
    # (4) 무작위 대조: 같은 달 같은 종목 수(1/n), 지수 200일선 아래면 현금(같은 M)
    rng = np.random.default_rng(14)
    cg = []
    for it in range(100):
        Wr = {}
        for t in rb:
            n = len(W1[t])
            u = list(U[t])
            Wr[t] = pd.Series(1.0 / n, index=rng.choice(u, n, replace=False)) if n else pd.Series(dtype=float)
        btr = E.backtest(c["r"], c["rf_d"], Wr, cost=c["cost"], end=c["end"])
        rr = btr["ret"]
        cg.append((1 + rr).prod() ** (252 / len(rr)) - 1)
    cg = np.array(cg)
    mine = [x for x in ROWS if x["구분"] == key and x["실험"] == "1/n 다 투자"][0]["연수익(CAGR)"]
    pct = (cg < mine).mean()
    p(f"  무작위 대조(같은 달 같은 수, 100번): CAGR 중앙 {np.median(cg):.1%} (5~95% {np.quantile(cg, .05):.1%}~{np.quantile(cg, .95):.1%}) → 전략 {mine:.1%}는 상위 {1 - pct:.0%}")
    ROWS.append({"구분": key, "실험": "무작위 대조 100번", "연수익(CAGR)": float(np.median(cg)),
                 "무작위 5%": float(np.quantile(cg, .05)), "무작위 95%": float(np.quantile(cg, .95)), "전략 백분위": float(pct)})
    L.touch_queue(f"보완1 {key} 끝")
    pd.DataFrame(ROWS).to_csv(L.RES / "1_rev1_summary.csv", index=False, encoding="utf-8-sig")

pd.to_pickle(RET, L.WORK / "ret1.pkl")
Y = E.yearly({f"{k[0]} {k[1]}": v for k, v in RET.items() if k[1] in ("1/n 다 투자", "가격만 N·L·M", "L만(상대강도 상위20)")})
Y.to_csv(L.RES / "1_yearly.csv", encoding="utf-8-sig")
p(f"\n소요 {time.time() - t0:.0f}s")
(L.RES / "1_rev1_console.txt").write_text("\n".join(OUT), encoding="utf-8")
L.touch_queue("보완1까지")
L.log("보완 1 완료 → results/1_rev1_console.txt, 1_rev1_summary.csv")
