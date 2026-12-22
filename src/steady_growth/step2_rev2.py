# -*- coding: utf-8 -*-
"""보완 2
(1) 1년 1회 리밸런싱(5월 말 = 새 사업연도 재무 반영 직후, 12개월 보유) — 재무는 1년에 한 번 바뀌므로 회전율 줄이기
(2) 무작위 대조를 비용 0으로 다시(보완 1 무작위는 달마다 새로 뽑아 비용이 커서 불공정) + 1년 1회판 무작위
(3) 싸게 사는 성장(GARP): 성장3 + 이익수익률(직전 사업연도 순이익 ÷ 월말 시총) 유니버스 상위 50% (한국만 — 미국은 시총 자료 없음)
(4) 지수 200일선 국면(아래면 현금)
(5) 요인 회귀(한국 시장·규모·가치·모멘텀 / 미국 FF5 + 모멘텀), 2025~ 제외
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sg_lib as S  # noqa: E402

L, L2, E = S.L, S.L2, S.E
t0 = time.time()
OUT, ROWS, FROWS = [], [], []
RET = {}


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def add(tag, key, m, bt=None, npk=None):
    m = dict(m)
    m.update(실험=tag, 구분=key)
    if npk is not None:
        m["평균 종목 수"] = float(npk.mean())
    ROWS.append(m)
    if bt is not None:
        RET[(key, tag)] = bt["ret"]
    p(f"  {key:6s} {tag:30s} " + L.fmt(m) + (f" | 종목 {npk.mean():.0f}" if npk is not None else ""))


def cagr(r):
    return (1 + r).prod() ** (252 / len(r)) - 1


def yearly_only(W):
    return {t: w for t, w in W.items() if t.month == 5}


S.touch_queue("보완2 시작")
MK = {"KR": L.ctx("KR"), "US": L.ctx("US"), "KRALL": L.ctx("KRALL")}
FAC = {"KR": L2.kr_factors(MK["KR"]), "KRALL": L2.kr_factors(MK["KRALL"]), "US": L2.us_factors()}
NI = S.kr_annual().set_index(["code", "fy"])["ni"].to_dict()
for key in ("KR", "US", "KRALL"):
    c = MK[key]
    rb = [t for t in c["rebal"] if t >= pd.Timestamp(S.START[key])]
    G = {k: v.reindex(rb) for k, v in S.fund(c, key).items()}
    low = S.lowvol_pct(c, rb) <= 0.5
    g3 = (G["s_run"] >= 3) & (G["o_run"] >= 3)
    reg = S.regime(c, rb)
    p(f"\n[{key}] {rb[0].date()}~{c['end'].date()}")
    W0, n0 = S.pick(c, rb, g3 & low)
    bt, m = L.run(c, W0)
    add("기본(월)", key, m, bt, n0)
    Wg, ng = S.pick(c, rb, g3)
    bt, m = L.run(c, Wg)
    add("성장3만(월)", key, m, bt, ng)
    Wl, nl = S.pick(c, rb, low)
    bt, m = L.run(c, Wl)
    add("저변동만(월)", key, m, bt, nl)
    # (1) 1년 1회
    for tag, W in [("기본 1년 1회(5월 말)", W0), ("성장3만 1년 1회", Wg), ("저변동만 1년 1회", Wl)]:
        Wy = yearly_only(W)
        bt, m = L.run(c, Wy)
        add(tag, key, m, bt)
    # (2) 비용 0 비교 + 무작위(비용 0)
    for tag, W in [("기본 비용0", W0), ("저변동만 비용0", Wl), ("기본 1년 1회 비용0", yearly_only(W0))]:
        bt, m = L.run(c, W, cost=0.0)
        add(tag, key, m, bt)
    rng = np.random.default_rng(152)
    cg, cgy = [], []
    for it in range(100):
        Wr = {}
        for t in rb:
            n = len(W0[t])
            pool = [x for x in c["uni"][t] if bool(low.loc[t].get(x, False))]
            Wr[t] = pd.Series(1.0 / n, index=rng.choice(pool, min(n, len(pool)), replace=False)) if n else pd.Series(dtype=float)
        cg.append(cagr(E.backtest(c["r"], c["rf_d"], Wr, cost=0.0, end=c["end"])["ret"]))
        cgy.append(cagr(E.backtest(c["r"], c["rf_d"], yearly_only(Wr), cost=c["cost"], end=c["end"])["ret"]))
    cg, cgy = np.array(cg), np.array(cgy)
    me0 = cagr(RET[(key, "기본 비용0")])
    mey = cagr(RET[(key, "기본 1년 1회(5월 말)")])
    p(f"  무작위(저변동 안, 비용 0, 월) 중앙 {np.median(cg):.1%} (5~95% {np.quantile(cg, .05):.1%}~{np.quantile(cg, .95):.1%}) → 기본 비용0 {me0:.1%} 백분위 {(cg < me0).mean():.0%}")
    p(f"  무작위(저변동 안, 1년 1회, 비용 뒤) 중앙 {np.median(cgy):.1%} (5~95% {np.quantile(cgy, .05):.1%}~{np.quantile(cgy, .95):.1%}) → 기본 1년 1회 {mey:.1%} 백분위 {(cgy < mey).mean():.0%}")
    ROWS.append({"구분": key, "실험": "무작위 비용0 월", "연수익(CAGR)": float(np.median(cg)), "5%": float(np.quantile(cg, .05)),
                 "95%": float(np.quantile(cg, .95)), "백분위": float((cg < me0).mean())})
    ROWS.append({"구분": key, "실험": "무작위 1년 1회", "연수익(CAGR)": float(np.median(cgy)), "5%": float(np.quantile(cgy, .05)),
                 "95%": float(np.quantile(cgy, .95)), "백분위": float((cgy < mey).mean())})
    # (3) GARP (한국)
    if key.startswith("KR"):
        mc = c["size"]
        ep = pd.DataFrame(index=pd.DatetimeIndex(rb), columns=c["c"].columns, dtype=float)
        for t in rb:
            u = list(c["uni"][t])
            fy = t.year - 1 if t.month >= 4 else t.year - 2
            ni = pd.Series([NI.get((x, fy), np.nan) for x in u], index=u)
            m_ = mc.loc[t].reindex(u) if t in mc.index else pd.Series(np.nan, index=u)
            # dart_fs 억 원, 시총 원 → 비율 순위만 쓰므로 단위 무관
            ep.loc[t, u] = (ni / m_.where(m_ > 0)).rank(pct=True)
        cheap = ep >= 0.5
        for tag, mask in [("성장3 + 이익수익률 상위 50%", g3 & cheap), ("성장3 + 이익수익률 상위 50% + 저변동", g3 & cheap & low),
                          ("이익수익률 상위 50%만(대조)", cheap)]:
            W, npk = S.pick(c, rb, mask)
            bt, m = L.run(c, W)
            add(tag, key, m, bt, npk)
        Wgp, _ = S.pick(c, rb, g3 & cheap)
        bt, m = L.run(c, yearly_only(Wgp))
        add("성장3 + 이익수익률 상위 50% 1년 1회", key, m, bt)
    # (4) 국면
    for tag, mask in [("기본 + 200일선", g3 & low), ("성장3만 + 200일선", g3)]:
        W, npk = S.pick(c, rb, mask, regime=reg)
        bt, m = L.run(c, W)
        add(tag, key, m, bt, npk)
    # (5) 2025 제외, 요인
    for tag in ("기본(월)", "성장3만(월)", "기본 1년 1회(5월 말)"):
        r = RET[(key, tag)]
        rr = r[r.index <= "2024-12-31"]
        m = E.metrics(rr, c["rf_d"], c["bench"])
        add(tag + " 2024년까지", key, m)
    f, cols = (FAC["US"], L2.US_COLS) if key == "US" else (FAC[key], L2.KR_COLS)
    tags = ["기본(월)", "성장3만(월)", "저변동만(월)", "기본 1년 1회(5월 말)"] + (["성장3 + 이익수익률 상위 50%"] if key.startswith("KR") else [])
    for tag in tags:
        row = L2.freg(RET[(key, tag)], f, cols)
        row.update(구분=key, 대상=tag)
        FROWS.append(row)
        p(f"  요인 {tag}: " + L2.fstr(row, cols))
    # 성장 − 저변동만 차이(같은 날 두 포트 일간 수익 차이)의 t
    d = (RET[(key, "기본(월)")] - RET[(key, "저변동만(월)")]).dropna()
    mu, tt = E.nw_t(E.to_month(RET[(key, "기본(월)")]) - E.to_month(RET[(key, "저변동만(월)")]))
    p(f"  기본 − 저변동만 월 차이 평균 {mu:+.2%} (NW t {tt:.2f}) → 성장 조건의 몫")
    ROWS.append({"구분": key, "실험": "기본−저변동만 월 차이", "평균": mu, "t": tt})
    S.touch_queue(f"보완2 {key} 끝")
    pd.DataFrame(ROWS).to_csv(S.RES / "2_rev2_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(FROWS).to_csv(S.RES / "2_rev2_factor.csv", index=False, encoding="utf-8-sig")

pd.to_pickle(RET, S.WORK / "ret2.pkl")
p(f"\n소요 {time.time() - t0:.0f}s")
(S.RES / "2_rev2_console.txt").write_text("\n".join(OUT), encoding="utf-8")
S.touch_queue("보완2까지")
S.log("보완 2 완료 → results/2_rev2_console.txt, 2_rev2_summary.csv, 2_rev2_factor.csv")
