# -*- coding: utf-8 -*-
"""보완 1
(1) 조건 나누기: 성장만(저변동 없음) / 저변동만(하위 50%) / 성장 + 저변동(기본) → 성장 몫과 저변동 몫
(2) N(연속 성장 햇수) 1·2·3·4·5, 매출만·영업이익만
(3) 성장 크기(3년 연평균 매출·영업이익 10% 이상)·성장 안정성(매출 증가율 표준편차 하위 절반)
(4) 한국 전 종목 유니버스
(5) 재무 지속성 점검: 과거 N년 연속 성장 종목이 다음 해에도 매출·영업이익이 함께 늘 확률 vs 전체 (가설 (다))
(6) 무작위 대조(같은 달 같은 수, 저변동 하위 50% 안에서 100번), 비용 2배, 앞/뒤 절반
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sg_lib as S  # noqa: E402

L, E = S.L, S.E
t0 = time.time()
OUT, ROWS = [], []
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
    p(f"  {key:6s} {tag:28s} " + L.fmt(m) + (f" | 종목 {npk.mean():.0f}" if npk is not None else ""))


S.touch_queue("보완1 시작")
MK = {"KR": L.ctx("KR"), "US": L.ctx("US"), "KRALL": L.ctx("KRALL")}
for key in ("KR", "US", "KRALL"):
    c = MK[key]
    rb = [t for t in c["rebal"] if t >= pd.Timestamp(S.START[key])]
    G = {k: v.reindex(rb) for k, v in S.fund(c, key).items()}
    lv = S.lowvol_pct(c, rb)
    low = lv <= 0.5
    p(f"\n[{key}] {rb[0].date()}~{c['end'].date()}")
    g3 = (G["s_run"] >= 3) & (G["o_run"] >= 3)
    sets = {"기본 성장3 + 저변동": g3 & low, "성장3만": g3, "저변동만(하위 50%)": low}
    for n in (1, 2, 4, 5):
        sets[f"성장{n} + 저변동"] = (G["s_run"] >= n) & (G["o_run"] >= n) & low
    sets["매출3만 + 저변동"] = (G["s_run"] >= 3) & low
    sets["영업이익3만 + 저변동"] = (G["o_run"] >= 3) & low
    sets["성장3 + 3년 연 10%↑ + 저변동"] = g3 & (G["s_cagr3"] >= 0.10) & (G["o_cagr3"] >= 0.10) & low
    sd_med = G["s_sd3"].where(g3).median(axis=1)
    sets["성장3 + 매출 증가율 안정 + 저변동"] = g3 & G["s_sd3"].le(sd_med, axis=0) & low
    sets["성장3 + 저변동 하위 30%"] = g3 & (lv <= 0.3)
    sets["재무 있음 + 저변동(대조)"] = G["n_years"].notna() & low
    for tag, mask in sets.items():
        W, npk = S.pick(c, rb, mask)
        bt, m = L.run(c, W, name=tag)
        add(tag, key, m, bt, npk)
        if tag == "기본 성장3 + 저변동":
            W0, n0 = W, npk
    bew, mew = L.run(c, L.ew_universe(c, rb))
    add("유니버스 동일가중", key, mew, bew)
    _, m = L.run(c, W0, cost=c["cost"] * 2)
    add("기본 비용 2배", key, m)
    r = RET[(key, "기본 성장3 + 저변동")]
    mid = r.index[len(r) // 2]
    for tag, rr in [("기본 앞 절반", r[r.index <= mid]), ("기본 뒤 절반", r[r.index > mid])]:
        m = E.metrics(rr, c["rf_d"], c["bench"])
        ew_ = RET[(key, "유니버스 동일가중")]
        m["같은 기간 동일가중"] = (1 + ew_.reindex(rr.index)).prod() ** (252 / len(rr)) - 1
        add(tag, key, m)
        p(f"      (같은 기간 동일가중 {m['같은 기간 동일가중']:.1%})")
    # 무작위 대조: 같은 달·같은 수를 저변동 하위 50% 안에서
    rng = np.random.default_rng(15)
    cg = []
    for it in range(100):
        Wr = {}
        for t in rb:
            n = len(W0[t])
            pool = [x for x in c["uni"][t] if bool(low.loc[t].get(x, False))]
            Wr[t] = pd.Series(1.0 / n, index=rng.choice(pool, min(n, len(pool)), replace=False)) if n else pd.Series(dtype=float)
        btr = E.backtest(c["r"], c["rf_d"], Wr, cost=c["cost"], end=c["end"])
        rr = btr["ret"]
        cg.append((1 + rr).prod() ** (252 / len(rr)) - 1)
    cg = np.array(cg)
    mine = (1 + r).prod() ** (252 / len(r)) - 1
    p(f"  무작위 대조(저변동 하위 50% 안, 같은 달 같은 수 100번): 중앙 {np.median(cg):.1%} (5~95% {np.quantile(cg, .05):.1%}~{np.quantile(cg, .95):.1%}) → 기본 {mine:.1%} 백분위 {(cg < mine).mean():.0%}")
    ROWS.append({"구분": key, "실험": "무작위 대조 100번(저변동 안)", "연수익(CAGR)": float(np.median(cg)), "5%": float(np.quantile(cg, .05)),
                 "95%": float(np.quantile(cg, .95)), "백분위": float((cg < mine).mean())})
    # (5) 재무 지속성: 신호일에 N년 연속 성장 → 1년 뒤(12개월 뒤 리밸런싱일) 기준 새 회계연도에서 매출·영업이익 모두 증가했나
    pers = []
    rbi = pd.DatetimeIndex(rb)
    for i, t in enumerate(rbi):
        j = i + 12
        if j >= len(rbi):
            break
        t2 = rbi[j]
        u = c["uni"][t]
        sr, orr = G["s_run"].loc[t].reindex(u), G["o_run"].loc[t].reindex(u)
        ny1, ny2 = G["n_years"].loc[t].reindex(u), G["n_years"].loc[t2].reindex(u)
        sr2, or2 = G["s_run"].loc[t2].reindex(u), G["o_run"].loc[t2].reindex(u)
        both_next = ((sr2 >= 1) & (or2 >= 1))
        ok = ny1.notna() & ny2.notna()
        for n in (0, 1, 2, 3, 4, 5):
            grp = ok & (sr >= n) & (orr >= n) if n else ok
            if grp.sum() == 0:
                continue
            pers.append((t, n, int(grp.sum()), float(both_next[grp].mean())))
    P = pd.DataFrame(pers, columns=["t", "N", "종목", "다음해 둘다 증가"])
    P = P[P["t"].dt.month == 5]          # 해마다 한 번(4월 말 새 재무 반영 뒤 5월 말)
    agg = P.groupby("N").agg(종목평균=("종목", "mean"), 확률=("다음해 둘다 증가", "mean"))
    p("  재무 지속성(해마다 5월 말 → 1년 뒤, 다음 회계연도 매출·영업이익 모두 증가 비율): " +
      ", ".join(f"N≥{n}: {r_['확률']:.1%}({r_['종목평균']:.0f}종목)" if n else f"전체: {r_['확률']:.1%}({r_['종목평균']:.0f}종목)" for n, r_ in agg.iterrows()))
    agg.assign(구분=key).to_csv(S.RES / f"1_persistence_{key}.csv", encoding="utf-8-sig")
    S.touch_queue(f"보완1 {key} 끝")
    pd.DataFrame(ROWS).to_csv(S.RES / "1_rev1_summary.csv", index=False, encoding="utf-8-sig")

pd.to_pickle(RET, S.WORK / "ret1.pkl")
p(f"\n소요 {time.time() - t0:.0f}s")
(S.RES / "1_rev1_console.txt").write_text("\n".join(OUT), encoding="utf-8")
S.touch_queue("보완1까지")
S.log("보완 1 완료 → results/1_rev1_console.txt, 1_rev1_summary.csv, 1_persistence_*.csv")
