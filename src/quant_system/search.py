# -*- coding: utf-8 -*-
"""최적 전략 찾기. 앞 절반 기간으로 고르고, 뒤 절반(고를 때 안 본 기간)으로 확인한다.

1단계(빠름, 기간 수익으로 계산) 종목 고르기 270가지
  신호 조합 15(#1·#2·#3·#26 중 1개 이상) × 빼는 비율 10·20·30% × 리밸런싱 2·4·8주 × 보유 버퍼 있음·없음
  점수 = 앞 절반의 동일가중 대비 정보비율(초과수익 평균 ÷ 초과수익 표준편차)
2단계(일별 모의 운용) 1단계 상위 8개 × 덧씌우기 5가지
  없음 / 시장 국면 / 변동성 목표 / 국면+변동성 / 국면+변동성+낙폭 브레이크
  점수 = 앞 절반 샤프
마지막: 1등 설정을 뒤 절반에서 확인 + 무작위 대조 200개 + 앞·뒤 순위 상관(낮으면 고른 게 운일 가능성)

  python search.py --source laptop          # 노트북 DB
  python search.py --source synthetic       # 가짜 데이터로 시험
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C         # noqa: E402
import data                # noqa: E402
import engine              # noqa: E402
import strategies as ST    # noqa: E402

HOLDS = (2, 4, 8)
CUTS = (0.10, 0.20, 0.30)
OVERLAYS = ("없음", "국면", "변동성", "국면+변동성", "국면+변동성+브레이크")
SIG = {num: (name, side) for num, name, side in C.SIGNALS}


def subsets():
    nums = [s[0] for s in C.SIGNALS]
    for k in range(1, len(nums) + 1):
        yield from itertools.combinations(nums, k)


class Base:
    """매주 날짜로 신호를 한 번 계산해 두고, 2·4·8주는 거기서 골라 쓴다."""

    def __init__(self, p):
        self.ctx = ST.Context(p, hold_weeks=1)
        self.ctx.market_index()                                  # 주간 기준 지수(국면 판단용)를 미리 계산
        W = self.ctx.dates
        self.elig = pd.DataFrame({dt: self.ctx.eligible(dt) for dt in W}).T.fillna(False).astype(bool)
        self.rank = {}
        for num, (_, side) in SIG.items():
            v = self.ctx.S[num].where(self.elig)
            self.rank[num] = (v.rank(axis=1, pct=True), side)

    def view(self, hold):
        v = copy.copy(self.ctx)
        v.dates = self.ctx.dates[::hold]
        return v

    def bad(self, combo, cut, dates):
        b = pd.DataFrame(False, index=dates, columns=self.elig.columns)
        for num in combo:
            q, side = self.rank[num]
            q = q.loc[dates]
            b |= (q > 1 - cut) if side == "high" else (q <= cut)
        return b & self.elig.loc[dates]


def select(base, combo, cut, hold, buffer):
    """반환: 날짜 × 종목 bool"""
    ds = base.ctx.dates[::hold]
    el = base.elig.loc[ds]
    new = el & ~base.bad(combo, cut, ds)
    if not buffer:
        return new
    keep_bad = base.bad(combo, cut / 2, ds)
    out = np.zeros(new.shape, bool)
    prev = np.zeros(new.shape[1], bool)
    nv, ev, kb = new.values, el.values, keep_bad.values
    for i in range(len(ds)):
        out[i] = nv[i] | (prev & ev[i] & ~kb[i])
        prev = out[i]
    return pd.DataFrame(out, index=ds, columns=new.columns)


def period_perf(sel: pd.DataFrame, PR: pd.DataFrame, cost=C.COST_ONE_WAY) -> pd.Series:
    """동일가중 기간 수익(비용 뺀 값). 회전율은 앞 기간 비중이 흘러간 뒤와의 차이."""
    S = sel.values.astype(float)
    n = S.sum(1, keepdims=True)
    W = np.divide(S, n, out=np.zeros_like(S), where=n > 0)
    R = np.nan_to_num(PR.loc[sel.index].values)
    port = (W * R).sum(1)
    out = np.empty(len(port))
    prev = np.zeros(S.shape[1])
    for i in range(len(port)):
        tr = np.abs(W[i] - prev).sum()
        out[i] = (1 - cost * tr) * (1 + port[i]) - 1
        prev = W[i] * (1 + R[i]) / (1 + port[i]) if 1 + port[i] > 0 else W[i] * 0
    return pd.Series(out, index=sel.index)


def ir(x: pd.Series, per_year: float) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(per_year)) if len(x) > 5 and x.std() > 0 else np.nan


def daily_decisions(base, sel, overlay):
    v = base.view(1)
    out = {}
    for dt, row in sel.iterrows():
        names = row[row].index
        if len(names) == 0:
            out[dt] = pd.Series(dtype=float)
            continue
        e = 1.0
        if "국면" in overlay:
            e = min(e, ST.regime_exposure(v, dt))
        if "변동성" in overlay:
            est = ST.vol_estimate(v, dt, names)
            if est and not np.isnan(est):
                e = min(e, C.V2["vol_target"] / est, C.V2["max_exposure"])
        out[dt] = pd.Series(e / len(names), index=names)
    return out


def sharpe(nav):
    r = nav.pct_change().dropna()
    return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan


def cagr(nav):
    y = (nav.index[-1] - nav.index[0]).days / 365.25
    return float(nav.iloc[-1] / nav.iloc[0]) ** (1 / y) - 1 if y > 0 else np.nan


def mdd(nav):
    return float((nav / nav.cummax() - 1).min())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "laptop"], default="synthetic")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--split", default=None, help="앞·뒤를 나누는 날짜(기본: 기간 한가운데)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda *m: print(f"[{time.time() - t0:7.1f}s]", *m, flush=True)

    p = data.make_synthetic(n=500, seed=1) if a.source == "synthetic" else data.load_laptop()
    log("데이터", p.check())
    base = Base(p)
    W = base.ctx.dates
    split = pd.Timestamp(a.split) if a.split else W[len(W) // 2]
    log("주간 날짜", len(W), "앞·뒤 나눔", split.date())

    # ---------------- 1단계
    rows, series = [], {}
    for hold in HOLDS:
        v = base.view(hold)
        import checks
        PR = checks.period_returns(v)
        per_year = 52 / hold
        ew_sel = base.elig.loc[v.dates]
        ew = period_perf(ew_sel, PR)
        for combo in subsets():
            for cut in CUTS:
                for buf in (False, True):
                    sel = select(base, combo, cut, hold, buf)
                    pr = period_perf(sel, PR)
                    x = pr - ew
                    isx, osx = x[x.index < split], x[x.index >= split]
                    key = f"{'+'.join('#%d' % c for c in combo)} · {int(cut * 100)}% · {hold}주 · 버퍼{'O' if buf else 'X'}"
                    rows.append({"설정": key, "신호": combo, "비율": cut, "주기": hold, "버퍼": buf,
                                 "앞 정보비율": ir(isx, per_year), "뒤 정보비율": ir(osx, per_year),
                                 "앞 초과(연)": isx.mean() * per_year, "뒤 초과(연)": osx.mean() * per_year,
                                 "평균 종목수": float(sel.sum(1).mean())})
        log(f"1단계 {hold}주 끝")
    s1 = pd.DataFrame(rows).sort_values("앞 정보비율", ascending=False).reset_index(drop=True)
    rho = s1[["앞 정보비율", "뒤 정보비율"]].corr(method="spearman").iloc[0, 1]
    log("1단계", len(s1), "가지, 앞·뒤 순위 상관", round(rho, 2))

    # ---------------- 2단계
    rows2, navs = [], {}
    ew_nav = ST.run(base.view(C.HOLD_WEEKS), "ew")["nav"]
    for _, r in s1.head(a.top).iterrows():
        sel = select(base, r["신호"], r["비율"], r["주기"], r["버퍼"])
        for ov in OVERLAYS:
            dec = daily_decisions(base, sel, ov)
            hook = ST.DrawdownBrake() if "브레이크" in ov else None
            res = engine.simulate(p.c, dec, C.COST_ONE_WAY, on_close=hook)
            nav = res["nav"]
            a_, b_ = nav[nav.index < split], nav[nav.index >= split]
            key = f"{r['설정']} · {ov}"
            navs[key] = nav
            rows2.append({"설정": key, "덧씌우기": ov, "앞 샤프": sharpe(a_), "뒤 샤프": sharpe(b_),
                          "앞 연수익": cagr(a_), "뒤 연수익": cagr(b_), "앞 최대낙폭": mdd(a_), "뒤 최대낙폭": mdd(b_),
                          "전체 연수익": cagr(nav), "전체 최대낙폭": mdd(nav),
                          "연 회전율": res["turnover"].sum() / ((nav.index[-1] - nav.index[0]).days / 365.25) / 2})
        log("2단계", r["설정"])
    s2 = pd.DataFrame(rows2).sort_values("앞 샤프", ascending=False).reset_index(drop=True)
    win = s2.iloc[0]
    e_a, e_b = ew_nav[ew_nav.index < split], ew_nav[ew_nav.index >= split]

    # ---------------- 1등 확인: 무작위 대조(뒤 절반)
    import checks
    wkey = win["설정"].rsplit(" · ", 1)[0]
    wr = s1[s1["설정"] == wkey].iloc[0]
    v = base.view(wr["주기"])
    sel = select(base, wr["신호"], wr["비율"], wr["주기"], wr["버퍼"])
    sel_b = {dt: row.astype(float) for dt, row in sel[sel.index >= split].iterrows()}
    vb = copy.copy(v)
    vb.dates = v.dates[v.dates >= split]
    rc = checks.random_control(vb, sel_b)

    out = Path(a.out) if a.out else C.OUT_DIR / f"{pd.Timestamp.now():%Y%m%d_%H%M}_탐색_{a.source}"
    out.mkdir(parents=True, exist_ok=True)
    s1.drop(columns=["신호"]).to_csv(out / "탐색_1단계.csv", index=False, encoding="utf-8-sig")
    s2.to_csv(out / "탐색_2단계.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(navs).assign(동일가중=ew_nav).to_csv(out / "탐색_장부가치.csv", encoding="utf-8-sig")
    best = {"설정": win["설정"], "신호": list(map(int, wr["신호"])), "빼는 비율": float(wr["비율"]),
            "주기(주)": int(wr["주기"]), "버퍼": bool(wr["버퍼"]), "덧씌우기": win["덧씌우기"]}
    (out / "최적설정.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")

    v0key = "#1+#2+#3+#26 · 20% · 4주 · 버퍼X"
    v0r = s1[s1["설정"] == v0key].iloc[0]
    L = ["# 최적 전략 찾기 결과", "", f"- 데이터: {p.source}",
         f"- 앞 절반(고르는 기간) {W[0].date()} ~ {split.date()}, 뒤 절반(확인 기간) {split.date()} ~ {p.c.index[-1].date()}",
         f"- 시도한 설정: 1단계 {len(s1)}가지, 2단계 {len(s2)}가지. 많이 시도할수록 1등은 운으로 뽑혔을 수 있어 뒤 절반 결과로 판단",
         "", "## 1등", "", f"**{win['설정']}**", "",
         "| | 앞 절반 | 뒤 절반 |", "|---|---|---|",
         f"| 샤프 | {win['앞 샤프']:.2f} | {win['뒤 샤프']:.2f} |",
         f"| 연수익률 | {win['앞 연수익']:.1%} | {win['뒤 연수익']:.1%} |",
         f"| 최대낙폭 | {win['앞 최대낙폭']:.1%} | {win['뒤 최대낙폭']:.1%} |",
         f"| 동일가중 샤프 | {sharpe(e_a):.2f} | {sharpe(e_b):.2f} |",
         f"| 동일가중 연수익률 | {cagr(e_a):.1%} | {cagr(e_b):.1%} |", "",
         f"- 뒤 절반 무작위 대조 {C.V2['n_random']}개보다 나은 비율: {rc['무작위보다 나은 비율']:.0%} (종목 고르기만, 비용 전)",
         f"- 연 회전율: {win['연 회전율']:.1f}",
         f"- 1단계 앞·뒤 순위 상관(스피어만): {rho:.2f}  "
         + ("→ 앞에서 좋던 설정이 뒤에서도 좋은 편" if rho > 0.3 else "→ 낮음: 설정 차이 대부분이 운일 수 있어, 1등보다 기본 v0를 쓰는 게 안전"),
         f"- 기본 v0(신호 4개·20%·4주) 정보비율: 앞 {v0r['앞 정보비율']:.2f}, 뒤 {v0r['뒤 정보비율']:.2f}",
         "", "## 2단계 상위 10 (앞 샤프 순)", "",
         "| 설정 | 앞 샤프 | 뒤 샤프 | 뒤 연수익 | 뒤 최대낙폭 |", "|---|---|---|---|---|"]
    for _, r in s2.head(10).iterrows():
        L.append(f"| {r['설정']} | {r['앞 샤프']:.2f} | {r['뒤 샤프']:.2f} | {r['뒤 연수익']:.1%} | {r['뒤 최대낙폭']:.1%} |")
    L += ["", "## 1단계 상위 10 (앞 정보비율 순)", "", "| 설정 | 앞 | 뒤 | 평균 종목수 |", "|---|---|---|---|"]
    for _, r in s1.head(10).iterrows():
        L.append(f"| {r['설정']} | {r['앞 정보비율']:.2f} | {r['뒤 정보비율']:.2f} | {r['평균 종목수']:.0f} |")
    f = out / "요약.md"
    f.write_text("\n".join(L), encoding="utf-8")
    log("결과", f)
    print(f.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
