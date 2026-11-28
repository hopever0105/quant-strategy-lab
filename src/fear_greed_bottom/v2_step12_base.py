# -*- coding: utf-8 -*-
"""12단계(기본 실행): 공용 코드 기준값 점검 + 명세 12단계 강건성

A 기준값 점검(대기열 규칙 9): SPY 매수 후 보유 CAGR(엔진 vs 직접), 1,000만 원 거래 비용, 국내 load() 동일가중 vs 코스피·수정주가 보정 건수
B 첫 도달 이벤트 강건성: 문턱 5·10·15, VIX 20·25·30(조용/시끄러운), 기간 분할(2007~2015 / 2016~), 코스피 적용
C 타이밍 전략 3개(VIX 기간구조, 신용 1년 상위 10%, 체크리스트 3/4 월): 기간 분할·비용 2배·2025 이후 제외·코스피 적용
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import v2_lib as L  # noqa: E402

RES = L.RES
OUT = []


def p(s):
    OUT.append(s)
    print(s)


def baseline(A):
    p("== A 기준값 점검 ==")
    spy = A["spy"].loc["2007-01-03":"2026-11-17"]
    yrs = (len(spy) - 1) / 252
    direct = (spy.iloc[-1] / spy.iloc[0]) ** (1 / yrs) - 1
    ar = spy.pct_change()
    r, pos = C.backtest(pd.Series(1.0, index=ar.index).shift(-1).fillna(1), ar, pd.Series(0.0, index=ar.index), cost=0)
    eng = C.metrics(r.iloc[1:])["CAGR"]
    p(f"SPY(배당 포함 수정종가) 2007-01-03~2026-11-17 매수 후 보유 CAGR: 직접 {direct:.4%} / 엔진 {eng:.4%} → "
      f"{'일치' if round(direct, 4) == round(eng, 4) else '불일치'}(소수 둘째 자리 %)")
    idx = pd.date_range("2020-01-01", periods=3, freq="B")
    r2, _ = C.backtest(pd.Series([1.0, 1.0, 1.0], index=idx), pd.Series(0.0, index=idx), pd.Series(0.0, index=idx))
    cost_won = -r2.iloc[1] * 10_000_000
    p(f"거래비용: 1,000만 원 × 0.05% = 5,000원 / 엔진 {cost_won:,.0f}원 → {'일치' if abs(cost_won - 5000) < 1e-6 else '불일치'}")
    r3, _ = C.backtest(pd.Series([1.0, 1.0, 1.0], index=idx), pd.Series(0.0, index=idx), pd.Series(0.0, index=idx), cost=0.001)
    p(f"거래비용 2배(0.10%): 1,000만 원 → 엔진 {-r3.iloc[1] * 1e7:,.0f}원 (기대 10,000원)")
    # 국내
    sys.path.insert(0, str(L.QUANT))
    from ohlc_panel import load as kload  # noqa: E402
    k = kload(log=lambda *a: None)
    c = k["c"].loc["2007-01-01":]
    rr = c.pct_change(fill_method=None)
    lim = pd.Series(np.where(c.index < "2015-06-15", 0.15, 0.30), index=c.index)
    over = int((rr.abs().gt(lim + 0.005, axis=0)).sum().sum())
    ew = rr.mean(axis=1)
    ks = A["kr"]["kospi"].reindex(c.index).pct_change()
    yr = pd.DataFrame({"동일가중(load)": (1 + ew.fillna(0)).groupby(c.index.year).prod() - 1,
                       "코스피": (1 + ks.fillna(0)).groupby(c.index.year).prod() - 1})
    yr["차이"] = yr.iloc[:, 0] - yr.iloc[:, 1]
    yr.to_csv(RES / "v2_12A_kr_baseline.csv", encoding="utf-8-sig", float_format="%.4f")
    nb = len(k.get("breaks", []))
    p(f"국내 load(): {c.shape[1]:,}종목(상장폐지 포함), {c.index[0].date()}~{c.index[-1].date()}, 수정주가 보정 {nb:,}건, "
      f"가격제한폭 초과 일수익 {over}건")
    p(f"  동일가중 vs 코스피 일수익 상관 {ew.corr(ks):.3f}, 연수익 차이 평균 {yr['차이'].mean():+.1%}, "
      f"최대 {yr['차이'].max():+.1%}({yr['차이'].idxmax()}) 최소 {yr['차이'].min():+.1%}({yr['차이'].idxmin()})")
    top = ew.dropna().sort_values()
    p("  동일가중 일수익 하위 5일: " + ", ".join(f"{d.date()} {v:.1%}" for d, v in top.head(5).items()))
    p("  동일가중 일수익 상위 5일: " + ", ".join(f"{d.date()} {v:.1%}" for d, v in top.tail(5)[::-1].items()))
    p(f"  변동성: 동일가중 {ew.std() * np.sqrt(252):.1%} / 코스피 {ks.std() * np.sqrt(252):.1%} "
      f"(배수 {ew.std() / ks.std():.2f})")


def events_robust(A):
    p("== B 첫 도달 이벤트 강건성 ==")
    us, fg, kr = A["us"], A["fg"], A["kr"]
    rows = []
    pxs = {"S&P500": us["spx"].ffill(), "나스닥100": us["ndx"].ffill()}
    for low in (5, 10, 15):
        ev_all = C.first_reach(fg["fg6"], low=low, rearm=25)
        vix_at = us["vix"].reindex(ev_all)
        for vth in (None, 20, 25, 30):
            groups = {"전부": ev_all} if vth is None else {
                f"조용(VIX<{vth})": ev_all[(vix_at < vth).values], f"시끄러움(VIX≥{vth})": ev_all[(vix_at >= vth).values]}
            if vth is not None and low != 10:
                continue
            for gname, evs in groups.items():
                for pname, (a, b) in list(L.PERIODS.items())[:3]:
                    e = evs[(evs >= a) & (evs <= b)]
                    for iname, px in pxs.items():
                        px3 = C.lev3(px, us["DFF"])
                        t = C.event_table(e, px, px3)
                        base = C.any_day(px.loc[:b], px3.loc[:b], start=a)
                        x = t["12개월"].dropna() if len(t) else pd.Series(dtype=float)
                        rows.append({"문턱": low, "구분": gname, "기간": pname, "지수": iname, "이벤트": len(e),
                                     "12개월 n": len(x), "12개월 중간값": x.median() if len(x) else np.nan,
                                     "12개월 상승비율": (x > 0).mean() if len(x) else np.nan,
                                     "아무 날 12개월 중간값": base["12개월"].median(),
                                     "6개월 추가하락 중간값": t["추가하락_1배"].median() if len(t) else np.nan,
                                     "아무 날 추가하락 중간값": base["추가하락_1배"].median(),
                                     "바닥 수": int(t.loc[t["완전한 6개월"], "바닥"].sum()) if len(t) else 0})
                    # 코스피: 미국 신호일 다음 한국 거래일(신호 다음 날 이후 첫 날)에 진입
                    kp = kr["kospi"].ffill()
                    kidx = kp.index
                    ke = []
                    for dd in e:
                        j = kidx.searchsorted(dd + pd.Timedelta(days=1))
                        if j < len(kidx):
                            ke.append(kidx[j])
                    ke = pd.DatetimeIndex(ke)
                    kp3 = C.lev3(kp, kr["DFF"])
                    t = C.event_table(ke, kp, kp3, entry_lag=1)
                    base = C.any_day(kp.loc[:b], kp3.loc[:b], start=a)
                    x = t["12개월"].dropna() if len(t) else pd.Series(dtype=float)
                    rows.append({"문턱": low, "구분": gname, "기간": pname, "지수": "코스피", "이벤트": len(ke),
                                 "12개월 n": len(x), "12개월 중간값": x.median() if len(x) else np.nan,
                                 "12개월 상승비율": (x > 0).mean() if len(x) else np.nan,
                                 "아무 날 12개월 중간값": base["12개월"].median(),
                                 "6개월 추가하락 중간값": t["추가하락_1배"].median() if len(t) else np.nan,
                                 "아무 날 추가하락 중간값": base["추가하락_1배"].median(),
                                 "바닥 수": int(t.loc[t["완전한 6개월"], "바닥"].sum()) if len(t) else 0})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_12B_events_robust.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for _, r in T.iterrows():
        if r["구분"] == "전부" or r["기간"] == "전체":
            p(f"[문턱 {r['문턱']} {r['구분']} {r['기간']} {r['지수']}] 이벤트 {r['이벤트']}, 12개월 중간값 "
              f"{r['12개월 중간값']:.1%}(상승 {r['12개월 상승비율']:.0%}, n {r['12개월 n']}) vs 아무 날 {r['아무 날 12개월 중간값']:.1%}; "
              f"6개월 추가하락 {r['6개월 추가하락 중간값']:.1%} vs {r['아무 날 추가하락 중간값']:.1%}; 바닥 {r['바닥 수']}")
    return T


def strategies(A):
    p("== C 타이밍 전략 강건성 ==")
    us, fl, kr, d = A["us"], A["fl"], A["kr"], A["d"]
    sigs = {"VIX 기간구조(비율<1)": L.sig_vix_term(us),
            "신용 1년 상위10% 현금": L.sig_credit(fl),
            "체크리스트 3/4 현금(월)": L.sig_checklist(d)}
    rows, rets = [], {}
    for sn, s in sigs.items():
        for iname, px, rate, s2 in (("S&P500", us["spx"], us["DFF"], s), ("나스닥100", us["ndx"], us["DFF"], s),
                                    ("코스피", kr["kospi"], A["kr_rate"], L.us_to_kr(s, kr.index))):
            levs = [("1배", px.ffill())] + ([("3배", C.lev3(px.ffill(), us["DFF"]))] if iname != "코스피" else [])
            for lev, pp in levs:
                for pname, (a, b) in L.PERIODS.items():
                    for cm in (1, 2):
                        r, pos, bh, rr = L.run(s2, pp, rate, a, b, cost=C.COST * cm)
                        m = L.met(r, bh, rr, pos)
                        mb = L.met(bh, None, rr)
                        rows.append({"전략": sn, "지수": iname, "배수": lev, "기간": pname, "비용배수": cm, **m,
                                     "보유 CAGR": mb["CAGR"], "보유 MDD": mb["MDD"], "보유 샤프": mb["샤프"],
                                     "CAGR 차이": m["CAGR"] - mb["CAGR"]})
                        if pname == "전체" and cm == 1:
                            rets[f"{sn}|{iname}|{lev}"] = r
                            rets[f"보유|{iname}|{lev}"] = bh
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_12C_strat_robust.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    pd.DataFrame(rets).to_pickle(RES / "v2_12C_rets.pkl")
    for _, r in T[T["배수"] == "1배"].iterrows():
        if r["비용배수"] == 2 and r["기간"] != "전체":
            continue
        p(f"[{r['전략']} | {r['지수']} {r['배수']} | {r['기간']} | 비용 {r['비용배수']}배] CAGR {r['CAGR']:.1%}"
          f"(보유 {r['보유 CAGR']:.1%}), MDD {r['MDD']:.1%}({r['보유 MDD']:.1%}), 샤프 {r['샤프']:.2f}({r['보유 샤프']:.2f}), "
          f"알파 t {r['알파 t값']:.2f}, 회전 {r['연 회전율']:.1f}")
    return T


def main():
    A = L.load_all()
    baseline(A)
    events_robust(A)
    strategies(A)
    (RES / "v2_12_base_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
