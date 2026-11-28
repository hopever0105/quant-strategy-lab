# -*- coding: utf-8 -*-
"""보완 1회차 (기본 실행을 보고 떠오른 보완점 전부)

1 체크리스트 판단일 민감도: 매달 마지막 거래일에서 0~20거래일 앞당긴 날 판단(21개) + 매주 금요일 + 매일
2 파라미터 주변값: 체크리스트 창(시장 폭 30·50·80, 신용 42·63·126, 구리 150·200·250, 금리 42·63·126) × 문턱 2·3,
  신용 필터 분위 0.80~0.95 × 창 126·252·504, VIX 비율 문턱 0.90~1.05 × 연속 확인 1·3·5일
3 무작위 대조: 전략 보유/현금 상태열을 무작위로 원형 이동(252일 이상)한 1,000개 → 같은 비중·같은 전환 횟수에서 운인지
4 요인 회귀: Fama-French 3요인+모멘텀(일, ~2026-09-30), Newey-West t, Treynor-Mazuy 시장 제곱항(타이밍 능력)
5 체크리스트 조건 빼보기: 4개 중 하나씩 빼고 3개 중 2개 이상 현금 / 조건 하나만
6 코스피 체크리스트: 시장 폭을 국내 전체 종목(상장폐지 포함)으로 바꾼 판
7 첫 도달 이벤트 무작위 검정: 35개 날짜를 무작위로 2,000번 뽑은 12개월 중간값 분포 안 백분위 + 60거래일 안 이벤트를 한 묶음으로 본 독립 구간 수
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import v2_lib as L  # noqa: E402

RES = L.RES
OUT = []
RNG = np.random.default_rng(20261123)


def p(s):
    OUT.append(s)
    print(s, flush=True)


def one(sig, px, rate, a="2007-01-01", b="2026-12-31", cost=C.COST):
    r, pos, bh, rr = L.run(sig, px, rate, a, b, cost=cost)
    return L.met(r, bh, rr, pos), r, pos, bh, rr


def r1_offsets(A):
    p("== 1 체크리스트 판단일 민감도 ==")
    d, us = A["d"], A["us"]
    rows = []
    for iname, px in (("S&P500", us["spx"]), ("나스닥100", us["ndx"])):
        for off in list(range(0, 21)) + ["주", "일"]:
            if off == "주":
                s = L.sig_checklist(d, freq="W")
            elif off == "일":
                s = L.sig_checklist(d, freq="D")
            else:
                s = L.sig_checklist(d, offset=off)
            m, *_ = one(s, px, us["DFF"])
            rows.append({"지수": iname, "판단일": off, **m})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_13_1_offsets.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for iname in ("S&P500", "나스닥100"):
        x = T[(T["지수"] == iname) & T["판단일"].apply(lambda v: isinstance(v, int))]
        p(f"[{iname}] 월 판단 21개: CAGR 중간값 {x['CAGR'].median():.1%}(최소 {x['CAGR'].min():.1%}, 최대 {x['CAGR'].max():.1%}), "
          f"샤프 중간값 {x['샤프'].median():.2f}({x['샤프'].min():.2f}~{x['샤프'].max():.2f}), MDD 중간값 {x['MDD'].median():.1%}"
          f"({x['MDD'].min():.1%}~{x['MDD'].max():.1%}), 알파 t 중간값 {x['알파 t값'].median():.2f}({x['알파 t값'].min():.2f}~{x['알파 t값'].max():.2f}), "
          f"마지막 거래일(0) 샤프 순위 {int((x['샤프'] > x.iloc[0]['샤프']).sum()) + 1}/21")
        for v in ("주", "일"):
            r = T[(T["지수"] == iname) & (T["판단일"] == v)].iloc[0]
            p(f"  {v} 판단: {L.fmt(r)}")
    return T


def r2_params(A):
    p("== 2 파라미터 주변값 ==")
    d, us, fl = A["d"], A["us"], A["fl"]
    rows = []
    bhm = {}
    for iname, px in (("S&P500", us["spx"]), ("나스닥100", us["ndx"])):
        _, _, _, bh, rr = one(pd.Series(1.0, index=us.index), px, us["DFF"])
        bhm[iname] = L.met(bh, None, rr)
    for aw, cw, uw, fw in product((30, 50, 80), (42, 63, 126), (150, 200, 250), (42, 63, 126)):
        cnt = L.conditions(d, ad_win=aw, cr_win=cw, cu_win=uw, ff_lag=fw).sum(axis=1)
        for k in (2, 3):
            s = L.monthly_on((cnt < k).astype(float))
            for iname, px in (("S&P500", us["spx"]), ("나스닥100", us["ndx"])):
                m, *_ = one(s, px, us["DFF"])
                rows.append({"전략": "체크리스트", "설정": f"폭{aw}/신용{cw}/구리{uw}/금리{fw}/문턱{k}", "문턱": k,
                             "지수": iname, **m, "보유 샤프": bhm[iname]["샤프"], "보유 MDD": bhm[iname]["MDD"]})
    for q, w in product((0.80, 0.85, 0.90, 0.95), (126, 252, 504)):
        s = L.sig_credit(fl, q=q, win=w)
        for iname, px in (("S&P500", us["spx"]), ("나스닥100", us["ndx"])):
            m, *_ = one(s, px, us["DFF"])
            rows.append({"전략": "신용", "설정": f"분위{q:.2f}/창{w}", "지수": iname, **m,
                         "보유 샤프": bhm[iname]["샤프"], "보유 MDD": bhm[iname]["MDD"]})
    for th, cf in product((0.90, 0.95, 1.00, 1.05), (1, 3, 5)):
        s = L.sig_vix_term(us, th=th, confirm=cf)
        for iname, px in (("S&P500", us["spx"]), ("나스닥100", us["ndx"])):
            m, *_ = one(s, px, us["DFF"])
            rows.append({"전략": "VIX 기간구조", "설정": f"문턱{th:.2f}/확인{cf}일", "지수": iname, **m,
                         "보유 샤프": bhm[iname]["샤프"], "보유 MDD": bhm[iname]["MDD"]})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_13_2_params.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for (sn, iname), g in T.groupby(["전략", "지수"], sort=False):
        subs = [("", g)] if sn != "체크리스트" else [(f" 문턱{k}", g[g["문턱"] == k]) for k in (2, 3)]
        for lab, x in subs:
            p(f"[{sn}{lab} | {iname}] 설정 {len(x)}개: 샤프 중간값 {x['샤프'].median():.2f}(보유 {x['보유 샤프'].iloc[0]:.2f}, "
              f"보유보다 높은 비율 {(x['샤프'] > x['보유 샤프']).mean():.0%}), CAGR 중간값 {x['CAGR'].median():.1%}, "
              f"MDD 중간값 {x['MDD'].median():.1%}(보유 {x['보유 MDD'].iloc[0]:.1%}), 알파 t 중간값 {x['알파 t값'].median():.2f}, "
              f"t>1.65 비율 {(x['알파 t값'] > 1.65).mean():.0%}, 최고 샤프 {x['샤프'].max():.2f}({x.loc[x['샤프'].idxmax(), '설정']})")
    return T


def base_sigs(A):
    return {"VIX 기간구조": L.sig_vix_term(A["us"]), "신용 1년 상위10%": L.sig_credit(A["fl"]),
            "체크리스트 3/4(월)": L.sig_checklist(A["d"])}


def r3_random(A, n=1000):
    p("== 3 무작위 대조(상태열 원형 이동 1,000개) ==")
    us = A["us"]
    rows = []
    for sn, s in base_sigs(A).items():
        for iname, px in (("S&P500", us["spx"]), ("나스닥100", us["ndx"])):
            m, r, pos, bh, rr = one(s, px, us["DFF"])
            st = s.reindex(bh.index).ffill().fillna(1).values
            N = len(st)
            ar = px.ffill().pct_change().reindex(bh.index)
            sh, md, cg = [], [], []
            for _ in range(n):
                k = RNG.integers(252, N - 252)
                s2 = pd.Series(np.roll(st, k), index=bh.index)
                r2, pos2 = C.backtest(s2, ar, rr)
                mm = C.metrics(r2, None, rr)
                sh.append(mm["샤프"]); md.append(mm["MDD"]); cg.append(mm["CAGR"])
            sh, md, cg = map(np.array, (sh, md, cg))
            rows.append({"전략": sn, "지수": iname, "샤프": m["샤프"], "무작위 샤프 중간값": np.median(sh),
                         "샤프 백분위": (sh < m["샤프"]).mean() * 100, "MDD": m["MDD"], "무작위 MDD 중간값": np.median(md),
                         "MDD 백분위(얕을수록 높음)": (md < m["MDD"]).mean() * 100, "CAGR": m["CAGR"],
                         "무작위 CAGR 중간값": np.median(cg), "CAGR 백분위": (cg < m["CAGR"]).mean() * 100,
                         "주식 비중": m["주식 비중 평균"]})
            rr_ = rows[-1]
            p(f"[{sn} | {iname}] 비중 {rr_['주식 비중']:.0%}: 샤프 {rr_['샤프']:.2f} vs 무작위 중간값 {rr_['무작위 샤프 중간값']:.2f} "
              f"(백분위 {rr_['샤프 백분위']:.0f}), MDD {rr_['MDD']:.1%} vs {rr_['무작위 MDD 중간값']:.1%}(백분위 {rr_['MDD 백분위(얕을수록 높음)']:.0f}), "
              f"CAGR {rr_['CAGR']:.1%} vs {rr_['무작위 CAGR 중간값']:.1%}(백분위 {rr_['CAGR 백분위']:.0f})")
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_13_3_random.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    return T


def r4_factor(A):
    p("== 4 요인 회귀(FF 3요인+모멘텀, ~2026-09-30, Newey-West 5일) ==")
    us = A["us"]
    rows = []
    for sn, s in list(base_sigs(A).items()) + [("매수 후 보유", pd.Series(1.0, index=us.index))]:
        for iname, px in (("S&P500", us["spx"]), ("나스닥100", us["ndx"])):
            m, r, pos, bh, rr = one(s, px, us["DFF"], b="2026-09-30")
            rr_ = bh if sn == "매수 후 보유" else r
            out = L.factor_reg(rr_, rr, A["ff"])
            for k, v in out.items():
                rows.append({"전략": sn, "지수": iname, "모형": k, **v})
            a, b = out["4요인"], out["4요인+시장제곱"]
            p(f"[{sn} | {iname}] 4요인 알파 {a['연 알파']:.1%}(t {a['알파 t']:.2f}), 시장 {a['시장 베타']:.2f}, 규모 {a['규모']:.2f}(t {a['규모 t']:.1f}), "
              f"가치 {a['가치']:.2f}(t {a['가치 t']:.1f}), 모멘텀 {a['모멘텀']:.2f}(t {a['모멘텀 t']:.1f}) / 시장제곱 {b['시장제곱']:.2f}(t {b['시장제곱 t']:.2f}), "
              f"그때 알파 {b['연 알파']:.1%}(t {b['알파 t']:.2f})")
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_13_4_factor.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    return T


def r5_ablation(A):
    p("== 5 체크리스트 조건 빼보기 ==")
    d, us = A["d"], A["us"]
    cond = L.conditions(d)
    rows = []
    sets = {"4개 중 3개(기본)": (list(cond.columns), 3)}
    for c in cond.columns:
        rest = [x for x in cond.columns if x != c]
        sets[f"'{c}' 빼고 3개 중 2개"] = (rest, 2)
        sets[f"'{c}' 빼고 3개 모두"] = (rest, 3)
        sets[f"'{c}' 하나만"] = ([c], 1)
    for nm, (cols, k) in sets.items():
        s = L.monthly_on((cond[cols].sum(axis=1) < k).astype(float))
        for iname, px in (("S&P500", us["spx"]), ("나스닥100", us["ndx"])):
            m, *_ = one(s, px, us["DFF"])
            rows.append({"조합": nm, "지수": iname, **m})
            p(f"[{nm} | {iname}] {L.fmt(m)}")
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_13_5_ablation.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    return T


def r6_kospi(A):
    p("== 6 코스피 체크리스트(국내 시장 폭) ==")
    d, us, kr = A["d"], A["us"], A["kr"]
    cond_us = L.conditions(d)
    ad = (kr["b_adv"] - kr["b_dec"]).fillna(0).cumsum()
    kr_b = (ad < ad.rolling(50, min_periods=45).mean()).astype(float)
    kr_b = kr_b.where(kr["b_n"].notna()).ffill()      # 2026-10-22 이후는 마지막 값 유지(패널 끝)
    other = L.us_to_kr(cond_us[["신용 확대", "구리 200일선 아래", "기준금리 상승"]].astype(float), kr.index)
    cnt_kr = other.sum(axis=1) + kr_b
    rows = []
    variants = {"미국 시장 폭(기본)": L.us_to_kr(L.sig_checklist(d), kr.index),
                "국내 시장 폭 3/4(월)": L.monthly_on((cnt_kr < 3).astype(float)),
                "국내 시장 폭 2/4(월)": L.monthly_on((cnt_kr < 2).astype(float))}
    for vn, s in variants.items():
        for a, b, pn in (("2007-01-01", "2026-12-31", "전체"), ("2007-01-01", "2015-12-31", "2007~2015"),
                         ("2016-01-01", "2026-12-31", "2016~")):
            m, r, pos, bh, rr = one(s, kr["kospi"], A["kr_rate"], a, b)
            mb = L.met(bh, None, rr)
            rows.append({"판": vn, "기간": pn, **m, "보유 CAGR": mb["CAGR"], "보유 MDD": mb["MDD"], "보유 샤프": mb["샤프"]})
            p(f"[코스피 {vn} | {pn}] {L.fmt(m)} / 보유 CAGR {mb['CAGR']:.1%}, MDD {mb['MDD']:.1%}, 샤프 {mb['샤프']:.2f}")
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_13_6_kospi.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    return T


def r7_event_random(A, n=2000):
    p("== 7 첫 도달 이벤트 무작위 검정 ==")
    us, fg = A["us"], A["fg"]
    ev = C.first_reach(fg["fg6"], low=10, rearm=25)
    # 독립 구간: 직전 이벤트와 60거래일 이상 떨어지면 새 묶음
    idx = us.index
    pos = np.array([idx.get_loc(x) for x in ev])
    grp = np.concatenate([[0], np.cumsum(np.diff(pos) > 60)])
    p(f"이벤트 {len(ev)}개 → 60거래일 묶음 {grp.max() + 1}개 독립 구간")
    rows = []
    for iname, px in (("S&P500", us["spx"].ffill()), ("나스닥100", us["ndx"].ffill())):
        f12 = (px.shift(-253) / px.shift(-1) - 1).loc["2007-01-01":].dropna()    # 다음 날 진입, 252일 보유
        evv = f12.reindex(ev).dropna()
        med = evv.median()
        pool = f12.values
        sims = np.median(RNG.choice(pool, size=(n, len(evv)), replace=True), axis=1)
        # 묶음 첫 이벤트만
        firsts = ev[np.r_[True, np.diff(grp) > 0]]
        evf = f12.reindex(firsts).dropna()
        sims_f = np.median(RNG.choice(pool, size=(n, len(evf))), axis=1)
        rows.append({"지수": iname, "이벤트 수": len(evv), "12개월 중간값": med, "무작위 중간값의 중간값": np.median(sims),
                     "백분위": (sims < med).mean() * 100, "묶음 첫 이벤트 수": len(evf), "묶음 12개월 중간값": evf.median(),
                     "묶음 백분위": (sims_f < evf.median()).mean() * 100})
        r = rows[-1]
        p(f"[{iname}] 35개 이벤트 12개월 중간값 {med:.1%} → 무작위 같은 수 날짜 중간값 분포에서 백분위 {r['백분위']:.0f} "
          f"(무작위 중간값 {r['무작위 중간값의 중간값']:.1%}); 묶음 첫 이벤트 {len(evf)}개 {evf.median():.1%} 백분위 {r['묶음 백분위']:.0f}")
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_13_7_event_random.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    return T


def main():
    A = L.load_all()
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7"]
    fns = {"1": r1_offsets, "2": r2_params, "3": r3_random, "4": r4_factor, "5": r5_ablation, "6": r6_kospi,
           "7": r7_event_random}
    for w in which:
        fns[w](A)
    (RES / f"v2_13_r1_summary_{''.join(which)}.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
