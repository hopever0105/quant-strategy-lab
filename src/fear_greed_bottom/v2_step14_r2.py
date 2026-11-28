# -*- coding: utf-8 -*-
"""보완 2회차 (보완 1 결과를 보고 떠오른 보완점 전부)

1 판단일 분산: 판단일 운을 없애려고 돈을 21조각으로 나눠 월말 0~20거래일 앞당긴 날에 각각 판단(비중 = 21개 평균).
  신용·VIX 기간구조도 같은 월 판단 21조각판을 만들어 매일 판단판과 비교
2 단계적 비중: 체크리스트 조건 수에 따라 주식 비중 1 − 조건 수/4 (0·25·50·75·100%), 21조각 판단
3 신호 결합: 체크리스트 21조각 + 신용 21조각 평균 / 둘 중 하나라도 위험이면 현금
4 표본 밖 파라미터 선택: 2007~2015에서 81개 설정 중 샤프 최고를 고르고 2016~에 적용 → 기본 설정·81개 중간값과 비교
5 배당 포함 기준: S&P500 대신 SPY, 나스닥100 대신 QQQ 수정종가(배당 재투자)로 다시 계산 + 요인 회귀
6 하락 구간별: S&P500 매수 후 보유 낙폭 15% 넘는 구간마다 고점→저점, 저점→6개월 동안 전략 수익과 저점 뒤 다시 주식으로 돌아온 날까지 거래일
7 3배 합성에 최종 후보 적용
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import data  # noqa: E402
import v2_lib as L  # noqa: E402

RES = L.RES
OUT = []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def tranche(raw_daily, n=21):
    return pd.concat([L.monthly_on(raw_daily, k) for k in range(n)], axis=1).mean(axis=1)


def one(sig, px, rate, a="2007-01-01", b="2026-12-31", cost=C.COST):
    r, pos, bh, rr = L.run(sig, px, rate, a, b, cost=cost)
    return L.met(r, bh, rr, pos), r, pos, bh, rr


def total_return_px(A):
    con = data.connect()
    q = data._q(con, "SELECT `날짜` d, `티커` t, `수정종가` a FROM us_price WHERE `티커` IN ('SPY','QQQ') AND `날짜`>=%s",
                ["2000-01-01"])
    con.close()
    q["d"] = pd.to_datetime(q["d"])
    q["a"] = pd.to_numeric(q["a"], errors="coerce")
    w = q.pivot_table(index="d", columns="t", values="a").sort_index()
    us = A["us"]
    return w.reindex(us.index).ffill()


def build_sigs(A):
    d, us, fl = A["d"], A["us"], A["fl"]
    cnt = L.conditions(d).sum(axis=1)
    raw_ck = (cnt < 3).astype(float)
    raw_cr = L.sig_credit(fl)
    raw_vx = L.sig_vix_term(us)
    S = {
        "체크리스트(월말)": L.sig_checklist(d),
        "체크리스트 21조각": tranche(raw_ck),
        "단계적 비중 21조각": tranche((1 - cnt / 4).astype(float)),
        "신용(매일)": raw_cr,
        "신용 21조각": tranche(raw_cr.fillna(1)),
        "VIX 기간구조(매일)": raw_vx,
        "VIX 기간구조 21조각": tranche(raw_vx.fillna(1)),
    }
    S["체크리스트+신용 평균 21조각"] = (S["체크리스트 21조각"] + S["신용 21조각"]) / 2
    S["체크리스트·신용 둘 중 하나면 현금 21조각"] = tranche((raw_ck * raw_cr.fillna(1)).astype(float))
    return S, cnt


def r1_main(A, S, TR):
    p("== 1·2·3 판단일 분산·단계적 비중·신호 결합 (가격지수, 1배) ==")
    us = A["us"]
    rows, rets = [], {}
    for iname, px in (("S&P500", us["spx"]), ("나스닥100", us["ndx"]), ("SPY(배당 포함)", TR["SPY"]),
                      ("QQQ(배당 포함)", TR["QQQ"])):
        for sn, s in S.items():
            for pname, (a, b) in list(L.PERIODS.items())[:3]:
                for cm in (1, 2):
                    m, r, pos, bh, rr = one(s, px, us["DFF"], a, b, cost=C.COST * cm)
                    mb = L.met(bh, None, rr)
                    rows.append({"지수": iname, "전략": sn, "기간": pname, "비용배수": cm, **m, "보유 CAGR": mb["CAGR"],
                                 "보유 MDD": mb["MDD"], "보유 샤프": mb["샤프"]})
                    if pname == "전체" and cm == 1:
                        rets[f"{sn}|{iname}"] = r
                        rets[f"보유|{iname}"] = bh
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_14_1_main.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    pd.DataFrame(rets).to_pickle(RES / "v2_14_rets.pkl")
    for _, r in T[(T["기간"] == "전체") & (T["비용배수"] == 1)].iterrows():
        p(f"[{r['지수']} | {r['전략']}] {L.fmt(r)} / 보유 {r['보유 CAGR']:.1%}·{r['보유 MDD']:.1%}·{r['보유 샤프']:.2f}")
    p("-- 기간 분할 샤프(전략/보유), 비용 2배 CAGR --")
    for (iname, sn), g in T.groupby(["지수", "전략"], sort=False):
        a = g[(g["기간"] == "2007~2015") & (g["비용배수"] == 1)].iloc[0]
        b = g[(g["기간"] == "2016~") & (g["비용배수"] == 1)].iloc[0]
        c2 = g[(g["기간"] == "전체") & (g["비용배수"] == 2)].iloc[0]
        p(f"[{iname} | {sn}] 2007~2015 {a['샤프']:.2f}/{a['보유 샤프']:.2f}, 2016~ {b['샤프']:.2f}/{b['보유 샤프']:.2f}, "
          f"비용 2배 CAGR {c2['CAGR']:.1%}, 알파 t {c2['알파 t값']:.2f}")
    return T, rets


def r4_oos(A):
    p("== 4 표본 밖 파라미터 선택(2007~2015에서 고르고 2016~에 적용) ==")
    d, us = A["d"], A["us"]
    rows = []
    for aw, cw, uw, fw in product((30, 50, 80), (42, 63, 126), (150, 200, 250), (42, 63, 126)):
        cnt = L.conditions(d, ad_win=aw, cr_win=cw, cu_win=uw, ff_lag=fw).sum(axis=1)
        s = tranche((cnt < 3).astype(float))
        for iname, px in (("S&P500", us["spx"]), ("나스닥100", us["ndx"])):
            m1, *_ = one(s, px, us["DFF"], "2007-01-01", "2015-12-31")
            m2, *_ = one(s, px, us["DFF"], "2016-01-01", "2026-12-31")
            rows.append({"설정": f"폭{aw}/신용{cw}/구리{uw}/금리{fw}", "지수": iname, "앞 샤프": m1["샤프"], "뒤 샤프": m2["샤프"],
                         "뒤 CAGR": m2["CAGR"], "뒤 MDD": m2["MDD"], "뒤 알파 t": m2["알파 t값"]})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_14_4_oos.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for iname, g in T.groupby("지수", sort=False):
        best = g.loc[g["앞 샤프"].idxmax()]
        dflt = g[g["설정"] == "폭50/신용63/구리200/금리63"].iloc[0]
        rho = g["앞 샤프"].corr(g["뒤 샤프"], method="spearman")
        _, _, _, bh, rr = one(pd.Series(1.0, index=us.index), us["spx" if iname == "S&P500" else "ndx"], us["DFF"],
                              "2016-01-01", "2026-12-31")
        mb = L.met(bh, None, rr)
        p(f"[{iname}] 앞에서 고른 설정 {best['설정']}(앞 샤프 {best['앞 샤프']:.2f}) → 뒤 샤프 {best['뒤 샤프']:.2f}, CAGR {best['뒤 CAGR']:.1%}, "
          f"MDD {best['뒤 MDD']:.1%}, 알파 t {best['뒤 알파 t']:.2f} / 기본 설정 뒤 샤프 {dflt['뒤 샤프']:.2f} / 81개 뒤 샤프 중간값 "
          f"{g['뒤 샤프'].median():.2f} / 보유 뒤 샤프 {mb['샤프']:.2f} / 앞·뒤 샤프 순위상관 {rho:.2f}, 뒤 샤프>보유 비율 {(g['뒤 샤프'] > mb['샤프']).mean():.0%}")
    return T


def r5_factor(A, S, TR):
    p("== 5 배당 포함 기준 요인 회귀(~2026-09-30) ==")
    us = A["us"]
    rows = []
    for sn in ("체크리스트 21조각", "신용 21조각", "VIX 기간구조 21조각", "체크리스트+신용 평균 21조각", "보유"):
        for iname, px in (("SPY(배당 포함)", TR["SPY"]), ("QQQ(배당 포함)", TR["QQQ"])):
            s = pd.Series(1.0, index=us.index) if sn == "보유" else S[sn]
            m, r, pos, bh, rr = one(s, px, us["DFF"], b="2026-09-30")
            out = L.factor_reg(bh if sn == "보유" else r, rr, A["ff"])
            for k, v in out.items():
                rows.append({"전략": sn, "지수": iname, "모형": k, **v})
            a, b = out["4요인"], out["4요인+시장제곱"]
            p(f"[{sn} | {iname}] 4요인 알파 {a['연 알파']:.1%}(t {a['알파 t']:.2f}), 시장 {a['시장 베타']:.2f}, 규모 {a['규모']:.2f}, 가치 {a['가치']:.2f}, "
              f"모멘텀 {a['모멘텀']:.2f}(t {a['모멘텀 t']:.1f}) / 시장제곱 t {b['시장제곱 t']:.2f}")
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_14_5_factor_tr.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    return T


def episodes(px, th=0.15):
    """매수 후 보유 낙폭이 th 넘는 구간: (고점일, 저점일, 회복일 또는 None)"""
    eq = px.dropna()
    peak = eq.cummax()
    dd = eq / peak - 1
    out, in_ep = [], False
    for d, v in dd.items():
        if not in_ep and v < 0:
            pk = peak.loc[:d].idxmax() if False else eq.loc[:d][eq.loc[:d] == peak.loc[d]].index[-1]
            in_ep, start, trough, tv = True, pk, d, v
        elif in_ep:
            if v < tv:
                trough, tv = d, v
            if v >= 0:
                if tv <= -th:
                    out.append((start, trough, d, tv))
                in_ep = False
    if in_ep and tv <= -th:
        out.append((start, trough, None, tv))
    return out


def r6_episodes(A, S):
    p("== 6 하락 구간별 (S&P500·나스닥100 가격지수, 낙폭 15% 이상) ==")
    us = A["us"]
    rows = []
    for iname, px in (("S&P500", us["spx"].ffill()), ("나스닥100", us["ndx"].ffill())):
        eps = episodes(px.loc["2007-01-01":])
        for sn in ("체크리스트 21조각", "체크리스트(월말)", "신용 21조각", "VIX 기간구조 21조각"):
            m, r, pos, bh, rr = one(S[sn], px, us["DFF"])
            eq, eqb = (1 + r).cumprod(), (1 + bh).cumprod()
            for (a, t, rec, tv) in eps:
                t6 = eq.index[min(eq.index.get_loc(t) + 126, len(eq) - 1)]
                after = pos.loc[t:]
                back = after[after >= 0.99]
                lag = (eq.index.get_loc(back.index[0]) - eq.index.get_loc(t)) if len(back) else np.nan
                rows.append({"지수": iname, "전략": sn, "고점": a.date(), "저점": t.date(), "보유 낙폭": tv,
                             "고점→저점 전략": eq.loc[t] / eq.loc[a] - 1, "고점→저점 보유": eqb.loc[t] / eqb.loc[a] - 1,
                             "저점→6개월 전략": eq.loc[t6] / eq.loc[t] - 1, "저점→6개월 보유": eqb.loc[t6] / eqb.loc[t] - 1,
                             "저점 날 주식 비중": pos.loc[t], "저점 뒤 100% 복귀 거래일": lag})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_14_6_episodes.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for iname in ("S&P500", "나스닥100"):
        g = T[(T["지수"] == iname) & (T["전략"] == "체크리스트 21조각")]
        for _, r in g.iterrows():
            p(f"[{iname} 체크리스트 21조각] {r['고점']}→{r['저점']} 보유 {r['고점→저점 보유']:.1%} vs 전략 {r['고점→저점 전략']:.1%}; "
              f"저점 뒤 6개월 보유 {r['저점→6개월 보유']:.1%} vs 전략 {r['저점→6개월 전략']:.1%}; 저점 날 비중 {r['저점 날 주식 비중']:.0%}, "
              f"100% 복귀 {r['저점 뒤 100% 복귀 거래일']}거래일")
    return T


def r7_lev(A, S):
    p("== 7 3배 합성 ==")
    us = A["us"]
    rows = []
    for iname, px in (("S&P500", us["spx"].ffill()), ("나스닥100", us["ndx"].ffill())):
        px3 = C.lev3(px, us["DFF"])
        for sn in ("체크리스트 21조각", "체크리스트+신용 평균 21조각", "단계적 비중 21조각", "신용 21조각"):
            for cm in (1, 2):
                m, r, pos, bh, rr = one(S[sn], px3, us["DFF"], cost=C.COST * cm)
                mb = L.met(bh, None, rr)
                rows.append({"지수": iname, "전략": sn, "비용배수": cm, **m, "보유 CAGR": mb["CAGR"], "보유 MDD": mb["MDD"],
                             "보유 샤프": mb["샤프"]})
                if cm == 1:
                    p(f"[{iname} 3배 | {sn}] {L.fmt(m)} / 3배 보유 {mb['CAGR']:.1%}·{mb['MDD']:.1%}·{mb['샤프']:.2f}")
    T = pd.DataFrame(rows)
    T.to_csv(RES / "v2_14_7_lev3.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    return T


def main():
    A = L.load_all()
    S, cnt = build_sigs(A)
    TR = total_return_px(A)
    which = sys.argv[1:] or ["1", "4", "5", "6", "7"]
    for w in which:
        if w == "1":
            r1_main(A, S, TR)
        elif w == "4":
            r4_oos(A)
        elif w == "5":
            r5_factor(A, S, TR)
        elif w == "6":
            r6_episodes(A, S)
        elif w == "7":
            r7_lev(A, S)
    (RES / f"v2_14_r2_summary_{''.join(which)}.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
