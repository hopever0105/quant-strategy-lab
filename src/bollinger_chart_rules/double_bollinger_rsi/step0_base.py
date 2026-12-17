# -*- coding: utf-8 -*-
"""기본 실행: 기준값 점검(대기열 규칙 9) + 데이터 검사 + 매매법 3개 영상 규칙 그대로 (한국·미국, 2000~)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kl_lib as K  # noqa: E402

OUT = []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def baseline(mk_kr, mk_us):
    p("== 기준값 점검 ==")
    # 미국: SPY 한 종목을 첫날 사서 끝까지 보유 → 포트폴리오 엔진 CAGR vs 직접
    spy = mk_us["idx"].dropna()
    spy = spy.loc["2000-02-01":]
    yrs = (len(spy) - 1) / 252
    direct = (spy.iloc[-1] / spy.iloc[0]) ** (1 / yrs) - 1
    fake = dict(C=pd.DataFrame({"SPY": spy}), rf=pd.Series(0.0, index=spy.index), cost=0.0)
    tr = pd.DataFrame({"n": [0], "t": [0], "fill": [spy.iloc[0]], "t_part": [-1], "p_part": [np.nan],
                       "t_exit": [len(spy) + 5], "p_exit": [np.nan], "frac": [1.0], "prio": [0.0]})
    r, st, _ = K.portfolio(tr, fake, K=1)
    eng = (1 + r.iloc[1:]).prod() ** (1 / yrs) - 1
    p(f"SPY 매수 후 보유 CAGR(2000-02-01~): 직접 {direct:.4%} / 포트폴리오 엔진 {eng:.4%} → {'일치' if round(direct, 4) == round(eng, 4) else '불일치'}")
    # 비용: 1,000만 원 매수 → 비용 = 진입 금액 × 비용률
    idx = pd.date_range("2020-01-01", periods=3, freq="B")
    fake = dict(C=pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=idx), rf=pd.Series(0.0, index=idx), cost=0.0025)
    tr = pd.DataFrame({"n": [0], "t": [1], "fill": [100.0], "t_part": [-1], "p_part": [np.nan], "t_exit": [99],
                       "p_exit": [np.nan], "frac": [1.0], "prio": [0.0]})
    r, st, _ = K.portfolio(tr, fake, K=1)
    eng_won = -r.iloc[1] * (1 + 0.0025) * 1e7     # 엔진은 자본 E 중 E/(1+c)를 매수 → 매수 금액당 비용 = 손실률 × (1+c)
    p(f"비용: 1,000만 원 매수 × 0.25% = 25,000원 / 엔진 {eng_won:,.0f}원 → {'일치' if abs(eng_won - 25000) < 0.01 else '불일치'}")
    # 국내: 동일가중(유니버스) vs 코스피, 보정 건수
    C = mk_kr["C"]
    R = C.ffill().pct_change(fill_method=None).where(mk_kr["U"].reindex(C.index).fillna(False))
    ew = R.mean(axis=1).loc["2000-02-01":]
    ks = mk_kr["bench"].loc["2000-02-01":]
    yr = pd.DataFrame({"유니버스 동일가중": (1 + ew.fillna(0)).groupby(ew.index.year).prod() - 1,
                       "코스피": (1 + ks).groupby(ks.index.year).prod() - 1})
    yr["차이"] = yr.iloc[:, 0] - yr.iloc[:, 1]
    yr.to_csv(K.RES / "0_kr_baseline.csv", encoding="utf-8-sig", float_format="%.4f")
    p(f"국내 수정주가 보정 {mk_kr.get('n_breaks')}건(2-3 기록 4,088건과 비교), 유니버스(시총 상위 500) 동일가중 vs 코스피 일수익 상관 "
      f"{ew.corr(ks):.3f}, 연수익 차이 평균 {yr['차이'].mean():+.1%}, 최대 {yr['차이'].max():+.1%}({yr['차이'].idxmax()}), "
      f"최소 {yr['차이'].min():+.1%}({yr['차이'].idxmin()})")


def data_check(mk, name):
    C = mk["C"]
    U = mk["U"].reindex(C.index).fillna(False)
    r = C.ffill().pct_change(fill_method=None).where(U)
    if name == "KR":
        lim = mk["lim"]
        over = int(r.abs().gt(lim + 0.005, axis=0).sum().sum())
        p(f"[{name}] 유니버스 안 하루 수익률 가격제한폭 초과 {over}건")
    else:
        p(f"[{name}] 유니버스 안 하루 ±80% 이상(데이터 오류로 0 처리된 것) {mk.get('nbad')}건, ±50% 초과 {int((r.abs() > 0.5).sum().sum())}건")
    bad_ohlc = int(((mk["H"] < mk["L"]) & U).sum().sum())
    p(f"[{name}] 고가 < 저가 {bad_ohlc}건, 시가 없음 → 종가 대체 비율 {float(((mk['O'] == C) & U).sum().sum() / U.sum().sum()):.1%}")


def main():
    mk = {"KR": K.market("KR"), "US": K.market("US")}
    baseline(mk["KR"], mk["US"])
    rows = []
    for name in ("KR", "US"):
        data_check(mk[name], name)
        I = K.indicators(mk[name])
        for mn, fn in (("M1 더블 볼린저 눌림 돌파", K.setup_m1), ("M2 RSI 다이버전스+외부 밴드", K.setup_m2),
                       ("M3 BBRSI 0선", K.setup_m3)):
            S = fn(mk[name], I)
            tr = K.trade_returns(K.gen_trades(mk[name], S, start="2000-02-01"), mk[name]["cost"])
            tr.to_pickle(K.RES / f"0_trades_{name}_{mn[:2]}.pkl")
            r, st, taken = K.portfolio(tr, mk[name], K=20, start="2000-02-01")
            o = K.summarize(r, mk[name], st, tr, taken)
            # 거래 전체(자리 제한 없이) 평균
            m_all, t_all = K.mean_t(tr.ret)
            gross = tr.ret + 2 * mk[name]["cost"]
            m_g, t_g = K.mean_t(gross)
            o.update(전체거래수=len(tr), 전체거래평균=m_all, 전체거래t=t_all, 비용전평균=m_g, 비용전t=t_g,
                     손절비율=float((tr.p_exit <= tr.stop + 1e-9).mean()) if tr.stop.notna().any() else np.nan,
                     절반익절비율=float((tr.t_part >= 0).mean()))
            rows.append({"시장": name, "매매법": mn, **o})
            p(f"[{name} | {mn}] {K.fmt(o)} / 벤치 {o['벤치CAGR']:.1%}·{o['벤치MDD']:.1%}·{o['벤치샤프']:.2f}")
            p(f"    후보 거래 전체 {len(tr):,}건 평균 {m_all:.2%}(t {t_all:.2f}), 비용 전 {m_g:.2%}(t {t_g:.2f}), 손절 비율 {o['손절비율']:.0%}, "
              f"절반 익절 {o['절반익절비율']:.0%}")
            srt = r.sort_values()
            p("    포트폴리오 하위 5일: " + ", ".join(f"{d.date()} {v:.1%}" for d, v in srt.head(5).items()) +
              " / 상위 5일: " + ", ".join(f"{d.date()} {v:.1%}" for d, v in srt.tail(5)[::-1].items()))
            b = mk[name]["bench"].reindex(r.index)
            p(f"    변동성 배수(전략/지수) {r.std() / b.std():.2f}")
            pd.Series(r).to_pickle(K.RES / f"0_ret_{name}_{mn[:2]}.pkl")
    pd.DataFrame(rows).to_csv(K.RES / "0_base.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (K.RES / "0_base_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
