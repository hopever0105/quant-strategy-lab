# -*- coding: utf-8 -*-
"""보완 2 (보완 1 결과를 보고 떠오른 보완점 전부)
1) 요인 회귀(자리20·동일가중): 미국 P2·P1 목표 없음의 플러스가 시장·모멘텀 노출인지 — 한국(시장·규모·12-1 모멘텀·1개월 반전, 직접 만듦),
   미국(Fama-French 5요인 + 모멘텀 + 1개월 반전). 요인 함수는 double_bollinger_rsi/step3_rev3.py 의 kr_factors·us_factors 재사용.
2) 공정한 기준가 대조: 보완 1의 '최저가 + 3%'는 상승 추세와 겹치지 않아 표본이 없었음 → 같은 창(t−120~t−5)에서 '거래량이 가장 작은 날'의 저가~고가.
   기본 목표·목표 없음 둘 다.
3) 국면 필터(지수 200일선 위): P2 기본·P2 왜곡 없음·P1 목표 없음·P2 근처 10% + 왜곡 청산 없음.
4) 청산이 의미 있는지: P2 / P2 왜곡 없음을 '20일 보유만'(다른 청산 없음)과 비교.
5) 한국 시봉 근사 B(2023-11-15 ~ 2026-10-22): 매수·매도 거래량을 시봉 틱 규칙(B1)·시봉 종가 위치(B2)로 바꾼 P2 vs 일봉 근사 A vs 왜곡 없음, 같은 기간.
   그리고 근사 A와 B1이 '매수 > 매도' 판단에서 얼마나 일치하는지.
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mb_lib as M  # noqa: E402
import data_b as DB  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("mb_step0", HERE / "step0_base.py")
KF = _load("kl_step3", M.STRAT / "bollinger_chart_rules/double_bollinger_rsi" / "step3_rev3.py")
OUT, FAC, HB = [], [], []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save():
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "2_rev2_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FAC).to_csv(M.RES / "2_rev2_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(HB).to_csv(M.RES / "2_rev2_hourlyB.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "2_rev2_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


def freg(name, tag, kind, r, f, cols):
    d = pd.concat([r.rename("r"), f], axis=1, join="inner").dropna()
    m = sm.OLS(d["r"] - d["RF"], sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    row = {"시장": name, "설정": tag, "방식": kind, "알파(연)": m.params["const"] * 252, "알파t": m.tvalues["const"], "R2": m.rsquared,
           "표본": len(d)}
    for c in cols:
        row[c] = m.params[c]
        row[c + "_t"] = m.tvalues[c]
    FAC.append(row)
    p(f"    요인 회귀({kind}): 알파 {row['알파(연)']:+.1%}(t {row['알파t']:.2f}), R² {row['R2']:.2f} / " +
      ", ".join(f"{c} {row[c]:+.2f}({row[c + '_t']:.1f})" for c in cols))


def run(name, mk, S, tag, cost, f, cols, filt=None):
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    if filt is not None:
        tr = tr[filt(tr)].reset_index(drop=True)
    n0 = len(S0.OUT)
    row = S0.evaluate(name, mk, tr, tag, cost, "2")
    OUT.extend(S0.OUT[n0:])
    if row is not None:
        mv, tv = BS1.random_vol(tr, mk)
        p(f"    변동성 맞춘 무작위 대조: {mv:+.2%}(t {tv:.2f})")
        row["변동성무작위"], row["변동성무작위t"] = mv, tv
        k = M.key(tag)
        for kind, pre in (("자리20", "2_ret20"), ("동일가중", "2_retew")):
            r = pd.read_pickle(M.RES / f"{pre}_{name}_{k}.pkl")
            freg(name, tag, kind, r, f, cols)
    save()
    return tr


BS1 = _load("bu_step1", M.STRAT / "bollinger_chart_rules/band_upgrade" / "step1_rev1.py")


def sub_stats(tr, mk, cost):
    if len(tr) < 30:
        return dict(후보=len(tr))
    a, b = K.mean_t(tr.ret + 2 * cost)
    ds = M.date_stats(tr)
    own, rnd, _, _ = R2.random_close(tr, mk)
    ok = ~np.isnan(own) & ~np.isnan(rnd)
    e, f = K.mean_t(pd.Series(own[ok] - rnd[ok])) if ok.sum() > 2 else (np.nan, np.nan)
    return dict(후보=len(tr), 보유=tr.hold.mean(), 비용전=a, 비용전t=b, 비용뒤=a - 2 * cost, 날짜평균=ds["날짜평균"], 날짜t=ds["날짜t"],
                날짜NWt=ds["날짜NWt"], 무작위차이=e, 무작위t=f)


def hourly_b(mk, I, cost):
    p("\n===== 한국 시봉 근사 B (2023-11-15 ~ 2026-10-22) =====")
    hb = DB.build()
    p(f"  근사 B 검사: {hb['check']}")
    idx, cl = mk["C"].index, mk["C"].columns
    B1 = hb["B1"].reindex(index=idx, columns=cl)
    B2 = hb["B2"].reindex(index=idx, columns=cl)
    a0, a1 = "2023-11-15", "2026-10-22"
    have = B1.notna()
    A = I["buyA"].where(have)
    U = mk["U"].reindex(idx).fillna(False) & mk["C"].notna()
    base = M.trend(I) & ((I["C"] / I["mw"] - 1) <= 0.05) & (I["C"] < I["O"]) & U & have
    bb = base.loc[a0:a1]
    a_buy = (A > 0.5).loc[a0:a1][bb]
    b_buy = (B1 > 0.5).loc[a0:a1][bb]
    b2_buy = (B2 > 0.5).loc[a0:a1][bb]
    va, vb, vb2 = a_buy.stack(), b_buy.stack(), b2_buy.stack()
    agree = float((va == vb).mean())
    p(f"  상승 추세·MVWAP 근처 음봉 {len(va):,}종목일: 근사 A 매수 우세 {va.mean():.1%}, B1 {vb.mean():.1%}, B2 {vb2.mean():.1%}, "
      f"A·B1 일치 {agree:.1%}, A·B2 일치 {float((va == vb2).mean()):.1%}, 일중 상관(A vs B1 매수 비율) "
      f"{float(pd.Series(A.loc[a0:a1].values.ravel()).corr(pd.Series(B1.loc[a0:a1].values.ravel()))):.3f}")
    HB.append({"설정": "판단 일치", "표본": len(va), "A매수우세": va.mean(), "B1매수우세": vb.mean(), "B2매수우세": vb2.mean(),
               "A_B1일치": agree, "A_B2일치": float((va == vb2).mean())})
    for tag, kw in (("P2 근사 A", dict()), ("P2 근사 B1 시봉 틱", dict(buy=B1)), ("P2 근사 B2 시봉 종가위치", dict(buy=B2)),
                    ("P2 왜곡 없음", dict(need_dist=False)), ("P2 근사 B1 반대(매도 우세 음봉)", dict(buy=1 - B1))):
        S = M.setup_p2(mk, I, **kw)
        if "buy" in kw or tag == "P2 왜곡 없음" or tag == "P2 근사 A":
            S["setup"] = S["setup"] & have
        tr = K.trade_returns(M.gen_trades(mk, S, start=a0, end=a1), cost)
        st = sub_stats(tr, mk, cost)
        HB.append({"설정": tag, **st})
        if st["후보"] >= 30:
            p(f"  [{tag}] 후보 {st['후보']:,}건, 보유 {st['보유']:.1f}일, 비용 전 {st['비용전']:+.2%}(t {st['비용전t']:.2f}), 비용 뒤 {st['비용뒤']:+.2%}"
              f" / 진입일 단위 비용 뒤 {st['날짜평균']:+.2%}(NW {st['날짜NWt']:.2f}) / 무작위 차이 {st['무작위차이']:+.2%}(t {st['무작위t']:.2f})")
        else:
            p(f"  [{tag}] 후보 {st['후보']}건 — 표본 부족")
        save()


def main():
    for name in ("KR", "US"):
        mk = M.market(name)
        I = M.ind(mk)
        cost = mk["cost"]
        idx = mk["C"].index
        ix = mk["idx"]
        regime = (ix > ix.rolling(200, min_periods=200).mean()).reindex(idx).fillna(False).values
        f, cols = KF.kr_factors(mk) if name == "KR" else KF.us_factors(mk)
        p(f"\n===== {name} / 요인 {cols} =====")
        up = lambda tr: regime[tr.t.values - 1]
        # 1) 요인 회귀(주요 설정)
        run(name, mk, M.setup_p1(mk, I), "P1 기본", cost, f, cols)
        run(name, mk, M.setup_p1(mk, I, tgt=None), "P1 대칭 목표 없음", cost, f, cols)
        run(name, mk, M.setup_p2(mk, I), "P2 기본", cost, f, cols)
        run(name, mk, M.setup_p2(mk, I, need_dist=False), "P2 왜곡 없음", cost, f, cols)
        # 2) 공정한 기준가 대조
        zlh = M.zone_minvol(I)
        run(name, mk, M.setup_p1(mk, I, zlh=zlh), "P1 범위 거래량 최소 날", cost, f, cols)
        run(name, mk, M.setup_p1(mk, I, zlh=zlh, tgt=None), "P1 범위 거래량 최소 날 목표 없음", cost, f, cols)
        # 3) 국면 필터
        run(name, mk, M.setup_p2(mk, I), "P2 국면 위", cost, f, cols, up)
        run(name, mk, M.setup_p2(mk, I, need_dist=False), "P2 왜곡 없음 국면 위", cost, f, cols, up)
        run(name, mk, M.setup_p1(mk, I, tgt=None), "P1 목표 없음 국면 위", cost, f, cols, up)
        run(name, mk, M.setup_p2(mk, I, near=0.10, exit_rule=None), "P2 근처10% 왜곡청산 없음 국면 위", cost, f, cols, up)
        # 4) 20일 보유만
        S = M.setup_p2(mk, I, exit_rule=None, maxhold=20)
        S["exit"] = None
        run(name, mk, S, "P2 20일 보유만", cost, f, cols)
        S = M.setup_p2(mk, I, need_dist=False, exit_rule=None, maxhold=20)
        S["exit"] = None
        run(name, mk, S, "P2 왜곡 없음 20일 보유만", cost, f, cols)
        # 5) 시봉 근사 B
        if name == "KR":
            hourly_b(mk, I, cost)


if __name__ == "__main__":
    main()
