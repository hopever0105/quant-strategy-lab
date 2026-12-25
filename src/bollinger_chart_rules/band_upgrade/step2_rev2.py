# -*- coding: utf-8 -*-
"""보완 2 (보완 1 결과를 보고 떠오른 보완점 전부)
1) 요인 회귀: 미국 N2·N3의 비용 뒤 플러스가 시장·소형·변동성 노출인지 — 한국(시장·규모·12-1 모멘텀·1개월 반전, 직접 만듦), 미국(FF 5요인 + 모멘텀 + 1개월 반전)
   요인 함수는 double_bollinger_rsi/step3_rev3.py 의 kr_factors·us_factors 재사용.
2) 필터 결합: 추세형(N1 팽창 없음·N3)은 '지수 200일선 위 + 시장 폭 넓은 날', N2는 '지수 200일선 위'.
3) N2 청산 변형: 목표 1R·3R, 최대 보유 20·120일, 손절 없음(목표·보유만) — 한 달 보유 수익이 패턴인지 보유 기간인지.
4) N1 청산 변형: 밴드 상단에서 전량 익절 / 손절을 중심선 아래로.
모든 설정: 후보 비용 전·뒤, 진입일 단위, 종가 기준 무작위, 자리20, 후보 전체 동일가중, 앞/뒤, 요인 회귀(자리20·동일가중).
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bu_lib as B  # noqa: E402

K, R2 = B.K, B.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("bu_step0", HERE / "step0_base.py")
KF = _load("kl_step3", B.STRAT / "bollinger_chart_rules/double_bollinger_rsi" / "step3_rev3.py")
OUT, FAC = [], []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def freg(name, tag, kind, r, f, cols):
    d = pd.concat([r.rename("r"), f], axis=1, join="inner").dropna()
    m = sm.OLS(d["r"] - d["RF"], sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    row = {"시장": name, "설정": tag, "방식": kind, "알파(연)": m.params["const"] * 252, "알파t": m.tvalues["const"], "R2": m.rsquared}
    for c in cols:
        row[c] = m.params[c]
        row[c + "_t"] = m.tvalues[c]
    FAC.append(row)
    p(f"    요인 회귀({kind}): 알파 {row['알파(연)']:+.1%}(t {row['알파t']:.2f}), R² {row['R2']:.2f} / " +
      ", ".join(f"{c} {row[c]:+.2f}({row[c + '_t']:.1f})" for c in cols))


def run(name, mk, S, tag, cost, f, cols, filt=None):
    tr = K.trade_returns(B.gen_trades(mk, S), cost)
    if filt is not None:
        tr = tr[filt(tr)].reset_index(drop=True)
    S0.evaluate(name, mk, tr, tag, cost, "2")
    OUT.extend(S0.OUT[-5:])
    key = tag.replace(' ', '_').replace('+', '').replace('·', '')
    for kind, pre in (("자리20", "2_ret20"), ("동일가중", "2_retew")):
        r = pd.read_pickle(B.RES / f"{pre}_{name}_{key}.pkl")
        freg(name, tag, kind, r, f, cols)
    pd.DataFrame(S0.ROWS).to_csv(B.RES / "2_rev2_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FAC).to_csv(B.RES / "2_rev2_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (B.RES / "2_rev2_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


def main():
    for name in ("KR", "US"):
        mk = B.market(name)
        I = B.ind(mk)
        cost = mk["cost"]
        idx = mk["C"].index
        ix = mk["idx"]
        regime = (ix > ix.rolling(200, min_periods=200).mean()).reindex(idx).fillna(False).values
        f, cols = KF.kr_factors(mk) if name == "KR" else KF.us_factors(mk)
        p(f"\n===== {name} / 요인 {cols} =====")

        def wide_of(S):
            cnt = S["setup"].sum(axis=1)
            return (cnt >= cnt.expanding(252).median()).reindex(idx).fillna(False).values

        # 1) 기본 3개 요인 회귀
        for tag, S in (("N1 기본", B.setup_n1(mk, I)), ("N2 기본", B.setup_n2(mk, I)), ("N3 기본", B.setup_n3(mk, I))):
            run(name, mk, S, tag, cost, f, cols)
        # 2) 필터 결합
        S = B.setup_n1(mk, I, expand=False)
        w = wide_of(S)
        run(name, mk, S, "N1 팽창 없음 국면+폭", cost, f, cols, lambda tr: regime[tr.t.values - 1] & w[tr.t.values - 1])
        S = B.setup_n3(mk, I)
        w3 = wide_of(S)
        run(name, mk, S, "N3 국면+폭", cost, f, cols, lambda tr: regime[tr.t.values - 1] & w3[tr.t.values - 1])
        run(name, mk, S, "N3 국면 위", cost, f, cols, lambda tr: regime[tr.t.values - 1])
        S = B.setup_n2(mk, I)
        run(name, mk, S, "N2 국면 위", cost, f, cols, lambda tr: regime[tr.t.values - 1])
        # 3) N2 청산 변형
        for tag, kw in (("N2 목표 1R", dict(tpR=1.0)), ("N2 목표 3R", dict(tpR=3.0)), ("N2 최대 20일", dict(maxhold=20)),
                        ("N2 최대 120일", dict(maxhold=120))):
            S2 = dict(S)
            S2.update(kw)
            run(name, mk, S2, tag, cost, f, cols)
        S2 = dict(S)
        S2.update(stop=None, maxhold=20)
        run(name, mk, S2, "N2 손절 없이 20일 보유", cost, f, cols)
        # 4) N1 청산 변형
        S1 = B.setup_n1(mk, I)
        S1a = dict(S1)
        S1a["frac"] = 1.0
        run(name, mk, S1a, "N1 상단 전량 익절", cost, f, cols)
        S1b = dict(S1)
        S1b["stop"] = I["vw"] - I["sd"]
        run(name, mk, S1b, "N1 손절 중심선−1σ", cost, f, cols)


if __name__ == "__main__":
    main()
