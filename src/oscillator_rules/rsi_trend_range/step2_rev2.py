# -*- coding: utf-8 -*-
"""보완 2 (보완 1 결과를 보고 떠오른 보완점 전부)
1) 요인 회귀(자리20·동일가중): 미국 C1·C2a·C1 국면의 플러스가 시장·규모·모멘텀·단기 반전 노출인지. 한국(시장·규모·12-1 모멘텀·1개월 반전),
   미국(Fama-French 5요인 + 모멘텀 + 1개월 반전) — double_bollinger_rsi/step3_rev3.py kr_factors·us_factors 재사용.
2) 변동성 맞춘 무작위 대조(band_upgrade step1 random_vol): 종가 기준 무작위가 0 근처인데, 변동성이 비슷한 종목과 비교해도 같은지.
3) 추세 안 무작위 진입 대조: '상승 추세 종목에서 아무 날이나 진입 + C1과 같은 청산'(진입 수를 C1과 맞춤, 씨앗 0·1·2) → RSI 50 돌파 타이밍이 더하는 것.
4) C5 상승장 RSI 40 지지 매수(카드웰: 상승장 RSI 범위 하단 40에서 지지): 상승 추세 + RSI가 40 아래로 처음 내려간 날(t−1일 ≥ 40 > t일) → 다음 날 매수,
   RSI > 60 또는 종가 < 200일선 또는 20일. 보완 1에서 '오른 다음 날 사면 되밀림'(단기 반전)을 반대로 이용하는지 확인. 종가 진입·국면 포함.
5) 좋은 설정 결합: C1 종가 진입 + 국면 + 청산 RSI30 / C2a 종가 진입 + 국면 / C4 칼만 q0.01 + 국면 + 종가 진입.
6) 결합 설정의 한국 비용 편도 0.15%(수수료 할인·세금 인하 가정) 민감도.
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cr_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("cr_step0", HERE / "step0_base.py")
KF = _load("kl_step3", M.STRAT / "bollinger_chart_rules/double_bollinger_rsi" / "step3_rev3.py")
BS1 = _load("bu_step1", M.STRAT / "bollinger_chart_rules/band_upgrade" / "step1_rev1.py")
OUT, FAC, RV = [], [], []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "2_rev2_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FAC).to_csv(M.RES / "2_rev2_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(RV).to_csv(M.RES / "2_rev2_randvol.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "2_rev2_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def freg(name, tag, kind, r, f, cols):
    d = pd.concat([r.rename("r"), f], axis=1, join="inner").dropna()
    m = sm.OLS(d["r"] - d["RF"], sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    row = {"시장": name, "설정": tag, "방식": kind, "알파(연)": m.params["const"] * 252, "알파t": m.tvalues["const"], "R2": m.rsquared,
           "표본": len(d)}
    for c in cols:
        row[c] = m.params[c]
        row[c + "_t"] = m.tvalues[c]
    FAC.append(row)
    p(f"    요인 회귀({kind}) [{tag}]: 알파 {row['알파(연)']:+.1%}(t {row['알파t']:.2f}), R² {row['R2']:.2f} / " +
      ", ".join(f"{c} {row[c]:+.2f}({row[c + '_t']:.1f})" for c in cols))


def facs(name, mk, tag, pre, f, cols):
    k = M.key(tag)
    for kind, pp in (("자리20", f"{pre}_ret20"), ("동일가중", f"{pre}_retew")):
        fn = M.RES / f"{pp}_{name}_{k}.pkl"
        if fn.exists():
            freg(name, tag, kind, pd.read_pickle(fn), f, cols)


def randvol(name, mk, tag, pre):
    fn = M.RES / f"{pre}_trades_{name}_{M.key(tag)}.pkl"
    tr = pd.read_pickle(fn)
    mv, tv = BS1.random_vol(tr, mk)
    RV.append({"시장": name, "설정": tag, "변동성무작위": mv, "변동성무작위t": tv, "후보": len(tr)})
    p(f"    변동성 맞춘 무작위 대조 [{tag}]: {mv:+.2%}(t {tv:.2f}), 후보 {len(tr):,}")


def run(name, mk, S, tag, cost, f=None, cols=None, rv=False):
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    n0 = len(S0.OUT)
    S0.evaluate(name, mk, tr, tag, cost, "2")
    OUT.extend(S0.OUT[n0:])
    if f is not None:
        facs(name, mk, tag, "2", f, cols)
    if rv:
        randvol(name, mk, tag, "2")
    return tr


def setup_c5(mk, I, lv=40.0, ex_rsi=60.0, hold=20, regime=None, ent_close=False):
    R = I["rsi"]
    sig = I["up"] & (R.shift(1) >= lv) & (R < lv)
    if regime is not None:
        sig &= regime.reindex(sig.index).fillna(False).values[:, None]
    ex = (R > ex_rsi) | (I["C"] < I["ma200"])
    return dict(setup=M.uni(mk, sig), stop=None, tplev=None, tpR=np.nan, exit=ex, part=None, frac=1.0, maxhold=hold,
                prio=-R, ent_close=ent_close)


def main():
    for name in ("KR", "US"):
        mk = M.market(name)
        cost = mk["cost"]
        I = M.ind(mk)
        LW = M.lows(I)
        reg = M.index_regime(mk)
        f, cols = KF.kr_factors(mk) if name == "KR" else KF.us_factors(mk)
        f.to_pickle(M.RES / f"2_factors_{name}.pkl")
        p(f"\n===================== {name} =====================")
        p("\n--- 1) 요인 회귀·2) 변동성 맞춘 무작위: 기본·보완 1 주요 설정 ---")
        for tag, pre in (("C1 RSI 50 되돌림", "0"), ("C2a 일반 다이버전스", "0"), ("C2b 히든 다이버전스", "0"),
                         ("C3 RSI 신호선 20일선", "0"), ("C4 벡터 RSI", "0"),
                         ("C1 RSI 50 되돌림 국면", "1"), ("C2a 일반 다이버전스 종가 진입", "1"), ("C1 RSI 50 되돌림 종가 진입", "1")):
            facs(name, mk, tag, pre, f, cols)
            randvol(name, mk, tag, pre)
            save(f"보완 2 {name} 요인")
        p("\n--- 3) 추세 안 무작위 진입 + C1 청산 ---")
        S1 = M.setup_c1(mk, I)
        n_sig = float(S1["setup"].values.sum())
        U = M.uni(mk, I["up"])
        n_up = float(U.values.sum())
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            rnd = pd.DataFrame(rng.random(U.shape) < n_sig / n_up, index=U.index, columns=U.columns)
            Sr = dict(S1, setup=U & rnd)
            run(name, mk, Sr, f"C1 대조 추세 안 무작위 진입 씨앗{seed}", cost)
            save(f"보완 2 {name} 무작위 진입")
        p("\n--- 4) C5 상승장 RSI 40 지지 매수 ---")
        run(name, mk, setup_c5(mk, I), "C5 RSI 40 지지", cost, f, cols, rv=True)
        run(name, mk, setup_c5(mk, I, ent_close=True), "C5 RSI 40 지지 종가 진입", cost)
        run(name, mk, setup_c5(mk, I, regime=reg), "C5 RSI 40 지지 국면", cost, f, cols, rv=True)
        run(name, mk, setup_c5(mk, I, lv=30.0), "C5 RSI 30 지지", cost)
        save(f"보완 2 {name} C5")
        p("\n--- 5) 좋은 설정 결합 ---")
        Sa = dict(M.setup_c1(mk, I, ex_rsi=30.0, regime=reg), ent_close=True)
        run(name, mk, Sa, "C1 결합 종가 국면 청산RSI30", cost, f, cols, rv=True)
        Sb = dict(M.setup_c2(mk, I, LW, "regular", regime=reg), ent_close=True)
        run(name, mk, Sb, "C2a 결합 종가 국면", cost, f, cols, rv=True)
        Sc = dict(M.setup_c4(mk, I, V=M.kalman(I["rsi"], 0.01), regime=reg), ent_close=True)
        run(name, mk, Sc, "C4 결합 q0.01 국면 종가", cost, f, cols, rv=True)
        save(f"보완 2 {name} 결합")
        if name == "KR":
            p("\n--- 6) 결합 설정 비용 0.15% ---")
            for tag, S in (("C1 결합 종가 국면 청산RSI30", Sa), ("C2a 결합 종가 국면", Sb), ("C4 결합 q0.01 국면 종가", Sc),
                           ("C5 RSI 40 지지 국면", setup_c5(mk, I, regime=reg))):
                run(name, mk, S, tag + " 비용0.15", 0.0015)
            save(f"보완 2 {name} 비용 0.15")
    save("보완 2 계산 끝")


if __name__ == "__main__":
    main()
