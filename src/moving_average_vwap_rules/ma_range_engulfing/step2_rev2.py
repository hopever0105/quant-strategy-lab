# -*- coding: utf-8 -*-
"""보완 2 (보완 1 결과를 보고 떠오른 보완점 전부)
1) 요인 회귀에 저변동 요인 추가: 보완 1에서 성과 차이를 만든 것은 '10봉 횡보'(없으면 한국 −17.9%, 있으면 +3.7%)이고 횡보 종목은 60일 변동성 하위
   4분의 1 근처 → 저변동(LVOL: 유니버스 안 60일 변동성 하위 3분의 1 − 상위 3분의 1, 월말 형성) 요인을 기존 요인(double_bollinger_rsi kr/us_factors)에 더해 회귀.
2) 변동성 맞춘 무작위 대조(band_upgrade step1 random_vol).
3) 같은 청산 + 무작위 진입: '그린라이트 + 10봉 횡보 + 20 EMA 위' 종목일에서 아무 날이나(진입 수 맞춤, 씨앗 0·1·2) → 장악형 타이밍의 몫.
4) 횡보 = 저변동인가: '그린라이트 + 20 EMA 위 + 60일 변동성 횡단면 하위 25%' 종목일에서 아무 날이나(진입 수 맞춤) + 같은 청산 → 횡보 조건을 단순 저변동으로 바꿔도 같은지.
5) 좋은 청산 결합: 영상 진입 + 3연속 음봉만 청산 + 국면 / 영상 진입 + 20일 보유 + 국면 / 횡보 20봉 + 20일 보유.
6) 한국 비용 편도 0.15%.
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pb_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("pb_step0", HERE / "step0_base.py")
CR2 = _load("cr_step2", M.STRAT / "oscillator_rules/rsi_trend_range" / "step2_rev2.py")
CR2.M = M
KF = CR2.KF
OUT = []
FAC, RV = CR2.FAC, CR2.RV
BASE = "PB 영상 규칙"


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "2_rev2_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FAC).to_csv(M.RES / "2_rev2_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(RV).to_csv(M.RES / "2_rev2_randvol.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "2_rev2_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def lvol_factor(mk):
    """유니버스 안 60일 변동성 하위 3분의 1 − 상위 3분의 1(동일가중, 월말 형성·다음 달 일간)"""
    C = mk["C"].ffill()
    R = C.pct_change(fill_method=None)
    U = mk["U"].reindex(C.index).fillna(False)
    v = np.log(C).diff().rolling(60, min_periods=40).std()
    me = C.groupby(C.index.to_period("M")).tail(1).index
    out = pd.Series(np.nan, index=C.index)
    for a, b in zip(me[:-1], me[1:]):
        m = (U.index > a) & (U.index <= b)
        if not m.any():
            continue
        u = U.loc[m].iloc[0]
        cols = u[u].index
        s = v.loc[a, cols].dropna()
        if len(s) < 30:
            continue
        lo = s[s <= s.quantile(1 / 3)].index
        hi = s[s >= s.quantile(2 / 3)].index
        days = R.index[m]
        out.loc[days] = R.loc[days, lo].mean(axis=1) - R.loc[days, hi].mean(axis=1)
    return out


def _fwd(n0):
    for s in CR2.OUT[n0:]:
        print(s, flush=True)
    OUT.extend(CR2.OUT[n0:])
    del CR2.OUT[n0:]


def facs(name, mk, tag, pre, f, cols, rv=True):
    n0 = len(CR2.OUT)
    CR2.facs(name, mk, tag, pre, f, cols)
    if rv:
        CR2.randvol(name, mk, tag, pre)
    _fwd(n0)


def run(name, mk, S, tag, cost, f=None, cols=None, rv=False):
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    n0 = len(S0.OUT)
    S0.evaluate(name, mk, tr, tag, cost, "2")
    OUT.extend(S0.OUT[n0:])
    if f is not None:
        facs(name, mk, tag, "2", f, cols, rv)
    return tr


def rnd_entry(name, mk, S, pool, tag, cost):
    n_sig = float(S["setup"].values.sum())
    n_pool = float(pool.values.sum())
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        r = pd.DataFrame(rng.random(pool.shape) < n_sig / n_pool, index=pool.index, columns=pool.columns)
        run(name, mk, dict(S, setup=pool & r), f"{tag} 씨앗{seed}", cost)


def main():
    del S0.ROWS[:]
    del S0.OUT[:]
    for name in ("KR", "US"):
        mk = M.market(name)
        cost = mk["cost"]
        I = M.ind(mk)
        reg = M.index_regime(mk)
        f, cols = KF.kr_factors(mk) if name == "KR" else KF.us_factors(mk)
        f["LVOL"] = lvol_factor(mk).reindex(f.index)
        cols = cols + ["LVOL"]
        f.to_pickle(M.RES / f"2_factors_{name}.pkl")
        p(f"\n===================== {name} =====================")
        p(f"저변동 요인(LVOL) 연평균 {f['LVOL'].mean() * 252:+.1%}, 변동성 {f['LVOL'].std() * np.sqrt(252):.1%}, 표본 {f['LVOL'].notna().sum():,}일")
        p("\n--- 1)·2) 요인 회귀(저변동 요인 포함)·변동성 맞춘 무작위 ---")
        for tag, pre in ((BASE, "0"), ("PB 캔들 조건 없음", "1"), ("PB 횡보 없음", "1"), ("PB 청산 3연속 음봉만", "1"),
                         ("PB 20일 보유만", "1"), ("PB 횡보 20봉", "1")):
            facs(name, mk, tag, pre, f, cols)
            save(f"보완 2 {name} 요인")
        S = M.setup_pb(mk, I)
        p("\n--- 3) 같은 청산 + '그린라이트·횡보·20 EMA 위' 안 무작위 진입 ---")
        pool = M.uni(mk, I["green"] & M.consol(I) & (I["C"] > I["e20"]))
        rnd_entry(name, mk, S, pool, "대조 횡보 안 무작위 진입", cost)
        save(f"보완 2 {name} 무작위 진입")
        p("\n--- 4) 횡보 대신 단순 저변동(60일 변동성 하위 25%) 안 무작위 진입 ---")
        U = mk["U"].reindex(mk["C"].index).fillna(False) & mk["C"].notna()
        lowv = I["vol60"].where(U).rank(axis=1, pct=True) <= 0.25
        pool2 = M.uni(mk, I["green"] & lowv & (I["C"] > I["e20"]))
        rnd_entry(name, mk, S, pool2, "대조 저변동 25% 안 무작위 진입", cost)
        save(f"보완 2 {name} 저변동 대조")
        p("\n--- 5) 좋은 청산 결합 ---")
        Sa = M.setup_pb(mk, I, exit_kind="three", regime=reg)
        run(name, mk, Sa, "결합 3연속 음봉만 국면", cost, f, cols, rv=True)
        Sb = dict(M.setup_pb(mk, I, regime=reg), exit=None, maxhold=20)
        run(name, mk, Sb, "결합 20일 보유 국면", cost, f, cols, rv=True)
        Sc = dict(M.setup_pb(mk, I, n=20), exit=None, maxhold=20)
        run(name, mk, Sc, "결합 횡보 20봉 20일 보유", cost, f, cols, rv=True)
        save(f"보완 2 {name} 결합")
        if name == "KR":
            p("\n--- 6) 비용 0.15% ---")
            for tag, SS in (("결합 3연속 음봉만 국면", Sa), ("결합 20일 보유 국면", Sb), ("결합 횡보 20봉 20일 보유", Sc)):
                run(name, mk, SS, tag + " 비용0.15", 0.0015)
            save(f"보완 2 {name} 비용 0.15")
    save("보완 2 계산 끝")


if __name__ == "__main__":
    main()
