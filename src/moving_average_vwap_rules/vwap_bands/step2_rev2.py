# -*- coding: utf-8 -*-
"""보완 2 (보완 1 결과를 보고 떠오른 보완점 전부)
1) 요인 회귀(한국 시장·규모·12-1 모멘텀·1개월 반전 / 미국 FF5 + 모멘텀 + 1개월 반전, 둘 다 저변동 요인 추가) + 변동성 맞춘 무작위:
   보완 1에서 '손절 없음'만 미국 플러스(+6.0%) → 하단 밴드 종목을 오래 들고 있는 베타·반전 노출인지.
2) 같은 풀 무작위 진입: '저가 ≤ 하단 밴드'인 종목일에서 아무 날이나(진입 수 맞춤, 씨앗 0·1·2) + 같은 청산
   (가) 기본 청산(손절·목표) (나) 손절 없음 청산 → 장악형 타이밍의 몫.
3) 손절을 넓게: 신호일 하단 밴드 − 1σ / 신호일 종가 −10% → '가까운 저점' 대신.
4) 결합: 손절 없음 + 종가 진입 + 최소 15봉 + 국면 / 손절 없음 + 3σ + 국면 / 손절 없음 + 종목 200일선 위.
5) 볼린저(이동 20일 단순 평균 ±2σ) 손절 없음 — 거래량 가중 VWAP 손절 없음과 같은지.
6) V2 손절 없음 / V2 손절 없음 + 국면.
7) 한국 비용 편도 0.15%(결합 설정).
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vw_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("vw_step0", HERE / "step0_base.py")
CR2 = _load("cr_step2", M.STRAT / "oscillator_rules/rsi_trend_range" / "step2_rev2.py")
CR2.M = M
KF = CR2.KF
OUT = []
FAC, RV = CR2.FAC, CR2.RV
B1, B2 = "V1 달 앵커 하단 밴드 장악형", "V2 다이나믹 앵커 눌림 장악형"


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
    """유니버스 안 60일 변동성 하위 3분의 1 − 상위 3분의 1(동일가중, 월말 형성·다음 달 일간) — ma_range_engulfing step2와 같은 식"""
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
    p(f"    풀 {n_pool:,.0f}종목일, 신호 {n_sig:,.0f}건 → 확률 {n_sig / n_pool:.3f}")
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
        I = M.base_ind(mk)
        reg = M.index_regime(mk)
        B = M.avwap(I, "M")
        f, cols = KF.kr_factors(mk) if name == "KR" else KF.us_factors(mk)
        f["LVOL"] = lvol_factor(mk).reindex(f.index)
        cols = cols + ["LVOL"]
        f.to_pickle(M.RES / f"2_factors_{name}.pkl")
        p(f"\n===================== {name} =====================")
        p(f"저변동 요인(LVOL) 연평균 {f['LVOL'].mean() * 252:+.1%}, 변동성 {f['LVOL'].std() * np.sqrt(252):.1%}, 표본 {f['LVOL'].notna().sum():,}일")
        p("\n--- 1) 요인 회귀·변동성 맞춘 무작위 (기본·보완 1 설정) ---")
        for tag, pre in ((B1, "0"), (B2, "0"), ("V1 손절 없음", "1"), ("V1 최소 15봉", "1"), ("V1 밴드 3.0σ", "1"), ("V1 국면", "1"),
                         ("V1 종가 진입", "1")):
            facs(name, mk, tag, pre, f, cols)
            save(f"보완 2 {name} 요인")
        S1 = M.setup_v1(mk, I, B)
        pool = M.uni(mk, (I["L"] <= B["lb"]) & B["lb"].notna() & (B["sd"] > 0))
        p("\n--- 2-가) 같은 풀(저가 ≤ 하단 밴드) 무작위 진입 + 기본 청산(손절·목표) ---")
        rnd_entry(name, mk, S1, pool, "대조 풀 무작위 기본 청산", cost)
        p("\n--- 2-나) 손절 없음: 영상 진입 vs 같은 풀 무작위 진입 ---")
        S1n = dict(S1, stop=None)
        run(name, mk, S1n, "V1 손절 없음", cost, f, cols, rv=True)
        rnd_entry(name, mk, S1n, pool, "대조 풀 무작위 손절 없음", cost)
        save(f"보완 2 {name} 풀 무작위")
        p("\n--- 3) 손절을 넓게 ---")
        run(name, mk, dict(S1, stop=B["lb"] - B["sd"]), "V1 손절 하단 밴드 아래 1σ", cost)
        run(name, mk, dict(S1, stop=I["C"] * 0.9), "V1 손절 종가 -10%", cost)
        save(f"보완 2 {name} 손절")
        p("\n--- 4) 결합 ---")
        B15 = M.avwap(I, "M", min_bars=15)
        Sa = dict(M.setup_v1(mk, I, B15, regime=reg), stop=None, ent_close=True)
        run(name, mk, Sa, "결합 손절 없음 종가 진입 최소 15봉 국면", cost, f, cols, rv=True)
        Sb = dict(M.setup_v1(mk, I, M.avwap(I, "M", k=3.0), regime=reg), stop=None)
        run(name, mk, Sb, "결합 손절 없음 3σ 국면", cost, f, cols, rv=True)
        Sc = dict(M.setup_v1(mk, I, B, extra=I["up200"]), stop=None)
        run(name, mk, Sc, "결합 손절 없음 종목 200일선 위", cost, f, cols, rv=True)
        save(f"보완 2 {name} 결합")
        p("\n--- 5) 볼린저(단순 20일) 손절 없음 ---")
        run(name, mk, dict(M.setup_v1(mk, I, M.rvwap(I, 20, weight="equal")), stop=None), "볼린저 하단 장악형 손절 없음", cost)
        p("\n--- 6) V2 손절 없음 ---")
        SW = M.swing_vwap(I, 10)
        run(name, mk, dict(M.setup_v2(mk, I, SW), stop=None), "V2 손절 없음", cost)
        run(name, mk, dict(M.setup_v2(mk, I, SW, regime=reg), stop=None), "V2 손절 없음 국면", cost, f, cols, rv=True)
        save(f"보완 2 {name} 볼린저·V2")
        if name == "KR":
            p("\n--- 7) 비용 0.15% ---")
            for tag, SS in (("결합 손절 없음 종가 진입 최소 15봉 국면", Sa), ("결합 손절 없음 3σ 국면", Sb), ("결합 손절 없음 종목 200일선 위", Sc)):
                run(name, mk, SS, tag + " 비용0.15", 0.0015)
            save(f"보완 2 {name} 비용 0.15")
    save("보완 2 계산 끝")


if __name__ == "__main__":
    main()
