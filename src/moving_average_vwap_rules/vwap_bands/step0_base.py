# -*- coding: utf-8 -*-
"""기본 실행: 기준값 점검(대기열 규칙 9, double_bollinger_rsi step0의 baseline·data_check 재사용) + 데이터 검사(밴드 밖 비율·스윙 앵커 빈도)
+ 영상 규칙 그대로 V1(달 앵커 VWAP 하단 2σ + 장악형 양봉, 손절 가까운 저점·목표 VWAP)·V1s(공매도 쌍)·V2(다이나믹 앵커 눌림 + 장악형)
평가: rsi_trend_range/step0_base.evaluate 그대로(결과 저장 폴더만 이 폴더로)
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vw_lib as M  # noqa: E402

K = M.K


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


CS0 = _load("cr_step0", M.STRAT / "oscillator_rules/rsi_trend_range" / "step0_base.py")
CS0.M = M
OUT, ROWS = CS0.OUT, CS0.ROWS
evaluate = CS0.evaluate
short_eval = CS0.short_eval


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage="기본"):
    pd.DataFrame(ROWS).to_csv(M.RES / "0_base.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "0_base_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def band_check(name, m, I, B, tag, U):
    nU = float(U.values.sum())
    ok = U & B["lb"].notna()
    n = float(ok.values.sum())
    fr = lambda x: float((x & ok).values.sum() / n)
    p(f"[{name}] {tag}: 밴드 계산된 종목일 {n / nU:.1%} / 종가 > 상단 {fr(I['C'] > B['ub']):.2%}, 종가 < 하단 {fr(I['C'] < B['lb']):.2%}, "
      f"저가 ≤ 하단 {fr(I['L'] <= B['lb']):.2%}, 고가 ≥ 상단 {fr(I['H'] >= B['ub']):.2%}, 밴드 폭(4σ ÷ VWAP) 중앙값 "
      f"{float(np.nanmedian((4 * B['sd'] / B['vw']).where(ok).values)):.1%}, σ = 0 비율 {fr(B['sd'] <= 0):.2%}")


def main():
    KS = _load("kl_step0", M.STRAT / "bollinger_chart_rules/double_bollinger_rsi" / "step0_base.py")
    mk = {"KR": M.market("KR"), "US": M.market("US")}
    old = K.RES
    K.RES = M.RES
    KS.baseline(mk["KR"], mk["US"])
    K.RES = old
    OUT.extend(KS.OUT)
    save("기본 기준값 점검")
    for name in ("KR", "US"):
        n0 = len(KS.OUT)
        KS.data_check(mk[name], name)
        OUT.extend(KS.OUT[n0:])
        m = mk[name]
        U = m["U"].reindex(m["C"].index).fillna(False) & m["C"].notna()
        nU = float(U.values.sum())
        I = M.base_ind(m)
        B = M.avwap(I, "M")
        SW = M.swing_vwap(I, 10)
        band_check(name, m, I, B, "달 앵커 VWAP ±2σ", U)
        band_check(name, m, I, SW, "스윙 앵커(k=10) VWAP ±2σ", U)
        bb = dict(vw=I["ma"], sd=I["sd"], ub=I["ma"] + 2 * I["sd"], lb=I["ma"] - 2 * I["sd"])
        band_check(name, m, I, bb, "볼린저 20일 ±2σ(비교)", U)
        fr = lambda x: float((x & U).values.sum() / nU)
        age = SW["age"].where(U & (SW["age"] >= 0))
        p(f"[{name}] 스윙 앵커 색 +1(스윙 저점) {fr(SW['color'] > 0):.1%}, −1 {fr(SW['color'] < 0):.1%}, 앵커 나이 중앙값 {float(np.nanmedian(age.values)):.0f}일, "
          f"색 +1이면서 종가 > 앵커 VWAP {fr((SW['color'] > 0) & (I['C'] > SW['vw'])):.1%} / 몸통 장악형 양봉 {fr(I['eng']):.2%}, 장악형 음봉 {fr(I['beng']):.2%}")
        cost = m["cost"]
        S1 = M.setup_v1(m, I, B)
        S2 = M.setup_v2(m, I, SW)
        p(f"[{name}] 진입 조건 종목일당: V1 {fr(S1['setup']):.3%}({int(S1['setup'].values.sum()):,}건), V2 {fr(S2['setup']):.3%}({int(S2['setup'].values.sum()):,}건)")
        # 장악형 날 하단 밴드 터치의 위치: 진입일 z
        z = ((I["C"] - B["vw"]) / B["sd"].replace(0, np.nan)).where(S1["setup"])
        p(f"[{name}] V1 신호일 종가 z(VWAP 대비 σ) 중앙값 {float(np.nanmedian(z.values)):.2f}, 목표까지 거리 중앙값 "
          f"{float(np.nanmedian((B['vw'] / I['C'] - 1).where(S1['setup']).values)):.2%}, 손절까지 거리 중앙값 "
          f"{float(np.nanmedian((1 - np.minimum(I['L'], I['L'].shift(1)) / I['C']).where(S1['setup']).values)):.2%}")
        for tag, S in (("V1 달 앵커 하단 밴드 장악형", S1), ("V2 다이나믹 앵커 눌림 장악형", S2)):
            tr = K.trade_returns(M.gen_trades(m, S), cost)
            if len(tr):
                why_tp = (tr.p_exit >= S["tplev"].reindex(index=m["C"].index, columns=m["C"].columns).values[tr.t.values - 1, tr.n.values] * 0.999)
                why_st = tr.p_exit <= tr.stop * 1.001
                p(f"[{name}] {tag} 청산 이유: 목표 {why_tp.mean():.0%}, 손절 {why_st.mean():.0%}, 진입일 손절 {(tr.t_exit == tr.t).mean():.0%}, "
                  f"최대 보유·기타 {(1 - why_tp.mean() - why_st.mean()):.0%}, 자료 끝 {tr.open.mean():.1%}")
            evaluate(name, m, tr, tag, cost, "0")
            save(f"기본 {name}")
        trs = M.gen_short(m, M.setup_v1_short(m, I, B), cost)
        trs.to_pickle(M.RES / f"0_trades_{name}_V1_short.pkl")
        short_eval(name, m, trs, "V1s 공매도 상단 밴드 장악형 음봉", cost)
        save(f"기본 {name} 공매도")
    save("기본 끝")


if __name__ == "__main__":
    main()
