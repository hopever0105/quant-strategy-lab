# -*- coding: utf-8 -*-
"""기본 실행: 기준값 점검(대기열 규칙 9, double_bollinger_rsi step0의 baseline·data_check 재사용) + 데이터 검사(그린라이트·횡보·장악형 빈도)
+ 영상 규칙 그대로 PB(200 EMA 위·상승 + 10봉 횡보 + 20 EMA 위 + 상승 장악형 → 다음 날 시가, 3연속 음봉·20 EMA 이탈 청산)
평가: rsi_trend_range/step0_base.evaluate 그대로(결과 저장 폴더만 이 폴더로)
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pb_lib as M  # noqa: E402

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


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage="기본"):
    pd.DataFrame(ROWS).to_csv(M.RES / "0_base.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "0_base_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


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
        I = M.ind(m)
        cs = M.consol(I)
        fr = lambda x: float((x & U).values.sum() / nU)
        p(f"[{name}] 종목일 {nU:,.0f} / 그린라이트(종가 > EMA200·EMA200 상승) {fr(I['green']):.1%}, 10봉 횡보 {fr(cs):.1%}, 그린라이트 + 횡보 {fr(I['green'] & cs):.2%}, "
          f"바깥 장악형 {fr(I['outside']):.2%}, 몸통 장악형 {fr(I['eng']):.2%}, 영상 진입 조건 전부 {fr(M.setup_pb(m, I)['setup']):.3%}")
        # 횡보 종목의 변동성: 횡보 조건이 저변동 종목을 고르는지
        v = I["vol60"].where(U)
        rk = v.rank(axis=1, pct=True)
        p(f"[{name}] 횡보 종목일의 60일 변동성 횡단면 백분위 평균 {float(np.nanmean(rk.where(cs).values)):.2f}(전체 0.50), "
          f"영상 진입일 {float(np.nanmean(rk.where(M.setup_pb(m, I)['setup']).values)):.2f}")
        cost = m["cost"]
        S = M.setup_pb(m, I)
        tr = K.trade_returns(M.gen_trades(m, S), cost)
        ex3 = (I["bear"] & I["bear"].shift(1, fill_value=False) & I["bear"].shift(2, fill_value=False))
        if len(tr):
            ci = m["C"].index
            why3 = ex3.values[tr.t_exit.values - 1, tr.n.values]
            p(f"[{name}] 청산 이유(청산일 전날 신호): 3연속 음봉 {np.nanmean(why3):.0%}, 20 EMA 이탈 {np.nanmean((I['C'] < I['e20']).values[tr.t_exit.values - 1, tr.n.values]):.0%}, 자료 끝 {tr.open.mean():.1%}")
        evaluate(name, m, tr, "PB 영상 규칙", cost, "0")
        save(f"기본 {name}")
    save("기본 끝")


if __name__ == "__main__":
    main()
