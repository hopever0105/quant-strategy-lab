# -*- coding: utf-8 -*-
"""기본 실행: 기준값 점검(대기열 규칙 9, kathy_lien_bb step0의 baseline·data_check 재사용) + 데이터 검사(조건 빈도·손절 거리)
+ 영상 규칙 그대로 MV(50 EMA 위 + RSI ≥ 60 + 눌림 뒤 20일 전고점 종가 돌파 양봉 → 다음 날 시가,
  열흘 저점 손절·2R 절반 익절·종가 < 50 EMA 잔량 청산)
평가: cardwell_rsi/step0_base.evaluate 그대로(결과 저장 폴더만 이 폴더로)
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ms_lib as M  # noqa: E402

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
BASE = "MV 민노비니 영상 규칙"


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
    save("0단계 기준값 점검")
    for name in ("KR", "US"):
        n0 = len(KS.OUT)
        KS.data_check(mk[name], name)
        OUT.extend(KS.OUT[n0:])
        m = mk[name]
        U = m["U"].reindex(m["C"].index).fillna(False) & m["C"].notna()
        nU = float(U.values.sum())
        I = M.ind(m)
        fr = lambda x: float((x & U).values.sum() / nU)
        above = I["C"] > I["e50"]
        r60 = I["rsi"] >= 60
        br = M.breakout(I)
        pb = M.pullback(I)
        S = M.setup_mv(m, I)
        p(f"[{name}] 종목일 {nU:,.0f} / 50 EMA 위 {fr(above):.1%}, RSI ≥ 60 {fr(r60):.1%}, 둘 다 {fr(above & r60):.1%}, "
          f"20일 전고점 종가 돌파 {fr(br):.2%}, 돌파 + 눌림(고점 5일 이상 전·3% 조정) {fr(br & pb):.2%}, "
          f"추세 템플릿 {fr(I['tt']):.1%}, 영상 진입 조건 전부 {fr(S['setup']):.3%}({int(S['setup'].values.sum()):,}건)")
        st = S["setup"]
        dist = ((I["C"] - I["low10"]) / I["C"]).where(st)
        p(f"[{name}] 신호일 종가 기준 손절 거리(열흘 저점) 분위 10·50·90% {np.nanquantile(dist.values, [0.1, 0.5, 0.9]).round(3).tolist()}, "
          f"RSI 중앙값 {float(np.nanmedian(I['rsi'].where(st).values)):.1f}, 63일 수익 중앙값 {float(np.nanmedian((I['C'] / I['C'].shift(63) - 1).where(st).values)):.1%}")
        v = I["vol60"].where(U)
        rk = v.rank(axis=1, pct=True)
        mo = (I["C"] / I["C"].shift(252) - 1).where(U).rank(axis=1, pct=True)
        p(f"[{name}] 신호 종목의 60일 변동성 횡단면 백분위 평균 {float(np.nanmean(rk.where(st).values)):.2f}, 12개월 수익 백분위 평균 {float(np.nanmean(mo.where(st).values)):.2f}(전체 0.50)")
        cost = m["cost"]
        tr = K.trade_returns(M.gen_trades(m, S), cost)
        if len(tr):
            part = (tr.t_part >= 0).mean()
            stopped = (tr.p_exit <= tr.stop * 1.0001).mean()
            p(f"[{name}] 청산 구성: 2R 절반 익절 도달 {part:.0%}, 손절로 끝남 {stopped:.0%}, 자료 끝 {tr.open.mean():.1%}, "
              f"평균 R {tr.R.mean():+.2f}, R 중앙값 {tr.R.median():+.2f}")
        evaluate(name, m, tr, BASE, cost, "0")
        save(f"0단계 기본 {name}")
    save("0단계 끝")


if __name__ == "__main__":
    main()
