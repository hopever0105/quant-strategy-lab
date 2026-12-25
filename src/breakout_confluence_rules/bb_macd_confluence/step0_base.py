# -*- coding: utf-8 -*-
"""기본 실행: 기준값 점검(대기열 규칙 9, kathy_lien_bb step0의 baseline·data_check 재사용)
+ 새 거래 생성기(_gen2) 점검: stop_pct=0·be=False면 cardwell_rsi 엔진과 거래가 같아야 함, stop_pct 손절가 = 체결가 × 0.98 확인
+ 데이터 검사(조건 빈도·손절 비율) + 영상 규칙 그대로 CF
평가: cardwell_rsi/step0_base.evaluate 그대로(결과 저장 폴더만 이 폴더로)
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tc_lib as M  # noqa: E402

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
BASE = "CF 영상 규칙"


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage="기본"):
    pd.DataFrame(ROWS).to_csv(M.RES / "0_base.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "0_base_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def engine_check(m, I, name):
    S = M.setup_cf(m, I, stop_pct=0.0, be=False)
    S2 = dict(S, stop=I["L"].rolling(5, min_periods=1).min())     # 수준 손절로 두 엔진 비교
    a = M.gen_trades(m, S2)
    b = M.CR.gen_trades(m, S2)
    same = len(a) == len(b) and np.allclose(a[["t", "t_exit", "p_exit", "fill"]].values, b[["t", "t_exit", "p_exit", "fill"]].values, equal_nan=True) \
        and np.allclose(a["p_part"].fillna(-1).values, b["p_part"].fillna(-1).values)
    t2 = M.gen_trades(m, M.setup_cf(m, I))
    ok2 = np.allclose(t2["stop"].values, t2["fill"].values * 0.98)
    p(f"[{name}] 새 거래 생성기 점검: 수준 손절·본전 없음에서 cardwell_rsi 엔진과 거래 {len(a):,}건 vs {len(b):,}건, 체결·청산 일치 {same} / "
      f"영상 설정 손절가 = 체결가 × 0.98 {ok2}")
    return same and ok2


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
        I = M.ind(m)
        if not engine_check(m, I, name):
            p("엔진 점검 실패 — 중단")
            save("엔진 점검 실패")
            return
        U = m["U"].reindex(m["C"].index).fillna(False) & m["C"].notna()
        nU = float(U.values.sum())
        fr = lambda x: float((x & U).values.sum() / nU)
        tr_ = I["C"] > I["e200"]
        tch = M.touched(I)
        gx = (I["hist"].shift(1) <= 0) & (I["hist"] > 0)
        S = M.setup_cf(m, I)
        p(f"[{name}] 종목일 {nU:,.0f} / 200 EMA 위 {fr(tr_):.1%}, 최근 10일 하단 터치 {fr(tch):.1%}, 둘 다 {fr(tr_ & tch):.1%}, MACD 골든크로스 {fr(gx):.2%}, "
          f"영상 진입 조건 전부 {fr(S['setup']):.3%}({int(S['setup'].values.sum()):,}건)")
        st = S["setup"]
        r20 = (I["C"].pct_change(fill_method=None).rolling(20).std()).where(st)
        dmid = ((I["ma"] - I["C"]) / I["C"]).where(st)
        p(f"[{name}] 신호일 20일 일간 변동성 중앙값 {float(np.nanmedian(r20.values)):.2%}(손절 2%와 비교), 신호일 종가 → 중심선 거리 분위 10·50·90% "
          f"{np.nanquantile(dmid.values, [0.1, 0.5, 0.9]).round(4).tolist()} (음수면 이미 중심선 위)")
        cost = m["cost"]
        tr = K.trade_returns(M.gen_trades(m, S), cost)
        if len(tr):
            part = (tr.t_part >= 0).mean()
            stopped = ((tr.p_exit <= tr.stop * 1.0001) & (tr.t_part < 0)).mean()
            bev = ((tr.t_part >= 0) & (tr.p_exit <= tr.fill * 1.0001)).mean()
            p(f"[{name}] 청산 구성: 1차(중심선) 절반 익절 {part:.0%}, 1차 전 −2% 손절 {stopped:.0%}, 1차 뒤 본전 이하 청산 {bev:.0%}, 진입일 당일 손절 {(tr.t_exit == tr.t).mean():.0%}, "
              f"자료 끝 {tr.open.mean():.1%}, 평균 보유 {tr.hold.mean():.1f}일")
        evaluate(name, m, tr, BASE, cost, "0")
        save(f"0단계 기본 {name}")
    save("0단계 끝")


if __name__ == "__main__":
    main()
