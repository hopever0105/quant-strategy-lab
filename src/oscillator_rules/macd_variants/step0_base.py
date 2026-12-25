# -*- coding: utf-8 -*-
"""기본 실행: 기준값 점검(대기열 규칙 9, double_bollinger_rsi step0의 baseline·data_check 재사용) + 데이터 검사(MACD·임펄스 포함)
+ 영상 규칙 그대로 M0(일반 MACD 교차, 비교 기준)·M1(히스토그램 골)·M2(엘더 임펄스, 공매도 쌍 포함)·M3(제로 래그 MACD)
평가: rsi_trend_range/step0_base.evaluate 그대로(결과 저장 폴더만 이 폴더로) — 후보 비용 전·뒤, 진입일 단위 평균·NW t,
종가 기준 무작위 대조, 자리20, 후보 전체 동일가중, 앞/뒤 절반
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import me_lib as M  # noqa: E402

K = M.K


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


CS0 = _load("cr_step0", M.STRAT / "oscillator_rules/rsi_trend_range" / "step0_base.py")
CS0.M = M                      # evaluate가 결과를 이 폴더(results)에 저장하도록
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


def runlen(B, U):
    """참(True) 구간 평균 길이(일)"""
    b = B.where(U).fillna(False).values.astype(np.int8)
    starts = ((b[1:] == 1) & (b[:-1] == 0)).sum()
    return float(b.sum() / max(starts, 1))


def main():
    KS = _load("kl_step0", M.STRAT / "bollinger_chart_rules/double_bollinger_rsi" / "step0_base.py")
    mk = {"KR": M.market("KR"), "US": M.market("US")}
    old = K.RES
    K.RES = M.RES                      # 기준값 표(0_kr_baseline.csv)를 이 폴더에 저장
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
        I = M.ind(m)
        nU = float(U.values.sum())
        h, zh = I["hist"], I["zhist"]
        x0 = ((h.shift(1) <= 0) & (h > 0)).where(U)
        xz1 = ((zh.shift(1) <= 0) & (zh > 0)).where(U)
        xz2 = ((zh.shift(2) <= 0) & (zh.shift(1) > 0) & (zh > 0)).where(U)
        G, Rd = I["green"], I["red"]
        g0 = (G & ~G.shift(1, fill_value=False)).where(U)
        h1 = h.shift(1)
        tr1 = ((h1 < 0) & (h1 <= h1.rolling(10, min_periods=10).min()) & (h > h1)).where(U)
        p(f"[{name}] 종목일 {nU:,.0f} / 일반 MACD 상향 교차 종목일당 {np.nansum(x0.values) / nU:.2%}, 히스토그램 골(M1) {np.nansum(tr1.values) / nU:.2%}, "
          f"제로 래그 교차(1일) {np.nansum(xz1.values) / nU:.2%}, 제로 래그 2일 확인 {np.nansum(xz2.values) / nU:.2%}, 임펄스 초록 시작 {np.nansum(g0.values) / nU:.2%}")
        p(f"[{name}] 임펄스 색 비율: 초록 {float((G & U).values.sum() / nU):.1%}, 빨강 {float((Rd & U).values.sum() / nU):.1%}, "
          f"파랑 {1 - float(((G | Rd) & U).values.sum() / nU):.1%} / 초록 평균 길이 {runlen(G, U):.1f}일, 빨강 {runlen(Rd, U):.1f}일, "
          f"히스토그램 양수 평균 길이 {runlen(h > 0, U):.1f}일, 제로 래그 양수 {runlen(zh > 0, U):.1f}일")
        # 제로 래그가 실제로 일찍 교차하는지: 일반 교차일 기준 가장 가까운 제로 래그 교차가 며칠 앞서는지(±10일 안)
        a = x0.fillna(0).values.astype(bool)
        z = ((zh.shift(1) <= 0) & (zh > 0)).fillna(False).values
        leads = []
        T = a.shape[0]
        for t in range(10, T):
            cols = np.where(a[t])[0]
            if len(cols) == 0:
                continue
            w = z[t - 10:t + 1, cols]
            has = w.any(axis=0)
            for j in np.where(has)[0]:
                leads.append(10 - np.where(w[:, j])[0].max())
        leads = np.array(leads)
        p(f"[{name}] 일반 MACD 상향 교차 중 직전 10일 안에 제로 래그 교차가 있는 비율 {len(leads) / max(a.sum(), 1):.1%}, "
          f"앞선 날 평균 {leads.mean():.1f}일(중앙값 {np.median(leads):.0f}일)")
        p(f"[{name}] 히스토그램(가격 대비) 절대값 중앙값 {float(np.nanmedian((h / I['C']).abs().where(U).values)):.4f}, "
          f"제로 래그 {float(np.nanmedian((zh / I['C']).abs().where(U).values)):.4f}")
        cost = m["cost"]
        for tag, S in (("M0 일반 MACD 교차", M.setup_m0(m, I)),
                       ("M1 히스토그램 골", M.setup_m1(m, I)),
                       ("M2 엘더 임펄스", M.setup_m2(m, I)),
                       ("M3 제로 래그 MACD", M.setup_m3(m, I))):
            tr = K.trade_returns(M.gen_trades(m, S), cost)
            evaluate(name, m, tr, tag, cost, "0")
            save(f"기본 {name} {tag[:2]}")
        trs = M.short_returns(M.gen_trades(m, M.setup_m2_short(m, I)), cost)
        trs.to_pickle(M.RES / f"0_trades_{name}_M2_short.pkl")
        short_eval(name, m, trs, "M2 공매도 임펄스 빨강", cost)
        save(f"기본 {name} 공매도")
    save("기본 끝")


if __name__ == "__main__":
    main()
