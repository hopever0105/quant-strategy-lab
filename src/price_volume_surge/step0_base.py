# -*- coding: utf-8 -*-
"""기본 실행: 기준값 점검(실행 목록 규칙 9, bollinger_chart_rules/double_bollinger_rsi step0의 baseline·data_check 재사용) + 한국 전 종목 자료 점검
+ 데이터 검사(거래량 결측·거래량 배수 분포·조건 빈도·다음 날 갭) + 기본 신호(3일 연속 상승 + 거래량 3배, 20일 보유)
평가: oscillator_rules/rsi_trend_range/step0_base.evaluate 그대로(결과 저장 폴더만 이 폴더로). 시장: 한국 전 종목(KRA), 한국 시총 상위 500(KR), 미국 상위 1,000(US)
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv_lib as M  # noqa: E402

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
BASE = "PV 3일 연속 상승 거래량 3배 20일 보유"
LAB = {"KRA": "한국 전 종목", "KR": "한국 시총 상위 500", "US": "미국 상위 1,000"}


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage="기본"):
    pd.DataFrame(ROWS).to_csv(M.RES / "0_base.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "0_base_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def markets():
    return {"KRA": M.market("KR", "all"), "KR": M.market("KR", "top"), "US": M.market("US")}


def all_baseline(mk):
    C = mk["C"]
    U = mk["U"].reindex(C.index).fillna(False)
    R = C.ffill().pct_change(fill_method=None).where(U)
    ew = R.mean(axis=1).loc["2000-02-01":]
    ks = mk["bench"].loc["2000-02-01":]
    yr = pd.DataFrame({"전 종목 동일가중": (1 + ew.fillna(0)).groupby(ew.index.year).prod() - 1,
                       "코스피": (1 + ks).groupby(ks.index.year).prod() - 1})
    yr["차이"] = yr.iloc[:, 0] - yr.iloc[:, 1]
    yr.to_csv(M.RES / "0_kra_baseline.csv", encoding="utf-8-sig", float_format="%.4f")
    p(f"[한국 전 종목] 종목 수(유니버스에 한 번이라도 든 보통주) {C.shape[1]:,}, 월별 유니버스 평균 {mk['n_uni_mean']:,.0f}(최소 {mk['n_uni_min']:,}·최대 {mk['n_uni_max']:,}),"
      f" 수정주가 보정 {mk['n_breaks']:,}건 / 동일가중 vs 코스피 일수익 상관 {ew.corr(ks):.3f}, 연수익 차이 평균 {yr['차이'].mean():+.1%},"
      f" 최대 {yr['차이'].max():+.1%}({yr['차이'].idxmax()}), 최소 {yr['차이'].min():+.1%}({yr['차이'].idxmin()})")


def main():
    KS = _load("kl_step0", M.STRAT / "bollinger_chart_rules/double_bollinger_rsi" / "step0_base.py")
    mks = markets()
    old = K.RES
    K.RES = M.RES
    KS.baseline(mks["KR"], mks["US"])
    K.RES = old
    OUT.extend(KS.OUT)
    all_baseline(mks["KRA"])
    save("0단계 기준값 점검")
    for name in ("KRA", "KR", "US"):
        mk = mks[name]
        mname = "US" if name == "US" else "KR"
        n0 = len(KS.OUT)
        KS.data_check(mk, mname)
        OUT.extend(f"  ({LAB[name]}) " + s for s in KS.OUT[n0:])
        I = M.ind(mk)
        U = mk["U"].reindex(mk["C"].index).fillna(False) & mk["C"].notna()
        nU = float(U.values.sum())
        fr = lambda x: float((x & U).values.sum() / nU)
        vnan = float((mk["V"].isna() & U).values.sum() / nU)
        vq = np.nanquantile(I["vr"].where(U).values, [0.5, 0.9, 0.99])
        s3 = I["streak"] >= 3
        v3 = I["vr"] >= 3
        S = M.setup_pv(mk, I)
        p(f"[{LAB[name]}] 종목일 {nU:,.0f} / 거래량 없음(0·결측) {vnan:.2%}, 거래량 배수 분위 50·90·99% {vq.round(2).tolist()} / "
          f"3일 연속 상승 {fr(s3):.2%}, 거래량 3배 이상 {fr(v3):.2%}, 둘 다 {fr(s3 & v3):.3%}({int(S['setup'].values.sum()):,}건)")
        st = S["setup"]
        r3 = I["r3"].where(st)
        gap = (mk["O"].shift(-1) / mk["C"] - 1).where(st)
        p(f"[{LAB[name]}] 신호일 3일 수익 분위 10·50·90% {np.nanquantile(r3.values, [0.1, 0.5, 0.9]).round(4).tolist()}, 신호일 하루 수익 중앙값 "
          f"{float(np.nanmedian(I['r1'].where(st).values)):.2%}, 다음 날 시가 갭 중앙값 {float(np.nanmedian(gap.values)):+.2%}(평균 {float(np.nanmean(gap.values)):+.2%})")
        if mname == "KR":
            lim = mk["lim"]
            near = (I["r1"] >= lim.values[:, None] * 0.95) & st
            p(f"[{LAB[name]}] 신호일 상한가 근처(가격제한폭 95% 이상) {float(near.values.sum() / max(st.values.sum(), 1)):.1%}")
        cost = mk["cost"]
        tr = K.trade_returns(M.gen_trades(mk, S), cost)
        p(f"[{LAB[name]}] 거래 {len(tr):,}건(신호 중 상한가 체결 못 함·보유 중 중복 제외), 자료 끝 청산 {tr.open.mean():.1%}")
        evaluate(name, mk, tr, BASE, cost, "0")
        save(f"0단계 기본 {name}")
    save("0단계 끝")


if __name__ == "__main__":
    main()
