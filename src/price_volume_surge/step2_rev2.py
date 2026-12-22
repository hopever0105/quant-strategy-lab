# -*- coding: utf-8 -*-
"""보완 2 (보완 1 결과를 보고 떠오른 보완점 전부)
1) 요인 회귀(한국 시장·규모·12-1 모멘텀·1개월 반전 + 저변동 / 미국 Fama-French 5 + 모멘텀 + 1개월 반전 + 저변동)와 변동성 맞춘 무작위:
   기본·종가 진입·가격만·3일 수익 10% 이하·국면 — 한국 마이너스가 소형·고변동 노출인지, 그것을 빼도 남는 '관심 쏠림' 몫인지.
2) 지연 진입: 신호 뒤 5일·10일 지나서 매수(20일 보유) — 반전이 첫 며칠에 끝나면 그 뒤엔 모멘텀이 남는지.
3) 하루 급증 대신 '5일 평균 거래량이 직전 20일 평균의 2배' + 3일 연속 상승 — 꾸준한 거래량 증가는 다른지.
4) 결합(보완 1에서 덜 나빴던 것 모으기): 3일 수익 10% 이하 + 지수 국면 + 신호일 종가 진입, 20일·60일 보유.
5) 한국 가격제한폭 ±15% → ±30%(2015-06-15) 전후 나눔(기본 거래).
6) 공매도 쪽 정보: 기본·5일 보유를 거꾸로 했을 때 비용 뒤 거래당·진입일 단위(한국 전 종목·시총 500·미국). 한국 시총 500은 대차 가능 종목에 가까움.
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv_lib as M  # noqa: E402

K, R2 = M.K, M.R2


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("pv_step0", HERE / "step0_base.py")
CR2 = _load("cr_step2", M.STRAT / "oscillator_rules/rsi_trend_range" / "step2_rev2.py")
CR2.M = M
PB2 = _load("pb_step2", M.STRAT / "moving_average_vwap_rules/ma_range_engulfing" / "step2_rev2.py")
KF = CR2.KF
OUT, SH, SPL = [], [], []
FAC, RV = CR2.FAC, CR2.RV
BASE = S0.BASE
LAB = S0.LAB


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "2_rev2_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FAC).drop_duplicates().to_csv(M.RES / "2_rev2_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(RV).drop_duplicates().to_csv(M.RES / "2_rev2_randvol.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(SH).to_csv(M.RES / "2_rev2_short.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(SPL).to_csv(M.RES / "2_rev2_split2015.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "2_rev2_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def facs(name, mk, tag, pre, f, cols, rv=True):
    n0 = len(CR2.OUT)
    CR2.facs(name, mk, tag, pre, f, cols)
    if rv:
        CR2.randvol(name, mk, tag, pre)
    OUT.extend(CR2.OUT[n0:])
    del CR2.OUT[n0:]


def run(name, mk, S, tag, f=None, cols=None, rv=False):
    cost = mk["cost"]
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    n0 = len(S0.OUT)
    S0.evaluate(name, mk, tr, tag, cost, "2")
    OUT.extend(S0.OUT[n0:])
    if f is not None:
        facs(name, mk, tag, "2", f, cols, rv)
    save(f"보완 2 {name} {tag}")
    return tr


def short_info(name, mk, tag, pre):
    fn = M.RES / f"{pre}_trades_{name}_{M.key(tag)}.pkl"
    if not fn.exists():
        return
    tr = pd.read_pickle(fn)
    c = mk["cost"]
    gross = tr.ret + 2 * c                       # 매수 쪽 비용 전
    sr = -gross - 2 * c                          # 공매도 쪽 비용 뒤(대차 비용 제외)
    t2 = tr.assign(ret=sr)
    m, t = K.mean_t(sr)
    ds = M.date_stats(t2)
    yr = t2.groupby(t2.date.dt.year).ret.mean()
    SH.append({"시장": name, "설정": tag, "후보": len(tr), "공매도비용뒤": m, "공매도t": t, "날짜평균": ds["날짜평균"], "날짜NWt": ds["날짜NWt"],
               "플러스해": int((yr > 0).sum()), "해수": len(yr)})
    p(f"  [{LAB[name]} {tag} 공매도 쪽] 비용 뒤 거래당 {m:+.2%}(t {t:.2f}), 진입일 단위 {ds['날짜평균']:+.2%}(NW {ds['날짜NWt']:.2f}),"
      f" 연도 평균 플러스 {int((yr > 0).sum())}/{len(yr)} (대차 비용 별도)")


def split2015(name, mk):
    tr = pd.read_pickle(M.RES / f"0_trades_{name}_{M.key(BASE)}.pkl")
    for nm, x in (("2015-06-15 전(±15%)", tr[tr.date < "2015-06-15"]), ("2015-06-15 뒤(±30%)", tr[tr.date >= "2015-06-15"])):
        x = x.reset_index(drop=True)
        ds = M.date_stats(x)
        own, rnd, _, _ = R2.random_close(x, mk)
        ok = ~np.isnan(own) & ~np.isnan(rnd)
        dm, dt = K.mean_t(pd.Series(own[ok] - rnd[ok]))
        SPL.append({"시장": name, "구간": nm, "후보": len(x), "비용뒤": x.ret.mean(), "날짜평균": ds["날짜평균"], "날짜NWt": ds["날짜NWt"],
                    "무작위차이": dm, "무작위t": dt})
        p(f"  [{LAB[name]} 기본 {nm}] 후보 {len(x):,}, 비용 뒤 거래당 {x.ret.mean():+.2%}, 진입일 단위 {ds['날짜평균']:+.2%}(NW {ds['날짜NWt']:.2f}),"
          f" 무작위 {dm:+.2%}(t {dt:.2f})")


def main():
    del S0.ROWS[:]
    del S0.OUT[:]
    mks = S0.markets()
    for name in ("KRA", "KR", "US"):
        mk = mks[name]
        I = M.ind(mk)
        reg = M.index_regime(mk)
        f, cols = KF.kr_factors(mk) if name != "US" else KF.us_factors(mk)
        f["LVOL"] = PB2.lvol_factor(mk).reindex(f.index)
        cols = cols + ["LVOL"]
        f.to_pickle(M.RES / f"2_factors_{name}.pkl")
        p(f"\n===================== {LAB[name]} =====================")
        p("\n--- 1) 요인 회귀·변동성 맞춘 무작위 ---")
        items = [(BASE, "0"), ("PV 종가 진입", "1"), ("PV 가격만(3일 연속 상승)", "1"), ("PV 3일 수익 10% 이하", "1"), ("PV 국면", "1")]
        for tag, pre in items:
            facs(name, mk, tag, pre, f, cols)
            save(f"보완 2 {name} 요인")
        p("\n--- 2) 지연 진입 ---")
        S = M.setup_pv(mk, I)
        for d in (5, 10):
            sd = M.uni(mk, S["setup"].shift(d).fillna(False).astype(bool))
            run(name, mk, dict(S, setup=sd), f"PV 신호 {d}일 뒤 진입")
        p("\n--- 3) 5일 평균 거래량 2배 + 3일 연속 상승 ---")
        run(name, mk, M.setup_pv(mk, I, need_vol=False, extra=I["vr5"] >= 2.0), "PV 5일 평균 거래량 2배")
        p("\n--- 4) 결합 ---")
        comb = M.setup_pv(mk, I, extra=I["r3"] <= 0.10, regime=reg)
        run(name, mk, dict(comb, ent_close=True), "결합 3일 10% 이하 국면 종가 20일", f, cols, rv=True)
        run(name, mk, dict(M.setup_pv(mk, I, extra=I["r3"] <= 0.10, regime=reg, hold=60), ent_close=True), "결합 3일 10% 이하 국면 종가 60일", f, cols, rv=True)
        if name != "US":
            p("\n--- 5) 가격제한폭 확대 전후 ---")
            split2015(name, mk)
            save(f"보완 2 {name} 2015 전후")
        p("\n--- 6) 공매도 쪽 정보 ---")
        short_info(name, mk, BASE, "0")
        short_info(name, mk, "PV 5일 보유", "1")
        short_info(name, mk, "PV 1일 보유", "1")
        save(f"보완 2 {name} 공매도")
    save("보완 2 계산 끝")


if __name__ == "__main__":
    main()
