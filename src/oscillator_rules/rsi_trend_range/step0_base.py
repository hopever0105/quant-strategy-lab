# -*- coding: utf-8 -*-
"""기본 실행: 기준값 점검(대기열 규칙 9, double_bollinger_rsi step0의 baseline·data_check 재사용) + 데이터 검사(RSI·칼만 포함)
+ 영상 규칙 그대로 C1(RSI 50 되돌림, 공매도 쌍 포함)·C2a(일반 다이버전스)·C2b(히든 다이버전스)·C3(RSI 신호선 50 + 20일선)·C4(벡터 RSI)
평가(모든 회차 공통 evaluate): 후보 비용 전·뒤, 진입일 단위 평균·NW t, 종가 기준 무작위 대조, 자리20, 후보 전체 동일가중, 앞/뒤 절반
"""
import importlib.util as iu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cr_lib as M  # noqa: E402

K, R2 = M.K, M.R2
OUT, ROWS = [], []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def evaluate(name, mk, tr, tag, cost, prefix, save=True):
    if len(tr) < 30:
        p(f"\n[{name} | {tag}] 후보 {len(tr)}건 — 표본 부족")
        ROWS.append({"시장": name, "설정": tag, "후보": len(tr)})
        return None
    g = tr.ret + 2 * cost
    a, b = K.mean_t(g)
    ds = M.date_stats(tr)
    own, rnd, d1, rd1 = R2.random_close(tr, mk)
    ok = ~np.isnan(own) & ~np.isnan(rnd)
    dm, dt = K.mean_t(pd.Series(own[ok] - rnd[ok])) if ok.sum() > 2 else (np.nan, np.nan)
    trc = K.trade_returns(tr, cost)
    r20, st, taken = K.portfolio(trc, mk, K=20, cost=cost, start="2000-02-01")
    o20 = K.summarize(r20, mk, st, trc, taken)
    rew, ex = R2.ew_port(tr, mk, cost)
    oew = K.summarize(rew, mk)
    half = {}
    for nm, r in (("자리20", r20), ("동일가중", rew)):
        for pn, a0, b0 in (("앞", "2000-02-01", "2012-12-31"), ("뒤", "2013-01-01", None)):
            rr = r.loc[a0:b0] if b0 else r.loc[a0:]
            half[f"{nm}{pn}"] = K.perf(rr, mk["rf"])["CAGR"]
    win = float((tr.ret > 0).mean())
    row = {"시장": name, "설정": tag, "후보": len(tr), "보유": tr.hold.mean(), "승률": win, "비용전": a, "비용전t": b, "비용뒤": a - 2 * cost,
           **ds, "무작위차이": dm, "무작위t": dt, "진입일신호": float(np.nanmean(d1)), "진입일무작위": float(np.nanmean(rd1)),
           "자리20CAGR": o20["CAGR"], "자리20MDD": o20["MDD"], "자리20샤프": o20["샤프"], "자리20변동성": o20["변동성"],
           "자리20알파t": o20["알파t"], "자리20베타": o20["베타"], "자리20회전율": st["회전율"], "자리20비중": st["평균투자비중"],
           "실행거래": st["실행거래"], "실행거래평균": o20.get("거래평균"),
           "동일가중CAGR": oew["CAGR"], "동일가중MDD": oew["MDD"], "동일가중샤프": oew["샤프"], "동일가중변동성": oew["변동성"],
           "동일가중알파t": oew["알파t"], "동일가중베타": oew["베타"], "벤치CAGR": o20["벤치CAGR"], **half}
    ROWS.append(row)
    p(f"\n[{name} | {tag}] 후보 {len(tr):,}건, 보유 {tr.hold.mean():.1f}일, 승률 {win:.0%}, 비용 전 {a:+.2%}(t {b:.2f}), 비용 뒤 {a - 2 * cost:+.2%} / "
      f"진입일 단위 {ds['날짜평균']:+.2%}(t {ds['날짜t']:.2f}, NW {ds['날짜NWt']:.2f}, {ds['날짜수']:,}일)")
    p(f"    무작위 대조(진입일 종가→청산일 종가) {dm:+.2%}(t {dt:.2f}), 진입일 하루 신호 {np.nanmean(d1):+.2%} vs 무작위 {np.nanmean(rd1):+.2%}")
    p(f"    자리20 {K.fmt(o20)} / 앞 {half['자리20앞']:.1%} 뒤 {half['자리20뒤']:.1%}")
    p(f"    동일가중 CAGR {oew['CAGR']:.1%}, MDD {oew['MDD']:.1%}, 샤프 {oew['샤프']:.2f}, 변동성 {oew['변동성']:.1%}, 알파 t {oew['알파t']:.2f}, 베타 {oew['베타']:.2f}"
      f" / 앞 {half['동일가중앞']:.1%} 뒤 {half['동일가중뒤']:.1%} / 벤치 {o20['벤치CAGR']:.1%}")
    srt = r20.sort_values()
    p("    자리20 하위 5일: " + ", ".join(f"{d.date()} {v:.1%}" for d, v in srt.head(5).items()) +
      " / 상위 5일: " + ", ".join(f"{d.date()} {v:.1%}" for d, v in srt.tail(5)[::-1].items()) +
      f" / 변동성 배수 {r20.std() / mk['bench'].reindex(r20.index).std():.2f}")
    sw = rew.sort_values()
    p("    동일가중 하위 5일: " + ", ".join(f"{d.date()} {v:.1%}" for d, v in sw.head(5).items()) +
      " / 상위 5일: " + ", ".join(f"{d.date()} {v:.1%}" for d, v in sw.tail(5)[::-1].items()) +
      f" / 변동성 배수 {rew.std() / mk['bench'].reindex(rew.index).std():.2f}")
    if save:
        k = M.key(tag)
        tr.to_pickle(M.RES / f"{prefix}_trades_{name}_{k}.pkl")
        r20.to_pickle(M.RES / f"{prefix}_ret20_{name}_{k}.pkl")
        rew.to_pickle(M.RES / f"{prefix}_retew_{name}_{k}.pkl")
    return row


def short_eval(name, mk, tr, tag, cost):
    if len(tr) < 30:
        p(f"\n[{name} | {tag}] 후보 {len(tr)}건 — 표본 부족")
        return None
    a, b = K.mean_t(tr.ret)
    dm = tr.groupby("t").ret.mean()
    c, d = K.mean_t(dm)
    yr = tr.groupby(tr.date.dt.year).ret.mean()
    p(f"\n[{name} | {tag}] 공매도 거래 {len(tr):,}건, 보유 {tr.hold.mean():.1f}일, 승률 {(tr.ret > 0).mean():.0%}, 비용 뒤 거래당 {a:+.2%}(t {b:.2f}), "
      f"진입일 단위 {c:+.2%}(t {d:.2f}) / 연도별 평균 플러스 해 {int((yr > 0).sum())}/{len(yr)}")
    ROWS.append({"시장": name, "설정": tag, "후보": len(tr), "보유": tr.hold.mean(), "승률": float((tr.ret > 0).mean()), "비용뒤": a,
                 "비용전t": b, "날짜평균": c, "날짜t": d})
    return a


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def save():
    pd.DataFrame(ROWS).to_csv(M.RES / "0_base.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / "0_base_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


def main():
    KS = _load("kl_step0", M.STRAT / "bollinger_chart_rules/double_bollinger_rsi" / "step0_base.py")
    mk = {"KR": M.market("KR"), "US": M.market("US")}
    old = K.RES
    K.RES = M.RES                      # 기준값 표(0_kr_baseline.csv)를 이 폴더에 저장
    KS.baseline(mk["KR"], mk["US"])
    K.RES = old
    OUT.extend(KS.OUT)
    for name in ("KR", "US"):
        n0 = len(KS.OUT)
        KS.data_check(mk[name], name)
        OUT.extend(KS.OUT[n0:])
        m = mk[name]
        U = m["U"].reindex(m["C"].index).fillna(False) & m["C"].notna()
        I = M.ind(m)
        LW = M.lows(I)
        R = I["rsi"].where(U)
        V = I["vrsi"].where(U)
        x50 = ((I["rsi"].shift(1) < 50) & (I["rsi"] >= 50)).where(U)
        v50 = ((I["vrsi"].shift(1) <= 50) & (I["vrsi"] > 50)).where(U)
        p(f"[{name}] RSI 평균 {float(np.nanmean(R.values)):.1f}, 50 위 비율 {float((R > 50).sum().sum() / R.notna().sum().sum()):.1%}, "
          f"상승 추세(200일선 위·상승) 종목일 {float((I['up'] & U).sum().sum() / U.sum().sum()):.1%}, 하락 추세 {float((I['dn'] & U).sum().sum() / U.sum().sum()):.1%}")
        p(f"[{name}] 상승 추세 안 RSI 10·50·90% 분위 {np.nanquantile(R.where(I['up']).values, [0.1, 0.5, 0.9]).round(1).tolist()}, "
          f"하락 추세 안 {np.nanquantile(R.where(I['dn']).values, [0.1, 0.5, 0.9]).round(1).tolist()} (카드웰: 상승장 40~80)")
        p(f"[{name}] 벡터 RSI(칼만 q=0.05) − RSI 차이 절대값 중앙값 {float(np.nanmedian((V - R).abs().values)):.2f}, "
          f"RSI 50 상향 교차 종목일당 {float(np.nansum(x50.values) / U.sum().sum()):.2%}, 벡터 RSI {float(np.nansum(v50.values) / U.sum().sum()):.2%}, "
          f"벡터 RSI 70 이상 {float((V >= 70).sum().sum() / V.notna().sum().sum()):.1%}, 80 이상 {float((V >= 80).sum().sum() / V.notna().sum().sum()):.1%}")
        cost = m["cost"]
        for tag, S in (("C1 RSI 50 되돌림", M.setup_c1(m, I)),
                       ("C2a 일반 다이버전스", M.setup_c2(m, I, LW, "regular")),
                       ("C2b 히든 다이버전스", M.setup_c2(m, I, LW, "hidden")),
                       ("C3 RSI 신호선 20일선", M.setup_c3(m, I)),
                       ("C4 벡터 RSI", M.setup_c4(m, I))):
            tr = K.trade_returns(M.gen_trades(m, S), cost)
            evaluate(name, m, tr, tag, cost, "0")
            save()
        trs = M.short_returns(M.gen_trades(m, M.setup_c1_short(m, I)), cost)
        trs.to_pickle(M.RES / f"0_trades_{name}_C1_short.pkl")
        short_eval(name, m, trs, "C1 공매도 RSI 50 이탈", cost)
        save()


if __name__ == "__main__":
    main()
