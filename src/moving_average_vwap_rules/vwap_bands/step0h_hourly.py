# -*- coding: utf-8 -*-
"""기본 실행(시봉): 한국 60분봉(kor_price_60m, 2023-11-14 ~ 2026-10-22, hourly_youtube 캐시, KRX 요청 없음)
영상은 분·시간 차트용 VWAP이라 시봉에서도 같은 규칙을 그대로 돌린다.
- 시봉 자료: double_bollinger_rsi/step3_rev3.hourly_mk (하루 6봉 09~14시 + 15:30 종가 봉, 일봉 수정주가 배율로 맞춤, 유니버스 = 그날 일봉 시총 상위 500)
- H1 주 앵커 VWAP 하단 2σ + 장악형 양봉 → 다음 봉 시가 매수, 손절 = 두 봉 저점, 목표 = VWAP, 최대 35봉(5거래일)
- H1d 하루 앵커(세션 VWAP, 최소 3봉) 같은 규칙 — 영상 원래 설정(트레이딩뷰 세션 앵커)
- H1s 공매도 쌍(주 앵커 상단 + 장악형 음봉), 거래 단위만
- H2 다이나믹 앵커(스윙 k=7봉 = 하루) 눌림 + 장악형, 상단 밴드 목표·앵커 VWAP 아래 닫히면 청산, 최대 35봉
평가: 거래당 비용 전·뒤, 진입일 단위 평균(t), 같은 봉 무작위 종목 대조(진입 봉 종가→청산 봉 종가), 지수 200일선 위, 같은 기간 일봉 V1·V2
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
OUT, HR = [], []


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


KF = _load("kl_step3", M.STRAT / "bollinger_chart_rules/double_bollinger_rsi" / "step3_rev3.py")


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage, prefix="0h"):
    pd.DataFrame(HR).to_csv(M.RES / f"{prefix}_hourly.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (M.RES / f"{prefix}_hourly_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def hourly_market():
    mk_kr = M.market("KR")
    mh, reg = KF.hourly_mk(mk_kr)
    for s in KF.OUT[-2:]:
        p(s)
    sys.path.insert(0, str(M.STRAT / "hourly_youtube"))
    import data_h as DH
    H = DH.build()["H"]
    mh["V"] = H.pivot_table(index="t", columns="code", values="v").reindex(index=mh["C"].index, columns=mh["C"].columns)
    mh["V"] = mh["V"].where(mh["V"] > 0)
    for c in ("O", "H", "L"):
        mh[c] = mh[c].where(mh["C"].notna())
    mh["cost"] = mk_kr["cost"]
    return mk_kr, mh, reg


def hstats(mh, tr, tag, cost, reg, extra=None):
    if len(tr) < 30:
        p(f"  [{tag}] 후보 {len(tr)}건 — 표본 부족")
        HR.append({"설정": tag, "후보": len(tr)})
        return None
    days = mh["C"].index.normalize()
    tr = tr.copy()
    tr["d"] = days[tr.t.values]
    a, b = K.mean_t(tr.ret + 2 * cost)
    dd = tr.groupby("d").ret.mean()
    c, d = K.mean_t(dd)
    own, rnd, d1, rd1 = R2.random_close(tr, mh)
    ok = ~np.isnan(own) & ~np.isnan(rnd)
    e, f = K.mean_t(pd.Series(own[ok] - rnd[ok])) if ok.sum() > 2 else (np.nan, np.nan)
    rg = reg.values[tr.t.values - 1]
    g, h = K.mean_t(tr.ret[rg] + 2 * cost) if rg.sum() > 2 else (np.nan, np.nan)
    win = float((tr.ret > 0).mean())
    p(f"  [{tag}] 후보 {len(tr):,}건, 보유 {tr.hold.mean():.1f}봉, 승률 {win:.0%}, 비용 전 {a:+.2%}(t {b:.2f}), 비용 뒤 {a - 2 * cost:+.2%} / "
      f"진입일 단위 비용 뒤 {c:+.2%}(t {d:.2f}, {len(dd):,}일) / 무작위 차이 {e:+.2%}(t {f:.2f}) / 지수 200일선 위 비용 전 {g:+.2%}(t {h:.2f}, {int(rg.sum()):,}건)")
    row = {"설정": tag, "후보": len(tr), "보유봉": tr.hold.mean(), "승률": win, "비용전": a, "비용전t": b, "비용뒤": a - 2 * cost, "날짜평균": c,
           "날짜t": d, "날짜수": len(dd), "무작위차이": e, "무작위t": f, "국면위비용전": g, "국면위t": h}
    if extra:
        row.update(extra)
    HR.append(row)
    return tr


def main():
    mk_kr, mh, reg = hourly_market()
    cost = mk_kr["cost"]
    U = mh["U"] & mh["C"].notna()
    I = M.base_ind(mh)
    Bw = M.avwap(I, "W", min_bars=5)
    Bd = M.avwap(I, "D", min_bars=3)
    SW = M.swing_vwap(I, 7)
    nU = float(U.values.sum())
    for tg, B in (("주 앵커", Bw), ("하루 앵커", Bd), ("스윙 앵커 k=7", SW)):
        ok = U & B["lb"].notna()
        n = float(ok.values.sum())
        fr = lambda x: float((x & ok).values.sum() / n)
        p(f"  시봉 {tg}: 밴드 계산 봉 {n / nU:.1%}, 종가 < 하단 {fr(I['C'] < B['lb']):.2%}, 종가 > 상단 {fr(I['C'] > B['ub']):.2%}, "
          f"저가 ≤ 하단 {fr(I['L'] <= B['lb']):.2%}, σ = 0 {fr(B['sd'] <= 0):.2%}, 밴드 폭 중앙값 {float(np.nanmedian((4 * B['sd'] / B['vw']).where(ok).values)):.2%}")
    p(f"  시봉 몸통 장악형 양봉 {float((I['eng'] & U).values.sum() / nU):.2%}, 음봉 {float((I['beng'] & U).values.sum() / nU):.2%}")
    save("기본 시봉 자료")
    sets = [("H1 주 앵커 하단 밴드 장악형", M.setup_v1(mh, I, Bw, maxhold=35)),
            ("H1d 하루 앵커 하단 밴드 장악형", M.setup_v1(mh, I, Bd, maxhold=35)),
            ("H2 다이나믹 앵커 눌림 장악형", M.setup_v2(mh, I, SW, maxhold=35))]
    for tag, S in sets:
        tr = K.trade_returns(M.gen_trades(mh, S, start=None), cost)
        tr = hstats(mh, tr, tag, cost, reg)
        if tr is not None:
            tr.to_pickle(M.RES / f"0h_trades_{M.key(tag)}.pkl")
        save("기본 시봉")
    trs = M.gen_short(mh, M.setup_v1_short(mh, I, Bw, maxhold=35), cost)
    a, b = K.mean_t(trs.ret)
    p(f"  [H1s 공매도 주 앵커 상단 장악형 음봉] 거래 {len(trs):,}건, 보유 {trs.hold.mean():.1f}봉, 승률 {(trs.ret > 0).mean():.0%}, 비용 뒤 {a:+.2%}(t {b:.2f})")
    HR.append({"설정": "H1s 공매도", "후보": len(trs), "보유봉": trs.hold.mean(), "비용뒤": a, "비용전t": b})
    trs.to_pickle(M.RES / "0h_trades_H1s.pkl")
    # 같은 기간 일봉
    for tag in ("V1 달 앵커 하단 밴드 장악형", "V2 다이나믹 앵커 눌림 장악형"):
        fn = M.RES / f"0_trades_KR_{M.key(tag)}.pkl"
        if fn.exists():
            tr = pd.read_pickle(fn)
            x = tr[(tr.date >= "2023-11-14") & (tr.date <= "2026-10-22")]
            a, b = K.mean_t(x.ret + 2 * cost) if len(x) > 2 else (np.nan, np.nan)
            p(f"     같은 기간 일봉 {tag}: 후보 {len(x):,}건, 비용 전 {a:+.2%}(t {b:.2f}), 비용 뒤 {a - 2 * cost:+.2%}")
            HR.append({"설정": f"같은 기간 일봉 {tag}", "후보": len(x), "비용전": a, "비용전t": b, "비용뒤": a - 2 * cost})
    save("기본 시봉 끝")


if __name__ == "__main__":
    main()
