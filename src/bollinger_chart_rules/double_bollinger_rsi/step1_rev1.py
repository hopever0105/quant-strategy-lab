# -*- coding: utf-8 -*-
"""보완 1 (기본 결과를 보고 떠오른 보완점 전부)
1) 무작위 진입 대조: 후보 거래마다 같은 날 유니버스 안 다른 종목을 같은 보유 기간(진입일 시가 → 청산일 종가) 동안 산 수익과 비교
2) 단순 규칙 대조: M1 눌림 조건 없이(추세 + 10일 고점 돌파) / M2 다이버전스 없이(외부 하단 터치 후 복귀) / M3 BBRSI 없이(20일 신고가 돌파만)
3) 시장 폭: 같은 날 신호 수가 과거(확장 창 252일 이상) 중앙값 이상인 날만 → 기본 진단에서 신호가 몰린 날이 좋았음
4) 시장 국면: 지수 종가 > 200일선인 날만
5) M1 청산 늦추기: 내부 상단 이탈 대신 20일선(중심선) 종가 이탈 → 회전율 감소
6) 자리 수 10·40, 우선순위 무작위, 비용 0·2배
7) 기간 분할: 2000~2012 / 2013~ / 2025 제외
신호는 t일 종가까지, 체결은 t+1일(기본과 같음).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kl_lib as K  # noqa: E402

OUT = []
ROWS = []
TROWS = []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def random_match(tr, mk, seed=0):
    """후보 거래마다 같은 진입일 유니버스 안 다른 종목 1개(무작위), 진입일 시가 → 청산일 종가. 후보 자신도 같은 방식으로 계산."""
    rng = np.random.default_rng(seed)
    O, C = mk["O"].values, mk["C"].ffill().values
    U = mk["U"].reindex(mk["C"].index).fillna(False).values
    t = tr.t.values
    te = tr.t_exit.values
    n = tr.n.values
    own = C[te, n] / O[t, n] - 1
    rnd = np.full(len(tr), np.nan)
    for i in range(len(tr)):
        cand = np.where(U[t[i] - 1] & ~np.isnan(O[t[i]]))[0]
        if len(cand) < 2:
            continue
        j = cand[rng.integers(len(cand))]
        if j == n[i]:
            j = cand[(np.searchsorted(cand, j) + 1) % len(cand)]
        rnd[i] = C[te[i], j] / O[t[i], j] - 1
    return own, rnd


def period_means(tr, cost):
    g = tr.ret + 2 * cost
    out = {}
    for nm, m in (("전체", np.ones(len(tr), bool)), ("2000~2012", tr.date.dt.year <= 2012),
                  ("2013~", tr.date.dt.year >= 2013), ("2025 제외", tr.date.dt.year != 2025)):
        x = g[m]
        mm, tt = K.mean_t(x) if len(x) > 2 else (np.nan, np.nan)
        out[nm] = (mm, tt, int(m.sum()))
    return out


def run_port(name, mk, tr, tag, K_=20, cost=None, prio_rand=False, filt=None):
    t2 = tr.copy()
    if filt is not None:
        t2 = t2[filt].reset_index(drop=True)
    if prio_rand:
        t2["prio"] = np.random.default_rng(1).random(len(t2))
    c = mk["cost"] if cost is None else cost
    t2 = K.trade_returns(t2, c)
    r, st, taken = K.portfolio(t2, mk, K=K_, cost=c, start="2000-02-01")
    o = K.summarize(r, mk, st, t2, taken)
    sub = {}
    for nm, a, b in (("앞", "2000-02-01", "2012-12-31"), ("뒤", "2013-01-01", None)):
        rr = r.loc[a:b] if b else r.loc[a:]
        sub[nm] = K.perf(rr, mk["rf"])["CAGR"]
    ROWS.append({"시장": name, "설정": tag, **o, "앞CAGR": sub["앞"], "뒤CAGR": sub["뒤"]})
    p(f"  [{tag}] {K.fmt(o)} / 앞 {sub['앞']:.1%} 뒤 {sub['뒤']:.1%}")
    return r, t2, taken


def main():
    for name in ("KR", "US"):
        mk = K.market(name)
        I = K.indicators(mk)
        cost = mk["cost"]
        idx = mk["C"].index
        ix = mk["idx"]
        regime = (ix > ix.rolling(200, min_periods=200).mean()).reindex(idx).fillna(False)
        U = mk["U"].reindex(idx).fillna(False)
        p(f"\n===== {name} (비용 편도 {cost:.2%}) =====")
        variants = {
            "M1": (K.setup_m1, {}),
            "M2": (K.setup_m2, {}),
            "M3": (K.setup_m3, {}),
        }
        for mn, (fn, kw) in variants.items():
            S = fn(mk, I, **kw)
            tr = K.trade_returns(K.gen_trades(mk, S, start="2000-02-01"), cost)
            cnt = S["setup"].sum(axis=1)
            med = cnt.expanding(252).median()
            wide = (cnt >= med).reindex(idx).fillna(False)
            tr["wide"] = wide.values[tr.t.values - 1]
            tr["reg"] = regime.values[tr.t.values - 1]
            p(f"\n--- {name} {mn} 후보 {len(tr):,}건 (비용 전 거래당 평균, t, 건수)")
            for k, v in period_means(tr, cost).items():
                p(f"    {k}: {v[0]:+.2%} (t {v[1]:.2f}, {v[2]:,}건)")
            # 1) 무작위 대조
            own, rnd = random_match(tr, mk)
            ok = ~np.isnan(own) & ~np.isnan(rnd)
            d = own[ok] - rnd[ok]
            m_d, t_d = K.mean_t(pd.Series(d))
            p(f"  무작위 대조(진입 시가→청산일 종가, 같은 날·같은 보유): 신호 {np.nanmean(own[ok]):+.2%} vs 무작위 {np.nanmean(rnd[ok]):+.2%}, "
              f"차이 {m_d:+.2%} (t {t_d:.2f}, {ok.sum():,}건)")
            for yr0, yr1 in ((2000, 2012), (2013, 2026)):
                mm = ok & (tr.date.dt.year.values >= yr0) & (tr.date.dt.year.values <= yr1)
                if mm.sum() > 2:
                    a, b = K.mean_t(pd.Series(own[mm] - rnd[mm]))
                    p(f"    {yr0}~{yr1}: 차이 {a:+.2%} (t {b:.2f}, {mm.sum():,}건)")
            TROWS.append({"시장": name, "매매법": mn, "구분": "무작위대조", "평균": m_d, "t": t_d, "건수": int(ok.sum())})
            # 3) 4) 시장 폭·국면 (후보 수준)
            for nm, msk in (("시장 폭 넓은 날", tr.wide.values), ("시장 폭 좁은 날", ~tr.wide.values),
                            ("지수 200일선 위", tr.reg.values), ("지수 200일선 아래", ~tr.reg.values)):
                x = tr.ret[msk] + 2 * cost
                a, b = K.mean_t(x)
                p(f"  {nm}: 비용 전 {a:+.2%} (t {b:.2f}, {msk.sum():,}건), 비용 뒤 {a - 2 * cost:+.2%}")
                TROWS.append({"시장": name, "매매법": mn, "구분": nm, "평균": a, "t": b, "건수": int(msk.sum())})
            # 포트폴리오 변형
            run_port(name, mk, tr, f"{mn} 기본(자리20)")
            run_port(name, mk, tr, f"{mn} 비용 0", cost=0.0)
            run_port(name, mk, tr, f"{mn} 비용 2배", cost=2 * cost)
            run_port(name, mk, tr, f"{mn} 자리10", K_=10)
            run_port(name, mk, tr, f"{mn} 자리40", K_=40)
            run_port(name, mk, tr, f"{mn} 우선순위 무작위", prio_rand=True)
            run_port(name, mk, tr, f"{mn} 시장 폭 넓은 날만", filt=tr.wide.values)
            run_port(name, mk, tr, f"{mn} 지수 200일선 위만", filt=tr.reg.values)
            run_port(name, mk, tr, f"{mn} 폭+국면", filt=tr.wide.values & tr.reg.values)
            tr.to_pickle(K.RES / f"1_trades_{name}_{mn}.pkl")
        # 2) 단순 규칙 대조
        C, ma, sd = I["Cf"], I["ma"], I["sd"]
        S1 = K.setup_m1(mk, I)
        S1n = dict(S1)
        S1n["setup"] = (C > ma + 0.5 * sd) & (ma > ma.shift(5)) & U & mk["C"].notna()
        S1slow = dict(S1)
        S1slow["exit"] = C < ma
        S2 = K.setup_m2(mk, I)
        lo = ma - 2 * sd
        S2n = dict(S2)
        S2n["setup"] = ((mk["L"].ffill() <= lo) | (C.shift(1) < lo.shift(1))) & (C > lo) & U & mk["C"].notna()
        S3 = K.setup_m3(mk, I)
        S3n = dict(S3)
        S3n["setup"] = (C > C.shift(1).rolling(20, min_periods=20).max()) & U & mk["C"].notna()
        for tag, S in (("M1 눌림 조건 없음", S1n), ("M1 청산 20일선 이탈", S1slow),
                       ("M2 다이버전스 없음", S2n), ("M3 BBRSI 없음(20일 신고가만)", S3n)):
            tr = K.trade_returns(K.gen_trades(mk, S, start="2000-02-01"), cost)
            a, b = K.mean_t(tr.ret + 2 * cost)
            p(f"\n--- {name} {tag}: 후보 {len(tr):,}건 비용 전 {a:+.2%} (t {b:.2f}), 비용 뒤 {a - 2 * cost:+.2%}, 평균 보유 {tr.hold.mean():.1f}일")
            TROWS.append({"시장": name, "매매법": tag, "구분": "단순 규칙 대조", "평균": a, "t": b, "건수": len(tr)})
            run_port(name, mk, tr, tag)
    pd.DataFrame(ROWS).to_csv(K.RES / "1_rev1_port.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(TROWS).to_csv(K.RES / "1_rev1_trades.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (K.RES / "1_rev1_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
