# -*- coding: utf-8 -*-
"""보완 2 (보완 1 결과를 보고 떠오른 보완점 전부)
1) 무작위 대조 고침: 보완 1은 '진입일 시가 → 청산일 종가'라 M1의 '진입일 고가가 기준가를 넘음' 조건(그날 이미 오른 것)이 신호 쪽에 섞임.
   → 진입일 종가 → 청산일 종가로 신호·무작위(같은 날 유니버스 안 다른 종목) 모두 측정. 진입일 하루는 따로 보고.
2) 자리 제한 없는 '후보 전체 동일가중' 포트폴리오: 자리 20개는 신호가 적은 날의 '혼자 나온 신호'로 빈자리를 채워 후보 평균보다 크게 나빠짐.
   → 그날 들고 있는 모든 거래를 같은 비중으로(거래 없으면 현금), 진입·청산 때 편도 비용. 절반 익절 뒤엔 남은 절반만 주식(나머지는 현금으로 간주).
3) 필터 결합: M1·M3는 '시장 폭 넓은 날(같은 날 신호 수 ≥ 과거 중앙값) + 지수 200일선 위', M2는 '지수 200일선 아래'(보완 1에서 비용 전 플러스였던 쪽).
4) M1 파라미터 주변값(폭+국면 조건): 내부 밴드 0.3·0.5·1.0σ × 기준 고점 5·10·20일 × 눌림 확인 3·5·10일 = 27개 조합.
5) M1 청산 20일선 이탈(보유가 길어 회전율 낮음) + 폭+국면.
6) 기간 분할(2000~2012 / 2013~ / 2025 제외)·비용 2배를 위 최종 후보에 모두.
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kl_lib as K  # noqa: E402

OUT, ROWS, TROWS, GRID = [], [], [], []


def p(s):
    OUT.append(s)
    print(s, flush=True)


@njit(cache=True)
def _ew(C, n_, t_, te_, fill_, tp_, pp_, pe_, frac_, cost, T):
    """후보 전체 동일가중: 날짜별 (활성 거래의 그날 수익 합, 활성 거래 수).
    진입일: 종가/체결가 − 1 − 비용. 이후: 종가/전일 종가 − 1, 청산일은 청산가 기준 − 비용.
    절반 익절일: 익절분은 익절가(− 비용), 남은 분은 종가. 그 뒤로는 거래 수익 = 남은 비율 × 주가 수익(나머지는 현금 0)."""
    S = np.zeros(T)
    N = np.zeros(T)
    for k in range(len(n_)):
        n, t, te = n_[k], t_[k], te_[k]
        keep = 1.0
        prev = fill_[k]
        for d in range(t, te + 1):
            c = C[d, n]
            if np.isnan(c):
                c = prev
            px = pe_[k] if d == te else c
            r = px / prev - 1.0
            if d == tp_[k] and tp_[k] >= 0:
                f = frac_[k]
                r = keep * (f * (pp_[k] / prev - 1.0 - cost) + (1 - f) * r)
                if d == te:
                    r -= keep * (1 - f) * cost
                keep = keep * (1 - f)
            else:
                r = keep * r
                if d == te:
                    r -= keep * cost
            if d == t:
                r -= cost
            S[d] += r
            N[d] += 1.0
            prev = px
    return S, N


def ew_port(tr, mk, cost):
    C = mk["C"].values.astype(np.float64)
    T = len(mk["C"].index)
    S, N = _ew(C, tr.n.values.astype(np.int64), tr.t.values.astype(np.int64), tr.t_exit.values.astype(np.int64),
               tr.fill.values.astype(np.float64), tr.t_part.values.astype(np.int64), tr.p_part.values.astype(np.float64),
               tr.p_exit.values.astype(np.float64), tr.frac.values.astype(np.float64), float(cost), T)
    rf = mk["rf"].reindex(mk["C"].index).fillna(0.0).values
    r = np.where(N > 0, S / np.maximum(N, 1e-12), rf)
    r = pd.Series(r, index=mk["C"].index).loc["2000-02-01":]
    expo = float((N[mk["C"].index >= "2000-02-01"] > 0).mean())
    return r, expo


def stats(r, mk, tag, name, extra=None):
    o = K.summarize(r, mk)
    sub = {}
    for nm, a, b in (("앞", "2000-02-01", "2012-12-31"), ("뒤", "2013-01-01", None)):
        rr = r.loc[a:b] if b else r.loc[a:]
        sub[nm] = K.perf(rr, mk["rf"])["CAGR"]
        aa, tt, _ = K.alpha_t(rr, mk["bench"].reindex(rr.index).fillna(0), mk["rf"])
        sub[nm + "t"] = tt
    r25 = r[r.index.year != 2025]
    sub["2025제외"] = K.perf(r25, mk["rf"])["CAGR"]
    row = {"시장": name, "설정": tag, **o, "앞CAGR": sub["앞"], "앞알파t": sub["앞t"], "뒤CAGR": sub["뒤"],
           "뒤알파t": sub["뒤t"], "2025제외CAGR": sub["2025제외"], **(extra or {})}
    ROWS.append(row)
    p(f"  [{tag}] CAGR {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 알파 {o['연알파']:.1%}(t {o['알파t']:.2f}), 베타 {o['베타']:.2f}"
      f" / 앞 {sub['앞']:.1%}(t {sub['앞t']:.2f}) 뒤 {sub['뒤']:.1%}(t {sub['뒤t']:.2f}) 2025 제외 {sub['2025제외']:.1%}"
      + (f" / {extra}" if extra else ""))
    return o


def random_close(tr, mk, seed=0):
    rng = np.random.default_rng(seed)
    C = mk["C"].ffill().values
    U = mk["U"].reindex(mk["C"].index).fillna(False).values
    t, te, n = tr.t.values, tr.t_exit.values, tr.n.values
    own = C[te, n] / C[t, n] - 1
    day1 = C[t, n] / tr.fill.values - 1
    rnd = np.full(len(tr), np.nan)
    rday1 = np.full(len(tr), np.nan)
    O = mk["O"].values
    for i in range(len(tr)):
        cand = np.where(U[t[i] - 1] & ~np.isnan(C[t[i]]) & ~np.isnan(O[t[i]]))[0]
        if len(cand) < 2:
            continue
        j = cand[rng.integers(len(cand))]
        if j == n[i]:
            j = cand[(np.searchsorted(cand, j) + 1) % len(cand)]
        rnd[i] = C[te[i], j] / C[t[i], j] - 1
        rday1[i] = C[t[i], j] / O[t[i], j] - 1
    return own, rnd, day1, rday1


def filters(mk, S, tr, regime):
    idx = mk["C"].index
    cnt = S["setup"].sum(axis=1)
    med = cnt.expanding(252).median()
    wide = (cnt >= med).reindex(idx).fillna(False).values
    reg = regime.values
    return wide[tr.t.values - 1], reg[tr.t.values - 1]


def evaluate(name, mk, tr, tag, cost, regime_cols=None):
    """후보 평균(비용 전·뒤)·무작위 대조(종가 기준)·자리20·후보 전체 동일가중·비용 2배"""
    g = tr.ret + 2 * cost
    a, b = K.mean_t(g)
    own, rnd, d1, rd1 = random_close(tr, mk)
    ok = ~np.isnan(own) & ~np.isnan(rnd)
    dm, dt = K.mean_t(pd.Series(own[ok] - rnd[ok]))
    yrs = tr.date.dt.year.values
    part = []
    for y0, y1 in ((2000, 2012), (2013, 2026)):
        mm = ok & (yrs >= y0) & (yrs <= y1)
        x, y = K.mean_t(pd.Series(own[mm] - rnd[mm])) if mm.sum() > 2 else (np.nan, np.nan)
        part.append((x, y))
    p(f"\n--- {name} {tag}: 후보 {len(tr):,}건, 비용 전 {a:+.2%}(t {b:.2f}), 비용 뒤 {a - 2 * cost:+.2%}, 보유 {tr.hold.mean():.1f}일")
    p(f"    무작위 대조(진입일 종가→청산일 종가): 신호 {np.nanmean(own[ok]):+.2%} vs 무작위 {np.nanmean(rnd[ok]):+.2%}, 차이 {dm:+.2%}(t {dt:.2f})"
      f" / 앞 {part[0][0]:+.2%}(t {part[0][1]:.2f}) 뒤 {part[1][0]:+.2%}(t {part[1][1]:.2f}) / 진입일 하루: 신호 {np.nanmean(d1):+.2%} vs 무작위 시가→종가 {np.nanmean(rd1):+.2%}")
    TROWS.append({"시장": name, "설정": tag, "후보": len(tr), "비용전": a, "비용전t": b, "비용뒤": a - 2 * cost,
                  "무작위차이": dm, "무작위차이t": dt, "앞차이": part[0][0], "앞차이t": part[0][1], "뒤차이": part[1][0],
                  "뒤차이t": part[1][1], "진입일신호": float(np.nanmean(d1)), "진입일무작위": float(np.nanmean(rd1)),
                  "보유": tr.hold.mean()})
    trc = K.trade_returns(tr, cost)
    r, st, taken = K.portfolio(trc, mk, K=20, cost=cost, start="2000-02-01")
    stats(r, mk, f"{tag} | 자리20", name, {"회전율": round(st["회전율"], 1), "비중": round(st["평균투자비중"], 2)})
    r2, ex = ew_port(tr, mk, cost)
    stats(r2, mk, f"{tag} | 후보 전체 동일가중", name, {"투자일비율": round(ex, 2)})
    r3, _ = ew_port(tr, mk, 2 * cost)
    stats(r3, mk, f"{tag} | 후보 전체 동일가중·비용 2배", name)
    r2.to_pickle(K.RES / f"2_ew_{name}_{tag.replace(' ', '_').replace('+', '')}.pkl")
    return r2


def main():
    for name in ("KR", "US"):
        mk = K.market(name)
        I = K.indicators(mk)
        cost = mk["cost"]
        idx = mk["C"].index
        ix = mk["idx"]
        regime = (ix > ix.rolling(200, min_periods=200).mean()).reindex(idx).fillna(False)
        p(f"\n===== {name} (비용 편도 {cost:.2%}) =====")
        # 기본 3개 + 필터
        for mn, fn in (("M1", K.setup_m1), ("M2", K.setup_m2), ("M3", K.setup_m3)):
            S = fn(mk, I)
            tr = K.gen_trades(mk, S, start="2000-02-01")
            tr = K.trade_returns(tr, cost)
            wide, reg = filters(mk, S, tr, regime)
            evaluate(name, mk, tr, f"{mn} 기본", cost)
            if mn in ("M1", "M3"):
                evaluate(name, mk, tr[wide & reg].reset_index(drop=True), f"{mn} 폭+국면", cost)
            else:
                evaluate(name, mk, tr[~reg].reset_index(drop=True), f"{mn} 지수 200일선 아래", cost)
        # M1 청산 20일선 이탈 + 폭+국면
        S = K.setup_m1(mk, I)
        S["exit"] = I["Cf"] < I["ma"]
        tr = K.trade_returns(K.gen_trades(mk, S, start="2000-02-01"), cost)
        wide, reg = filters(mk, S, tr, regime)
        evaluate(name, mk, tr[wide & reg].reset_index(drop=True), "M1 청산 20일선 + 폭+국면", cost)
        # M1 주변값 27개 (폭+국면, 후보 평균과 후보 전체 동일가중만)
        p(f"\n--- {name} M1 주변값 27개 (폭+국면)")
        for inner, hi, pull in product((0.3, 0.5, 1.0), (5, 10, 20), (3, 5, 10)):
            S = K.setup_m1(mk, I, inner=inner, pull=pull, hi=hi)
            tr = K.trade_returns(K.gen_trades(mk, S, start="2000-02-01"), cost)
            wide, reg = filters(mk, S, tr, regime)
            tf = tr[wide & reg].reset_index(drop=True)
            a, b = K.mean_t(tf.ret + 2 * cost)
            r2, _ = ew_port(tf, mk, cost)
            o = K.summarize(r2, mk)
            GRID.append({"시장": name, "내부밴드": inner, "기준고점일": hi, "눌림확인일": pull, "후보": len(tf), "비용전": a,
                         "비용전t": b, "비용뒤": a - 2 * cost, "동일가중CAGR": o["CAGR"], "샤프": o["샤프"], "알파t": o["알파t"]})
            p(f"    밴드 {inner} 고점 {hi} 눌림 {pull}: 후보 {len(tf):,}, 비용 뒤 {a - 2 * cost:+.2%}(비용 전 t {b:.2f}), 동일가중 CAGR {o['CAGR']:.1%} 샤프 {o['샤프']:.2f} 알파 t {o['알파t']:.2f}")
        pd.DataFrame(ROWS).to_csv(K.RES / "2_rev2_port.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
        pd.DataFrame(TROWS).to_csv(K.RES / "2_rev2_trades.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
        pd.DataFrame(GRID).to_csv(K.RES / "2_rev2_grid.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    (K.RES / "2_rev2_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
