# -*- coding: utf-8 -*-
"""보완 1 (기본 결과를 보고 떠오른 보완점 전부)
1) 단순 규칙 대조: N1 장악형 없음 / N1 중심선을 단순 20일선으로(거래량 가중이 정보를 더하는지) / N1 팽창 조건 없음
   N2 '두 번째 바닥은 밴드 안' 조건 없음 / N2 하락 추세 조건 없음 / N3 장악형 없음(색 전환 뒤 눌림만)
2) 변동성 맞춘 무작위 대조: W 바닥·돌파 종목은 변동성이 큰 종목 → 같은 날 유니버스 안 60일 변동성 5분위가 같은 종목 중 무작위(종가 기준)
3) 국면(지수 200일선 위/아래)·시장 폭(같은 날 신호 수 ≥ 과거 중앙값) 나눠 보기
4) 비용 0·2배(후보 전체 동일가중), 2025 제외
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bu_lib as B  # noqa: E402
import importlib.util as _iu  # noqa: E402
_sp = _iu.spec_from_file_location("bu_step0", HERE / "step0_base.py")
S0 = _iu.module_from_spec(_sp)
_sp.loader.exec_module(S0)

K, R2 = B.K, B.R2
OUT, ROWS = [], []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def random_vol(tr, mk, seed=0):
    rng = np.random.default_rng(seed)
    C = mk["C"].ffill()
    vol = C.pct_change(fill_method=None).rolling(60, min_periods=40).std()
    U = mk["U"].reindex(C.index).fillna(False).values
    Cv = C.values
    Vv = vol.values
    t, te, n = tr.t.values, tr.t_exit.values, tr.n.values
    own = Cv[te, n] / Cv[t, n] - 1
    rnd = np.full(len(tr), np.nan)
    for i in range(len(tr)):
        u = U[t[i] - 1] & ~np.isnan(Vv[t[i] - 1]) & ~np.isnan(Cv[t[i]])
        cand = np.where(u)[0]
        if len(cand) < 20 or np.isnan(Vv[t[i] - 1, n[i]]):
            continue
        q = np.quantile(Vv[t[i] - 1, cand], [0.2, 0.4, 0.6, 0.8])
        b = np.searchsorted(q, Vv[t[i] - 1, n[i]])
        bc = np.searchsorted(q, Vv[t[i] - 1, cand])
        cc = cand[(bc == b) & (cand != n[i])]
        if len(cc) == 0:
            continue
        j = cc[rng.integers(len(cc))]
        rnd[i] = Cv[te[i], j] / Cv[t[i], j] - 1
    ok = ~np.isnan(own) & ~np.isnan(rnd)
    return K.mean_t(pd.Series(own[ok] - rnd[ok])) if ok.sum() > 2 else (np.nan, np.nan)


def split_stats(name, tag, tr, S, mk, regime, cost):
    cnt = S["setup"].sum(axis=1)
    med = cnt.expanding(252).median()
    wide = (cnt >= med).reindex(mk["C"].index).fillna(False).values[tr.t.values - 1]
    reg = regime.values[tr.t.values - 1]
    out = {}
    for nm, m in (("국면 위", reg), ("국면 아래", ~reg), ("폭 넓음", wide), ("폭 좁음", ~wide), ("2025 제외", tr.date.dt.year.values != 2025)):
        x = tr[m]
        if len(x) < 30:
            continue
        ds = B.date_stats(x)
        a, b = K.mean_t(x.ret + 2 * cost)
        out[nm] = (a, b, ds["날짜평균"], ds["날짜NWt"], len(x))
    p(f"    나눠 보기(비용 전 거래당 / 비용 뒤 진입일 단위 NW t): " + ", ".join(f"{k} {v[0]:+.2%}(t {v[1]:.1f}) / {v[2]:+.2%}(NW {v[3]:.1f}) {v[4]:,}건" for k, v in out.items()))
    mv, tv = random_vol(tr, mk)
    p(f"    변동성 맞춘 무작위 대조(종가 기준): {mv:+.2%}(t {tv:.2f})")
    r0, _ = R2.ew_port(tr, mk, 0.0)
    r2, _ = R2.ew_port(tr, mk, 2 * cost)
    p(f"    동일가중 비용 0: CAGR {K.perf(r0, mk['rf'])['CAGR']:.1%}, 비용 2배: {K.perf(r2, mk['rf'])['CAGR']:.1%}")
    ROWS.append({"시장": name, "설정": tag, "변동성무작위": mv, "변동성무작위t": tv, "동일가중비용0": K.perf(r0, mk["rf"])["CAGR"],
                 "동일가중비용2배": K.perf(r2, mk["rf"])["CAGR"],
                 **{f"{k}_비용전": v[0] for k, v in out.items()}, **{f"{k}_날짜NWt": v[3] for k, v in out.items()},
                 **{f"{k}_날짜평균": v[2] for k, v in out.items()}})
    return wide, reg


def main():
    for name in ("KR", "US"):
        mk = B.market(name)
        I = B.ind(mk)
        cost = mk["cost"]
        idx = mk["C"].index
        ix = mk["idx"]
        regime = (ix > ix.rolling(200, min_periods=200).mean()).reindex(idx).fillna(False)
        p(f"\n===== {name} =====")
        variants = [
            ("N1 기본", lambda: B.setup_n1(mk, I)),
            ("N1 장악형 없음", lambda: B.setup_n1(mk, I, engulf=False)),
            ("N1 중심선 단순20일선", lambda: B.setup_n1(mk, I, center="ma")),
            ("N1 팽창 조건 없음", lambda: B.setup_n1(mk, I, expand=False)),
            ("N2 기본", lambda: B.setup_n2(mk, I)),
            ("N2 둘째 바닥 밴드 안 조건 없음", lambda: B.setup_n2(mk, I, inside=False)),
            ("N2 하락 추세 조건 없음", lambda: B.setup_n2(mk, I, need_down=False)),
            ("N3 기본", lambda: B.setup_n3(mk, I)),
            ("N3 장악형 없음", lambda: B.setup_n3(mk, I, engulf=False)),
        ]
        for tag, f in variants:
            S = f()
            tr = K.trade_returns(B.gen_trades(mk, S), cost)
            S0.evaluate(name, mk, tr, tag, cost, "1")
            OUT.extend(S0.OUT[-5:])
            split_stats(name, tag, tr, S, mk, regime, cost)
            pd.DataFrame(S0.ROWS).to_csv(B.RES / "1_rev1_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
            pd.DataFrame(ROWS).to_csv(B.RES / "1_rev1_split.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
            (B.RES / "1_rev1_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
