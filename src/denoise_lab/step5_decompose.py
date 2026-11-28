# -*- coding: utf-8 -*-
"""결과기록 ⑥-2 수익 원천 분해 (최종 설정)
대상: ⑤ 볼린저 이벤트(원래·칼만), ④ 듀얼 S4 상위 20%(원래·칼만), 칼만 − 원래 차이, 잡음 되돌림 후보(칼만 잡음 5일 평균 롱숏·롱온리, 비용 전·후)
① 요인 회귀(일간, HAC 5): 한국 = 시장(코스피−무위험)·규모(작은−큰)·12-1 모멘텀·1개월 반전(직접 만든 3분위 요인, kathy_lien_bb 와 같은 방식)
                        미국 = Fama-French 6요인(Mkt-RF·SMB·HML·RMW·CMA·MOM, quant/cache/druck13f/ff6_daily.pkl) + 1개월 반전
② 상위 5% 제거: 볼린저는 거래 수익 상위 5% 거래 제거 후 거래 평균, 모든 포트폴리오는 일간 수익 상위 5% 날 제거 후 연수익
③ 연도별 기여: 가장 좋은 3개 해가 전체 합에서 차지하는 비율, 지수 대비 초과·이긴 해 수
출력: results/5_요인회귀.csv, results/5_상위제거.csv, results/5_연도기여.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import dn_lib as L

sys.stdout.reconfigure(encoding="utf-8")
B, E = L.B, L.E
STRAT = L.HERE.parent
QUANT = STRAT.parent.parent.parent / "quant"
FAC, TOP, YRC = [], [], []


def kr_factors(mk):
    """유니버스 안 동일가중 3분위 요인(월말 형성, 다음 달 일간): 규모(작은−큰), 12-1 모멘텀(높은−낮은), 1개월 반전(낮은−높은)
    (kathy_lien_bb/step3_rev3.py kr_factors 와 같은 식, 원본은 건드리지 않고 복사)"""
    mc = pd.read_pickle(STRAT / "dual_momentum" / "work" / "mcap_kr.pkl")
    mc.index = mc.index.to_period("M")
    C = mk["C"].ffill()
    R = mk["C"].ffill().pct_change(fill_method=None)
    U = mk["U"].reindex(C.index).fillna(False)
    me = C.groupby(C.index.to_period("M")).tail(1).index
    out = {k: pd.Series(np.nan, index=C.index) for k in ("SMB", "MOM", "STR")}
    for a, b in zip(me[:-1], me[1:]):
        m = (U.index > a) & (U.index <= b)
        if not m.any():
            continue
        u = U.loc[m].iloc[0]
        cols = u[u].index
        days = R.index[(R.index > a) & (R.index <= b)]
        rr = R.loc[days, cols]
        sigs = {}
        if a.to_period("M") in mc.index:
            sigs["SMB"] = -mc.loc[a.to_period("M")].reindex(cols)
        ia = C.index.get_loc(a)
        if ia >= 252:
            sigs["MOM"] = C.iloc[ia - 21][cols] / C.iloc[ia - 252][cols] - 1
        if ia >= 21:
            sigs["STR"] = -(C.iloc[ia][cols] / C.iloc[ia - 21][cols] - 1)
        for k, s in sigs.items():
            s = s.dropna()
            if len(s) < 30:
                continue
            hi = s[s >= s.quantile(2 / 3)].index
            lo = s[s <= s.quantile(1 / 3)].index
            out[k].loc[days] = rr[hi].mean(axis=1) - rr[lo].mean(axis=1)
    f = pd.DataFrame(out)
    f["RF"] = mk["rf"]
    f["Mkt-RF"] = mk["bench"] - mk["rf"]
    cols = [c for c in ["Mkt-RF", "SMB", "MOM", "STR"] if f[c].notna().sum() > 1000]
    return f, cols


def us_factors(mk):
    f = pd.read_pickle(QUANT / "cache" / "druck13f" / "ff6_daily.pkl").copy()
    C = mk["C"].ffill()
    R = C.pct_change(fill_method=None)
    U = mk["U"].reindex(C.index).fillna(False)
    me = C.groupby(C.index.to_period("M")).tail(1).index
    st = pd.Series(np.nan, index=C.index)
    for a, b in zip(me[:-1], me[1:]):
        m = (U.index > a) & (U.index <= b)
        if not m.any():
            continue
        u = U.loc[m].iloc[0]
        cols = u[u].index
        ia = C.index.get_loc(a)
        if ia < 21:
            continue
        s = -(C.iloc[ia][cols] / C.iloc[ia - 21][cols] - 1)
        s = s.dropna()
        days = R.index[m]
        hi = s[s >= s.quantile(2 / 3)].index
        lo = s[s <= s.quantile(1 / 3)].index
        st.loc[days] = R.loc[days, hi].mean(axis=1) - R.loc[days, lo].mean(axis=1)
    f["STR"] = st.reindex(f.index)
    cols = [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"] if c in f.columns] + ["STR"]
    return f, cols


def freg(name, tag, r, f, cols, excess=True):
    """excess=True: 전략 수익 − 무위험. False: 이미 0원 투자(롱숏·차이)라 그대로"""
    d = pd.concat([r.rename("r"), f], axis=1, join="inner").dropna()
    y = d["r"] - d["RF"] if excess else d["r"]
    m = sm.OLS(y, sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    row = {"시장": name, "대상": tag, "알파(연)": m.params["const"] * 252, "알파t": m.tvalues["const"], "R2": m.rsquared, "표본": len(d),
           "기간": f"{d.index[0]:%Y-%m}~{d.index[-1]:%Y-%m}"}
    for c in cols:
        row[c] = m.params[c]
        row[c + "_t"] = m.tvalues[c]
    FAC.append(row)
    print(f"  {name} {tag}: 알파 {row['알파(연)']:+.1%}(t {row['알파t']:.2f}), R² {row['R2']:.2f} / "
          + ", ".join(f"{c} {row[c]:+.2f}(t {row[c + '_t']:.1f})" for c in cols))


def cagr(r):
    r = r.dropna()
    return (1 + r).prod() ** (252 / len(r)) - 1


def drop_top_days(name, tag, r, frac=0.05):
    r = r.dropna()
    thr = r.quantile(1 - frac)
    kept = r[r < thr]
    row = {"시장": name, "대상": tag, "방식": "일간 수익 상위 5% 날 제거",
           "전체": r.mean() * 252, "제거 후": kept.mean() * 252, "전체 연복리": cagr(r), "제거 후 연복리": cagr(kept)}
    TOP.append(row)
    print(f"  {name} {tag}: 상위 5% 날 제거 연평균 {row['전체']:+.1%} → {row['제거 후']:+.1%}, 연복리 {row['전체 연복리']:+.1%} → {row['제거 후 연복리']:+.1%}")


def drop_top_trades(name, tag, tr, cost, frac=0.05):
    x = tr["수익"].astype(float) - 2 * cost
    thr = x.quantile(1 - frac)
    k = x[x < thr]
    srt = x.sort_values(ascending=False)
    row = {"시장": name, "대상": tag, "방식": "거래 수익 상위 5% 거래 제거(비용 뒤, 건당)",
           "전체": x.mean(), "제거 후": k.mean(), "거래 수": len(x), "승률": (x > 0).mean(), "제거 후 승률": (k > 0).mean(),
           "상위 5% 거래가 전체 합에서 차지": srt.iloc[: int(len(x) * frac)].sum() / x.sum() if x.sum() != 0 else np.nan}
    TOP.append(row)
    print(f"  {name} {tag}: 건당(비용 뒤) {row['전체']:+.2%} → 상위 5% 거래 제거 {row['제거 후']:+.2%}, 승률 {row['승률']:.1%} → {row['제거 후 승률']:.1%}")


def year_contrib(name, tag, r, bench):
    y = (1 + r.dropna()).groupby(r.dropna().index.year).prod() - 1
    by = (1 + bench.reindex(r.dropna().index).fillna(0)).groupby(r.dropna().index.year).prod() - 1
    ex = y - by
    s = y.sort_values(ascending=False)
    row = {"시장": name, "대상": tag, "연수익 합": y.sum(), "상위 3개 해": ", ".join(f"{i}({v:+.0%})" for i, v in s.iloc[:3].items()),
           "상위 3개 해 비중": s.iloc[:3].sum() / y.sum() if y.sum() != 0 else np.nan,
           "지수 대비 초과 평균": ex.mean(), "지수 이긴 해": f"{(ex > 0).sum()}/{len(ex)}",
           "가장 나쁜 해": f"{y.idxmin()}({y.min():+.0%})"}
    YRC.append(row)
    print(f"  {name} {tag}: 상위 3개 해 {row['상위 3개 해']} 비중 {row['상위 3개 해 비중']:.0%}, 지수 대비 초과 평균 {row['지수 대비 초과 평균']:+.1%}, 이긴 해 {row['지수 이긴 해']}")


def main():
    rets = pd.read_pickle(L.WORK / "rets1.pkl")
    for name in ["KR", "US"]:
        print(f"=== {name}")
        mk = L.market(name)
        cost = mk["cost"]
        f, cols = kr_factors(mk) if name == "KR" else us_factors(mk)
        print("  요인:", cols, "표본", f[cols].dropna().shape[0])
        # 볼린저 이벤트(원래·칼만) — 거래 목록이 필요해 다시 실행(1회차와 같은 설정)
        bbr = {}
        for meth, kw in [("raw", {}), ("kalman", {"lam": 0.1})]:
            P = L.denoised(mk, meth, **kw)
            z, up = B.features(mk, cf_source=P)
            res = B.run(mk, z, up)
            chk = (res["ret"] - rets[f"{name}|bb|{meth}"].reindex(res["ret"].index)).abs().max()
            print(f"  볼린저 {meth} 재실행 vs 1회차 최대 차이 {chk:.2e}")
            bbr[meth] = res
            freg(name, f"볼린저 {meth}", res["ret"], f, cols)
            drop_top_trades(name, f"볼린저 {meth}", res["trades"], cost)
            drop_top_days(name, f"볼린저 {meth}", res["ret"])
            year_contrib(name, f"볼린저 {meth}", res["ret"], mk["bench"])
        freg(name, "볼린저 칼만 − 원래", bbr["kalman"]["ret"] - bbr["raw"]["ret"], f, cols, excess=False)
        # 듀얼 S4
        k_raw = [k for k in rets if k.startswith(f"{name}|dm|S4") and k.endswith("|raw")][0]
        k_kal = [k for k in rets if k.startswith(f"{name}|dm|S4") and k.endswith("|kalman")][0]
        for tag, k in [("듀얼 S4 raw", k_raw), ("듀얼 S4 kalman", k_kal)]:
            r = rets[k]
            freg(name, tag, r, f, cols)
            drop_top_days(name, tag, r)
            year_contrib(name, tag, r, mk["bench"])
        freg(name, "듀얼 S4 칼만 − 원래", rets[k_kal] - rets[k_raw].reindex(rets[k_kal].index), f, cols, excess=False)
        # 잡음 되돌림 후보(칼만 잡음 5일 평균). 인덱스 = 신호일 t, 수익은 t+2 날 → 수익 날짜로 옮겨 요인과 맞춤
        cd = pd.read_pickle(L.WORK / f"cand_{name}.pkl")
        days = mk["U"].index
        pos = days.get_indexer(cd.index)
        ok = pos + 2 < len(days)
        cd = cd[ok]
        cd.index = days[pos[ok] + 2]
        ls_n = cd["ls"] - (cd["tv_t"] + cd["tv_b"]) * 2 * cost
        lo_n = cd["lo"] - cd["tv_t"] * 2 * cost
        for tag, r in [("잡음 되돌림 롱숏(비용 전)", cd["ls"]), ("잡음 되돌림 롱숏(비용 뒤)", ls_n),
                       ("잡음 되돌림 롱온리(비용 전)", cd["lo"]), ("잡음 되돌림 롱온리(비용 뒤)", lo_n)]:
            freg(name, tag, r, f, cols, excess=False)
        for tag, r in [("잡음 되돌림 롱숏(비용 전)", cd["ls"]), ("잡음 되돌림 롱온리(비용 전)", cd["lo"])]:
            drop_top_days(name, tag, r)
            y = r.groupby(r.index.year).sum()
            s = y.sort_values(ascending=False)
            YRC.append({"시장": name, "대상": tag, "연수익 합": y.sum(), "상위 3개 해": ", ".join(f"{i}({v:+.0%})" for i, v in s.iloc[:3].items()),
                        "상위 3개 해 비중": s.iloc[:3].sum() / y.sum(), "지수 대비 초과 평균": np.nan,
                        "지수 이긴 해": f"플러스 해 {(y > 0).sum()}/{len(y)}", "가장 나쁜 해": f"{y.idxmin()}({y.min():+.0%})"})
            print(f"  {name} {tag}: 상위 3개 해 {YRC[-1]['상위 3개 해']} 비중 {YRC[-1]['상위 3개 해 비중']:.0%}, {YRC[-1]['지수 이긴 해']}")
    pd.DataFrame(FAC).to_csv(L.OUT / "5_요인회귀.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(TOP).to_csv(L.OUT / "5_상위제거.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(YRC).to_csv(L.OUT / "5_연도기여.csv", index=False, encoding="utf-8-sig")
    print("저장: results/5_요인회귀.csv, 5_상위제거.csv, 5_연도기여.csv")


if __name__ == "__main__":
    main()
