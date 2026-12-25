# -*- coding: utf-8 -*-
"""보완 3 (보완 2 결과를 보고 떠오른 보완점 전부) + 최종 실행
1) 후보 전체 동일가중 계산 점검: 거래 하나만 넣었을 때 일간 수익을 복리로 곱한 값 = 거래 수익(비용 포함)인지.
2) 날짜 묶음 통계: 거래당 평균은 플러스(한국 M1 폭+국면 비용 뒤 +0.40%, t 16.8)인데 시간 기준 포트폴리오는 마이너스.
   같은 날 신호가 몰린 거래는 서로 상관돼 거래 단위 t값이 부풀려졌을 수 있음 → 진입일별 평균을 한 표본으로 보고 평균·t,
   진입일 신호 수 구간별 평균, 거래 단위 평균 vs 날짜 단위 평균 비교.
3) 최종 설정(한국·미국 각각): M1 폭+국면 / M1 청산 20일선 + 폭+국면 / M1 밴드 0.3·고점 20·눌림 10 + 폭+국면(주변값 최상) — 자리 20·후보 전체 동일가중
   연도별 수익률, 요인 회귀(한국: 시장·규모·12-1 모멘텀·1개월 반전 직접 만든 요인 / 미국: Fama-French 6요인 + 1개월 반전), 상위 5% 거래 제거,
   연도별 기여, 비용 0.15%(한국 낮은 비용 가정) 민감도.
4) 영상의 원래 시간 단위(10분~1시간봉): 한국 시봉 kor_price_60m(2023-11~2026-10, hourly_youtube 캐시, 일봉 수정주가 수준으로 맞춘 것)
   에서 M1·M2·M3를 같은 규칙으로(봉 단위) — 후보 평균·날짜 묶음·무작위 대조, 같은 기간 일봉 결과와 비교.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kl_lib as K  # noqa: E402
import step2_rev2 as R2  # noqa: E402

STRAT = HERE.parents[1]
QUANT = K.QUANT
OUT, ROWS, YR, FAC, CL = [], [], [], [], []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save():
    pd.DataFrame(ROWS).to_csv(K.RES / "3_rev3_port.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(CL).to_csv(K.RES / "3_rev3_cluster.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FAC).to_csv(K.RES / "3_rev3_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    if YR:
        pd.concat(YR, axis=1).to_csv(K.RES / "3_rev3_yearly.csv", encoding="utf-8-sig", float_format="%.4f")
    (K.RES / "3_rev3_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


# ------------------------------------------------------------ 1) 동일가중 점검
def check_ew(mk, tr, cost):
    p("  동일가중 계산 점검(거래 1건씩, 복리 곱 vs 거래 수익):")
    sel = list(tr.index[tr.t_part < 0][:3]) + list(tr.index[tr.t_part >= 0][:2])
    for i in sel:
        one = tr.loc[[i]].reset_index(drop=True)
        C = mk["C"].values.astype(np.float64)
        S, N = R2._ew(C, one.n.values.astype(np.int64), one.t.values.astype(np.int64), one.t_exit.values.astype(np.int64),
                      one.fill.values.astype(np.float64), one.t_part.values.astype(np.int64), one.p_part.values.astype(np.float64),
                      one.p_exit.values.astype(np.float64), one.frac.values.astype(np.float64), float(cost), len(C))
        comp = np.prod(1 + S[N > 0]) - 1
        p(f"    {one.code[0]} {one.date[0].date()}~{one.exit_date[0].date()} 절반익절 {'있음' if one.t_part[0] >= 0 else '없음'}: "
          f"복리 {comp:+.3%} / 거래 수익 {one.ret[0]:+.3%}")


# ------------------------------------------------------------ 2) 날짜 묶음
def cluster(name, tag, tr, cost):
    g = tr.groupby("t").ret
    dm = g.mean()
    a, b = K.mean_t(tr.ret)
    c, d = K.mean_t(dm)
    nday = g.size()
    # 날짜 묶음 + Newey-West(진입일 순서, 보유 겹침 고려 10일)
    y = dm.values
    m = sm.OLS(y, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    bins = pd.cut(nday, [0, 1, 3, 10, 30, 1e9], labels=["1건", "2~3건", "4~10건", "11~30건", "31건 이상"])
    by = dm.groupby(bins, observed=False).agg(["mean", "size"])
    wsum = (dm * nday).groupby(bins, observed=False).sum() / nday.groupby(bins, observed=False).sum()
    p(f"  [{name} {tag}] 거래 단위 비용 뒤 {a:+.2%}(t {b:.2f}, {len(tr):,}건) / 진입일 단위 {c:+.2%}(t {d:.2f}, NW t {m.tvalues[0]:.2f}, {len(dm):,}일)")
    p("     진입일 신호 수별 진입일 평균(일수): " + ", ".join(f"{k} {v['mean']:+.2%}({int(v['size'])})" for k, v in by.iterrows()))
    CL.append({"시장": name, "설정": tag, "거래평균": a, "거래t": b, "거래수": len(tr), "날짜평균": c, "날짜t": d,
               "날짜NWt": m.tvalues[0], "날짜수": len(dm),
               **{f"날짜평균_{k}": v for k, v in by["mean"].items()}, **{f"일수_{k}": v for k, v in by["size"].items()}})


# ------------------------------------------------------------ 3) 요인
def kr_factors(mk):
    """유니버스 안 동일가중 3분위 요인(월말 형성, 다음 달 일간): 규모(작은−큰), 12-1 모멘텀(높은−낮은), 1개월 반전(낮은−높은)"""
    sys.path.insert(0, str(STRAT / "dual_momentum"))
    mc = pd.read_pickle(STRAT / "dual_momentum" / "work" / "mcap_kr.pkl")
    mc.index = mc.index.to_period("M")
    C = mk["C"].ffill()
    R = mk["C"].ffill().pct_change(fill_method=None)
    U = mk["U"].reindex(C.index).fillna(False)
    me = C.groupby(C.index.to_period("M")).tail(1).index
    out = {k: pd.Series(np.nan, index=C.index) for k in ("SMB", "MOM", "STR")}
    for a, b in zip(me[:-1], me[1:]):
        u = U.loc[(U.index > a) & (U.index <= b)].iloc[0] if ((U.index > a) & (U.index <= b)).any() else None
        if u is None:
            continue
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


def freg(name, tag, r, f, cols):
    d = pd.concat([r.rename("r"), f], axis=1, join="inner").dropna()
    m = sm.OLS(d["r"] - d["RF"], sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    row = {"시장": name, "설정": tag, "알파(연)": m.params["const"] * 252, "알파t": m.tvalues["const"], "R2": m.rsquared, "표본": len(d)}
    for c in cols:
        row[c] = m.params[c]
        row[c + "_t"] = m.tvalues[c]
    FAC.append(row)
    p(f"    요인 회귀: 알파 {row['알파(연)']:+.1%}(t {row['알파t']:.2f}), R² {row['R2']:.2f} / " +
      ", ".join(f"{c} {row[c]:+.2f}(t {row[c + '_t']:.1f})" for c in cols))


def final(name, mk, tr, tag, cost, f, cols):
    trc = K.trade_returns(tr, cost)
    r20, st, taken = K.portfolio(trc, mk, K=20, cost=cost, start="2000-02-01")
    rew, ex = R2.ew_port(tr, mk, cost)
    for kind, r in (("자리20", r20), ("후보 전체 동일가중", rew)):
        lab = f"{tag} | {kind}"
        o = R2.stats(r, mk, lab, name)
        ROWS.append(R2.ROWS[-1])
        freg(name, lab, r, f, cols)
        y = K.yearly(r).rename(f"{name} {lab}")
        YR.append(y)
        r.to_pickle(K.RES / f"3_ret_{name}_{tag.replace(' ', '_').replace('+', '').replace('·', '')}_{kind[:2]}.pkl")
    yb = K.yearly(mk["bench"].reindex(r20.index).fillna(0)).rename(f"{name} 벤치")
    if not any(s.name == yb.name for s in YR):
        YR.append(yb)
    # 상위 5% 거래 제거(거래 단위, 자리 제한 없음)
    q = trc.ret.quantile(0.95)
    a, b = K.mean_t(trc.ret)
    c, d = K.mean_t(trc.ret[trc.ret < q])
    p(f"    상위 5% 거래(수익 {q:+.1%} 이상) 제거: 거래당 {a:+.2%}(t {b:.2f}) → {c:+.2%}(t {d:.2f})")
    yc = trc.groupby(trc.date.dt.year).ret.agg(["sum", "mean", "size"])
    yc["기여비율"] = yc["sum"] / yc["sum"].sum()
    p("    진입 연도별 거래 수익 합의 비중 상위 5개: " + ", ".join(f"{i} {v:.0%}" for i, v in yc["기여비율"].sort_values(ascending=False).head(5).items()))
    yc.to_csv(K.RES / f"3_yearcontrib_{name}_{tag.replace(' ', '_').replace('+', '').replace('·', '')}.csv", encoding="utf-8-sig")
    # 비용 0.15%(한국만) 민감도
    if name == "KR":
        rl, _ = R2.ew_port(tr, mk, 0.0015)
        trl = K.trade_returns(tr, 0.0015)
        rl20, _, _ = K.portfolio(trl, mk, K=20, cost=0.0015, start="2000-02-01")
        p(f"    비용 편도 0.15% 가정: 자리20 CAGR {K.perf(rl20, mk['rf'])['CAGR']:.1%}, 동일가중 CAGR {K.perf(rl, mk['rf'])['CAGR']:.1%}")
    return r20, rew


# ------------------------------------------------------------ 4) 시봉
def hourly_mk(mk_kr):
    sys.path.insert(0, str(STRAT / "hourly_youtube"))
    import data_h as DH
    B = DH.build()
    H = B["H"]
    p(f"  시봉 자료: {len(B['codes'])}종목, {len(H):,}봉, 대조 {B['check']}")
    O = H.pivot_table(index="t", columns="code", values="o")
    Hh = H.pivot_table(index="t", columns="code", values="h")
    L = H.pivot_table(index="t", columns="code", values="l")
    C = H.pivot_table(index="t", columns="code", values="c")
    days = C.index.normalize()
    Ud = mk_kr["U"].reindex(columns=C.columns).fillna(False)
    U = Ud.reindex(days).fillna(False)
    U.index = C.index
    ix = mk_kr["idx"]
    reg_d = (ix > ix.rolling(200, min_periods=200).mean()).shift(1)   # 전날 종가 기준
    reg = pd.Series(reg_d.reindex(days).fillna(False).values, index=C.index)
    p(f"  시봉 유니버스: 한국 일봉 유니버스(시총 상위 500)와 겹치는 종목 {int(U.any().sum())}개, 봉당 평균 {U.sum(axis=1).mean():.0f}종목")
    return dict(O=O, H=Hh, L=L, C=C, U=U, lim=pd.Series(10.0, index=C.index), rf=pd.Series(0.0, index=C.index),
                bench=pd.Series(0.0, index=C.index), idx=ix, cost=mk_kr["cost"]), reg


def hourly(mk_kr, tr_daily):
    p("\n===== 한국 시봉(60분, 하루 6봉 + 15:30 종가 봉) =====")
    mh, reg = hourly_mk(mk_kr)
    cost = mk_kr["cost"]
    I = K.indicators(mh)
    for mn, fn in (("M1", K.setup_m1), ("M2", K.setup_m2), ("M3", K.setup_m3)):
        S = fn(mh, I)
        tr = K.trade_returns(K.gen_trades(mh, S), cost)
        tr["d"] = tr.date.dt.normalize()
        a, b = K.mean_t(tr.ret + 2 * cost)
        own, rnd, d1, rd1 = R2.random_close(tr, mh)
        ok = ~np.isnan(own) & ~np.isnan(rnd)
        dm, dt = K.mean_t(pd.Series(own[ok] - rnd[ok]))
        dd = tr.groupby("d").ret.mean()
        c, d = K.mean_t(dd)
        rg = reg.values[tr.t.values - 1]
        e, f = K.mean_t(tr.ret[rg] + 2 * cost) if rg.sum() > 2 else (np.nan, np.nan)
        p(f"  [시봉 {mn}] 후보 {len(tr):,}건, 보유 {tr.hold.mean():.1f}봉, 비용 전 {a:+.2%}(t {b:.2f}), 비용 뒤 {a - 2 * cost:+.2%} / "
          f"진입일 단위 비용 뒤 {c:+.2%}(t {d:.2f}) / 무작위 대조(진입 봉 종가→청산 봉 종가) {dm:+.2%}(t {dt:.2f}) / 지수 200일선 위 비용 전 {e:+.2%}(t {f:.2f}, {int(rg.sum()):,}건)")
        CL.append({"시장": "KR 시봉", "설정": mn, "거래평균": a - 2 * cost, "거래t": b, "거래수": len(tr), "날짜평균": c, "날짜t": d,
                   "무작위차이": dm, "무작위t": dt, "국면위비용전": e, "국면위t": f})
        x = tr_daily[mn]
        x = x[(x.date >= "2023-11-14") & (x.date <= "2026-10-22")]
        g, h = K.mean_t(x.ret + 2 * cost)
        p(f"     같은 기간 일봉 {mn}: 후보 {len(x):,}건, 비용 전 {g:+.2%}(t {h:.2f}), 비용 뒤 {g - 2 * cost:+.2%}")
        tr.to_pickle(K.RES / f"3_trades_hourly_{mn}.pkl")


def chart(rets, fn, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10, 5))
    for lab, r in rets.items():
        ax.plot((1 + r).cumprod(), label=lab, lw=1.2)
    ax.set_yscale("log")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    K.CH.mkdir(exist_ok=True)
    fig.savefig(K.CH / fn, dpi=120)
    plt.close(fig)


def main():
    tr_kr = {}
    for name in ("KR", "US"):
        mk = K.market(name)
        I = K.indicators(mk)
        cost = mk["cost"]
        idx = mk["C"].index
        ix = mk["idx"]
        regime = (ix > ix.rolling(200, min_periods=200).mean()).reindex(idx).fillna(False)
        f, cols = kr_factors(mk) if name == "KR" else us_factors(mk)
        p(f"\n===== {name} (비용 편도 {cost:.2%}) / 요인 {cols} =====")
        sets = {}
        for mn, fn in (("M1", K.setup_m1), ("M2", K.setup_m2), ("M3", K.setup_m3)):
            S = fn(mk, I)
            tr = K.trade_returns(K.gen_trades(mk, S, start="2000-02-01"), cost)
            wide, reg = R2.filters(mk, S, tr, regime)
            if name == "KR":
                tr_kr[mn] = tr
            sets[f"{mn} 기본"] = tr
            if mn != "M2":
                sets[f"{mn} 폭+국면"] = tr[wide & reg].reset_index(drop=True)
            if mn == "M1":
                check_ew(mk, tr, cost)
        S = K.setup_m1(mk, I)
        S["exit"] = I["Cf"] < I["ma"]
        tr = K.trade_returns(K.gen_trades(mk, S, start="2000-02-01"), cost)
        wide, reg = R2.filters(mk, S, tr, regime)
        sets["M1 청산20일선 폭+국면"] = tr[wide & reg].reset_index(drop=True)
        S = K.setup_m1(mk, I, inner=0.3, hi=20, pull=10)
        tr = K.trade_returns(K.gen_trades(mk, S, start="2000-02-01"), cost)
        wide, reg = R2.filters(mk, S, tr, regime)
        sets["M1 밴드0.3·고점20·눌림10 폭+국면"] = tr[wide & reg].reset_index(drop=True)
        p("\n-- 날짜 묶음 통계")
        for tag, tr in sets.items():
            cluster(name, tag, tr, cost)
        save()
        p("\n-- 최종 설정")
        curves = {}
        for tag in ("M1 폭+국면", "M1 청산20일선 폭+국면", "M1 밴드0.3·고점20·눌림10 폭+국면"):
            p(f"  ({tag})")
            r20, rew = final(name, mk, sets[tag], tag, cost, f, cols)
            curves[f"{tag} 자리20"] = r20
            curves[f"{tag} 동일가중"] = rew
            save()
        for tag in ("M1 기본", "M3 폭+국면"):
            p(f"  ({tag})")
            r20, rew = final(name, mk, sets[tag], tag, cost, f, cols)
            if tag == "M1 기본":
                curves["M1 기본(영상 규칙) 자리20"] = r20
            save()
        b = mk["bench"].reindex(r20.index).fillna(0)
        curves["벤치(" + ("코스피" if name == "KR" else "SPY") + ")"] = b
        chart(curves, f"3_equity_{name}.png", f"{'한국' if name == 'KR' else '미국'} 더블 볼린저 눌림 돌파(M1) 누적 수익(로그)")
    hourly(K.market("KR"), tr_kr)
    save()


if __name__ == "__main__":
    main()
