# -*- coding: utf-8 -*-
"""보완 3 (보완 2 결과를 보고 떠오른 보완점 전부) + 최종
1) C5 RSI 30 지지(보완 2에서 유일하게 무작위 대비 플러스, 미국 자리20 샤프 0.44): 요인 회귀·변동성 맞춘 무작위·비용 2배·국면.
2) C5 주변값 27개(지지선 25·30·35 × 청산 RSI 50·60·70 × 최대 보유 10·20·40) — 진입일 단위 비용 뒤 평균과 자리20 CAGR. 좋은 곳이 한 점인지 넓은 언덕인지.
3) 표본 밖 선택: 27개 중 2000~2012 진입일 단위 평균이 가장 높은 설정을 고르고 2013~에서 확인, 앞·뒤 순위 상관.
4) 대형·유동성 종목만(60일 거래대금 순위 한국 상위 200·미국 상위 300): C5 RSI 30, C1 기본, C1 결합 — 작은 종목 효과인지.
5) 최종 설정 연도별·벤치 이긴 해·비용 2배·상위 5% 거래 제거·진입 연도 기여·2025 제외: 영상 규칙 C1(한국·미국), C1 결합, C5 RSI 30.
6) 차트.
"""
import importlib.util as iu
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cr_lib as M  # noqa: E402

K, R2 = M.K, M.R2
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("cr_step0", HERE / "step0_base.py")
S2 = _load("cr_step2", HERE / "step2_rev2.py")
OUT, GRID, LC, FIN, YR = [], [], [], [], []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "3_rev3_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(S2.FAC).to_csv(M.RES / "3_rev3_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(S2.RV).to_csv(M.RES / "3_rev3_randvol.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(GRID).to_csv(M.RES / "3_rev3_grid_oos.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(LC).to_csv(M.RES / "3_rev3_largecap.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FIN).to_csv(M.RES / "3_final.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    if YR:
        pd.concat(YR, axis=1).to_csv(M.RES / "3_final_yearly.csv", encoding="utf-8-sig", float_format="%.4f")
    (M.RES / "3_rev3_summary.txt").write_text("\n".join(OUT + S2.OUT), encoding="utf-8")
    M.touch_queue(stage)


def run(name, mk, S, tag, cost, f=None, cols=None, rv=False):
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    n0 = len(S0.OUT)
    S0.evaluate(name, mk, tr, tag, cost, "3")
    OUT.extend(S0.OUT[n0:])
    if f is not None:
        n1 = len(S2.OUT)
        S2.facs(name, mk, tag, "3", f, cols)
        if rv:
            S2.randvol(name, mk, tag, "3")
        OUT.extend(S2.OUT[n1:])
        del S2.OUT[n1:]
    return tr


# ------------------------------------------------------------ 2)·3) 주변값·표본 밖
def grid(name, mk, I, cost):
    p(f"\n===== 2)·3) {name} C5 주변값 27개 + 표본 밖 =====")
    rows = []
    for lv in (25.0, 30.0, 35.0):
        for ex in (50.0, 60.0, 70.0):
            for hold in (10, 20, 40):
                tag = f"C5 지지{int(lv)} 청산{int(ex)} 보유{hold}"
                tr = K.trade_returns(M.gen_trades(mk, S2.setup_c5(mk, I, lv=lv, ex_rsi=ex, hold=hold)), cost)
                a = tr[tr.date <= "2012-12-31"]
                b = tr[tr.date >= "2013-01-01"]
                sa = M.date_stats(a) if len(a) > 30 else dict(날짜평균=np.nan, 날짜NWt=np.nan)
                sb = M.date_stats(b) if len(b) > 30 else dict(날짜평균=np.nan, 날짜NWt=np.nan)
                sall = M.date_stats(tr)
                r20, st, _ = K.portfolio(tr, mk, K=20, cost=cost, start="2000-02-01")
                o = K.summarize(r20, mk, st)
                row = {"시장": name, "설정": tag, "지지": lv, "청산RSI": ex, "보유": hold, "후보": len(tr),
                       "전체_날짜평균": sall["날짜평균"], "전체_NWt": sall["날짜NWt"], "앞_날짜평균": sa["날짜평균"], "앞_NWt": sa["날짜NWt"],
                       "앞_후보": len(a), "뒤_날짜평균": sb["날짜평균"], "뒤_NWt": sb["날짜NWt"], "뒤_후보": len(b),
                       "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"], "자리20샤프": o["샤프"], "자리20알파t": o["알파t"]}
                rows.append(row)
                p(f"  [{tag}] 후보 {len(tr):,}, 진입일 단위 {sall['날짜평균']:+.2%}(NW {sall['날짜NWt']:.2f}) / 앞 {sa['날짜평균']:+.2%}(NW {sa['날짜NWt']:.2f})"
                  f" 뒤 {sb['날짜평균']:+.2%}(NW {sb['날짜NWt']:.2f}) / 자리20 {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 알파 t {o['알파t']:.2f}")
    d = pd.DataFrame(rows)
    ia = d["앞_날짜평균"].idxmax()
    ra = d["앞_날짜평균"].rank(ascending=False)
    rb = d["뒤_날짜평균"].rank(ascending=False)
    rc = float(ra.corr(rb, method="spearman"))
    sel = d.loc[ia]
    p(f"  → 앞(2000~2012)에서 고른 것: {sel['설정']} (앞 {sel['앞_날짜평균']:+.2%}) — 뒤 {sel['뒤_날짜평균']:+.2%}(NW {sel['뒤_NWt']:.2f}), "
      f"27개 중 뒤 순위 {int(rb[ia])}위, 앞·뒤 순위 상관 {rc:.2f} / 27개 중 전체 진입일 단위 플러스 {int((d['전체_날짜평균'] > 0).sum())}개, "
      f"자리20 CAGR 중앙값 {d['자리20CAGR'].median():.1%}(최소 {d['자리20CAGR'].min():.1%}, 최대 {d['자리20CAGR'].max():.1%})")
    d["선택"] = d.index == ia
    d["앞뒤순위상관"] = rc
    GRID.extend(d.to_dict("records"))
    return sel


# ------------------------------------------------------------ 4) 대형·유동성
def liq_rank(mk, name):
    C = mk["C"]
    if name == "KR":
        import ohlc_panel as OP
        amt = OP.load(log=lambda *a: None)["amt"].reindex(index=C.index, columns=C.columns).astype("float64")
    else:
        amt = C * mk["V"]
    a60 = amt.rolling(60, min_periods=40).mean().where(mk["U"].reindex(C.index).fillna(False))
    return a60.rank(axis=1, ascending=False)


def largecap(name, mk, I, cost, reg):
    top = 200 if name == "KR" else 300
    p(f"\n===== 4) {name} 대형·유동성 상위 {top}만 =====")
    rk = liq_rank(mk, name).values
    cfg = [("C5 RSI 30 지지", S2.setup_c5(mk, I, lv=30.0)),
           ("C1 RSI 50 되돌림", M.setup_c1(mk, I)),
           ("C1 결합 종가 국면 청산RSI30", dict(M.setup_c1(mk, I, ex_rsi=30.0, regime=reg), ent_close=True))]
    for tag, S in cfg:
        tr = K.trade_returns(M.gen_trades(mk, S), cost)
        big = rk[tr.t.values - 1, tr.n.values] <= top
        for nm, x in ((f"{tag} 상위{top}", tr[big]), (f"{tag} 나머지", tr[~big])):
            x = x.reset_index(drop=True)
            if len(x) < 30:
                p(f"  [{nm}] 후보 {len(x)} — 표본 부족")
                LC.append({"시장": name, "설정": nm, "후보": len(x)})
                continue
            ds = M.date_stats(x)
            own, rnd, _, _ = R2.random_close(x, mk)
            ok = ~np.isnan(own) & ~np.isnan(rnd)
            dm, dt = K.mean_t(pd.Series(own[ok] - rnd[ok]))
            mv, tv = S2.BS1.random_vol(x, mk)
            r20, s20, tk = K.portfolio(x, mk, K=20, cost=cost, start="2000-02-01")
            o = K.summarize(r20, mk, s20)
            LC.append({"시장": name, "설정": nm, "후보": len(x), "비용뒤": x.ret.mean(), "날짜평균": ds["날짜평균"], "날짜NWt": ds["날짜NWt"],
                       "무작위차이": dm, "무작위t": dt, "변동성무작위": mv, "변동성무작위t": tv, "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"],
                       "자리20샤프": o["샤프"], "자리20알파t": o["알파t"], "자리20베타": o["베타"], "투자비중": s20["평균투자비중"]})
            p(f"  [{nm}] 후보 {len(x):,}, 비용 뒤 거래당 {x.ret.mean():+.2%}, 진입일 단위 {ds['날짜평균']:+.2%}(NW {ds['날짜NWt']:.2f}), 무작위 {dm:+.2%}(t {dt:.2f}),"
              f" 변동성 맞춘 무작위 {mv:+.2%}(t {tv:.2f}) / 자리20 CAGR {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 알파 t {o['알파t']:.2f},"
              f" 베타 {o['베타']:.2f}, 비중 {s20['평균투자비중']:.0%}")


# ------------------------------------------------------------ 5) 최종
def finals(mks):
    p("\n===== 5) 최종 설정 =====")
    sets = [("US", "0", "C1 RSI 50 되돌림", "미국 C1 영상 규칙"), ("US", "2", "C1 결합 종가 국면 청산RSI30", "미국 C1 결합"),
            ("US", "3", "C5 RSI 30 지지", "미국 C5 RSI 30 지지"), ("KR", "0", "C1 RSI 50 되돌림", "한국 C1 영상 규칙"),
            ("KR", "2", "C1 결합 종가 국면 청산RSI30", "한국 C1 결합"), ("KR", "3", "C5 RSI 30 지지", "한국 C5 RSI 30 지지")]
    for name, pre, tag, label in sets:
        mk = mks[name]
        cost = mk["cost"]
        k = M.key(tag)
        tr = pd.read_pickle(M.RES / f"{pre}_trades_{name}_{k}.pkl")
        r20 = pd.read_pickle(M.RES / f"{pre}_ret20_{name}_{k}.pkl")
        rew = pd.read_pickle(M.RES / f"{pre}_retew_{name}_{k}.pkl")
        b = mk["bench"].reindex(r20.index).fillna(0)
        bname = "코스피" if name == "KR" else "SPY"
        yb = (1 + b).groupby(b.index.year).prod() - 1
        y = pd.DataFrame({f"{label} 자리20": (1 + r20).groupby(r20.index.year).prod() - 1,
                          f"{label} 동일가중": (1 + rew).groupby(rew.index.year).prod() - 1})
        if not any(bname in c for x in YR for c in x.columns):
            y[bname] = yb
        YR.append(y)
        o20 = K.summarize(r20, mk)
        oew = K.summarize(rew, mk)
        win_y = float((y[f"{label} 자리20"] > yb).mean())
        win_ew = float((y[f"{label} 동일가중"] > yb).mean())
        tr2 = K.trade_returns(tr, 2 * cost)
        r2x, _, _ = K.portfolio(tr2, mk, K=20, cost=2 * cost, start="2000-02-01")
        o2x = K.summarize(r2x, mk)
        r25 = r20[r20.index.year != 2025]
        c25 = K.perf(r25, mk["rf"])["CAGR"]
        q = tr.ret.quantile(0.95)
        x = tr[tr.ret < q]
        m_all, t_all = K.mean_t(tr.ret)
        m_cut, t_cut = K.mean_t(x.ret)
        ds_cut = M.date_stats(x)
        cy = tr.groupby(tr.date.dt.year).ret.sum()
        top3 = cy.sort_values(ascending=False).head(3)
        row = {"설정": label, "CAGR": o20["CAGR"], "MDD": o20["MDD"], "샤프": o20["샤프"], "변동성": o20["변동성"], "알파t": o20["알파t"],
               "베타": o20["베타"], "동일가중CAGR": oew["CAGR"], "동일가중MDD": oew["MDD"], "동일가중샤프": oew["샤프"],
               "벤치CAGR": o20["벤치CAGR"], "벤치MDD": o20["벤치MDD"], "벤치샤프": o20["벤치샤프"], "이긴해비율": win_y, "동일가중이긴해": win_ew,
               "비용2배CAGR": o2x["CAGR"], "비용2배샤프": o2x["샤프"], "2025제외CAGR": c25, "거래평균": m_all, "거래t": t_all,
               "상위5%제거평균": m_cut, "상위5%제거t": t_cut, "상위5%제거_날짜평균": ds_cut["날짜평균"], "상위5%제거_날짜NWt": ds_cut["날짜NWt"],
               "기여상위3년": ", ".join(f"{i} {v / cy.sum():.0%}" for i, v in top3.items()) if cy.sum() > 0 else "합 음수"}
        FIN.append(row)
        p(f"  [{label}] 자리20 CAGR {o20['CAGR']:.1%}, MDD {o20['MDD']:.1%}, 샤프 {o20['샤프']:.2f}, 변동성 {o20['변동성']:.1%}, 알파 t {o20['알파t']:.2f}, 베타 {o20['베타']:.2f}"
          f" / 동일가중 {oew['CAGR']:.1%}·{oew['MDD']:.1%}·{oew['샤프']:.2f} / 벤치 {o20['벤치CAGR']:.1%}·MDD {o20['벤치MDD']:.1%}·샤프 {o20['벤치샤프']:.2f}"
          f" / 벤치 이긴 해 자리20 {win_y:.0%}·동일가중 {win_ew:.0%}")
        p(f"     비용 2배 CAGR {o2x['CAGR']:.1%}(샤프 {o2x['샤프']:.2f}), 2025 제외 {c25:.1%} / 거래당(비용 뒤) {m_all:+.2%}(t {t_all:.2f}) → 상위 5% 제거"
          f" {m_cut:+.2%}(t {t_cut:.2f}), 진입일 단위 {ds_cut['날짜평균']:+.2%}(NW {ds_cut['날짜NWt']:.2f}) / 기여 상위 3년: {row['기여상위3년']}")
        p("     연도별(자리20): " + ", ".join(f"{i} {v:+.1%}" for i, v in y[f"{label} 자리20"].items()))
        p("     연도별(동일가중): " + ", ".join(f"{i} {v:+.1%}" for i, v in y[f"{label} 동일가중"].items()))
    save("보완 3 최종")


# ------------------------------------------------------------ 6) 차트
def plain(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def charts(mks):
    names = {"C1 RSI 50 되돌림": "C1 RSI 50 되돌림", "C2a 일반 다이버전스": "C2a 일반 다이버전스", "C2b 히든 다이버전스": "C2b 히든 다이버전스",
             "C3 RSI 신호선 20일선": "C3 RSI 신호선(50)+20일선", "C4 벡터 RSI": "C4 벡터 RSI(칼만)"}
    # 1) 누적: 영상 규칙 5개 + 벤치 (자리20)
    for name in ("KR", "US"):
        mk = mks[name]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for tag, lab in names.items():
            r = pd.read_pickle(M.RES / f"0_ret20_{name}_{M.key(tag)}.pkl")
            ax.plot((1 + r).cumprod(), lw=1.1, label=lab)
        r = pd.read_pickle(M.RES / f"3_ret20_{name}_{M.key('C5 RSI 30 지지')}.pkl")
        ax.plot((1 + r).cumprod(), lw=1.6, color="black", ls="--", label="C5 상승장 RSI 30 지지(보완)")
        b = mk["bench"].reindex(r.index).fillna(0)
        ax.plot((1 + b).cumprod(), lw=1.8, color="gray", label="코스피" if name == "KR" else "SPY")
        ax.set_yscale("log")
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} 카드웰 RSI 매매법 누적 수익(자리 20, 비용 뒤, 로그)")
        ax.legend(fontsize=8, ncol=2)
        plain(ax)
        fig.tight_layout()
        fig.savefig(M.CH / f"1_cum_{name}.png", dpi=130)
        plt.close(fig)
    # 2) C1 대 추세 안 무작위 진입(진입일 단위 비용 뒤 평균)
    d = pd.read_csv(M.RES / "2_rev2_main.csv")
    b0 = pd.read_csv(M.RES / "0_base.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axs, ("KR", "US")):
        v = [float(b0[(b0["시장"] == name) & (b0["설정"] == "C1 RSI 50 되돌림")]["날짜평균"].iloc[0])]
        lab = ["C1 RSI 50\n돌파 진입"]
        for sd in (0, 1, 2):
            v.append(float(d[(d["시장"] == name) & (d["설정"] == f"C1 대조 추세 안 무작위 진입 씨앗{sd}")]["날짜평균"].iloc[0]))
            lab.append(f"무작위\n씨앗 {sd}")
        ax.bar(lab, np.array(v) * 100, color=["#c0392b", "#95a5a6", "#95a5a6", "#95a5a6"])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'}: 같은 청산, 진입만 다름")
        ax.set_ylabel("진입일 단위 거래당 수익(비용 뒤, %)")
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "2_c1_vs_random_entry.png", dpi=130)
    plt.close(fig)
    # 3) 추세별 RSI 분포
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, name in zip(axs, ("KR", "US")):
        mk = mks[name]
        I = M.ind(mk)
        U = mk["U"].reindex(mk["C"].index).fillna(False) & mk["C"].notna()
        R = I["rsi"].where(U)
        bins = np.arange(0, 101, 2)
        for msk, lab, col in ((I["up"], "상승 추세(200일선 위·상승)", "#c0392b"), (I["dn"], "하락 추세", "#2c3e50")):
            x = R.where(msk).values.ravel()
            x = x[~np.isnan(x)]
            ax.hist(x, bins=bins, density=True, alpha=0.5, color=col, label=lab)
        for v in (40, 50, 80):
            ax.axvline(v, color="gray", lw=0.8, ls=":")
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} 종목 일봉 RSI(14) 분포")
        ax.set_xlabel("RSI")
        ax.legend(fontsize=8)
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "3_rsi_by_trend.png", dpi=130)
    plt.close(fig)
    # 4) 벡터 RSI 예시(미국 거래대금 1위 근처 종목 하나, 2023~2024)
    mk = mks["US"]
    I = M.ind(mk)
    code = "AAPL" if "AAPL" in mk["C"].columns else mk["C"].columns[0]
    sl = slice("2023-01-01", "2024-12-31")
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1.4]})
    axs[0].plot(I["C"][code].loc[sl], color="black", lw=1)
    axs[0].set_title(f"{code} 종가와 벡터 RSI(칼만 필터 RSI) 예시")
    axs[1].plot(I["rsi"][code].loc[sl], color="#95a5a6", lw=0.8, label="RSI(14)")
    axs[1].plot(I["vrsi"][code].loc[sl], color="#c0392b", lw=1.3, label="벡터 RSI(칼만 q=0.05)")
    for v, c in ((50, "black"), (70, "#e67e22"), (80, "#e74c3c")):
        axs[1].axhline(v, color=c, lw=0.7, ls="--")
    axs[1].legend(fontsize=8)
    for ax in axs:
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "4_vector_rsi_example.png", dpi=130)
    plt.close(fig)
    # 5) 요인 알파(자리20) 막대: 기본 5개
    f2 = pd.read_csv(M.RES / "2_rev2_factor.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, name in zip(axs, ("KR", "US")):
        x = f2[(f2["시장"] == name) & (f2["방식"] == "자리20") & (f2["설정"].isin(list(names)))]
        ax.barh([names[s] for s in x["설정"]], x["알파(연)"] * 100, color="#7f8c8d")
        for i, (a, t) in enumerate(zip(x["알파(연)"], x["알파t"])):
            ax.text(a * 100, i, f" t {t:.1f}", va="center", fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} 요인 회귀 알파(자리20, 연 %)")
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "5_factor_alpha.png", dpi=130)
    plt.close(fig)
    # 6) C5 주변값 열지도(진입일 단위 평균, 보유 20)
    g = pd.DataFrame(GRID)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axs, ("KR", "US")):
        x = g[(g["시장"] == name) & (g["보유"] == 20)].pivot(index="지지", columns="청산RSI", values="전체_날짜평균") * 100
        im = ax.imshow(x.values, cmap="RdBu", vmin=-1, vmax=1)
        ax.set_xticks(range(len(x.columns)), [f"청산 RSI>{int(c)}" for c in x.columns])
        ax.set_yticks(range(len(x.index)), [f"지지 RSI<{int(i)}" for i in x.index])
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                ax.text(j, i, f"{x.values[i, j]:+.2f}", ha="center", va="center", fontsize=9)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} C5 진입일 단위 거래당(%, 보유 20일)")
    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.savefig(M.CH / "6_c5_grid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    p("\n차트 6개 저장: charts/1_cum_KR.png, 1_cum_US.png, 2_c1_vs_random_entry.png, 3_rsi_by_trend.png, 4_vector_rsi_example.png, 5_factor_alpha.png, 6_c5_grid.png")


def main():
    mks = {}
    for name in ("KR", "US"):
        mk = M.market(name)
        mks[name] = mk
        cost = mk["cost"]
        I = M.ind(mk)
        reg = M.index_regime(mk)
        f = pd.read_pickle(M.RES / f"2_factors_{name}.pkl")
        cols = [c for c in (["Mkt-RF", "SMB", "MOM", "STR"] if name == "KR" else ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "STR"]) if c in f.columns]
        p(f"\n===================== {name} =====================")
        p("\n===== 1) C5 RSI 30 지지 =====")
        run(name, mk, S2.setup_c5(mk, I, lv=30.0), "C5 RSI 30 지지", cost, f, cols, rv=True)
        run(name, mk, S2.setup_c5(mk, I, lv=30.0, regime=reg), "C5 RSI 30 지지 국면", cost, f, cols, rv=True)
        run(name, mk, S2.setup_c5(mk, I, lv=30.0), "C5 RSI 30 지지 비용2배", 2 * cost)
        save(f"보완 3 {name} C5")
        grid(name, mk, I, cost)
        save(f"보완 3 {name} 주변값")
        largecap(name, mk, I, cost, reg)
        save(f"보완 3 {name} 대형주")
    finals(mks)
    charts(mks)
    save("보완 3 계산 끝")


if __name__ == "__main__":
    main()
