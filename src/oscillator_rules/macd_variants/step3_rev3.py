# -*- coding: utf-8 -*-
"""보완 3 (보완 2 결과를 보고 떠오른 보완점 전부) + 최종
1) 느린 MACD 주변값 24개(빠른 선 24·36·48·60 × 느린 선 배수 1.5·2.2·3.0 × 신호선 배수 0.375·0.75) + 표본 밖 선택(2000~2012 진입일 단위 1위 → 2013~),
   앞·뒤 순위 상관. 느린 MACD가 좋아진 것이 한 점인지 넓은 언덕인지.
2) 같은 청산 + 무작위 진입 대조를 48-104-36에도(씨앗 0·1·2): 보완 2에서 24-52-18은 무작위 진입과 같았음.
3) 엘더 삼중 스크린 근사(영상의 '방향 검증용' 원래 쓰임): 주봉 대신 일봉 5배 길이 MACD(60-130-45) 히스토그램이 5일 전보다 높음(조류 상승)
   + 일봉 M1 히스토그램 골(물결 눌림) → 매수, 청산은 M1과 같음(교차 청산). 주봉 조류 없이 M1 교차 청산과 비교.
4) 대형·유동성 상위만(한국 상위 200·미국 상위 300 / 나머지): M0 기본, M0 48-104-36.
5) 결합 M0 48-104-36 + 국면 + 종가 진입.
6) 최종 설정 연도별·벤치 이긴 해·비용 2배·상위 5% 거래 제거·진입 연도 기여·2025 제외: 영상 M0(한국·미국), M0 48-104-36(한국·미국), 200일선 보유 대조(한국·미국).
7) 차트.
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
import me_lib as M  # noqa: E402

K, R2 = M.K, M.R2
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("me_step0", HERE / "step0_base.py")
S2 = _load("me_step2", HERE / "step2_rev2.py")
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
    (M.RES / "3_rev3_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def run(name, mk, S, tag, cost, f=None, cols=None, rv=False):
    tr = K.trade_returns(M.gen_trades(mk, S), cost)
    n0 = len(S0.OUT)
    S0.evaluate(name, mk, tr, tag, cost, "3")
    OUT.extend(S0.OUT[n0:])
    if f is not None:
        n1 = len(S2.OUT)
        S2.facs(name, mk, tag, "3", f, cols, rv)
        OUT.extend(S2.OUT[n1:])
        del S2.OUT[n1:]
    return tr


# ------------------------------------------------------------ 1) 주변값·표본 밖
def grid(name, mk, I, cost):
    p(f"\n===== 1) {name} 느린 MACD 주변값 24개 + 표본 밖 =====")
    ok = mk["C"].ffill().notna()
    rows = []
    for fa in (24, 36, 48, 60):
        for sm in (1.5, 2.2, 3.0):
            for gm in (0.375, 0.75):
                sl, sg = int(round(fa * sm)), int(round(fa * gm))
                tag = f"M0 MACD {fa}-{sl}-{sg}"
                _, _, h = M.macd(I["C"], fa, sl, sg)
                tr = K.trade_returns(M.gen_trades(mk, M.setup_m0(mk, I, hist=h.where(ok))), cost)
                a = tr[tr.date <= "2012-12-31"]
                b = tr[tr.date >= "2013-01-01"]
                sa = M.date_stats(a) if len(a) > 30 else dict(날짜평균=np.nan, 날짜NWt=np.nan)
                sb = M.date_stats(b) if len(b) > 30 else dict(날짜평균=np.nan, 날짜NWt=np.nan)
                sall = M.date_stats(tr)
                r20, st, _ = K.portfolio(tr, mk, K=20, cost=cost, start="2000-02-01")
                o = K.summarize(r20, mk, st)
                row = {"시장": name, "설정": tag, "빠른선": fa, "느린선배수": sm, "신호선배수": gm, "후보": len(tr), "보유": tr.hold.mean(),
                       "전체_날짜평균": sall["날짜평균"], "전체_NWt": sall["날짜NWt"], "앞_날짜평균": sa["날짜평균"], "앞_NWt": sa["날짜NWt"],
                       "뒤_날짜평균": sb["날짜평균"], "뒤_NWt": sb["날짜NWt"], "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"],
                       "자리20샤프": o["샤프"], "자리20알파t": o["알파t"], "회전율": st["회전율"]}
                rows.append(row)
                p(f"  [{tag}] 후보 {len(tr):,}, 보유 {tr.hold.mean():.0f}일, 진입일 단위 {sall['날짜평균']:+.2%}(NW {sall['날짜NWt']:.2f}) / 앞 {sa['날짜평균']:+.2%}"
                  f" 뒤 {sb['날짜평균']:+.2%}(NW {sb['날짜NWt']:.2f}) / 자리20 {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 알파 t {o['알파t']:.2f}, 회전율 {st['회전율']:.1f}")
    d = pd.DataFrame(rows)
    ia = d["앞_날짜평균"].idxmax()
    ra = d["앞_날짜평균"].rank(ascending=False)
    rb = d["뒤_날짜평균"].rank(ascending=False)
    rc = float(ra.corr(rb, method="spearman"))
    ib = d["앞_자리20"] if "앞_자리20" in d else None
    sel = d.loc[ia]
    p(f"  → 앞(2000~2012)에서 고른 것: {sel['설정']} (앞 {sel['앞_날짜평균']:+.2%}) — 뒤 {sel['뒤_날짜평균']:+.2%}(NW {sel['뒤_NWt']:.2f}), "
      f"24개 중 뒤 순위 {int(rb[ia])}위, 앞·뒤 순위 상관 {rc:.2f} / 전체 진입일 단위 플러스 {int((d['전체_날짜평균'] > 0).sum())}개, "
      f"자리20 CAGR 중앙값 {d['자리20CAGR'].median():.1%}(최소 {d['자리20CAGR'].min():.1%}, 최대 {d['자리20CAGR'].max():.1%}), "
      f"보유 일수와 자리20 CAGR 순위 상관 {float(d['보유'].corr(d['자리20CAGR'], method='spearman')):.2f}")
    d["선택"] = d.index == ia
    d["앞뒤순위상관"] = rc
    GRID.extend(d.to_dict("records"))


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


def largecap(name, mk, I, cost, hs):
    top = 200 if name == "KR" else 300
    p(f"\n===== 4) {name} 대형·유동성 상위 {top}만 =====")
    rk = liq_rank(mk, name).values
    for tag, S in (("M0 일반 MACD 교차", M.setup_m0(mk, I)), ("M0 MACD 48-104-36", M.setup_m0(mk, I, hist=hs))):
        tr = K.trade_returns(M.gen_trades(mk, S), cost)
        big = rk[tr.t.values - 1, tr.n.values] <= top
        for nm, x in ((f"{tag} 상위{top}", tr[big]), (f"{tag} 나머지", tr[~big])):
            x = x.reset_index(drop=True)
            if len(x) < 30:
                LC.append({"시장": name, "설정": nm, "후보": len(x)})
                continue
            ds = M.date_stats(x)
            own, rnd, _, _ = R2.random_close(x, mk)
            okk = ~np.isnan(own) & ~np.isnan(rnd)
            dm, dt = K.mean_t(pd.Series(own[okk] - rnd[okk]))
            mv, tv = S2.CR2.BS1.random_vol(x, mk)
            r20, s20, _ = K.portfolio(x, mk, K=20, cost=cost, start="2000-02-01")
            o = K.summarize(r20, mk, s20)
            LC.append({"시장": name, "설정": nm, "후보": len(x), "비용뒤": x.ret.mean(), "날짜평균": ds["날짜평균"], "날짜NWt": ds["날짜NWt"],
                       "무작위차이": dm, "무작위t": dt, "변동성무작위": mv, "변동성무작위t": tv, "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"],
                       "자리20샤프": o["샤프"], "자리20알파t": o["알파t"], "자리20베타": o["베타"], "투자비중": s20["평균투자비중"]})
            p(f"  [{nm}] 후보 {len(x):,}, 비용 뒤 거래당 {x.ret.mean():+.2%}, 진입일 단위 {ds['날짜평균']:+.2%}(NW {ds['날짜NWt']:.2f}), 무작위 {dm:+.2%}(t {dt:.2f}),"
              f" 변동성 맞춘 무작위 {mv:+.2%}(t {tv:.2f}) / 자리20 CAGR {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 알파 t {o['알파t']:.2f},"
              f" 베타 {o['베타']:.2f}, 비중 {s20['평균투자비중']:.0%}")


# ------------------------------------------------------------ 6) 최종
def finals(mks):
    p("\n===== 6) 최종 설정 =====")
    sets = [("US", "0", "M0 일반 MACD 교차", "미국 M0 영상 규칙"), ("US", "2", "M0 MACD 48-104-36", "미국 M0 48-104-36"),
            ("US", "3", "결합 M0 48-104-36 국면 종가", "미국 M0 48-104-36 결합"), ("US", "2", "대조 200일선 돌파 보유", "미국 200일선 보유 대조"),
            ("KR", "0", "M0 일반 MACD 교차", "한국 M0 영상 규칙"), ("KR", "2", "M0 MACD 48-104-36", "한국 M0 48-104-36"),
            ("KR", "3", "결합 M0 48-104-36 국면 종가", "한국 M0 48-104-36 결합"), ("KR", "2", "대조 200일선 돌파 보유", "한국 200일선 보유 대조")]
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
        c25 = K.perf(r20[r20.index.year != 2025], mk["rf"])["CAGR"]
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
    save("보완 3 최종")


# ------------------------------------------------------------ 7) 차트
def plain(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def charts(mks):
    names = {"M0 일반 MACD 교차": "M0 일반 MACD 교차(12-26-9)", "M1 히스토그램 골": "M1 히스토그램 골",
             "M2 엘더 임펄스": "M2 엘더 임펄스", "M3 제로 래그 MACD": "M3 제로 래그 MACD"}
    for name in ("KR", "US"):
        mk = mks[name]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for tag, lab in names.items():
            r = pd.read_pickle(M.RES / f"0_ret20_{name}_{M.key(tag)}.pkl")
            ax.plot((1 + r).cumprod(), lw=1.1, label=lab)
        r = pd.read_pickle(M.RES / f"2_ret20_{name}_{M.key('M0 MACD 48-104-36')}.pkl")
        ax.plot((1 + r).cumprod(), lw=1.6, color="black", ls="--", label="느린 MACD 48-104-36(보완)")
        r2 = pd.read_pickle(M.RES / f"2_ret20_{name}_{M.key('대조 200일선 돌파 보유')}.pkl")
        ax.plot((1 + r2).cumprod(), lw=1.2, color="#8e44ad", ls=":", label="대조: 200일선 위 보유")
        b = mk["bench"].reindex(r.index).fillna(0)
        ax.plot((1 + b).cumprod(), lw=1.8, color="gray", label="코스피" if name == "KR" else "SPY")
        ax.set_yscale("log")
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} MACD 매매법 누적 수익(자리 20, 비용 뒤, 로그)")
        ax.legend(fontsize=8, ncol=2)
        plain(ax)
        fig.tight_layout()
        fig.savefig(M.CH / f"1_cum_{name}.png", dpi=130)
        plt.close(fig)
    # 2) MACD 길이별(빠름→느림) 진입일 단위 거래당·자리20 CAGR
    b1 = pd.read_csv(M.RES / "1_rev1_main.csv")
    b0 = pd.read_csv(M.RES / "0_base.csv")
    b2 = pd.read_csv(M.RES / "2_rev2_main.csv")
    allr = pd.concat([b0, b1, b2])
    labs = [("M0 MACD 8-17-9", "8-17-9"), ("M0 일반 MACD 교차", "12-26-9"), ("M0 MACD 19-39-9", "19-39-9"), ("M0 MACD 24-52-18", "24-52-18"),
            ("M0 MACD 36-78-27", "36-78-27"), ("M0 MACD 48-104-36", "48-104-36")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, tt in zip(axs, ("날짜평균", "자리20CAGR"), ("진입일 단위 거래당(비용 뒤, %)", "자리20 CAGR(%)")):
        for name, c in (("KR", "#c0392b"), ("US", "#2c3e50")):
            v = [float(allr[(allr["시장"] == name) & (allr["설정"] == s)][col].iloc[0]) * 100 for s, _ in labs]
            ax.plot([l for _, l in labs], v, marker="o", color=c, label="한국" if name == "KR" else "미국")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(tt)
        ax.tick_params(axis="x", rotation=30)
        ax.legend(fontsize=8)
        plain(ax)
    fig.suptitle("MACD 길이: 빠를수록 나쁘고 느릴수록 좋아짐(영상 주장과 반대)")
    fig.tight_layout()
    fig.savefig(M.CH / "2_macd_length.png", dpi=130)
    plt.close(fig)
    # 3) 엘더 임펄스·제로 래그 예시(AAPL 2023~2024)
    mk = mks["US"]
    I = M.ind(mk)
    code = "AAPL" if "AAPL" in mk["C"].columns else mk["C"].columns[0]
    sl = slice("2023-01-01", "2024-06-30")
    imp = M.impulse(I)[code].loc[sl]
    c = I["C"][code].loc[sl]
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1.4]})
    cols = imp.map({1: "#27ae60", -1: "#c0392b", 0: "#2980b9"})
    axs[0].scatter(c.index, c.values, c=cols.values, s=6)
    axs[0].set_title(f"{code} 종가와 엘더 임펄스 색(초록 매수 관점·빨강 공매도 관점·파랑 중립)")
    axs[1].bar(I["hist"][code].loc[sl].index, I["hist"][code].loc[sl].values, color="#95a5a6", width=1.0, label="일반 MACD 히스토그램")
    axs[1].plot(I["zhist"][code].loc[sl], color="#c0392b", lw=1.0, label="제로 래그 히스토그램")
    axs[1].axhline(0, color="black", lw=0.7)
    axs[1].legend(fontsize=8)
    for ax in axs:
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "3_impulse_zerolag_example.png", dpi=130)
    plt.close(fig)
    # 4) 요인 알파(자리20) 막대
    f2 = pd.read_csv(M.RES / "2_rev2_factor.csv")
    show = dict(names, **{"M0 MACD 24-52-18": "M0 느린 24-52-18", "M0 MACD 36-78-27": "M0 느린 36-78-27", "M0 MACD 48-104-36": "M0 느린 48-104-36",
                          "대조 200일선 돌파 보유": "대조 200일선 보유"})
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, name in zip(axs, ("KR", "US")):
        x = f2[(f2["시장"] == name) & (f2["방식"] == "자리20") & (f2["설정"].isin(list(show)))].drop_duplicates("설정")
        ax.barh([show[s] for s in x["설정"]], x["알파(연)"] * 100, color="#7f8c8d")
        for i, (a, t) in enumerate(zip(x["알파(연)"], x["알파t"])):
            ax.text(a * 100, i, f" t {t:.1f}", va="center", fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} 요인 회귀 알파(자리20, 연 %)")
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "4_factor_alpha.png", dpi=130)
    plt.close(fig)
    # 5) 주변값 열지도(신호선 배수 0.75)
    g = pd.DataFrame(GRID)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    im = None
    for ax, name in zip(axs, ("KR", "US")):
        x = g[(g["시장"] == name) & (g["신호선배수"] == 0.75)].pivot(index="빠른선", columns="느린선배수", values="전체_날짜평균") * 100
        im = ax.imshow(x.values, cmap="RdBu", vmin=-2, vmax=2)
        ax.set_xticks(range(len(x.columns)), [f"느린 선 ×{c}" for c in x.columns])
        ax.set_yticks(range(len(x.index)), [f"빠른 선 {int(i)}" for i in x.index])
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                ax.text(j, i, f"{x.values[i, j]:+.2f}", ha="center", va="center", fontsize=9)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} 진입일 단위 거래당(%, 신호선 ×0.75)")
    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.savefig(M.CH / "5_slow_macd_grid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    # 6) 같은 청산 + 무작위 진입 대조(느린 MACD 2개)
    d3 = pd.concat([b2, pd.read_csv(M.RES / "3_rev3_main.csv")])
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axs, ("KR", "US")):
        v, lab, colr = [], [], []
        for base, rnd in (("M0 MACD 24-52-18", "M0 24-52-18 대조 양수 구간 무작위 진입 씨앗"), ("M0 MACD 48-104-36", "M0 48-104-36 대조 양수 구간 무작위 진입 씨앗")):
            src = allr if base == "M0 MACD 24-52-18" else d3
            v.append(float(src[(src["시장"] == name) & (src["설정"] == base)]["날짜평균"].iloc[0]) * 100)
            lab.append(base.replace("M0 MACD ", "교차 "))
            colr.append("#c0392b")
            rr = d3[(d3["시장"] == name) & d3["설정"].str.startswith(rnd)]["날짜평균"].mean() * 100
            v.append(rr)
            lab.append(base.replace("M0 MACD ", "무작위 ") + "\n(씨앗 3개 평균)")
            colr.append("#95a5a6")
        ax.bar(lab, v, color=colr)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'}: 같은 청산, 진입만 다름")
        ax.set_ylabel("진입일 단위 거래당(비용 뒤, %)")
        ax.tick_params(axis="x", labelsize=8)
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "6_cross_vs_random_entry.png", dpi=130)
    plt.close(fig)
    p("\n차트 7개 저장: charts/1_cum_KR.png, 1_cum_US.png, 2_macd_length.png, 3_impulse_zerolag_example.png, 4_factor_alpha.png, 5_slow_macd_grid.png, 6_cross_vs_random_entry.png")


def main():
    del S0.ROWS[:]
    del S0.OUT[:]
    mks = {}
    for name in ("KR", "US"):
        mk = M.market(name)
        mks[name] = mk
        cost = mk["cost"]
        I = M.ind(mk)
        reg = M.index_regime(mk)
        f = pd.read_pickle(M.RES / f"2_factors_{name}.pkl")
        cols = [c for c in (["Mkt-RF", "SMB", "MOM", "STR"] if name == "KR" else ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "STR"]) if c in f.columns]
        ok = mk["C"].ffill().notna()
        hs = M.macd(I["C"], 48, 104, 36)[2].where(ok)
        p(f"\n===================== {name} =====================")
        grid(name, mk, I, cost)
        save(f"보완 3 {name} 주변값")
        p(f"\n===== 2) {name} 48-104-36 양수 구간 무작위 진입 + 같은 청산 =====")
        S1 = M.setup_m0(mk, I, hist=hs)
        n_sig = float(S1["setup"].values.sum())
        pos = M.uni(mk, hs > 0)
        n_pos = float(pos.values.sum())
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            rnd = pd.DataFrame(rng.random(pos.shape) < n_sig / n_pos, index=pos.index, columns=pos.columns)
            run(name, mk, dict(S1, setup=pos & rnd), f"M0 48-104-36 대조 양수 구간 무작위 진입 씨앗{seed}", cost)
        save(f"보완 3 {name} 무작위 진입")
        p(f"\n===== 3) {name} 엘더 삼중 스크린 근사 =====")
        hw = M.macd(I["C"], 60, 130, 45)[2].where(ok)
        tide = hw > hw.shift(5)
        run(name, mk, M.setup_m1(mk, I, exit_kind="cross", extra=tide), "삼중 스크린 주간 조류 + M1 골", cost, f, cols, rv=True)
        run(name, mk, dict(M.setup_m1(mk, I, exit_kind="cross", extra=tide), ent_close=True), "삼중 스크린 종가 진입", cost)
        save(f"보완 3 {name} 삼중 스크린")
        largecap(name, mk, I, cost, hs)
        save(f"보완 3 {name} 대형주")
        p(f"\n===== 5) {name} 결합 =====")
        run(name, mk, dict(M.setup_m0(mk, I, hist=hs, regime=reg), ent_close=True), "결합 M0 48-104-36 국면 종가", cost, f, cols, rv=True)
        save(f"보완 3 {name} 결합")
    finals(mks)
    charts(mks)
    save("보완 3 계산 끝")


if __name__ == "__main__":
    main()
