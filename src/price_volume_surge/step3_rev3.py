# -*- coding: utf-8 -*-
"""보완 3 (보완 2 결과를 보고 떠오른 보완점 전부) + 최종
1) 결합의 같은 풀 무작위 진입(씨앗 0~4): 풀 = 지수 국면 + 3일 연속 상승 + 3일 수익 10% 이하(거래량 조건만 뺌), 같은 보유·종가 진입.
   보완 2 결합 플러스가 '거래량 급증'의 몫인지, 국면 + 완만한 상승 풀의 몫인지. 한국 전 종목 60일·20일, 시총 500 20일, 미국 60일.
2) 주변값 18개(거래량 2·3·5배 × 3일 수익 상한 5·10·15% × 보유 20·60일, 모두 국면 + 종가 진입) + 표본 밖 선택(2000~2012 자리20 1위 → 2013~), 순위 상관.
3) 대형·유동성 상위(한국 전 종목 60일 거래대금 상위 200·미국 상위 300)와 나머지: 기본·결합.
4) 최종 설정 연도별·벤치 이긴 해·비용 2배·상위 5% 거래 제거·진입 연도 기여·2025 제외, 가설의 약한 구간(2000·2005~2008·2020~2022).
5) 차트.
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
import pv_lib as M  # noqa: E402

K, R2 = M.K, M.R2
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("pv_step0", HERE / "step0_base.py")
ME3 = _load("me_step3", M.STRAT / "oscillator_rules/macd_variants" / "step3_rev3.py")     # liq_rank
OUT, GRID, LC, FIN, YR, RC = [], [], [], [], [], []
BASE = S0.BASE
LAB = S0.LAB
BEN = {"KRA": 0.070, "KR": 0.070, "US": 0.082}
MAIN = {"KRA": ("결합 3일 10% 이하 국면 종가 60일", 60), "KR": ("결합 3일 10% 이하 국면 종가 20일", 20), "US": ("결합 3일 10% 이하 국면 종가 60일", 60)}


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(GRID).to_csv(M.RES / "3_rev3_grid_oos.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(LC).to_csv(M.RES / "3_rev3_largecap.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(RC).to_csv(M.RES / "3_rev3_random_combo.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FIN).to_csv(M.RES / "3_final.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    if YR:
        pd.concat(YR, axis=1).to_csv(M.RES / "3_final_yearly.csv", encoding="utf-8-sig", float_format="%.4f")
    (M.RES / "3_rev3_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def comb(mk, I, reg, hold, vmult=3.0, rmax=0.10):
    return dict(M.setup_pv(mk, I, vmult=vmult, extra=I["r3"] <= rmax, regime=reg, hold=hold), ent_close=True)


def pool_of(mk, I, reg, rmax=0.10):
    rg = pd.DataFrame(np.repeat(reg.reindex(I["C"].index).fillna(False).values[:, None], I["C"].shape[1], axis=1),
                      index=I["C"].index, columns=I["C"].columns)
    return M.uni(mk, (I["streak"] >= 3) & (I["r3"] <= rmax) & rg)


# ------------------------------------------------------------ 1) 결합 무작위 진입
def rnd_combo(name, mk, I, reg, cost):
    holds = (60, 20) if name == "KRA" else (MAIN[name][1],)
    pool = pool_of(mk, I, reg)
    for h in holds:
        tag = f"결합 3일 10% 이하 국면 종가 {h}일"
        S = comb(mk, I, reg, h)
        p(f"\n===== 1) {LAB[name]} {tag}: 같은 보유 + 같은 풀(국면 + 3일 연속 상승 + 3일 수익 10% 이하, 거래량 조건 없음) 안 무작위 진입 5개 =====")
        tr0 = K.trade_returns(M.gen_trades(mk, S), cost)
        r0, s0, _ = K.portfolio(tr0, mk, K=20, cost=cost, start="2000-02-01")
        o0 = K.summarize(r0, mk, s0)
        d0 = M.date_stats(tr0)
        RC.append({"시장": name, "설정": tag, "종류": "신호", "후보": len(tr0), "날짜평균": d0["날짜평균"], "날짜NWt": d0["날짜NWt"],
                   "자리20CAGR": o0["CAGR"], "자리20MDD": o0["MDD"], "자리20샤프": o0["샤프"], "투자비중": s0["평균투자비중"]})
        n_sig = float(S["setup"].values.sum())
        n_pool = float(pool.values.sum())
        p(f"  풀 종목일 {n_pool:,.0f}, 신호 {n_sig:,.0f} → 뽑는 확률 {n_sig / n_pool:.3%}")
        vals, dv = [], []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            r = pd.DataFrame(rng.random(pool.shape) < n_sig / n_pool, index=pool.index, columns=pool.columns)
            tr = K.trade_returns(M.gen_trades(mk, dict(S, setup=pool & r)), cost)
            rr, st, _ = K.portfolio(tr, mk, K=20, cost=cost, start="2000-02-01")
            o = K.summarize(rr, mk, st)
            d = M.date_stats(tr)
            vals.append(o["CAGR"])
            dv.append(d["날짜평균"])
            RC.append({"시장": name, "설정": tag, "종류": f"무작위 씨앗{seed}", "후보": len(tr), "날짜평균": d["날짜평균"], "날짜NWt": d["날짜NWt"],
                       "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"], "자리20샤프": o["샤프"], "투자비중": st["평균투자비중"]})
            p(f"  [무작위 씨앗{seed}] 후보 {len(tr):,}, 진입일 단위 {d['날짜평균']:+.2%}(NW {d['날짜NWt']:.2f}), 자리20 {o['CAGR']:.1%}·MDD {o['MDD']:.1%}·샤프 {o['샤프']:.2f}, 비중 {st['평균투자비중']:.0%}")
        p(f"  [신호] 후보 {len(tr0):,}, 진입일 단위 {d0['날짜평균']:+.2%}(NW {d0['날짜NWt']:.2f}), 자리20 {o0['CAGR']:.1%}·MDD {o0['MDD']:.1%}·샤프 {o0['샤프']:.2f},"
          f" 비중 {s0['평균투자비중']:.0%} → 무작위 5개 자리20 CAGR 평균 {np.mean(vals):.1%}(최소 {min(vals):.1%}, 최대 {max(vals):.1%}),"
          f" 진입일 단위 평균 {np.mean(dv):+.2%}, 신호 순위 {1 + sum(v > o0['CAGR'] for v in vals)}/6")


# ------------------------------------------------------------ 2) 주변값
def grid(name, mk, I, cost, reg):
    p(f"\n===== 2) {LAB[name]} 주변값 18개 + 표본 밖 (국면 + 종가 진입) =====")
    rows = []
    for vm in (2.0, 3.0, 5.0):
        for rm in (0.05, 0.10, 0.15):
            for h in (20, 60):
                tag = f"거래량 {int(vm)}배 3일 수익 {int(rm * 100)}% 이하 {h}일"
                tr = K.trade_returns(M.gen_trades(mk, comb(mk, I, reg, h, vm, rm)), cost)
                if len(tr) < 60:
                    p(f"  [{tag}] 후보 {len(tr)} — 표본 부족")
                    continue
                a = tr[tr.date <= "2012-12-31"]
                b = tr[tr.date >= "2013-01-01"]
                sa = M.date_stats(a) if len(a) > 30 else dict(날짜평균=np.nan, 날짜NWt=np.nan)
                sb = M.date_stats(b) if len(b) > 30 else dict(날짜평균=np.nan, 날짜NWt=np.nan)
                sall = M.date_stats(tr)
                r20, st, _ = K.portfolio(tr, mk, K=20, cost=cost, start="2000-02-01")
                o = K.summarize(r20, mk, st)
                ca = K.perf(r20.loc[:"2012-12-31"], mk["rf"])["CAGR"]
                cb = K.perf(r20.loc["2013-01-01":], mk["rf"])["CAGR"]
                rows.append({"시장": name, "설정": tag, "거래량": vm, "3일상한": rm, "보유": h, "후보": len(tr),
                             "전체_날짜평균": sall["날짜평균"], "전체_NWt": sall["날짜NWt"], "앞_날짜평균": sa["날짜평균"], "앞_NWt": sa["날짜NWt"],
                             "뒤_날짜평균": sb["날짜평균"], "뒤_NWt": sb["날짜NWt"], "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"],
                             "자리20샤프": o["샤프"], "자리20알파t": o["알파t"], "투자비중": st["평균투자비중"], "앞CAGR": ca, "뒤CAGR": cb})
                p(f"  [{tag}] 후보 {len(tr):,}, 진입일 단위 {sall['날짜평균']:+.2%}(NW {sall['날짜NWt']:.2f}) / 앞 {sa['날짜평균']:+.2%} 뒤 {sb['날짜평균']:+.2%}"
                  f"(NW {sb['날짜NWt']:.2f}) / 자리20 {o['CAGR']:.1%}(앞 {ca:.1%}·뒤 {cb:.1%}), MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 알파 t {o['알파t']:.2f}, 비중 {st['평균투자비중']:.0%}")
    d = pd.DataFrame(rows)
    ia = d["앞CAGR"].idxmax()
    rc = float(d["앞CAGR"].rank().corr(d["뒤CAGR"].rank(), method="spearman"))
    rcd = float(d["앞_날짜평균"].rank().corr(d["뒤_날짜평균"].rank(), method="spearman"))
    rb = d["뒤CAGR"].rank(ascending=False)
    sel = d.loc[ia]
    p(f"  → 앞(2000~2012) 자리20 CAGR 1위: {sel['설정']} (앞 {sel['앞CAGR']:.1%}) — 뒤(2013~) {sel['뒤CAGR']:.1%}, {len(d)}개 중 뒤 {int(rb[ia])}위,"
      f" CAGR 순위 상관 {rc:.2f}, 진입일 단위 순위 상관 {rcd:.2f} / 진입일 단위 플러스 {int((d['전체_날짜평균'] > 0).sum())}개,"
      f" 자리20 CAGR 중앙값 {d['자리20CAGR'].median():.1%}(최소 {d['자리20CAGR'].min():.1%}, 최대 {d['자리20CAGR'].max():.1%}), 벤치 넘은 수 "
      f"{int((d['자리20CAGR'] > BEN[name]).sum())}개, 뒤 CAGR 중앙값 {d['뒤CAGR'].median():.1%}"
      f" / 보유별 중앙값: 20일 {d[d['보유'] == 20]['자리20CAGR'].median():.1%}, 60일 {d[d['보유'] == 60]['자리20CAGR'].median():.1%}"
      f" / 거래량별 중앙값: " + ", ".join(f"{int(v)}배 {d[d['거래량'] == v]['자리20CAGR'].median():.1%}" for v in (2.0, 3.0, 5.0))
      + " / 3일 상한별 중앙값: " + ", ".join(f"{int(r * 100)}% {d[d['3일상한'] == r]['자리20CAGR'].median():.1%}" for r in (0.05, 0.10, 0.15)))
    d["선택"] = d.index == ia
    d["앞뒤순위상관"] = rc
    GRID.extend(d.to_dict("records"))


# ------------------------------------------------------------ 3) 대형주
def largecap(name, mk, I, cost, reg):
    top = 300 if name == "US" else 200
    p(f"\n===== 3) {LAB[name]} 대형·유동성 상위 {top}만 =====")
    if name == "US":
        rk = ME3.liq_rank(mk, "US").values
    else:
        amt = mk["amt"]
        a60 = amt.rolling(60, min_periods=40).mean().where(mk["U"].reindex(mk["C"].index).fillna(False))
        rk = a60.rank(axis=1, ascending=False).values
    tagc, h = MAIN[name]
    for tag, S in ((BASE, M.setup_pv(mk, I)), (tagc, comb(mk, I, reg, h))):
        tr = K.trade_returns(M.gen_trades(mk, S), cost)
        big = rk[tr.t.values - 1, tr.n.values] <= top
        for nm, x in ((f"{tag} 상위{top}", tr[big]), (f"{tag} 나머지", tr[~big])):
            x = x.reset_index(drop=True)
            if len(x) < 30:
                LC.append({"시장": name, "설정": nm, "후보": len(x)})
                p(f"  [{nm}] 후보 {len(x)} — 표본 부족")
                continue
            ds = M.date_stats(x)
            own, rnd, _, _ = R2.random_close(x, mk)
            okk = ~np.isnan(own) & ~np.isnan(rnd)
            dm, dt = K.mean_t(pd.Series(own[okk] - rnd[okk]))
            r20, s20, _ = K.portfolio(x, mk, K=20, cost=cost, start="2000-02-01")
            o = K.summarize(r20, mk, s20)
            LC.append({"시장": name, "설정": nm, "후보": len(x), "비용뒤": x.ret.mean(), "날짜평균": ds["날짜평균"], "날짜NWt": ds["날짜NWt"],
                       "무작위차이": dm, "무작위t": dt, "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"], "자리20샤프": o["샤프"],
                       "자리20알파t": o["알파t"], "투자비중": s20["평균투자비중"]})
            p(f"  [{nm}] 후보 {len(x):,}, 비용 뒤 거래당 {x.ret.mean():+.2%}, 진입일 단위 {ds['날짜평균']:+.2%}(NW {ds['날짜NWt']:.2f}), 무작위 {dm:+.2%}(t {dt:.2f})"
              f" / 자리20 CAGR {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 알파 t {o['알파t']:.2f}, 비중 {s20['평균투자비중']:.0%}")


# ------------------------------------------------------------ 4) 최종
WEAK = (2000, 2005, 2006, 2007, 2008, 2020, 2021, 2022)


def finals(mks, regs):
    p("\n===== 4) 최종 설정 =====")
    for name in ("KRA", "KR", "US"):
        mk = mks[name]
        cost = mk["cost"]
        I = M.ind(mk)
        reg = regs[name]
        tagc, h = MAIN[name]
        Sc = comb(mk, I, reg, h)
        pool = pool_of(mk, I, reg)
        rng = np.random.default_rng(0)
        n_sig = float(Sc["setup"].values.sum())
        r = pd.DataFrame(rng.random(pool.shape) < n_sig / float(pool.values.sum()), index=pool.index, columns=pool.columns)
        lab = LAB[name]
        bname = "SPY" if name == "US" else "코스피"
        items = [(f"{lab} 기본 규칙", M.setup_pv(mk, I)), (f"{lab} {tagc}", Sc), (f"{lab} 대조 무작위 진입(같은 풀·보유)", dict(Sc, setup=pool & r))]
        for label, S in items:
            tr = K.trade_returns(M.gen_trades(mk, S), cost)
            r20, st, _ = K.portfolio(tr, mk, K=20, cost=cost, start="2000-02-01")
            rew, _ = R2.ew_port(tr, mk, cost)
            b = mk["bench"].reindex(r20.index).fillna(0)
            yb = (1 + b).groupby(b.index.year).prod() - 1
            y = pd.DataFrame({f"{label} 자리20": (1 + r20).groupby(r20.index.year).prod() - 1})
            if not any(c == bname for x in YR for c in x.columns):
                y[bname] = yb
            YR.append(y)
            o20 = K.summarize(r20, mk, st)
            oew = K.summarize(rew, mk)
            win_y = float((y[f"{label} 자리20"] > yb).mean())
            tr2 = K.trade_returns(tr, 2 * cost)
            r2x, _, _ = K.portfolio(tr2, mk, K=20, cost=2 * cost, start="2000-02-01")
            o2x = K.summarize(r2x, mk)
            c25 = K.perf(r20[r20.index.year != 2025], mk["rf"])["CAGR"]
            q = tr.ret.quantile(0.95)
            x = tr[tr.ret < q]
            m_all, t_all = K.mean_t(tr.ret)
            m_cut, t_cut = K.mean_t(x.ret)
            ds_cut = M.date_stats(x)
            r20c, _, _ = K.portfolio(x.reset_index(drop=True), mk, K=20, cost=cost, start="2000-02-01")
            ocut = K.summarize(r20c, mk)
            cy = tr.groupby(tr.date.dt.year).ret.sum()
            top3 = cy.sort_values(ascending=False).head(3)
            yy = y[f"{label} 자리20"]
            weak = ", ".join(f"{w} {yy.get(w, np.nan):+.0%}(벤치 {yb.get(w, np.nan):+.0%})" for w in WEAK if w in yy.index)
            row = {"설정": label, "CAGR": o20["CAGR"], "MDD": o20["MDD"], "샤프": o20["샤프"], "변동성": o20["변동성"], "알파t": o20["알파t"],
                   "베타": o20["베타"], "투자비중": st["평균투자비중"], "동일가중CAGR": oew["CAGR"], "동일가중MDD": oew["MDD"], "동일가중샤프": oew["샤프"],
                   "벤치CAGR": o20["벤치CAGR"], "벤치MDD": o20["벤치MDD"], "벤치샤프": o20["벤치샤프"], "이긴해비율": win_y,
                   "비용2배CAGR": o2x["CAGR"], "2025제외CAGR": c25, "거래평균": m_all, "거래t": t_all, "상위5%제거평균": m_cut, "상위5%제거t": t_cut,
                   "상위5%제거_날짜평균": ds_cut["날짜평균"], "상위5%제거_날짜NWt": ds_cut["날짜NWt"], "상위5%제거_자리20CAGR": ocut["CAGR"],
                   "기여상위3년": ", ".join(f"{i} {v / cy.sum():.0%}" for i, v in top3.items()) if cy.sum() > 0 else "합 음수",
                   "약한구간": weak}
            FIN.append(row)
            p(f"  [{label}] 자리20 CAGR {o20['CAGR']:.1%}, MDD {o20['MDD']:.1%}, 샤프 {o20['샤프']:.2f}, 변동성 {o20['변동성']:.1%}, 알파 t {o20['알파t']:.2f},"
              f" 베타 {o20['베타']:.2f}, 비중 {st['평균투자비중']:.0%} / 동일가중 {oew['CAGR']:.1%}·{oew['MDD']:.1%} / 벤치 {o20['벤치CAGR']:.1%}·{o20['벤치MDD']:.1%}·{o20['벤치샤프']:.2f}"
              f" / 이긴 해 {win_y:.0%} / 비용 2배 {o2x['CAGR']:.1%}, 2025 제외 {c25:.1%} / 거래당 {m_all:+.2%}(t {t_all:.2f}) → 상위 5% 제거 {m_cut:+.2%}(t {t_cut:.2f}),"
              f" 진입일 단위 {ds_cut['날짜평균']:+.2%}(NW {ds_cut['날짜NWt']:.2f}), 자리20 {ocut['CAGR']:.1%} / 기여 상위: {row['기여상위3년']}")
            p("     약한 구간 예측 연도: " + weak)
            p("     연도별: " + ", ".join(f"{i} {v:+.1%}" for i, v in yy.items()))
            r20.to_pickle(M.RES / f"3_final_ret20_{name}_{M.key(label)}.pkl")
            if label.endswith(tagc):
                tr.to_pickle(M.RES / f"3_final_trades_{name}_{M.key(label)}.pkl")
        save(f"보완 3 최종 {name}")


# ------------------------------------------------------------ 5) 차트
def plain(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def charts(mks):
    for name in ("KRA", "KR", "US"):
        mk = mks[name]
        lab = LAB[name]
        tagc = MAIN[name][0]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        r = None
        for label, st_ in ((f"{lab} 기본 규칙", dict(color="#c0392b", lw=1.4)),
                           (f"{lab} {tagc}", dict(color="black", lw=1.6, ls="--")),
                           (f"{lab} 대조 무작위 진입(같은 풀·보유)", dict(color="#95a5a6", lw=1.3))):
            r = pd.read_pickle(M.RES / f"3_final_ret20_{name}_{M.key(label)}.pkl")
            ax.plot((1 + r).cumprod(), label=label.replace(f"{lab} ", ""), **st_)
        b = mk["bench"].reindex(r.index).fillna(0)
        ax.plot((1 + b).cumprod(), lw=1.8, color="#7f8c8d", alpha=0.6, label="SPY" if name == "US" else "코스피")
        ax.set_yscale("log")
        ax.set_title(f"{lab} 주가·거래량 동시상승 누적 수익(자리 20, 비용 뒤, 로그) — 빈자리는 현금")
        ax.legend(fontsize=8)
        plain(ax)
        fig.tight_layout()
        fig.savefig(M.CH / f"1_cum_{name}.png", dpi=130)
        plt.close(fig)
    # 2) 조건 바꾸기 막대(한국 전 종목·미국)
    allr = pd.concat([pd.read_csv(M.RES / f) for f in ("0_base.csv", "1_rev1_main.csv", "2_rev2_main.csv")])
    rc = pd.DataFrame(RC)
    items = [(BASE, "기본"), ("PV 종가 진입", "종가 진입"), ("PV 가격만(3일 연속 상승)", "가격만"), ("PV 거래량만(3배)", "거래량만"),
             ("PV 3일 수익 10% 이하", "3일 수익\n10% 이하"), ("PV 국면", "지수 국면"), ("PV 신호 5일 뒤 진입", "5일 뒤 진입")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, name in zip(axs, ("KRA", "US")):
        v = [float(allr[(allr["시장"] == name) & (allr["설정"] == s)]["자리20CAGR"].iloc[0]) * 100 for s, _ in items]
        l = [x for _, x in items]
        tagc = MAIN[name][0]
        v.append(float(allr[(allr["시장"] == name) & (allr["설정"] == tagc)]["자리20CAGR"].iloc[0]) * 100)
        l.append("결합")
        v.append(float(rc[(rc["시장"] == name) & (rc["설정"] == tagc) & rc["종류"].str.startswith("무작위")]["자리20CAGR"].mean()) * 100)
        l.append("결합 풀\n무작위 진입")
        cols = ["#c0392b"] + ["#e67e22"] * 6 + ["#2c3e50", "#95a5a6"]
        ax.bar(l, v, color=cols)
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(BEN[name] * 100, color="#7f8c8d", lw=1, ls=":", label="벤치")
        ax.set_title(f"{LAB[name]}: 조건 바꾸기·같은 풀 무작위 진입(자리20 CAGR, 비용 뒤 %)", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.legend(fontsize=7)
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "2_condition_ablation.png", dpi=130)
    plt.close(fig)
    # 3) 보유 기간별 진입일 단위 수익·무작위 차이
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (col, ttl) in zip(axs, (("날짜평균", "진입일 단위 평균 수익(비용 뒤, %)"), ("무작위차이", "같은 날 무작위 종목 대비(%)"))):
        for name, colr in (("KRA", "#c0392b"), ("KR", "#e67e22"), ("US", "#2980b9")):
            hs, vs = [], []
            for h in (1, 5, 10, 20, 60):
                tag = BASE if h == 20 else f"PV {h}일 보유"
                x = allr[(allr["시장"] == name) & (allr["설정"] == tag)]
                if len(x):
                    hs.append(h)
                    vs.append(float(x[col].iloc[0]) * 100)
            ax.plot(hs, vs, marker="o", color=colr, label=LAB[name])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 20, 60], ["1일", "5일", "10일", "20일", "60일"])
        ax.set_title(ttl, fontsize=9)
        ax.legend(fontsize=7)
        plain(ax)
    fig.suptitle("보유 기간별 성과: 3일 연속 상승 + 거래량 3배, 다음 날 시가 진입", fontsize=10)
    fig.tight_layout()
    fig.savefig(M.CH / "3_holding_curve.png", dpi=130)
    plt.close(fig)
    # 4) 주변값 열지도(한국 전 종목·미국, 60일 보유)
    g = pd.DataFrame(GRID)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    im = None
    for i, name in enumerate(("KRA", "US")):
        for j, h in enumerate((20, 60)):
            ax = axs[i, j]
            x = g[(g["시장"] == name) & (g["보유"] == h)].pivot(index="거래량", columns="3일상한", values="자리20CAGR") * 100
            im = ax.imshow(x.values, cmap="RdBu", vmin=-12, vmax=12)
            ax.set_xticks(range(len(x.columns)), [f"3일 수익 {int(c * 100)}% 이하" for c in x.columns], fontsize=8)
            ax.set_yticks(range(len(x.index)), [f"거래량 {int(r)}배" for r in x.index])
            for a in range(x.shape[0]):
                for c in range(x.shape[1]):
                    ax.text(c, a, f"{x.values[a, c]:.1f}", ha="center", va="center", fontsize=8)
            ax.set_title(f"{LAB[name]} · {h}일 보유", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.7, label="자리20 CAGR(%) — 국면 + 종가 진입")
    fig.savefig(M.CH / "4_grid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    # 5) 요인 노출(기본 vs 결합)
    fac = pd.read_csv(M.RES / "2_rev2_factor.csv").drop_duplicates()
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, name in zip(axs, ("KRA", "KR", "US")):
        tagc = MAIN[name][0]
        ff = ["Mkt-RF", "SMB", "MOM", "STR", "LVOL"]
        nm = {"Mkt-RF": "시장", "SMB": "규모", "MOM": "모멘텀", "STR": "단기반전", "LVOL": "저변동"}
        wv = 0.38
        for k_, (tg, colr) in enumerate(((BASE, "#c0392b"), (tagc, "black"))):
            rr = fac[(fac["시장"] == name) & (fac["설정"] == tg) & (fac["방식"] == "자리20")].iloc[0]
            ax.bar(np.arange(len(ff)) + (k_ - 0.5) * wv, [rr[c] for c in ff], width=wv, color=colr,
                   label=("기본" if tg == BASE else "결합") + f" 알파 {rr['알파(연)']:+.1%}(t {rr['알파t']:.1f})")
        ax.set_xticks(range(len(ff)), [nm[c] for c in ff])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{LAB[name]} 요인 노출(자리20)", fontsize=9)
        ax.legend(fontsize=7)
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "5_factor.png", dpi=130)
    plt.close(fig)
    # 6) 신호 뒤 평균 누적 초과 수익(사건 연구, 한국 전 종목·미국, 기본 신호, 신호일 종가 기준 −5~+60일)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name, colr in (("KRA", "#c0392b"), ("KR", "#e67e22"), ("US", "#2980b9")):
        mk = mks[name]
        I = M.ind(mk)
        S = M.setup_pv(mk, I)
        st = S["setup"].values
        C = I["C"].values
        U = mk["U"].reindex(I["C"].index).fillna(False).values & ~np.isnan(mk["C"].values)
        tt, nn = np.nonzero(st)
        rr = mk["C"].ffill().pct_change(fill_method=None).values
        mkt = np.nanmean(np.where(U, rr, np.nan), axis=1)
        ex = np.where(np.isnan(rr), 0.0, rr) - np.nan_to_num(mkt)[:, None]
        T = C.shape[0]
        m = {}
        for k in range(-4, 61):          # k일의 하루 초과 수익 평균(신호일 = 0)
            t2 = tt + k
            ok = (t2 >= 0) & (t2 < T)
            m[k] = float(np.nanmean(ex[t2[ok], nn[ok]]))
        xs = list(range(-5, 61))
        ys = []
        for k in xs:                     # 누적: 0에서 0, 뒤는 1~k일 합, 앞은 −(k+1~0일 합)
            if k > 0:
                ys.append(sum(m[j] for j in range(1, k + 1)))
            elif k == 0:
                ys.append(0.0)
            else:
                ys.append(-sum(m[j] for j in range(k + 1, 1)))
        ax.plot(xs, np.array(ys) * 100, color=colr, label=LAB[name])
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("신호일(0, 종가) 기준 거래일")
    ax.set_ylabel("유니버스 동일가중 대비 누적 초과 수익(%)")
    ax.set_title("3일 연속 상승 + 거래량 3배 신호 전후 평균 누적 초과 수익(비용 전, 신호일 종가 = 0)")
    ax.legend(fontsize=8)
    plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "6_event_study.png", dpi=130)
    plt.close(fig)
    p("\n차트 8개 저장: charts/1_cum_KRA.png, 1_cum_KR.png, 1_cum_US.png, 2_condition_ablation.png, 3_holding_curve.png, 4_grid.png, 5_factor.png, 6_event_study.png")


def main():
    mks, regs = {}, {}
    for name in ("KRA", "KR", "US"):
        mk = S0.markets()[name] if False else (M.market("KR", "all") if name == "KRA" else M.market(name, "top"))
        mks[name] = mk
        cost = mk["cost"]
        I = M.ind(mk)
        reg = M.index_regime(mk)
        regs[name] = reg
        p(f"\n===================== {LAB[name]} =====================")
        rnd_combo(name, mk, I, reg, cost)
        save(f"보완 3 {name} 결합 무작위")
        grid(name, mk, I, cost, reg)
        save(f"보완 3 {name} 주변값")
        if name != "KR":
            largecap(name, mk, I, cost, reg)
            save(f"보완 3 {name} 대형주")
    finals(mks, regs)
    charts(mks)
    save("보완 3 계산 끝")


if __name__ == "__main__":
    main()
