# -*- coding: utf-8 -*-
"""보완 3 (보완 2 결과를 보고 떠오른 보완점 전부) + 최종
1) 결합 설정의 같은 풀 무작위 진입 대조(씨앗 0~4): 한국 '결합 종가 국면 창5 손절 6%'·'결합 종가 국면 창5 20일 보유',
   미국 '결합 종가 국면 창5 손절 없음'·'결합 종가 국면 창5 20일 보유'
   — 같은 손절·익절·청산 + 같은 풀(200 EMA 위 + 최근 5일 하단 터치 + 지수 국면) 안 아무 날 진입.
   보완 2의 결합 플러스가 MACD 골든크로스 타이밍인지, 아니면 '국면 + 종가 + 최근 터치 + 넓은 손절' 조합(풀) 덕인지.
2) 주변값 18개(터치 창 3·5·10일 × 손절 4%·6%·없음 × 청산 '영상(1차 중심선 절반·본전·히스토그램과 중심선)'·'20일 보유',
   모두 국면 + 종가 진입) + 표본 밖 선택(2000~2012 자리20 CAGR 1위 → 2013~), 순위 상관.
3) 대형·유동성 상위만(한국 상위 200·미국 상위 300)과 나머지: 영상 규칙·결합.
4) 최종 설정 연도별·벤치 이긴 해·비용 2배·상위 5% 거래 제거·진입 연도 기여·2025 제외: 영상 규칙, 결합, 대조(같은 풀 무작위 진입 씨앗 0)
   — 한국·미국. 가설의 약한 구간(2000·2008·2020·2022) 연도 수익 표시.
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
import tc_lib as M  # noqa: E402

K, R2 = M.K, M.R2
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("tc_step0", HERE / "step0_base.py")
ME3 = _load("me_step3", M.STRAT / "oscillator_rules/macd_variants" / "step3_rev3.py")     # liq_rank
OUT, GRID, LC, FIN, YR, RC = [], [], [], [], [], []
BASE = S0.BASE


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


def regm_of(I, reg):
    return pd.DataFrame(np.repeat(reg.reindex(I["C"].index).fillna(False).values[:, None], I["C"].shape[1], axis=1),
                        index=I["C"].index, columns=I["C"].columns)


def combos(mk, I, reg, name):
    """(태그, 설정, 같은 풀) — 첫째가 최종 결합"""
    rg = regm_of(I, reg)
    pool = M.uni(mk, (I["C"] > I["e200"]) & M.touched(I, 5) & rg)
    out = []
    if name == "KR":
        S = dict(M.setup_cf(mk, I, win=5, regime=reg, stop_pct=0.06), ent_close=True)
        out.append(("결합 종가 국면 창5 손절 6%", S, pool))
    else:
        S = dict(M.setup_cf(mk, I, win=5, regime=reg, stop_pct=0.0, be=False), ent_close=True)
        out.append(("결합 종가 국면 창5 손절 없음", S, pool))
    S = dict(M.setup_cf(mk, I, win=5, regime=reg, stop_pct=0.0, be=False, tp=None, exit_kind=None, maxhold=20), ent_close=True)
    out.append(("결합 종가 국면 창5 20일 보유", S, pool))
    return out


# ------------------------------------------------------------ 1) 결합 무작위 진입
def rnd_combo(name, mk, I, reg, cost):
    for tag, S, pool in combos(mk, I, reg, name):
        p(f"\n===== 1) {name} {tag}: 같은 손절·익절·청산 + 같은 풀(200 EMA 위 + 5일 안 하단 터치 + 지수 국면) 안 무작위 진입 5개 =====")
        tr0 = K.trade_returns(M.gen_trades(mk, S), cost)
        r0, s0, _ = K.portfolio(tr0, mk, K=20, cost=cost, start="2000-02-01")
        o0 = K.summarize(r0, mk, s0)
        d0 = M.date_stats(tr0)
        RC.append({"시장": name, "설정": tag, "종류": "신호", "후보": len(tr0), "보유": tr0.hold.mean(), "날짜평균": d0["날짜평균"], "날짜NWt": d0["날짜NWt"],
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
            RC.append({"시장": name, "설정": tag, "종류": f"무작위 씨앗{seed}", "후보": len(tr), "보유": tr.hold.mean(), "날짜평균": d["날짜평균"],
                       "날짜NWt": d["날짜NWt"], "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"], "자리20샤프": o["샤프"], "투자비중": st["평균투자비중"]})
            p(f"  [무작위 씨앗{seed}] 후보 {len(tr):,}, 보유 {tr.hold.mean():.1f}일, 진입일 단위 {d['날짜평균']:+.2%}(NW {d['날짜NWt']:.2f}), "
              f"자리20 {o['CAGR']:.1%}·MDD {o['MDD']:.1%}·샤프 {o['샤프']:.2f}, 비중 {st['평균투자비중']:.0%}")
        p(f"  [신호] 후보 {len(tr0):,}, 보유 {tr0.hold.mean():.1f}일, 진입일 단위 {d0['날짜평균']:+.2%}(NW {d0['날짜NWt']:.2f}), 자리20 {o0['CAGR']:.1%}·MDD {o0['MDD']:.1%}"
          f"·샤프 {o0['샤프']:.2f}, 비중 {s0['평균투자비중']:.0%} → 무작위 5개 자리20 CAGR 평균 {np.mean(vals):.1%}(최소 {min(vals):.1%}, 최대 {max(vals):.1%}),"
          f" 진입일 단위 평균 {np.mean(dv):+.2%}, 신호 순위 {1 + sum(v > o0['CAGR'] for v in vals)}/6")


# ------------------------------------------------------------ 2) 주변값
def grid(name, mk, I, cost, reg):
    p(f"\n===== 2) {name} 주변값 18개 + 표본 밖 (국면 + 종가 진입) =====")
    rows = []
    for win in (3, 5, 10):
        for sp in (0.04, 0.06, 0.0):
            for ex in ("video", "hold20"):
                tag = f"창 {win}일 손절 " + (f"{int(sp * 100)}%" if sp > 0 else "없음") + " " + ("영상 청산" if ex == "video" else "20일 보유")
                if ex == "video":
                    kw = dict(win=win, regime=reg, stop_pct=sp, be=sp > 0)
                else:
                    kw = dict(win=win, regime=reg, stop_pct=sp, be=False, tp=None, exit_kind=None, maxhold=20)
                S = dict(M.setup_cf(mk, I, **kw), ent_close=True)
                tr = K.trade_returns(M.gen_trades(mk, S), cost)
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
                rows.append({"시장": name, "설정": tag, "창": win, "손절": sp, "청산": ex, "후보": len(tr), "보유": tr.hold.mean(),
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
      f"{int((d['자리20CAGR'] > (0.070 if name == 'KR' else 0.082)).sum())}개, 뒤 CAGR 중앙값 {d['뒤CAGR'].median():.1%}"
      f" / 청산별 자리20 중앙값: 영상 {d[d['청산'] == 'video']['자리20CAGR'].median():.1%}, 20일 보유 {d[d['청산'] == 'hold20']['자리20CAGR'].median():.1%}"
      f" / 손절별 중앙값: " + ", ".join(f"{'없음' if s == 0 else f'{int(s * 100)}%'} {d[d['손절'] == s]['자리20CAGR'].median():.1%}" for s in (0.04, 0.06, 0.0))
      + " / 창별 중앙값: " + ", ".join(f"{w}일 {d[d['창'] == w]['자리20CAGR'].median():.1%}" for w in (3, 5, 10)))
    d["선택"] = d.index == ia
    d["앞뒤순위상관"] = rc
    GRID.extend(d.to_dict("records"))


# ------------------------------------------------------------ 3) 대형주
def largecap(name, mk, I, cost, reg):
    top = 200 if name == "KR" else 300
    p(f"\n===== 3) {name} 대형·유동성 상위 {top}만 =====")
    rk = ME3.liq_rank(mk, name).values
    tagc, Sc, _ = combos(mk, I, reg, name)[0]
    for tag, S in ((BASE, M.setup_cf(mk, I)), (tagc, Sc)):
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
WEAK = (2000, 2008, 2020, 2022)


def finals(mks, regs):
    p("\n===== 4) 최종 설정 =====")
    for name in ("US", "KR"):
        mk = mks[name]
        cost = mk["cost"]
        I = M.ind(mk)
        tagc, Sc, pool = combos(mk, I, regs[name], name)[0]
        Sv = M.setup_cf(mk, I)
        rng = np.random.default_rng(0)
        n_sig = float(Sc["setup"].values.sum())
        r = pd.DataFrame(rng.random(pool.shape) < n_sig / float(pool.values.sum()), index=pool.index, columns=pool.columns)
        lab = "한국" if name == "KR" else "미국"
        bname = "코스피" if name == "KR" else "SPY"
        items = [(f"{lab} 영상 규칙", Sv), (f"{lab} {tagc}", Sc), (f"{lab} 대조 무작위 진입(같은 풀·청산)", dict(Sc, setup=pool & r))]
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
    save("보완 3 최종")


# ------------------------------------------------------------ 5) 차트
def plain(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def charts(mks, regs):
    for name in ("KR", "US"):
        mk = mks[name]
        lab = "한국" if name == "KR" else "미국"
        tagc = "결합 종가 국면 창5 손절 6%" if name == "KR" else "결합 종가 국면 창5 손절 없음"
        fig, ax = plt.subplots(figsize=(10, 5.5))
        r = None
        for label, st_ in ((f"{lab} 영상 규칙", dict(color="#c0392b", lw=1.4)),
                           (f"{lab} {tagc}", dict(color="black", lw=1.6, ls="--")),
                           (f"{lab} 대조 무작위 진입(같은 풀·청산)", dict(color="#95a5a6", lw=1.3))):
            r = pd.read_pickle(M.RES / f"3_final_ret20_{name}_{M.key(label)}.pkl")
            ax.plot((1 + r).cumprod(), label=label.replace(f"{lab} ", ""), **st_)
        b = mk["bench"].reindex(r.index).fillna(0)
        ax.plot((1 + b).cumprod(), lw=1.8, color="#7f8c8d", alpha=0.6, label="코스피" if name == "KR" else "SPY")
        ax.set_yscale("log")
        ax.set_title(f"{lab} 컨플루언스 컨플루언스 누적 수익(자리 20, 비용 뒤, 로그) — 빈자리는 현금")
        ax.legend(fontsize=8)
        plain(ax)
        fig.tight_layout()
        fig.savefig(M.CH / f"1_cum_{name}.png", dpi=130)
        plt.close(fig)
    # 2) 조건 바꾸기·손절·무작위 진입: 자리20 CAGR
    b0 = pd.read_csv(M.RES / "0_base.csv")
    b1 = pd.read_csv(M.RES / "1_rev1_main.csv")
    b2 = pd.read_csv(M.RES / "2_rev2_main.csv")
    allr = pd.concat([b0, b1, b2])
    items = [(BASE, "영상 규칙"), ("CF 손절 없음", "손절 빼기"), ("CF 종가 진입", "종가 진입"),
             ("CF 골든크로스 없음(하단 터치 당일)", "골든크로스\n빼기"), ("CF 하단 터치 없음", "하단 터치\n빼기"), ("CF 200 EMA 없음", "200 EMA\n빼기")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, name in zip(axs, ("KR", "US")):
        v = [float(allr[(allr["시장"] == name) & (allr["설정"] == s)]["자리20CAGR"].iloc[0]) * 100 for s, _ in items]
        l = [x for _, x in items]
        v.append(float(b2[(b2["시장"] == name) & b2["설정"].str.startswith("대조 추세·터치 안 무작위 진입 영상 청산 씨앗")]["자리20CAGR"].mean()) * 100)
        l.append("같은 풀\n무작위 진입")
        tagc = "결합 종가 국면 창5 손절 6%" if name == "KR" else "결합 종가 국면 창5 손절 없음"
        v.append(float(b2[(b2["시장"] == name) & (b2["설정"] == tagc)]["자리20CAGR"].iloc[0]) * 100)
        l.append("결합")
        rc = pd.DataFrame(RC)
        v.append(float(rc[(rc["시장"] == name) & (rc["설정"] == tagc) & rc["종류"].str.startswith("무작위")]["자리20CAGR"].mean()) * 100)
        l.append("결합 풀\n무작위 진입")
        cols = ["#c0392b", "#e67e22", "#e67e22", "#e67e22", "#e67e22", "#e67e22", "#95a5a6", "#2c3e50", "#95a5a6"]
        ax.bar(l, v, color=cols)
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(float(b0[b0["시장"] == name]["벤치CAGR"].iloc[0]) * 100, color="#7f8c8d", lw=1, ls=":", label="벤치")
        ax.set_title(f"{'한국' if name == 'KR' else '미국'}: 조건 바꾸기·같은 풀 무작위 진입(자리20 CAGR, 비용 뒤 %)", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.legend(fontsize=7)
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "2_condition_ablation.png", dpi=130)
    plt.close(fig)
    # 3) 주변값 열지도
    g = pd.DataFrame(GRID)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    im = None
    for i, name in enumerate(("KR", "US")):
        for j, ex in enumerate(("video", "hold20")):
            ax = axs[i, j]
            x = g[(g["시장"] == name) & (g["청산"] == ex)].pivot(index="손절", columns="창", values="자리20CAGR") * 100
            im = ax.imshow(x.values, cmap="RdBu", vmin=-12, vmax=12)
            ax.set_xticks(range(len(x.columns)), [f"터치 창 {int(c)}일" for c in x.columns])
            ax.set_yticks(range(len(x.index)), ["손절 없음" if s == 0 else f"손절 {int(s * 100)}%" for s in x.index])
            for a in range(x.shape[0]):
                for c in range(x.shape[1]):
                    ax.text(c, a, f"{x.values[a, c]:.1f}", ha="center", va="center", fontsize=8)
            ax.set_title(f"{'한국' if name == 'KR' else '미국'} · {'영상 청산(1차 중심선 절반·본전·추세와 모멘텀 꺾임)' if ex == 'video' else '20일 보유'}", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.7, label="자리20 CAGR(%) — 국면 + 종가 진입")
    fig.savefig(M.CH / "3_grid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    # 4) 요인 노출 막대(영상 규칙 vs 결합, 자리20)
    fac = pd.read_csv(M.RES / "2_rev2_factor.csv").drop_duplicates()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axs, ("KR", "US")):
        tagc = "결합 종가 국면 창5 손절 6%" if name == "KR" else "결합 종가 국면 창5 손절 없음"
        ff = ["Mkt-RF", "SMB", "MOM", "STR", "LVOL"]
        nm = {"Mkt-RF": "시장", "SMB": "규모", "MOM": "모멘텀", "STR": "단기반전", "LVOL": "저변동"}
        wv = 0.38
        for k_, (tg, colr) in enumerate(((BASE, "#c0392b"), (tagc, "black"))):
            rr = fac[(fac["시장"] == name) & (fac["설정"] == tg) & (fac["방식"] == "자리20")].iloc[0]
            ax.bar(np.arange(len(ff)) + (k_ - 0.5) * wv, [rr[c] for c in ff], width=wv, color=colr,
                   label=("영상 규칙" if tg == BASE else "결합") + f" 알파 {rr['알파(연)']:+.1%}(t {rr['알파t']:.1f})")
        ax.set_xticks(range(len(ff)), [nm[c] for c in ff])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} 요인 노출(자리20)", fontsize=9)
        ax.legend(fontsize=7)
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "5_factor.png", dpi=130)
    plt.close(fig)
    # 5) 예시: 미국 영상 규칙 한 종목 매매(1차 익절이 있는 거래)
    mk = mks["US"]
    I = M.ind(mk)
    tr = pd.read_pickle(M.RES / f"0_trades_US_{M.key(BASE)}.pkl")
    tr = tr[(tr.t_part >= 0)]
    code = tr.code.value_counts().index[0]
    t = tr[tr.code == code].iloc[len(tr[tr.code == code]) // 2]
    d0 = mk["C"].index[max(int(t.t) - 60, 0)]
    d1 = mk["C"].index[min(int(t.t_exit) + 30, len(mk["C"].index) - 1)]
    sl = slice(d0, d1)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2]))
    ax.plot(I["C"][code].loc[sl], color="black", lw=1, label="종가")
    ax.plot(I["e200"][code].loc[sl], color="#2980b9", lw=1.1, label="EMA200")
    ax.plot(I["ma"][code].loc[sl], color="#7f8c8d", lw=0.9, label="볼린저 중심선(20일)")
    ax.plot(I["lb"][code].loc[sl], color="#e67e22", lw=0.8, ls=":", label="볼린저 하단")
    ax.plot(I["ub"][code].loc[sl], color="#e67e22", lw=0.8, ls=":")
    ax.axhline(t.stop, color="#c0392b", lw=0.8, ls=":", label="손절가(진입가 −2%)")
    ax.axvline(t.date, color="#27ae60", lw=1.2, ls="--", label="매수(골든크로스 다음 날 시가)")
    ax.axvline(mk["C"].index[int(t.t_part)], color="#8e44ad", lw=1.0, ls="--", label="1차 절반(중심선)")
    ax.axvline(t.exit_date, color="#c0392b", lw=1.2, ls="--", label="잔량 청산")
    ax.set_title(f"{code} 컨플루언스 컨플루언스 매매 예시 ({t.date.date()} ~ {t.exit_date.date()}, 거래 수익 {t.ret:+.1%})")
    ax.legend(fontsize=7, ncol=3)
    plain(ax)
    h = I["hist"][code].loc[sl]
    ax2.bar(h.index, h.values, color=np.where(h.values > 0, "#27ae60", "#c0392b"), width=1.0)
    ax2.set_title("MACD 히스토그램(12-26-9)", fontsize=8)
    plain(ax2)
    fig.tight_layout()
    fig.savefig(M.CH / "4_trade_example.png", dpi=130)
    plt.close(fig)
    # 6) 결합 최종 청산 사유·보유일 분포(한국·미국)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, name in zip(axs, ("KR", "US")):
        lab = "한국" if name == "KR" else "미국"
        tagc = "결합 종가 국면 창5 손절 6%" if name == "KR" else "결합 종가 국면 창5 손절 없음"
        trc = pd.read_pickle(M.RES / f"3_final_trades_{name}_{M.key(f'{lab} {tagc}')}.pkl")
        ax.hist(trc.ret.clip(-0.3, 0.3) * 100, bins=60, color="#2c3e50", alpha=0.8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{lab} 결합 거래 수익 분포(비용 뒤, ±30% 자름) 평균 {trc.ret.mean():+.2%}, 승률 {(trc.ret > 0).mean():.0%}", fontsize=9)
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "6_trade_dist.png", dpi=130)
    plt.close(fig)
    p("\n차트 7개 저장: charts/1_cum_KR.png, 1_cum_US.png, 2_condition_ablation.png, 3_grid.png, 4_trade_example.png, 5_factor.png, 6_trade_dist.png")


def main():
    mks, regs = {}, {}
    for name in ("KR", "US"):
        mk = M.market(name)
        mks[name] = mk
        cost = mk["cost"]
        I = M.ind(mk)
        reg = M.index_regime(mk)
        regs[name] = reg
        p(f"\n===================== {name} =====================")
        rnd_combo(name, mk, I, reg, cost)
        save(f"보완 3 {name} 결합 무작위")
        grid(name, mk, I, cost, reg)
        save(f"보완 3 {name} 주변값")
        largecap(name, mk, I, cost, reg)
        save(f"보완 3 {name} 대형주")
    finals(mks, regs)
    charts(mks, regs)
    save("보완 3 계산 끝")


if __name__ == "__main__":
    main()
