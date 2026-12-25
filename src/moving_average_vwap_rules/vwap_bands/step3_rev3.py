# -*- coding: utf-8 -*-
"""보완 3 (보완 2 결과를 보고 떠오른 보완점 전부) + 최종
1) 결합 설정의 같은 풀 무작위 대조: 보완 2에서 가장 좋았던 '손절 없음 + 종목 200일선 위'(미국 7.1%, 변동성 맞춘 무작위 대비 t 3.07)도
   같은 청산 + 같은 후보 풀(종목 200일선 위·상승 + 저가 ≤ 달 앵커 하단 밴드) 안 무작위 진입(씨앗 0~4)과 비교 + 요인 회귀.
   더해서 '200일선 위 종목 아무 날이나'(밴드 조건 없음) 무작위 진입 + 같은 청산(목표 = 그날 달 앵커 VWAP 대신 최대 33일 보유) — 밴드 터치 자체의 몫.
2) 주변값 16개(앵커 달·분기 × 밴드 1.5·2·2.5·3σ × 최대 보유 20·60일, 모두 손절 없음 + 종목 200일선 위) + 표본 밖 선택(2000~2012 진입일 단위 1위 → 2013~), 순위 상관.
3) 대형·유동성 상위만(한국 상위 200·미국 상위 300)과 나머지: 영상 V1·결합.
4) 최종 설정 연도별·벤치 이긴 해·비용 2배·상위 5% 거래 제거·진입 연도 기여·2025 제외: 영상 V1·영상 V2·결합·대조(같은 풀 무작위 씨앗 0).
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
import vw_lib as M  # noqa: E402

K, R2 = M.K, M.R2
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("vw_step0", HERE / "step0_base.py")
S2 = _load("vw_step2", HERE / "step2_rev2.py")
ME3 = _load("me_step3", M.STRAT / "oscillator_rules/macd_variants" / "step3_rev3.py")     # liq_rank
OUT, GRID, LC, FIN, YR, RC = [], [], [], [], [], []
B1, B2 = "V1 달 앵커 하단 밴드 장악형", "V2 다이나믹 앵커 눌림 장악형"
COMBO = "결합 손절 없음 종목 200일선 위"


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "3_rev3_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(S2.FAC).to_csv(M.RES / "3_rev3_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(S2.RV).to_csv(M.RES / "3_rev3_randvol.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(GRID).to_csv(M.RES / "3_rev3_grid_oos.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(LC).to_csv(M.RES / "3_rev3_largecap.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(RC).to_csv(M.RES / "3_rev3_random_combo.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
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
        n2 = len(S2.CR2.OUT)
        S2.CR2.facs(name, mk, tag, "3", f, cols)
        if rv:
            S2.CR2.randvol(name, mk, tag, "3")
        OUT.extend(S2.CR2.OUT[n2:])
        for s in S2.CR2.OUT[n2:]:
            print(s, flush=True)
        del S2.CR2.OUT[n2:]
        del S2.OUT[n1:]
    return tr


def combo(mk, I):
    B = M.avwap(I, "M")
    S = dict(M.setup_v1(mk, I, B, extra=I["up200"]), stop=None)
    pool = M.uni(mk, I["up200"] & (I["L"] <= B["lb"]) & B["lb"].notna() & (B["sd"] > 0))
    return S, pool


# ------------------------------------------------------------ 1) 결합 무작위 진입
def rnd_combo(name, mk, I, cost, f, cols):
    S, pool = combo(mk, I)
    p(f"\n===== 1) {name} {COMBO}: 같은 청산 + 같은 후보 풀 안 무작위 진입 5개 + 밴드 없는 풀 =====")
    tr0 = run(name, mk, S, COMBO, cost, f, cols, rv=True)
    r0, s0, _ = K.portfolio(tr0, mk, K=20, cost=cost, start="2000-02-01")
    o0 = K.summarize(r0, mk, s0)
    d0 = M.date_stats(tr0)
    RC.append({"시장": name, "설정": COMBO, "종류": "신호", "후보": len(tr0), "날짜평균": d0["날짜평균"], "날짜NWt": d0["날짜NWt"],
               "자리20CAGR": o0["CAGR"], "자리20MDD": o0["MDD"], "자리20샤프": o0["샤프"], "자리20알파t": o0["알파t"], "투자비중": s0["평균투자비중"]})
    n_sig = float(S["setup"].values.sum())
    n_pool = float(pool.values.sum())
    vals = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        r = pd.DataFrame(rng.random(pool.shape) < n_sig / n_pool, index=pool.index, columns=pool.columns)
        tag = f"대조 결합 풀 무작위 씨앗{seed}"
        tr = run(name, mk, dict(S, setup=pool & r), tag, cost, f if seed == 0 else None, cols)
        rr, st, _ = K.portfolio(tr, mk, K=20, cost=cost, start="2000-02-01")
        o = K.summarize(rr, mk, st)
        d = M.date_stats(tr)
        vals.append(o["CAGR"])
        RC.append({"시장": name, "설정": COMBO, "종류": f"무작위 씨앗{seed}", "후보": len(tr), "날짜평균": d["날짜평균"], "날짜NWt": d["날짜NWt"],
                   "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"], "자리20샤프": o["샤프"], "자리20알파t": o["알파t"], "투자비중": st["평균투자비중"]})
    p(f"  [신호] 자리20 {o0['CAGR']:.1%} → 같은 풀 무작위 5개 평균 {np.mean(vals):.1%}(최소 {min(vals):.1%}, 최대 {max(vals):.1%}), 신호 순위 {1 + sum(v > o0['CAGR'] for v in vals)}/6")
    # 밴드 조건 없는 풀: 200일선 위·상승 종목일 아무 날이나, 최대 33일 보유(손절·목표 없음)
    pool2 = M.uni(mk, I["up200"])
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.random(pool2.shape) < n_sig / float(pool2.values.sum()), index=pool2.index, columns=pool2.columns)
    tr = run(name, mk, dict(S, setup=pool2 & r, tplev=None, maxhold=33), "대조 200일선 위 아무 날 33일 보유", cost, f, cols)
    rr, st, _ = K.portfolio(tr, mk, K=20, cost=cost, start="2000-02-01")
    o = K.summarize(rr, mk, st)
    d = M.date_stats(tr)
    RC.append({"시장": name, "설정": COMBO, "종류": "밴드 없는 풀(200일선 위 아무 날, 33일 보유)", "후보": len(tr), "날짜평균": d["날짜평균"], "날짜NWt": d["날짜NWt"],
               "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"], "자리20샤프": o["샤프"], "자리20알파t": o["알파t"], "투자비중": st["평균투자비중"]})


# ------------------------------------------------------------ 2) 주변값
def grid(name, mk, I, cost):
    p(f"\n===== 2) {name} 주변값 16개 + 표본 밖 =====")
    rows = []
    for an in ("M", "Q"):
        for kk in (1.5, 2.0, 2.5, 3.0):
            B = M.avwap(I, an, k=kk)
            for mh in (20, 60):
                tag = f"{'달' if an == 'M' else '분기'} 앵커 {kk}σ 최대 {mh}일"
                S = dict(M.setup_v1(mk, I, B, extra=I["up200"], maxhold=mh), stop=None)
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
                rows.append({"시장": name, "설정": tag, "앵커": an, "배수": kk, "최대보유": mh, "후보": len(tr),
                             "전체_날짜평균": sall["날짜평균"], "전체_NWt": sall["날짜NWt"], "앞_날짜평균": sa["날짜평균"], "앞_NWt": sa["날짜NWt"],
                             "뒤_날짜평균": sb["날짜평균"], "뒤_NWt": sb["날짜NWt"], "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"],
                             "자리20샤프": o["샤프"], "자리20알파t": o["알파t"], "투자비중": st["평균투자비중"]})
                p(f"  [{tag}] 후보 {len(tr):,}, 진입일 단위 {sall['날짜평균']:+.2%}(NW {sall['날짜NWt']:.2f}) / 앞 {sa['날짜평균']:+.2%} 뒤 {sb['날짜평균']:+.2%}"
                  f"(NW {sb['날짜NWt']:.2f}) / 자리20 {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 알파 t {o['알파t']:.2f}")
    d = pd.DataFrame(rows)
    ia = d["앞_날짜평균"].idxmax()
    rc = float(d["앞_날짜평균"].rank().corr(d["뒤_날짜평균"].rank(), method="spearman"))
    rb = d["뒤_날짜평균"].rank(ascending=False)
    sel = d.loc[ia]
    p(f"  → 앞에서 고른 것: {sel['설정']} (앞 {sel['앞_날짜평균']:+.2%}) — 뒤 {sel['뒤_날짜평균']:+.2%}(NW {sel['뒤_NWt']:.2f}), {len(d)}개 중 뒤 {int(rb[ia])}위,"
      f" 순위 상관 {rc:.2f} / 자리20 CAGR 중앙값 {d['자리20CAGR'].median():.1%}(최소 {d['자리20CAGR'].min():.1%}, 최대 {d['자리20CAGR'].max():.1%}),"
      f" 알파 t 중앙값 {d['자리20알파t'].median():.2f}(최대 {d['자리20알파t'].max():.2f})")
    d["선택"] = d.index == ia
    d["앞뒤순위상관"] = rc
    GRID.extend(d.to_dict("records"))


# ------------------------------------------------------------ 3) 대형주
def largecap(name, mk, I, cost):
    top = 200 if name == "KR" else 300
    p(f"\n===== 3) {name} 대형·유동성 상위 {top}만 =====")
    rk = ME3.liq_rank(mk, name).values
    Sc, _ = combo(mk, I)
    for tag, S in ((B1, M.setup_v1(mk, I, M.avwap(I, "M"))), (COMBO, Sc)):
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
            r20, s20, _ = K.portfolio(x, mk, K=20, cost=cost, start="2000-02-01")
            o = K.summarize(r20, mk, s20)
            LC.append({"시장": name, "설정": nm, "후보": len(x), "비용뒤": x.ret.mean(), "날짜평균": ds["날짜평균"], "날짜NWt": ds["날짜NWt"],
                       "무작위차이": dm, "무작위t": dt, "자리20CAGR": o["CAGR"], "자리20MDD": o["MDD"], "자리20샤프": o["샤프"],
                       "자리20알파t": o["알파t"], "투자비중": s20["평균투자비중"]})
            p(f"  [{nm}] 후보 {len(x):,}, 비용 뒤 거래당 {x.ret.mean():+.2%}, 진입일 단위 {ds['날짜평균']:+.2%}(NW {ds['날짜NWt']:.2f}), 무작위 {dm:+.2%}(t {dt:.2f})"
              f" / 자리20 CAGR {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 알파 t {o['알파t']:.2f}, 비중 {s20['평균투자비중']:.0%}")


# ------------------------------------------------------------ 4) 최종
def finals(mks):
    p("\n===== 4) 최종 설정 =====")
    for name in ("US", "KR"):
        mk = mks[name]
        cost = mk["cost"]
        I = M.base_ind(mk)
        Sc, pool = combo(mk, I)
        rng = np.random.default_rng(0)
        r = pd.DataFrame(rng.random(pool.shape) < float(Sc["setup"].values.sum()) / float(pool.values.sum()), index=pool.index, columns=pool.columns)
        lab = "한국" if name == "KR" else "미국"
        sets = ((f"{lab} 영상 V1", M.setup_v1(mk, I, M.avwap(I, "M"))), (f"{lab} 영상 V2", M.setup_v2(mk, I, M.swing_vwap(I, 10))),
                (f"{lab} {COMBO}", Sc), (f"{lab} 대조 무작위 진입(같은 풀·청산)", dict(Sc, setup=pool & r)))
        for label, S in sets:
            tr = K.trade_returns(M.gen_trades(mk, S), cost)
            r20, st, _ = K.portfolio(tr, mk, K=20, cost=cost, start="2000-02-01")
            rew, _ = R2.ew_port(tr, mk, cost)
            b = mk["bench"].reindex(r20.index).fillna(0)
            bname = "코스피" if name == "KR" else "SPY"
            yb = (1 + b).groupby(b.index.year).prod() - 1
            y = pd.DataFrame({f"{label} 자리20": (1 + r20).groupby(r20.index.year).prod() - 1})
            if not any(bname in c for x in YR for c in x.columns):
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
            cy = tr.groupby(tr.date.dt.year).ret.sum()
            top3 = cy.sort_values(ascending=False).head(3)
            row = {"설정": label, "CAGR": o20["CAGR"], "MDD": o20["MDD"], "샤프": o20["샤프"], "변동성": o20["변동성"], "알파t": o20["알파t"],
                   "베타": o20["베타"], "회전율": st["회전율"], "투자비중": st["평균투자비중"], "거래수": len(tr), "동일가중CAGR": oew["CAGR"], "동일가중MDD": oew["MDD"],
                   "동일가중샤프": oew["샤프"], "벤치CAGR": o20["벤치CAGR"], "벤치MDD": o20["벤치MDD"], "벤치샤프": o20["벤치샤프"], "이긴해비율": win_y,
                   "비용2배CAGR": o2x["CAGR"], "2025제외CAGR": c25, "거래평균": m_all, "거래t": t_all, "상위5%제거평균": m_cut, "상위5%제거t": t_cut,
                   "상위5%제거_날짜평균": ds_cut["날짜평균"], "상위5%제거_날짜NWt": ds_cut["날짜NWt"],
                   "기여상위3년": ", ".join(f"{i} {v / cy.sum():.0%}" for i, v in top3.items()) if cy.sum() > 0 else "합 음수"}
            FIN.append(row)
            p(f"  [{label}] 자리20 CAGR {o20['CAGR']:.1%}, MDD {o20['MDD']:.1%}, 샤프 {o20['샤프']:.2f}, 변동성 {o20['변동성']:.1%}, 알파 t {o20['알파t']:.2f},"
              f" 베타 {o20['베타']:.2f}, 회전율 {st['회전율']:.1f}, 비중 {st['평균투자비중']:.0%}, 거래 {len(tr):,} / 동일가중 {oew['CAGR']:.1%}·{oew['MDD']:.1%}"
              f" / 벤치 {o20['벤치CAGR']:.1%}·{o20['벤치MDD']:.1%}·{o20['벤치샤프']:.2f} / 이긴 해 {win_y:.0%} / 비용 2배 {o2x['CAGR']:.1%}, 2025 제외 {c25:.1%}"
              f" / 거래당 {m_all:+.2%}(t {t_all:.2f}) → 상위 5% 제거 {m_cut:+.2%}(t {t_cut:.2f}) / 기여 상위: {row['기여상위3년']}")
            p("     연도별: " + ", ".join(f"{i} {v:+.1%}" for i, v in y[f"{label} 자리20"].items()))
            r20.to_pickle(M.RES / f"3_final_ret20_{name}_{M.key(label)}.pkl")
    save("보완 3 최종")


# ------------------------------------------------------------ 5) 차트
def plain(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def charts(mks):
    for name in ("KR", "US"):
        mk = mks[name]
        lab = "한국" if name == "KR" else "미국"
        fig, ax = plt.subplots(figsize=(10, 5.5))
        r = None
        for label, st_ in ((f"{lab} 영상 V1", dict(color="#c0392b", lw=1.4)), (f"{lab} 영상 V2", dict(color="#e67e22", lw=1.2)),
                           (f"{lab} {COMBO}", dict(color="black", lw=1.6, ls="--")),
                           (f"{lab} 대조 무작위 진입(같은 풀·청산)", dict(color="#95a5a6", lw=1.3))):
            r = pd.read_pickle(M.RES / f"3_final_ret20_{name}_{M.key(label)}.pkl")
            ax.plot((1 + r).cumprod(), label=label.replace(f"{lab} ", ""), **st_)
        b = mk["bench"].reindex(r.index).fillna(0)
        ax.plot((1 + b).cumprod(), lw=1.8, color="#7f8c8d", alpha=0.6, label="코스피" if name == "KR" else "SPY")
        ax.set_yscale("log")
        ax.set_title(f"{lab} VWAP 밴드 매매법 누적 수익(자리 20, 비용 뒤, 로그)")
        ax.legend(fontsize=8)
        plain(ax)
        fig.tight_layout()
        fig.savefig(M.CH / f"1_cum_{name}.png", dpi=130)
        plt.close(fig)
    # 2) 손절·장악형 빼기: 거래당 비용 전(%)
    allr = pd.concat([pd.read_csv(M.RES / f) for f in ("0_base.csv", "1_rev1_main.csv", "2_rev2_main.csv")])
    items = [(B1, "영상 V1"), ("V1 캔들 조건 없음", "장악형 빼기"), ("대조 풀 무작위 기본 청산 씨앗", "같은 풀\n무작위"),
             ("V1 손절 없음", "손절 빼기"), ("대조 풀 무작위 손절 없음 씨앗", "손절 없음\n같은 풀 무작위"), (COMBO, "손절 없음 +\n200일선 위")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, name in zip(axs, ("KR", "US")):
        v, l = [], []
        for s, lb in items:
            x = allr[(allr["시장"] == name) & allr["설정"].str.startswith(s)]
            v.append(float(x["비용전"].mean()) * 100)
            l.append(lb)
        ax.bar(l, v, color=["#c0392b", "#e67e22", "#95a5a6", "#2c3e50", "#95a5a6", "black"])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'}: 조건 빼기·같은 풀 무작위(거래당 비용 전 %)", fontsize=9)
        ax.tick_params(axis="x", labelsize=7.5)
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "2_condition_ablation.png", dpi=130)
    plt.close(fig)
    # 3) 주변값 열지도(자리20 CAGR)
    g = pd.DataFrame(GRID)
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5))
    im = None
    for i, name in enumerate(("KR", "US")):
        for j, an in enumerate(("M", "Q")):
            ax = axs[i, j]
            x = g[(g["시장"] == name) & (g["앵커"] == an)].pivot(index="최대보유", columns="배수", values="자리20CAGR") * 100
            im = ax.imshow(x.values, cmap="RdBu", vmin=-10, vmax=10)
            ax.set_xticks(range(len(x.columns)), [f"{c}σ" for c in x.columns])
            ax.set_yticks(range(len(x.index)), [f"최대 {int(r)}일" for r in x.index])
            for a in range(x.shape[0]):
                for c in range(x.shape[1]):
                    ax.text(c, a, f"{x.values[a, c]:+.1f}", ha="center", va="center", fontsize=8)
            ax.set_title(f"{'한국' if name == 'KR' else '미국'} · {'달' if an == 'M' else '분기'} 앵커 (손절 없음 + 200일선 위)", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.7, label="자리20 CAGR(%)")
    fig.savefig(M.CH / "3_grid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    # 4) 예시: 미국 한 종목 달 앵커 VWAP·밴드와 영상 V1 진입
    mk = mks["US"]
    I = M.base_ind(mk)
    B = M.avwap(I, "M")
    tr = pd.read_pickle(M.RES / f"0_trades_US_{M.key(B1)}.pkl")
    code = tr.code.value_counts().index[0]
    t = tr[tr.code == code].iloc[len(tr[tr.code == code]) // 2]
    d0 = mk["C"].index[max(int(t.t) - 45, 0)]
    d1 = mk["C"].index[min(int(t.t_exit) + 25, len(mk["C"].index) - 1)]
    sl = slice(d0, d1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(I["C"][code].loc[sl], color="black", lw=1, label="종가")
    ax.plot(B["vw"][code].loc[sl], color="#2980b9", lw=1.1, label="달 앵커 VWAP")
    ax.plot(B["ub"][code].loc[sl], color="#7f8c8d", lw=0.8, ls=":", label="상·하단 밴드(±2σ)")
    ax.plot(B["lb"][code].loc[sl], color="#7f8c8d", lw=0.8, ls=":")
    ax.axvline(t.date, color="#27ae60", lw=1.2, ls="--", label="매수(장악형 다음 날)")
    ax.axvline(t.exit_date, color="#c0392b", lw=1.2, ls="--", label="청산")
    ax.set_title(f"{code} VWAP 하단 밴드 매매 예시 ({t.date.date()} ~ {t.exit_date.date()}, 거래 수익 {t.ret:+.1%})")
    ax.legend(fontsize=8, ncol=3)
    plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "4_trade_example.png", dpi=130)
    plt.close(fig)
    p("\n차트 5개 저장: charts/1_cum_KR.png, 1_cum_US.png, 2_condition_ablation.png, 3_grid.png, 4_trade_example.png")


def main():
    del S0.ROWS[:]
    del S0.OUT[:]
    mks = {}
    for name in ("KR", "US"):
        mk = M.market(name)
        mks[name] = mk
        cost = mk["cost"]
        I = M.base_ind(mk)
        f = pd.read_pickle(M.RES / f"2_factors_{name}.pkl")
        cols = [c for c in f.columns if c not in ("RF",)]
        cols = [c for c in cols if c in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "STR", "LVOL")]
        p(f"\n===================== {name} =====================")
        rnd_combo(name, mk, I, cost, f, cols)
        save(f"보완 3 {name} 결합 무작위")
        grid(name, mk, I, cost)
        save(f"보완 3 {name} 주변값")
        largecap(name, mk, I, cost)
        save(f"보완 3 {name} 대형주")
    finals(mks)
    charts(mks)
    save("보완 3 계산 끝")


if __name__ == "__main__":
    main()
