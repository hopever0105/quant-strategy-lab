# -*- coding: utf-8 -*-
"""보완 3 (보완 2 결과를 보고 떠오른 보완점 전부) + 최종
1) 결합 설정의 무작위 진입 대조(씨앗 0~4): 한국 '템플릿 국면 종가 RSI70'·'템플릿 국면 종가 50EMA만', 미국 '템플릿 국면 종가 RSI70'·'템플릿 국면 종가 60일 보유'
   — 같은 손절·익절·청산 + 같은 풀(추세 템플릿 + 지수 국면 + 종가 > EMA50 + RSI ≥ 70/60) 안 아무 날 진입. 돌파 타이밍 몫이 결합에서도 0인지.
2) 추세 템플릿 월간 보유(사건 없이): 월말에 '템플릿 + RSI ≥ 60'(또는 템플릿만) 종목 동일가중, 지수 200일선 아래면 현금, 비용 반영
   → 돌파·손절·익절 없이 종목 선별만으로 같은 성과가 나는지. 요인 회귀 포함.
3) 주변값 24개(RSI 60·65·70·75 × 전고점 10·20·50일 × 청산 '영상(손절·2R 절반·50 EMA)'·'50 EMA만', 모두 템플릿 + 국면 + 종가 진입)
   + 표본 밖 선택(2000~2012 진입일 단위 1위 → 2013~), 순위 상관.
4) 대형·유동성 상위만(한국 상위 200·미국 상위 300)과 나머지: 영상 규칙·결합(RSI 70).
5) 최종 설정 연도별·벤치 이긴 해·비용 2배·상위 5% 거래 제거·진입 연도 기여·2025 제외: 영상 규칙, 결합(템플릿 국면 종가 RSI70), 대조(같은 풀 무작위 진입 씨앗 0),
   템플릿 월간 보유 — 한국·미국. 가설의 약한 구간(2009·2020·2011·2015·2018·2000·2008·2022) 연도 수익 표시.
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
import ms_lib as M  # noqa: E402

K, R2 = M.K, M.R2
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S0 = _load("ms_step0", HERE / "step0_base.py")
S2 = _load("ms_step2", HERE / "step2_rev2.py")
ME3 = _load("me_step3", M.STRAT / "oscillator_rules/macd_variants" / "step3_rev3.py")     # liq_rank
OUT, GRID, LC, FIN, YR, RC, MH = [], [], [], [], [], [], []
BASE = S0.BASE


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save(stage):
    pd.DataFrame(S0.ROWS).to_csv(M.RES / "3_rev3_main.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(S2.FAC).to_csv(M.RES / "3_rev3_factor.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(GRID).to_csv(M.RES / "3_rev3_grid_oos.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(LC).to_csv(M.RES / "3_rev3_largecap.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(RC).to_csv(M.RES / "3_rev3_random_combo.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(MH).to_csv(M.RES / "3_rev3_monthly_template.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FIN).to_csv(M.RES / "3_final.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    if YR:
        pd.concat(YR, axis=1).to_csv(M.RES / "3_final_yearly.csv", encoding="utf-8-sig", float_format="%.4f")
    (M.RES / "3_rev3_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    M.touch_queue(stage)


def regm_of(I, reg):
    return pd.DataFrame(np.repeat(reg.reindex(I["C"].index).fillna(False).values[:, None], I["C"].shape[1], axis=1),
                        index=I["C"].index, columns=I["C"].columns)


def combos(mk, I, reg, name):
    """(태그, 설정, 같은 풀)"""
    rg = regm_of(I, reg)
    out = []
    S = dict(M.setup_mv(mk, I, tt=True, regime=reg, rsi_min=70.0), ent_close=True)
    pool = M.uni(mk, I["tt"] & rg & (I["C"] > I["e50"]) & (I["rsi"] >= 70))
    out.append(("결합 템플릿 국면 종가 RSI70", S, pool))
    if name == "KR":
        S = dict(M.setup_mv(mk, I, tt=True, regime=reg, stop=None, tpR=np.nan), ent_close=True)
        tag = "결합 템플릿 국면 종가 50EMA만"
    else:
        S = dict(M.setup_mv(mk, I, tt=True, regime=reg, stop=None, tpR=np.nan, exit_kind=None, maxhold=60), ent_close=True)
        tag = "결합 템플릿 국면 종가 60일 보유"
    pool = M.uni(mk, I["tt"] & rg & (I["C"] > I["e50"]) & (I["rsi"] >= 60))
    out.append((tag, S, pool))
    return out


# ------------------------------------------------------------ 1) 결합 무작위 진입
def rnd_combo(name, mk, I, reg, cost):
    for tag, S, pool in combos(mk, I, reg, name):
        p(f"\n===== 1) {name} {tag}: 같은 손절·익절·청산 + 같은 풀 안 무작위 진입 5개 =====")
        tr0 = K.trade_returns(M.gen_trades(mk, S), cost)
        r0, s0, _ = K.portfolio(tr0, mk, K=20, cost=cost, start="2000-02-01")
        o0 = K.summarize(r0, mk, s0)
        d0 = M.date_stats(tr0)
        RC.append({"시장": name, "설정": tag, "종류": "신호", "후보": len(tr0), "날짜평균": d0["날짜평균"], "날짜NWt": d0["날짜NWt"],
                   "자리20CAGR": o0["CAGR"], "자리20MDD": o0["MDD"], "자리20샤프": o0["샤프"], "투자비중": s0["평균투자비중"]})
        n_sig = float(S["setup"].values.sum())
        n_pool = float(pool.values.sum())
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
        p(f"  [신호] 후보 {len(tr0):,}, 진입일 단위 {d0['날짜평균']:+.2%}(NW {d0['날짜NWt']:.2f}), 자리20 {o0['CAGR']:.1%}·MDD {o0['MDD']:.1%}·샤프 {o0['샤프']:.2f}, 비중 {s0['평균투자비중']:.0%}"
          f" → 무작위 5개 자리20 CAGR 평균 {np.mean(vals):.1%}(최소 {min(vals):.1%}, 최대 {max(vals):.1%}), 진입일 단위 평균 {np.mean(dv):+.2%}, 신호 순위 {1 + sum(v > o0['CAGR'] for v in vals)}/6")


# ------------------------------------------------------------ 2) 템플릿 월간 보유
def monthly_template(name, mk, I, reg, cost, f, cols, need_rsi=True):
    C = mk["C"]
    R = C.ffill().pct_change(fill_method=None).where(C.notna())
    U = mk["U"].reindex(C.index).fillna(False) & C.notna()
    cond = I["tt"] & U
    if need_rsi:
        cond &= I["rsi"] >= 60
    me = C.groupby(C.index.to_period("M")).tail(1).index
    rg = reg.reindex(C.index).fillna(False)
    rf = mk["rf"].reindex(C.index).fillna(0.0)
    out = pd.Series(np.nan, index=C.index)
    w_prev = pd.Series(dtype=float)
    turn, nsel = [], []
    for a, b in zip(me[:-1], me[1:]):
        m = (C.index > a) & (C.index <= b)
        days = C.index[m]
        if rg.loc[a]:
            sel = cond.loc[a]
            sel = sel[sel].index
        else:
            sel = []
        if len(sel) >= 5:
            w = pd.Series(1.0 / len(sel), index=sel)
        else:
            w = pd.Series(dtype=float)
        tw = float(w.sub(w_prev, fill_value=0).abs().sum())
        turn.append(tw)
        nsel.append(len(w))
        if len(w):
            rr = R.loc[days, w.index].fillna(0.0)
            # 같은 달 안 비중은 매수 후 보유(가격 따라 움직임)
            cum = (1 + rr).cumprod()
            val = cum.mul(w, axis=1).sum(axis=1)
            dr = val / val.shift(1).fillna(1.0) - 1
            dr.iloc[0] = dr.iloc[0] - tw * cost
            out.loc[days] = dr.values
            w_prev = (cum.iloc[-1] * w) / (cum.iloc[-1] * w).sum()
        else:
            dr = rf.loc[days].copy()
            dr.iloc[0] = dr.iloc[0] - tw * cost
            out.loc[days] = dr.values
            w_prev = pd.Series(dtype=float)
    out = out.loc["2000-02-01":].dropna()
    o = K.summarize(out, mk)
    tag = "템플릿 월간 보유" + (" RSI60" if need_rsi else "")
    row = {"시장": name, "설정": tag, "CAGR": o["CAGR"], "MDD": o["MDD"], "샤프": o["샤프"], "변동성": o["변동성"], "알파t": o["알파t"],
           "베타": o["베타"], "벤치CAGR": o["벤치CAGR"], "연회전율": float(np.mean(turn) * 12), "평균종목수": float(np.mean(nsel)),
           "현금달비율": float(np.mean(np.array(nsel) == 0))}
    half = {}
    for pn, a0, b0 in (("앞", "2000-02-01", "2012-12-31"), ("뒤", "2013-01-01", None)):
        rr = out.loc[a0:b0] if b0 else out.loc[a0:]
        half[pn] = K.perf(rr, mk["rf"])["CAGR"]
    row.update(앞=half["앞"], 뒤=half["뒤"])
    MH.append(row)
    p(f"  [{name} {tag}] CAGR {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 변동성 {o['변동성']:.1%}, 알파 t {o['알파t']:.2f}, 베타 {o['베타']:.2f}"
      f" / 연 회전율 {row['연회전율']:.1f}, 평균 종목 수 {row['평균종목수']:.0f}, 현금 달 {row['현금달비율']:.0%} / 앞 {half['앞']:.1%} 뒤 {half['뒤']:.1%} / 벤치 {o['벤치CAGR']:.1%}")
    n0 = len(S2.CR2.OUT)
    S2.CR2.freg(name, tag, "월간", out, f, cols)
    for s in S2.CR2.OUT[n0:]:
        p(s)
    del S2.CR2.OUT[n0:]
    out.to_pickle(M.RES / f"3_monthly_{name}_{M.key(tag)}.pkl")
    return out


# ------------------------------------------------------------ 3) 주변값
def grid(name, mk, I, cost, reg):
    p(f"\n===== 3) {name} 주변값 24개 + 표본 밖 (템플릿 + 국면 + 종가 진입) =====")
    rows = []
    for rsi in (60.0, 65.0, 70.0, 75.0):
        for look in (10, 20, 50):
            for ex in ("video", "ema"):
                tag = f"RSI {int(rsi)} 전고점 {look}일 " + ("영상 청산" if ex == "video" else "50EMA만")
                kw = dict(tt=True, regime=reg, rsi_min=rsi, look=look)
                if ex == "ema":
                    kw.update(stop=None, tpR=np.nan)
                S = dict(M.setup_mv(mk, I, **kw), ent_close=True)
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
                rows.append({"시장": name, "설정": tag, "RSI": rsi, "전고점": look, "청산": ex, "후보": len(tr),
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
      f" 자리20 CAGR 중앙값 {d['자리20CAGR'].median():.1%}(최소 {d['자리20CAGR'].min():.1%}, 최대 {d['자리20CAGR'].max():.1%}), 뒤 CAGR 중앙값 {d['뒤CAGR'].median():.1%}"
      f" / 청산별 자리20 중앙값: 영상 {d[d['청산'] == 'video']['자리20CAGR'].median():.1%}, 50EMA만 {d[d['청산'] == 'ema']['자리20CAGR'].median():.1%}"
      f" / RSI별 중앙값: " + ", ".join(f"{int(r)} {d[d['RSI'] == r]['자리20CAGR'].median():.1%}" for r in (60, 65, 70, 75)))
    d["선택"] = d.index == ia
    d["앞뒤순위상관"] = rc
    GRID.extend(d.to_dict("records"))


# ------------------------------------------------------------ 4) 대형주
def largecap(name, mk, I, cost, reg):
    top = 200 if name == "KR" else 300
    p(f"\n===== 4) {name} 대형·유동성 상위 {top}만 =====")
    rk = ME3.liq_rank(mk, name).values
    tagc, Sc, _ = combos(mk, I, reg, name)[0]
    for tag, S in ((BASE, M.setup_mv(mk, I)), (tagc, Sc)):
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


# ------------------------------------------------------------ 5) 최종
WEAK = (2000, 2008, 2009, 2011, 2015, 2018, 2020, 2022)


def finals(mks, regs):
    p("\n===== 5) 최종 설정 =====")
    for name in ("US", "KR"):
        mk = mks[name]
        cost = mk["cost"]
        I = M.ind(mk)
        tagc, Sc, pool = combos(mk, I, regs[name], name)[0]
        Sv = M.setup_mv(mk, I)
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
            cy = tr.groupby(tr.date.dt.year).ret.sum()
            top3 = cy.sort_values(ascending=False).head(3)
            yy = y[f"{label} 자리20"]
            weak = ", ".join(f"{w} {yy.get(w, np.nan):+.0%}(벤치 {yb.get(w, np.nan):+.0%})" for w in WEAK if w in yy.index)
            row = {"설정": label, "CAGR": o20["CAGR"], "MDD": o20["MDD"], "샤프": o20["샤프"], "변동성": o20["변동성"], "알파t": o20["알파t"],
                   "베타": o20["베타"], "투자비중": st["평균투자비중"], "동일가중CAGR": oew["CAGR"], "동일가중MDD": oew["MDD"], "동일가중샤프": oew["샤프"],
                   "벤치CAGR": o20["벤치CAGR"], "벤치MDD": o20["벤치MDD"], "벤치샤프": o20["벤치샤프"], "이긴해비율": win_y,
                   "비용2배CAGR": o2x["CAGR"], "2025제외CAGR": c25, "거래평균": m_all, "거래t": t_all, "상위5%제거평균": m_cut, "상위5%제거t": t_cut,
                   "상위5%제거_날짜평균": ds_cut["날짜평균"], "상위5%제거_날짜NWt": ds_cut["날짜NWt"],
                   "기여상위3년": ", ".join(f"{i} {v / cy.sum():.0%}" for i, v in top3.items()) if cy.sum() > 0 else "합 음수",
                   "약한구간": weak}
            FIN.append(row)
            p(f"  [{label}] 자리20 CAGR {o20['CAGR']:.1%}, MDD {o20['MDD']:.1%}, 샤프 {o20['샤프']:.2f}, 변동성 {o20['변동성']:.1%}, 알파 t {o20['알파t']:.2f},"
              f" 베타 {o20['베타']:.2f}, 비중 {st['평균투자비중']:.0%} / 동일가중 {oew['CAGR']:.1%}·{oew['MDD']:.1%} / 벤치 {o20['벤치CAGR']:.1%}·{o20['벤치MDD']:.1%}·{o20['벤치샤프']:.2f}"
              f" / 이긴 해 {win_y:.0%} / 비용 2배 {o2x['CAGR']:.1%}, 2025 제외 {c25:.1%} / 거래당 {m_all:+.2%}(t {t_all:.2f}) → 상위 5% 제거 {m_cut:+.2%}(t {t_cut:.2f}),"
              f" 진입일 단위 {ds_cut['날짜평균']:+.2%}(NW {ds_cut['날짜NWt']:.2f}) / 기여 상위: {row['기여상위3년']}")
            p("     약한 구간 예측 연도: " + weak)
            p("     연도별: " + ", ".join(f"{i} {v:+.1%}" for i, v in yy.items()))
            r20.to_pickle(M.RES / f"3_final_ret20_{name}_{M.key(label)}.pkl")
        # 템플릿 월간 보유(이미 계산한 것) 연도별
        mt = pd.read_pickle(M.RES / f"3_monthly_{name}_{M.key('템플릿 월간 보유 RSI60')}.pkl")
        YR.append(pd.DataFrame({f"{lab} 템플릿 월간 보유 RSI60": (1 + mt).groupby(mt.index.year).prod() - 1}))
    save("보완 3 최종")


# ------------------------------------------------------------ 6) 차트
def plain(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def charts(mks):
    tagc = "결합 템플릿 국면 종가 RSI70"
    for name in ("KR", "US"):
        mk = mks[name]
        lab = "한국" if name == "KR" else "미국"
        fig, ax = plt.subplots(figsize=(10, 5.5))
        r = None
        for label, st_ in ((f"{lab} 영상 규칙", dict(color="#c0392b", lw=1.4)),
                           (f"{lab} {tagc}", dict(color="black", lw=1.6, ls="--")),
                           (f"{lab} 대조 무작위 진입(같은 풀·청산)", dict(color="#95a5a6", lw=1.3))):
            r = pd.read_pickle(M.RES / f"3_final_ret20_{name}_{M.key(label)}.pkl")
            ax.plot((1 + r).cumprod(), label=label.replace(f"{lab} ", ""), **st_)
        mt = pd.read_pickle(M.RES / f"3_monthly_{name}_{M.key('템플릿 월간 보유 RSI60')}.pkl")
        ax.plot((1 + mt).cumprod(), color="#2980b9", lw=1.2, label="추세 템플릿 월간 보유(RSI ≥ 60)")
        b = mk["bench"].reindex(r.index).fillna(0)
        ax.plot((1 + b).cumprod(), lw=1.8, color="#7f8c8d", alpha=0.6, label="코스피" if name == "KR" else "SPY")
        ax.set_yscale("log")
        ax.set_title(f"{lab} 민노비니 2단계 돌파 누적 수익(자리 20, 비용 뒤, 로그) — 빈자리는 현금")
        ax.legend(fontsize=8)
        plain(ax)
        fig.tight_layout()
        fig.savefig(M.CH / f"1_cum_{name}.png", dpi=130)
        plt.close(fig)
    # 2) 조건 빼기·무작위 진입: 자리20 CAGR
    b0 = pd.read_csv(M.RES / "0_base.csv")
    b1 = pd.read_csv(M.RES / "1_rev1_main.csv")
    b2 = pd.read_csv(M.RES / "2_rev2_main.csv")
    allr = pd.concat([b0, b1, b2])
    items = [(BASE, "영상 규칙"), ("MV 눌림 없음", "눌림 빼기"), ("MV RSI 조건 없음", "RSI 빼기"), ("MV 종가 진입", "종가 진입"),
             ("MV 추세 템플릿 국면", "템플릿·국면\n더하기")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, name in zip(axs, ("KR", "US")):
        v = [float(allr[(allr["시장"] == name) & (allr["설정"] == s)]["자리20CAGR"].iloc[0]) * 100 for s, _ in items]
        l = [x for _, x in items]
        for pre, lb in (("대조 EMA50·RSI60 안 무작위 진입 씨앗", "EMA50·RSI60\n무작위 진입"),
                        ("대조 템플릿 국면 RSI60 안 무작위 진입 씨앗", "템플릿·국면·RSI60\n무작위 진입")):
            v.append(float(b2[(b2["시장"] == name) & b2["설정"].str.startswith(pre)]["자리20CAGR"].mean()) * 100)
            l.append(lb)
        cols = ["#c0392b", "#e67e22", "#e67e22", "#e67e22", "#2c3e50", "#95a5a6", "#95a5a6"]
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
        for j, ex in enumerate(("video", "ema")):
            ax = axs[i, j]
            x = g[(g["시장"] == name) & (g["청산"] == ex)].pivot(index="RSI", columns="전고점", values="자리20CAGR") * 100
            im = ax.imshow(x.values, cmap="RdBu", vmin=-12, vmax=12)
            ax.set_xticks(range(len(x.columns)), [f"전고점 {int(c)}일" for c in x.columns])
            ax.set_yticks(range(len(x.index)), [f"RSI {int(r)}" for r in x.index])
            for a in range(x.shape[0]):
                for c in range(x.shape[1]):
                    ax.text(c, a, f"{x.values[a, c]:.1f}", ha="center", va="center", fontsize=8)
            ax.set_title(f"{'한국' if name == 'KR' else '미국'} · {'영상 청산(손절·2R 절반·50 EMA)' if ex == 'video' else '50 EMA 이탈만'}", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.7, label="자리20 CAGR(%) — 템플릿 + 국면 + 종가 진입")
    fig.savefig(M.CH / "3_grid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    # 4) 요인 노출 막대(영상 규칙 vs 결합, 자리20)
    fac = pd.read_csv(M.RES / "2_rev2_factor.csv").drop_duplicates()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axs, ("KR", "US")):
        ff = ["Mkt-RF", "SMB", "MOM", "STR", "LVOL"]
        nm = {"Mkt-RF": "시장", "SMB": "규모", "MOM": "모멘텀", "STR": "단기반전", "LVOL": "저변동"}
        wv = 0.38
        for k_, (tg, colr) in enumerate(((BASE, "#c0392b"), ("결합 템플릿 국면 종가 RSI70", "black"))):
            rr = fac[(fac["시장"] == name) & (fac["설정"] == tg) & (fac["방식"] == "자리20")].iloc[0]
            ax.bar(np.arange(len(ff)) + (k_ - 0.5) * wv, [rr[c] for c in ff], width=wv, color=colr,
                   label=("영상 규칙" if tg == BASE else "결합(템플릿·국면·종가·RSI 70)") + f" 알파 {rr['알파(연)']:+.1%}(t {rr['알파t']:.1f})")
        ax.set_xticks(range(len(ff)), [nm[c] for c in ff])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} 요인 노출(자리20)", fontsize=9)
        ax.legend(fontsize=7)
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "5_factor.png", dpi=130)
    plt.close(fig)
    # 5) 예시: 미국 한 종목 매매
    mk = mks["US"]
    I = M.ind(mk)
    tr = pd.read_pickle(M.RES / f"0_trades_US_{M.key(BASE)}.pkl")
    tr = tr[(tr.t_part >= 0)]
    code = tr.code.value_counts().index[0]
    t = tr[tr.code == code].iloc[len(tr[tr.code == code]) // 2]
    d0 = mk["C"].index[max(int(t.t) - 60, 0)]
    d1 = mk["C"].index[min(int(t.t_exit) + 30, len(mk["C"].index) - 1)]
    sl = slice(d0, d1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(I["C"][code].loc[sl], color="black", lw=1, label="종가")
    ax.plot(I["e50"][code].loc[sl], color="#2980b9", lw=1.1, label="EMA50")
    ax.plot(I["piv"][20][code].loc[sl], color="#e67e22", lw=0.8, ls=":", label="20일 전고점")
    ax.axhline(t.stop, color="#c0392b", lw=0.8, ls=":", label="손절가(열흘 저점)")
    ax.axvline(t.date, color="#27ae60", lw=1.2, ls="--", label="매수(돌파 다음 날 시가)")
    ax.axvline(mk["C"].index[int(t.t_part)], color="#8e44ad", lw=1.0, ls="--", label="2R 절반 익절")
    ax.axvline(t.exit_date, color="#c0392b", lw=1.2, ls="--", label="잔량 청산(50 EMA 이탈)")
    ax.set_title(f"{code} 민노비니 돌파 매매 예시 ({t.date.date()} ~ {t.exit_date.date()}, 거래 수익 {t.ret:+.1%})")
    ax.legend(fontsize=7, ncol=3)
    plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "4_trade_example.png", dpi=130)
    plt.close(fig)
    p("\n차트 6개 저장: charts/1_cum_KR.png, 1_cum_US.png, 2_condition_ablation.png, 3_grid.png, 4_trade_example.png, 5_factor.png")


def main():
    del S0.ROWS[:]
    del S0.OUT[:]
    mks, regs = {}, {}
    for name in ("KR", "US"):
        mk = M.market(name)
        mks[name] = mk
        cost = mk["cost"]
        I = M.ind(mk)
        reg = M.index_regime(mk)
        regs[name] = reg
        f = pd.read_pickle(M.RES / f"2_factors_{name}.pkl")
        cols = [c for c in f.columns if c not in ("RF",)]
        cols = [c for c in cols if c in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "STR", "LVOL")]
        p(f"\n===================== {name} =====================")
        rnd_combo(name, mk, I, reg, cost)
        save(f"보완 3 {name} 결합 무작위")
        p(f"\n===== 2) {name} 추세 템플릿 월간 보유 =====")
        monthly_template(name, mk, I, reg, cost, f, cols, need_rsi=True)
        monthly_template(name, mk, I, reg, cost, f, cols, need_rsi=False)
        save(f"보완 3 {name} 템플릿 월간")
        grid(name, mk, I, cost, reg)
        save(f"보완 3 {name} 주변값")
        largecap(name, mk, I, cost, reg)
        save(f"보완 3 {name} 대형주")
    finals(mks, regs)
    charts(mks)
    save("보완 3 계산 끝")


if __name__ == "__main__":
    main()
