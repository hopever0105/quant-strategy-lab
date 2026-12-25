# -*- coding: utf-8 -*-
"""보완 3 (보완 2 결과를 보고 떠오른 보완점 전부) + 최종 정리
1) 영상의 시간 단위: 한국 60분봉(2023-11~2026-10)에서 P1·P2를 시봉 그대로(MVWAP 100봉, 기준가 범위 120봉, 근사 A = 시봉 종가 위치), 같은 기간 일봉과 비교.
2) 대형·유동성 종목만: 신호 전날 60일 평균 거래대금 순위가 유니버스 안 상위(한국 200, 미국 300)인 종목만 — 소형주 노출(규모 +0.2~0.4)을 빼면 남는지.
3) 표본 밖 선택: 2000~2012에서 P2 (근처 3·5·10%) × (왜곡 청산 있음·없음) 6개 중 진입일 단위 비용 뒤 평균이 가장 높은 것을 골라 2013~ 에서 확인.
4) 최종 설정(보완 2 결과 파일 재사용): 미국 P2 기본(영상 규칙), 미국 P2 근처 10%·왜곡 청산 없음·국면 위, 한국 같은 설정, 한국 P1 기본.
   연도별 수익(자리20·벤치), 비용 2배, 상위 5% 거래 제거, 진입 연도별 기여, 같은 날 신호 수별 진입일 평균.
5) 차트: 누적(미국·한국), 연도별, 요인 노출, 시봉 근사 비교.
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
import mb_lib as M  # noqa: E402

K, R2 = M.K, M.R2
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


KF = _load("kl_step3", M.STRAT / "bollinger_chart_rules/double_bollinger_rsi" / "step3_rev3.py")
S2 = _load("mb_step2", HERE / "step2_rev2.py")
OUT, HR, LC, OOS, FIN, YR = [], [], [], [], [], []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def save():
    pd.DataFrame(HR).to_csv(M.RES / "3_hourly.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(LC).to_csv(M.RES / "3_largecap.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(OOS).to_csv(M.RES / "3_oos.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    pd.DataFrame(FIN).to_csv(M.RES / "3_final.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    if YR:
        pd.concat(YR, axis=1).to_csv(M.RES / "3_yearly.csv", encoding="utf-8-sig", float_format="%.4f")
    (M.RES / "3_rev3_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


# ------------------------------------------------------------ 1) 시봉
def hourly(mk_kr):
    p("\n===== 1) 한국 60분봉 (시봉 단위로 영상 규칙) =====")
    mh, reg = KF.hourly_mk(mk_kr)
    OUT.extend(KF.OUT[-2:])
    sys.path.insert(0, str(M.STRAT / "hourly_youtube"))
    import data_h as DH
    H = DH.build()["H"]
    mh["V"] = H.pivot_table(index="t", columns="code", values="v").reindex(index=mh["C"].index, columns=mh["C"].columns)
    mh["V"] = mh["V"].where(mh["V"] > 0)
    I = M.ind(mh)
    cost = mk_kr["cost"]
    sets = [("P1 시봉", M.setup_p1(mh, I)), ("P1 시봉 목표 없음", M.setup_p1(mh, I, tgt=None)),
            ("P2 시봉", M.setup_p2(mh, I)), ("P2 시봉 왜곡 없음", M.setup_p2(mh, I, need_dist=False)),
            ("P2 시봉 근처10% 왜곡청산 없음", M.setup_p2(mh, I, near=0.10, exit_rule=None))]
    days = mh["C"].index.normalize()
    for tag, S in sets:
        S["maxhold"] = S["maxhold"] * 7          # 일 단위 최대 보유를 시봉 수로(하루 7봉)
        tr = K.trade_returns(M.gen_trades(mh, S, start=None), cost)
        if len(tr) < 30:
            p(f"  [{tag}] 후보 {len(tr)}건 — 표본 부족")
            HR.append({"설정": tag, "후보": len(tr)})
            continue
        tr["d"] = days[tr.t.values]
        a, b = K.mean_t(tr.ret + 2 * cost)
        dd = tr.groupby("d").ret.mean()
        c, d = K.mean_t(dd)
        own, rnd, _, _ = R2.random_close(tr, mh)
        ok = ~np.isnan(own) & ~np.isnan(rnd)
        e, f = K.mean_t(pd.Series(own[ok] - rnd[ok])) if ok.sum() > 2 else (np.nan, np.nan)
        rg = reg.values[tr.t.values - 1]
        g, h = K.mean_t(tr.ret[rg] + 2 * cost) if rg.sum() > 2 else (np.nan, np.nan)
        p(f"  [{tag}] 후보 {len(tr):,}건, 보유 {tr.hold.mean():.1f}봉, 비용 전 {a:+.2%}(t {b:.2f}), 비용 뒤 {a - 2 * cost:+.2%} / 날짜 단위 비용 뒤 {c:+.2%}(t {d:.2f})"
          f" / 무작위 차이 {e:+.2%}(t {f:.2f}) / 지수 200일선 위 비용 전 {g:+.2%}(t {h:.2f}, {int(rg.sum()):,}건)")
        HR.append({"설정": tag, "후보": len(tr), "보유봉": tr.hold.mean(), "비용전": a, "비용전t": b, "비용뒤": a - 2 * cost, "날짜평균": c,
                   "날짜t": d, "무작위차이": e, "무작위t": f, "국면위비용전": g, "국면위t": h})
        save()
    for tag in ("P1 기본", "P2 기본", "P2 왜곡 없음"):
        tr = pd.read_pickle(M.RES / f"2_trades_KR_{M.key(tag)}.pkl")
        x = tr[(tr.date >= "2023-11-14") & (tr.date <= "2026-10-22")]
        a, b = K.mean_t(x.ret + 2 * cost) if len(x) > 2 else (np.nan, np.nan)
        dd = x.groupby("t").ret.mean()
        c, d = K.mean_t(dd) if len(dd) > 2 else (np.nan, np.nan)
        p(f"     같은 기간 일봉 {tag}: 후보 {len(x):,}건, 비용 전 {a:+.2%}(t {b:.2f}), 비용 뒤 {a - 2 * cost:+.2%}, 진입일 단위 {c:+.2%}(t {d:.2f})")
        HR.append({"설정": f"같은 기간 일봉 {tag}", "후보": len(x), "비용전": a, "비용전t": b, "비용뒤": a - 2 * cost, "날짜평균": c, "날짜t": d})
    save()


# ------------------------------------------------------------ 2) 대형·유동성
def liq_rank(mk, name):
    C = mk["C"]
    if name == "KR":
        import ohlc_panel as OP
        amt = OP.load(log=lambda *a: None)["amt"].reindex(index=C.index, columns=C.columns).astype("float64")
    else:
        amt = C * mk["V"]
    a60 = amt.rolling(60, min_periods=40).mean().where(mk["U"].reindex(C.index).fillna(False))
    return a60.rank(axis=1, ascending=False)


def largecap(name, mk, I, cost, regime):
    p(f"\n===== 2) {name} 대형·유동성 종목만 =====")
    top = 200 if name == "KR" else 300
    rk = liq_rank(mk, name).values
    cfg = [("P2 기본", lambda: M.setup_p2(mk, I), None),
           ("P2 근처10% 왜곡청산 없음 국면 위", lambda: M.setup_p2(mk, I, near=0.10, exit_rule=None), True),
           ("P1 대칭 목표 없음", lambda: M.setup_p1(mk, I, tgt=None), None)]
    for tag, fn, useg in cfg:
        tr = K.trade_returns(M.gen_trades(mk, fn()), cost)
        big = rk[tr.t.values - 1, tr.n.values] <= top
        if useg:
            big &= regime[tr.t.values - 1]
        for nm, x in ((f"{tag} 상위{top}", tr[big]), (f"{tag} 나머지", tr[~big & (regime[tr.t.values - 1] if useg else True)])):
            x = x.reset_index(drop=True)
            st = S2.sub_stats(x, mk, cost)
            row = {"시장": name, "설정": nm, **st}
            if st["후보"] >= 30:
                mv, tv = S2.BS1.random_vol(x, mk)
                row.update(변동성무작위=mv, 변동성무작위t=tv)
                r20, s20, tk = K.portfolio(K.trade_returns(x, cost), mk, K=20, cost=cost, start="2000-02-01")
                o = K.summarize(r20, mk, s20)
                row.update(자리20CAGR=o["CAGR"], 자리20MDD=o["MDD"], 자리20샤프=o["샤프"], 자리20알파t=o["알파t"], 자리20베타=o["베타"])
                p(f"  [{nm}] 후보 {st['후보']:,}, 비용 전 {st['비용전']:+.2%}(t {st['비용전t']:.2f}), 진입일 단위 비용 뒤 {st['날짜평균']:+.2%}(NW {st['날짜NWt']:.2f}),"
                  f" 무작위 {st['무작위차이']:+.2%}(t {st['무작위t']:.2f}), 변동성 맞춘 무작위 {mv:+.2%}(t {tv:.2f}) / 자리20 CAGR {o['CAGR']:.1%}, MDD {o['MDD']:.1%},"
                  f" 샤프 {o['샤프']:.2f}, 알파 t {o['알파t']:.2f}, 베타 {o['베타']:.2f}")
            else:
                p(f"  [{nm}] 후보 {st['후보']} — 표본 부족")
            LC.append(row)
            save()


# ------------------------------------------------------------ 3) 표본 밖 선택
def oos(name, mk, I, cost):
    p(f"\n===== 3) {name} 표본 밖 선택 (2000~2012에서 고르고 2013~ 확인) =====")
    best = None
    rows = []
    for near in (0.03, 0.05, 0.10):
        for ex in ("dist2", None):
            tag = f"P2 근처{int(near * 100)}% 왜곡청산 {'있음' if ex else '없음'}"
            tr = K.trade_returns(M.gen_trades(mk, M.setup_p2(mk, I, near=near, exit_rule=ex)), cost)
            a = tr[tr.date <= "2012-12-31"]
            b = tr[tr.date >= "2013-01-01"]
            sa, sb = M.date_stats(a), M.date_stats(b)
            row = {"시장": name, "설정": tag, "앞_날짜평균": sa["날짜평균"], "앞_NWt": sa["날짜NWt"], "앞_후보": len(a),
                   "뒤_날짜평균": sb["날짜평균"], "뒤_NWt": sb["날짜NWt"], "뒤_후보": len(b)}
            rows.append(row)
            p(f"  [{tag}] 앞 {sa['날짜평균']:+.2%}(NW {sa['날짜NWt']:.2f}, {len(a):,}건) / 뒤 {sb['날짜평균']:+.2%}(NW {sb['날짜NWt']:.2f}, {len(b):,}건)")
            if best is None or row["앞_날짜평균"] > best["앞_날짜평균"]:
                best = row
    ranks_a = pd.Series([r["앞_날짜평균"] for r in rows]).rank(ascending=False)
    ranks_b = pd.Series([r["뒤_날짜평균"] for r in rows]).rank(ascending=False)
    rc = float(ranks_a.corr(ranks_b, method="spearman"))
    p(f"  → 앞에서 고른 것: {best['설정']} — 뒤 {best['뒤_날짜평균']:+.2%}(NW {best['뒤_NWt']:.2f}), 6개 중 뒤 순위 {int(ranks_b[rows.index(best)])}위, 앞·뒤 순위 상관 {rc:.2f}")
    for r in rows:
        r["선택"] = r is best
        r["앞뒤순위상관"] = rc
    OOS.extend(rows)
    save()


# ------------------------------------------------------------ 4) 최종
FINALS = [("US", "P2 기본", "미국 P2 영상 규칙"), ("US", "P2 근처10% 왜곡청산 없음 국면 위", "미국 P2 근처 10%·국면 위"),
          ("KR", "P2 근처10% 왜곡청산 없음 국면 위", "한국 P2 근처 10%·국면 위"), ("KR", "P1 기본", "한국 P1 영상 규칙")]


def finals(mks):
    p("\n===== 4) 최종 설정 =====")
    for name, tag, label in FINALS:
        mk = mks[name]
        cost = mk["cost"]
        k = M.key(tag)
        tr = pd.read_pickle(M.RES / f"2_trades_{name}_{k}.pkl")
        r20 = pd.read_pickle(M.RES / f"2_ret20_{name}_{k}.pkl")
        rew = pd.read_pickle(M.RES / f"2_retew_{name}_{k}.pkl")
        b = mk["bench"].reindex(r20.index).fillna(0)
        y = pd.DataFrame({f"{label} 자리20": (1 + r20).groupby(r20.index.year).prod() - 1,
                          f"{label} 동일가중": (1 + rew).groupby(rew.index.year).prod() - 1})
        if not any(c.startswith(f"{'코스피' if name == 'KR' else 'SPY'}") for x in YR for c in x.columns):
            y[f"{'코스피' if name == 'KR' else 'SPY'}"] = (1 + b).groupby(b.index.year).prod() - 1
        YR.append(y)
        o20 = K.summarize(r20, mk)
        win_y = float((y[f"{label} 자리20"] > ((1 + b).groupby(b.index.year).prod() - 1)).mean())
        # 비용 2배
        tr2 = K.trade_returns(tr, 2 * cost)
        r2x, _, _ = K.portfolio(tr2, mk, K=20, cost=2 * cost, start="2000-02-01")
        o2x = K.summarize(r2x, mk)
        # 상위 5% 거래 제거
        q = tr.ret.quantile(0.95)
        x = tr[tr.ret < q]
        m_all, t_all = K.mean_t(tr.ret)
        m_cut, t_cut = K.mean_t(x.ret)
        ds_cut = M.date_stats(x)
        # 진입 연도별 기여(거래 수익 합 비중)
        cy = tr.groupby(tr.date.dt.year).ret.sum()
        top3 = cy.sort_values(ascending=False).head(3)
        # 같은 날 신호 수별
        cnt = tr.groupby("t").size()
        tr["cnt"] = tr.t.map(cnt)
        bins = pd.cut(tr.cnt, [0, 1, 3, 10, 30, 10 ** 6], labels=["1", "2~3", "4~10", "11~30", "31+"])
        bycnt = tr.groupby(bins, observed=False).ret.agg(["mean", "size"])
        row = {"설정": label, "CAGR": o20["CAGR"], "MDD": o20["MDD"], "샤프": o20["샤프"], "변동성": o20["변동성"], "알파t": o20["알파t"],
               "베타": o20["베타"], "벤치CAGR": o20["벤치CAGR"], "벤치MDD": o20["벤치MDD"], "벤치샤프": o20["벤치샤프"], "이긴해비율": win_y,
               "비용2배CAGR": o2x["CAGR"], "비용2배샤프": o2x["샤프"], "거래평균": m_all, "거래t": t_all, "상위5%제거평균": m_cut,
               "상위5%제거t": t_cut, "상위5%제거_날짜평균": ds_cut["날짜평균"], "상위5%제거_날짜NWt": ds_cut["날짜NWt"],
               "기여상위3년": ", ".join(f"{i} {v / cy.sum():.0%}" for i, v in top3.items()) if cy.sum() > 0 else "합 음수"}
        FIN.append(row)
        p(f"  [{label}] 자리20 CAGR {o20['CAGR']:.1%}, MDD {o20['MDD']:.1%}, 샤프 {o20['샤프']:.2f}, 변동성 {o20['변동성']:.1%}, 알파 t {o20['알파t']:.2f}, 베타 {o20['베타']:.2f}"
          f" / 벤치 {o20['벤치CAGR']:.1%}·MDD {o20['벤치MDD']:.1%}·샤프 {o20['벤치샤프']:.2f} / 벤치 이긴 해 {win_y:.0%}")
        p(f"     비용 2배: CAGR {o2x['CAGR']:.1%}, 샤프 {o2x['샤프']:.2f} / 거래당(비용 뒤) {m_all:+.2%}(t {t_all:.2f}) → 상위 5% 제거 {m_cut:+.2%}(t {t_cut:.2f}),"
          f" 진입일 단위 {ds_cut['날짜평균']:+.2%}(NW {ds_cut['날짜NWt']:.2f}) / 기여 상위 3년: {row['기여상위3년']}")
        p("     같은 날 신호 수별 거래당(비용 뒤): " + ", ".join(f"{i} {r['mean']:+.2%}({int(r['size']):,}건)" for i, r in bycnt.iterrows()))
        p("     연도별(자리20): " + ", ".join(f"{i} {v:+.1%}" for i, v in y[f"{label} 자리20"].items()))
        save()


# ------------------------------------------------------------ 5) 차트
def plain(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def charts(mks):
    for name, sets in (("US", [("P2 기본", "P2 영상 규칙"), ("P2 근처10% 왜곡청산 없음 국면 위", "P2 근처 10%·국면 위"), ("P1 기본", "P1 영상 규칙")]),
                       ("KR", [("P2 기본", "P2 영상 규칙"), ("P2 근처10% 왜곡청산 없음 국면 위", "P2 근처 10%·국면 위"), ("P1 기본", "P1 영상 규칙")])):
        mk = mks[name]
        fig, ax = plt.subplots(figsize=(10, 5))
        for tag, lab in sets:
            r = pd.read_pickle(M.RES / f"2_ret20_{name}_{M.key(tag)}.pkl")
            ax.plot((1 + r).cumprod(), label=lab, lw=1.2)
        b = mk["bench"].loc["2000-02-01":]
        ax.plot((1 + b).cumprod(), label="코스피" if name == "KR" else "SPY", color="gray", lw=1.0, ls="--")
        ax.set_yscale("log")
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} 기준가 범위·MVWAP 매매법 누적(자리 20, 비용 뒤, 로그)")
        ax.legend()
        plain(ax)
        fig.tight_layout()
        fig.savefig(M.CH / f"3_equity_{name}.png", dpi=150)
        plt.close(fig)
    if YR:
        Y = pd.concat(YR, axis=1)
        cols = [c for c in Y.columns if "자리20" in c and "근처 10%" in c] + [c for c in ("SPY", "코스피") if c in Y.columns]
        fig, ax = plt.subplots(figsize=(12, 5))
        Y[cols].plot.bar(ax=ax, width=0.8)
        ax.set_title("연도별 수익: P2 근처 10%·국면 위(자리 20) vs 벤치")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        plain(ax)
        fig.tight_layout()
        fig.savefig(M.CH / "3_yearly_final.png", dpi=150)
        plt.close(fig)
    fz = pd.read_csv(M.RES / "2_rev2_factor.csv")
    fz = fz[(fz["방식"] == "동일가중") & fz["설정"].isin(["P2 기본", "P2 왜곡 없음", "P2 근처10% 왜곡청산 없음 국면 위", "P1 대칭 목표 없음"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, (name, g) in zip(axes, fz.groupby("시장")):
        fc = [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "STR"] if c in g.columns and g[c].notna().all()]
        g.set_index("설정")[fc].T.plot.bar(ax=ax)
        ax.set_title(f"{'한국' if name == 'KR' else '미국'} 요인 노출(동일가중)")
        plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "3_factor.png", dpi=150)
    plt.close(fig)
    hb = pd.read_csv(M.RES / "2_rev2_hourlyB.csv")
    hb = hb[hb["설정"] != "판단 일치"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(hb["설정"], hb["날짜평균"] * 100)
    ax.set_ylabel("진입일 단위 거래당 비용 뒤(%)")
    ax.set_title("한국 P2 거래량 왜곡 근사 방식별(2023-11~2026-10)")
    ax.tick_params(axis="x", rotation=15)
    plain(ax)
    fig.tight_layout()
    fig.savefig(M.CH / "3_hourlyB.png", dpi=150)
    plt.close(fig)
    p("\n차트 저장: charts/3_equity_US.png, 3_equity_KR.png, 3_yearly_final.png, 3_factor.png, 3_hourlyB.png")


def main():
    mks = {"KR": M.market("KR"), "US": M.market("US")}
    hourly(mks["KR"])
    for name in ("KR", "US"):
        mk = mks[name]
        I = M.ind(mk)
        cost = mk["cost"]
        ix = mk["idx"]
        regime = (ix > ix.rolling(200, min_periods=200).mean()).reindex(mk["C"].index).fillna(False).values
        largecap(name, mk, I, cost, regime)
        oos(name, mk, I, cost)
    finals(mks)
    charts(mks)
    save()


if __name__ == "__main__":
    main()
