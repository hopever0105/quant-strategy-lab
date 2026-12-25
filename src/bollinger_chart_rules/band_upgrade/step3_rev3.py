# -*- coding: utf-8 -*-
"""보완 3 (보완 2 결과를 보고 떠오른 보완점 전부) + 최종 정리
1) 영상의 시간 단위와 '오후 2시 이후 장악형' 조건: 한국 60분봉(kor_price_60m, 2023-11~2026-10, hourly_youtube 캐시)에서 N1·N2·N3,
   N1·N3는 장악형 양봉이 14시 봉·15:30 종가 봉에서 나온 것만 따로. 같은 기간 일봉과 비교.
2) 최종 설정(저장된 보완 2 결과 사용, 다시 계산 없음): 미국 N2 국면 위(동일가중), 미국 N2 기본(영상 규칙), 한국 N3 국면+폭(자리20)
   연도별 수익, 상위 5% 거래 제거, 진입 연도별 기여, 같은 날 신호 수별 진입일 평균.
3) 차트: 누적(미국·한국), 연도별, 신호 수별, 요인 노출.
"""
import importlib.util as iu
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bu_lib as B  # noqa: E402

K, R2 = B.K, B.R2
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _load(name, path):
    sp = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


KF = _load("kl_step3", B.STRAT / "bollinger_chart_rules/double_bollinger_rsi" / "step3_rev3.py")
OUT, HR = [], []


def p(s):
    OUT.append(s)
    print(s, flush=True)


def key(tag):
    return tag.replace(' ', '_').replace('+', '').replace('·', '')


def hourly():
    p("\n===== 한국 60분봉 =====")
    mk_kr = B.market("KR")
    mh, reg = KF.hourly_mk(mk_kr)
    OUT.extend(KF.OUT[-2:])
    sys.path.insert(0, str(B.STRAT / "hourly_youtube"))
    import data_h as DH
    H = DH.build()["H"]
    mh["V"] = H.pivot_table(index="t", columns="code", values="v").reindex(index=mh["C"].index, columns=mh["C"].columns)
    I = B.ind(mh)
    late = pd.Series(mh["C"].index.hour >= 14, index=mh["C"].index)
    cost = mk_kr["cost"]
    days = mh["C"].index.normalize()
    sets = [("N1 시봉", B.setup_n1(mh, I)), ("N2 시봉", B.setup_n2(mh, I)), ("N3 시봉", B.setup_n3(mh, I))]
    S1 = B.setup_n1(mh, I)
    S1["setup"] = S1["setup"] & late.values[:, None]
    S3 = B.setup_n3(mh, I)
    S3["setup"] = S3["setup"] & late.values[:, None]
    sets += [("N1 시봉 오후 장악형", S1), ("N3 시봉 오후 장악형", S3)]
    for tag, S in sets:
        tr = K.trade_returns(B.gen_trades(mh, S, start=None), cost)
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
    # 같은 기간 일봉
    for tag in ("N1 기본", "N2 기본", "N3 기본"):
        tr = pd.read_pickle(B.RES / f"2_trades_KR_{key(tag)}.pkl")
        x = tr[(tr.date >= "2023-11-14") & (tr.date <= "2026-10-22")]
        a, b = K.mean_t(x.ret + 2 * cost) if len(x) > 2 else (np.nan, np.nan)
        p(f"     같은 기간 일봉 {tag}: 후보 {len(x):,}건, 비용 전 {a:+.2%}(t {b:.2f}), 비용 뒤 {a - 2 * cost:+.2%}")
        HR.append({"설정": f"같은 기간 일봉 {tag}", "후보": len(x), "비용전": a, "비용전t": b, "비용뒤": a - 2 * cost})
    pd.DataFrame(HR).to_csv(B.RES / "3_hourly.csv", index=False, encoding="utf-8-sig", float_format="%.5f")


def finals():
    p("\n===== 최종 설정 =====")
    fins = [("US", "N2 국면 위", "ew"), ("US", "N2 기본", "ew"), ("US", "N2 기본", "20"), ("KR", "N3 국면+폭", "20"), ("KR", "N2 기본", "20")]
    yr = {}
    for m, tag, kind in fins:
        mk = K.market(m)
        r = pd.read_pickle(B.RES / f"2_ret{kind}_{m}_{key(tag)}.pkl")
        lab = f"{m} {tag} {'동일가중' if kind == 'ew' else '자리20'}"
        yr[lab] = K.yearly(r)
        b = mk["bench"].reindex(r.index).fillna(0)
        yr[f"{m} 벤치"] = K.yearly(b)
        o = K.summarize(r, mk)
        win = int((K.yearly(r) > K.yearly(b)).sum())
        p(f"  [{lab}] CAGR {o['CAGR']:.1%}, MDD {o['MDD']:.1%}, 샤프 {o['샤프']:.2f}, 알파 {o['연알파']:.1%}(t {o['알파t']:.2f}), 베타 {o['베타']:.2f}, 벤치 이긴 해 {win}/{len(K.yearly(r))}")
        tr = pd.read_pickle(B.RES / f"2_trades_{m}_{key(tag)}.pkl")
        q = tr.ret.quantile(0.95)
        a, t1 = K.mean_t(tr.ret)
        c, t2 = K.mean_t(tr.ret[tr.ret < q])
        p(f"    상위 5% 거래(+{q:.1%} 이상) 제거: 거래당 {a:+.2%}(t {t1:.2f}) → {c:+.2%}(t {t2:.2f})")
        yc = tr.groupby(tr.date.dt.year).ret.sum()
        p("    진입 연도별 거래 수익 합 상위 5개(전체 합 대비): " + ", ".join(f"{i} {v / yc.sum():.0%}" for i, v in yc.sort_values(ascending=False).head(5).items()))
        n = tr.groupby("t").size()
        dm = tr.groupby("t").ret.mean()
        bins = pd.cut(n, [0, 1, 3, 10, 30, 1e9], labels=["1건", "2~3건", "4~10건", "11~30건", "31건 이상"])
        g = dm.groupby(bins, observed=False).agg(["mean", "size"])
        p("    같은 날 신호 수별 진입일 평균(비용 뒤): " + ", ".join(f"{k} {v['mean']:+.2%}({int(v['size'])}일)" for k, v in g.iterrows()))
    Y = pd.DataFrame(yr)
    Y = Y.loc[:, ~Y.columns.duplicated()]
    Y.to_csv(B.RES / "3_yearly.csv", encoding="utf-8-sig", float_format="%.4f")
    return Y


def plain(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def charts(Y):
    for m, sets in (("US", [("N1 기본", "20"), ("N2 기본", "20"), ("N2 기본", "ew"), ("N2 국면 위", "ew"), ("N3 기본", "ew")]),
                    ("KR", [("N1 기본", "20"), ("N2 기본", "20"), ("N3 기본", "20"), ("N3 국면+폭", "20"), ("N2 국면 위", "ew")])):
        mk = K.market(m)
        fig, ax = plt.subplots(figsize=(10, 5))
        for tag, kind in sets:
            r = pd.read_pickle(B.RES / f"2_ret{kind}_{m}_{key(tag)}.pkl")
            ax.plot((1 + r).cumprod(), lw=1.2, label=f"{tag} ({'동일가중' if kind == 'ew' else '자리 20'})")
        b = mk["bench"].reindex(r.index).fillna(0)
        ax.plot((1 + b).cumprod(), color="gray", lw=1.4, label="SPY" if m == "US" else "코스피")
        ax.set_yscale("log")
        plain(ax)
        ax.set_title(f"{'미국' if m == 'US' else '한국'} 존 볼린저 업그레이드 매매법 누적 수익(로그 눈금)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(B.CH / f"3_equity_{m}.png", dpi=120)
        plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, (lab, bl) in zip(axes, (("US N2 국면 위 동일가중", "US 벤치"), ("KR N3 국면+폭 자리20", "KR 벤치"))):
        x = np.arange(len(Y))
        ax.bar(x - 0.2, Y[lab].values * 100, 0.4, label=lab.replace("US ", "미국 ").replace("KR ", "한국 "))
        ax.bar(x + 0.2, Y[bl].values * 100, 0.4, color="gray", label="SPY" if bl.startswith("US") else "코스피")
        ax.axhline(0, color="black", lw=0.8)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        ax.set_xticks(x)
        ax.set_xticklabels(Y.index, rotation=90)
        ax.set_ylabel("%")
    axes[0].set_title("연도별 수익률: 최종 설정 vs 지수")
    fig.tight_layout()
    fig.savefig(B.CH / "3_yearly_final.png", dpi=120)
    plt.close(fig)
    f = pd.read_csv(B.RES / "2_rev2_factor.csv")
    x = f[(f["방식"] == "동일가중") & (f["설정"].isin(["N2 기본", "N3 기본"]))]
    cols = ["Mkt-RF", "SMB", "MOM", "STR"]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.2
    for i, (_, r) in enumerate(x.iterrows()):
        ax.bar(np.arange(len(cols)) + (i - 1.5) * w, [r[c] for c in cols], w,
               label=f"{'미국' if r['시장'] == 'US' else '한국'} {r['설정']} (알파 t {r['알파t']:.2f}, R² {r['R2']:.2f})")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(["시장", "소형(규모)", "모멘텀", "1개월 반전"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("요인 노출(후보 전체 동일가중): 수익은 시장·소형주 노출로 설명된다")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(B.CH / "3_factor.png", dpi=120)
    plt.close(fig)


def main():
    Y = finals()
    (B.RES / "3_rev3_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
    charts(Y)
    hourly()
    (B.RES / "3_rev3_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
