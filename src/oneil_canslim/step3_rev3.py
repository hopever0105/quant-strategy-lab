# -*- coding: utf-8 -*-
"""보완 3 + 최종
최종 설정 = 오닐 원래 숫자(C 25%·A 4년 연속 증가 + 3년 연 25%·N 85%·S 1.0·L 80·M 200일선) + 1/max(n,10) + 손절 −8%
(1) 강건성: 비용 2배, 손절 6·7·10·15%, 기간 앞/뒤 절반, 2025~2026 제외, 무작위 대조 200번(같은 달 같은 수 + 같은 손절)
(2) 수익 원천: 지수 + M(시장 방향만) vs 전략 → 시장 방향 몫과 종목 선택 몫, 투자한 달만 지수 대비, 요인 회귀,
    연도별 기여, 상위 5% 종목·월 제거, 많이 번 종목
(3) 미리 예측한 약한 구간: 2020-03~08 급반등, 2018~2019 박스권, 2022 하락
(4) 차트 7개
"""
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cs_lib as L  # noqa: E402
import cs_lib2 as L2  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
E = L.E
t0 = time.time()
OUT, ROWS, FROWS = [], [], []
RET, EXTRA = {}, {}


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def add(tag, key, m):
    m = dict(m)
    m["실험"] = tag
    m["구분"] = key
    ROWS.append(m)
    p(f"  {key:10s} {tag:24s} " + L.fmt(m) + (f" | 손절 {m['손절 비율']:.0%}" if "손절 비율" in m else ""))


def cagr(r):
    r = r.dropna()
    return (1 + r).prod() ** (252 / len(r)) - 1 if len(r) else np.nan


def stock_month(c, W, stop=0.08):
    """종목·월 단위 수익(손절 반영, 비용 전) → DataFrame(t, code, w, r)"""
    idx = c["r"].index
    pos = {d: i for i, d in enumerate(idx)}
    rb = sorted(W)
    rows = []
    for k, t in enumerate(rb):
        w = W[t]
        if len(w) == 0:
            continue
        tn = rb[k + 1] if k + 1 < len(rb) else c["end"]
        sub = c["r"].iloc[pos[t] + 1:pos[tn] + 1][w.index].values
        path = np.cumprod(1 + sub, axis=0)
        hit = path <= 1 - stop
        for j, code in enumerate(w.index):
            if hit[:, j].any():
                rr = path[hit[:, j].argmax(), j] - 1
            else:
                rr = path[-1, j] - 1
            rows.append((t, code, float(w[code]), float(rr)))
    return pd.DataFrame(rows, columns=["t", "code", "w", "r"])


L.touch_queue("보완3 시작")
MK = {"KR": L.ctx("KR"), "US": L.ctx("US"), "KRALL": L.ctx("KRALL")}
FAC = {"KR": L2.kr_factors(MK["KR"]), "KRALL": L2.kr_factors(MK["KRALL"]), "US": L2.us_factors()}
NAMES = pd.read_csv(L.D.CACHE / "larry" / "listing_info_v4.csv", dtype=str).drop_duplicates("code").set_index("code")["name"]
FULL = ("C", "A", "N", "S", "L", "M")
LONG = ("A", "N", "S", "L", "M")
cases = [("KR_LONG", "KR", LONG), ("KR", "KR", FULL), ("KRALL_LONG", "KRALL", LONG), ("KRALL", "KRALL", FULL), ("US", "US", FULL)]
LAB = {"KR_LONG": "한국 시총500 장기판(C 없음, 2017~)", "KR": "한국 시총500 전체판(2019~)",
       "KRALL_LONG": "한국 전 종목 장기판(2017~)", "KRALL": "한국 전 종목 전체판(2019~)", "US": "미국 상위 1,000(2011~)"}
YEARLY = {}
for key, mk, use in cases:
    c = MK[mk]
    rb = L.rebal_from(c, key)
    p(f"\n[{key}] {LAB[key]} {rb[0].date()}~{c['end'].date()}")
    cond, rsp, U = L.conditions(c, rb, {"use": FULL if "C" in use else LONG})
    W0, npass = L.select(c, rb, {"use": use}, cond, rsp, U)
    bt_ns, m_ns = L.run(c, W0, name="기본(손절 없음)")
    add("기본(손절 없음)", key, m_ns)
    bt, m = L2.run_stop(c, W0, stop=0.08, name="최종")
    add("최종(손절 8%)", key, m)
    r = bt["ret"]
    RET[(key, "최종")] = r
    RET[(key, "손절 없음")] = bt_ns["ret"]
    bi = c["bench"].reindex(r.index).fillna(0.0)
    rf = c["rf_d"].reindex(r.index).fillna(0.0)
    # 지수 + M
    mk_on = cond["M"].reindex(rb)
    flag = pd.Series(np.nan, index=r.index)
    ends = rb[1:] + [c["end"]]
    for a, b_ in zip(rb, ends):
        flag[(flag.index > a) & (flag.index <= b_)] = float(mk_on.loc[a])
    im = bi * flag + rf * (1 - flag)
    RET[(key, "지수")] = bi
    RET[(key, "지수+M")] = im
    bew, mew = L.run(c, L.ew_universe(c, rb), name="동일가중")
    RET[(key, "동일가중")] = bew["ret"]
    mi = E.metrics(bi, c["rf_d"], c["bench"], name="지수")
    mim = E.metrics(im, c["rf_d"], c["bench"], name="지수+M")
    add(c["bench_name"], key, mi)
    add(c["bench_name"] + " + M(200일선 현금)", key, mim)
    add("유니버스 동일가중", key, mew)
    # (1) 강건성
    _, mm = L2.run_stop(c, W0, stop=0.08, cost=c["cost"] * 2)
    add("최종 비용 2배", key, mm)
    for st in (0.06, 0.07, 0.10, 0.15):
        _, mm = L2.run_stop(c, W0, stop=st)
        add(f"손절 {st:.0%}", key, mm)
    mid = r.index[len(r) // 2]
    for tag, rr in [("앞 절반", r[r.index <= mid]), ("뒤 절반", r[r.index > mid]), ("2024년까지(2025~ 제외)", r[r.index <= "2024-12-31"])]:
        mm = E.metrics(rr, c["rf_d"], c["bench"], name=tag)
        mm["지수 CAGR"] = cagr(bi.reindex(rr.index))
        add(f"{tag}", key, mm)
        p(f"      (같은 기간 지수 {mm['지수 CAGR']:.1%})")
    rng = np.random.default_rng(214)
    cg = []
    for it in range(200):
        Wr = {}
        for t in rb:
            n = len(W0[t])
            u = list(U[t])
            Wr[t] = pd.Series(W0[t].values, index=rng.choice(u, n, replace=False)) if n else pd.Series(dtype=float)
        btr = L2.backtest_stop(c["r"], c["rf_d"], Wr, cost=c["cost"], end=c["end"], stop=0.08)
        cg.append(cagr(btr["ret"]))
    cg = np.array(cg)
    pct = (cg < m["연수익(CAGR)"]).mean()
    p(f"  무작위 대조 200번(같은 달·같은 수·같은 비중·같은 손절): CAGR 중앙 {np.median(cg):.1%} (5~95% {np.quantile(cg, .05):.1%}~{np.quantile(cg, .95):.1%}) → 최종 {m['연수익(CAGR)']:.1%} 백분위 {pct:.1%}")
    EXTRA[(key, "무작위")] = dict(med=float(np.median(cg)), q05=float(np.quantile(cg, .05)), q95=float(np.quantile(cg, .95)), pct=float(pct))
    # (2) 수익 원천
    pm, bm, im_m = E.to_month(r), E.to_month(bi), E.to_month(im)
    onm = E.to_month(flag.fillna(0)) != 0
    inv = pm[onm.reindex(pm.index).fillna(False)]
    dif = inv - bm.reindex(inv.index)
    mu, tt = E.nw_t(dif)
    p(f"  시장 방향 몫: 지수 {cagr(bi):.1%} → 지수+M {cagr(im):.1%} (MDD {mi['최대낙폭']:.1%} → {mim['최대낙폭']:.1%}) / 전략 {cagr(r):.1%}")
    p(f"  종목 선택 몫: 투자한 달({len(inv)}개월) 전략 − 지수 월평균 {dif.mean():+.2%} (NW t {tt:.2f}), 이긴 달 {(dif > 0).mean():.0%}")
    EXTRA[(key, "선택")] = dict(n=len(inv), mean=float(dif.mean()), t=float(tt), win=float((dif > 0).mean()))
    f, cols = (FAC["US"], L2.US_COLS) if mk == "US" else (FAC[mk], L2.KR_COLS)
    for tag, rr in [("최종", r), ("손절 없음", bt_ns["ret"]), ("지수+M", im)]:
        row = L2.freg(rr, f, cols)
        row.update({"구분": key, "대상": tag})
        FROWS.append(row)
        p(f"  요인 {tag}: " + L2.fstr(row, cols))
    SM = stock_month(c, W0)
    SM["contrib"] = SM["w"] * SM["r"]
    q95 = SM["contrib"].quantile(0.95)
    # 상위 5% 종목·월 제거(그 자리 수익 0) → 월 수익(비용 전) 다시
    def month_ret(df):
        g = df.groupby("t").apply(lambda x: (x["w"] * x["r"]).sum())
        return g.reindex(rb).fillna(0.0)
    full_m = month_ret(SM)
    cut = SM.copy()
    cut.loc[cut["contrib"] > q95, "r"] = 0.0
    cut_m = month_ret(cut)
    yrs = len(rb) / 12
    cg_full = (1 + full_m).prod() ** (1 / yrs) - 1
    cg_cut = (1 + cut_m).prod() ** (1 / yrs) - 1
    p(f"  상위 5% 종목·월({int((SM['contrib'] > q95).sum())}개, 기여 > {q95:.2%}) 제거: 비용 전 월 합산 CAGR {cg_full:.1%} → {cg_cut:.1%} (현금 이자 제외)")
    EXTRA[(key, "상위5%")] = dict(n=int((SM["contrib"] > q95).sum()), full=float(cg_full), cut=float(cg_cut), nobs=len(SM))
    top = SM.groupby("code")["contrib"].sum().sort_values(ascending=False)
    nm = (lambda x: f"{NAMES.get(x, x)}({x})") if mk != "US" else (lambda x: x)
    p("  많이 번 종목 10(기여 합): " + ", ".join(f"{nm(k)} {v:+.1%}" for k, v in top.head(10).items()))
    p("  많이 잃은 종목 5: " + ", ".join(f"{nm(k)} {v:+.1%}" for k, v in top.tail(5).items()))
    p(f"  종목·월 {len(SM)}개, 손절 걸린 비율 {(SM['r'] <= -0.08 + 1e-12).mean():.1%}, 종목·월 승률 {(SM['r'] > 0).mean():.1%}, "
      f"평균 {SM['r'].mean():+.2%}, 이긴 것 평균 {SM.loc[SM['r'] > 0, 'r'].mean():+.2%}, 진 것 평균 {SM.loc[SM['r'] <= 0, 'r'].mean():+.2%}")
    SM.to_csv(L.RES / f"3_stock_month_{key}.csv", index=False, encoding="utf-8-sig")
    # (3) 약한 구간
    for nm_, a, b_ in [("2020-03~08 급반등", "2020-03-01", "2020-08-31"), ("2018~2019 박스권", "2018-01-01", "2019-12-31"),
                       ("2022 하락", "2022-01-01", "2022-12-31"), ("2025~2026 대형주 급등", "2025-01-01", "2026-12-31")]:
        rr = r[(r.index >= a) & (r.index <= b_)]
        if len(rr) < 20:
            continue
        bb = bi.reindex(rr.index)
        p(f"  {nm_}: 전략 {(1 + rr).prod() - 1:+.1%} / 지수 {(1 + bb).prod() - 1:+.1%} / 지수+M {(1 + im.reindex(rr.index)).prod() - 1:+.1%}")
    Y = E.yearly({"최종": r, "손절 없음": bt_ns["ret"], c["bench_name"]: bi, "지수+M": im, "동일가중": bew["ret"]})
    YEARLY[key] = Y
    Y.to_csv(L.RES / f"3_yearly_{key}.csv", encoding="utf-8-sig")
    p("  연도별: " + " / ".join(f"{y} {Y.loc[y, '최종']:+.0%}({Y.loc[y, c['bench_name']]:+.0%})" for y in Y.index))
    EXTRA[(key, "보유")] = bt["n"]
    EXTRA[(key, "npass")] = npass
    L.touch_queue(f"보완3 {key} 끝")
    pd.DataFrame(ROWS).to_csv(L.RES / "3_rev3_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(FROWS).to_csv(L.RES / "3_rev3_factor.csv", index=False, encoding="utf-8-sig")

pd.to_pickle({"RET": RET, "EXTRA": EXTRA}, L.WORK / "ret3.pkl")
pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in RET.items()}).to_csv(L.RES / "3_daily_returns.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- 차트
p("\n[차트]")
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, key in zip(axs, ["KR_LONG", "KRALL_LONG", "US"]):
    for tag, col, lw in [("최종", "#c0392b", 2.0), ("손절 없음", "#e67e22", 1.2), ("지수", "#34495e", 1.4), ("지수+M", "#7f8c8d", 1.0), ("동일가중", "#95a5a6", 1.0)]:
        s = RET[(key, tag)]
        lab = {"최종": "CAN SLIM 최종(손절 8%)", "손절 없음": "CAN SLIM 손절 없음", "지수": "코스피" if key != "US" else "SPY",
               "지수+M": "지수 + 200일선 현금", "동일가중": "유니버스 동일가중"}[tag]
        ax.plot((1 + s).cumprod(), color=col, lw=lw, label=lab, ls="--" if tag == "지수+M" else "-")
    ax.set_yscale("log")
    ax.set_title(LAB[key], fontsize=10)
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(L.CH / "1_cum_final.png", dpi=130)
plt.close(fig)

S1 = pd.read_csv(L.RES / "1_rev1_summary.csv")
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
order = ["1/n 다 투자", "−C", "−A", "−N", "−S", "−L", "−M", "가격만 N·L·M", "재무만 C·A·M", "L·M", "L만(상대강도 상위20)"]
for ax, key in zip(axs, ["KR_LONG", "KRALL_LONG", "US"]):
    d = S1[S1["구분"] == key].set_index("실험")["연수익(CAGR)"].reindex(order).dropna()
    cols = ["#c0392b" if i == 0 else ("#2980b9" if v > 0 else "#7f8c8d") for i, v in enumerate(d.values)]
    ax.barh(range(len(d)), d.values * 100, color=cols)
    ax.set_yticks(range(len(d)), [x.replace("1/n 다 투자", "전부(1/n)") for x in d.index], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(LAB[key] + " — 조건 빼기(CAGR %)", fontsize=9)
    ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(L.CH / "2_ablation.png", dpi=130)
plt.close(fig)

S2 = pd.read_csv(L.RES / "2_rev2_summary.csv")
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
for ax, key in zip(axs, ["KR_LONG", "US"]):
    d = S2[S2["구분"] == key].set_index("실험")
    d = d[~d.index.str.contains("점수|A통과|1/max\\(n,5\\)")]
    ax.barh(range(len(d)), d["샤프"].values, color=["#c0392b" if "기본" in i else "#2980b9" for i in d.index])
    ax.set_yticks(range(len(d)), d.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_title(LAB[key] + " — 주변값 샤프(비용 뒤)", fontsize=9)
    ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(L.CH / "3_neighbors.png", dpi=130)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
for ax, key in zip(axs, ["KR_LONG", "US"]):
    Y = YEARLY[key]
    bn = "코스피" if key != "US" else "SPY"
    x = np.arange(len(Y))
    ax.bar(x - 0.2, Y["최종"] * 100, 0.4, color="#c0392b", label="CAN SLIM 최종")
    ax.bar(x + 0.2, Y[bn] * 100, 0.4, color="#34495e", label=bn)
    ax.set_xticks(x, Y.index, fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(LAB[key] + " 연도별 수익(%)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(L.CH / "4_yearly.png", dpi=130)
plt.close(fig)

FR = pd.DataFrame(FROWS)
fig, axs = plt.subplots(1, 2, figsize=(14, 4))
for ax, (keys, cols) in zip(axs, [(["KR_LONG", "KR", "KRALL_LONG", "KRALL"], L2.KR_COLS), (["US"], L2.US_COLS)]):
    wv = 0.8 / len(keys)
    for i, key in enumerate(keys):
        rr = FR[(FR["구분"] == key) & (FR["대상"] == "최종")].iloc[0]
        ax.bar(np.arange(len(cols)) + (i - (len(keys) - 1) / 2) * wv, [rr[c_] for c_ in cols], wv, label=f"{LAB[key]} 알파 {rr['알파(연)']:+.1%}(t {rr['알파t']:.1f})")
    nmap = {"Mkt-RF": "시장", "SMB": "규모", "HML": "가치", "RMW": "수익성", "CMA": "투자", "MOM": "모멘텀"}
    ax.set_xticks(range(len(cols)), [nmap[c_] for c_ in cols])
    ax.axhline(0, color="k", lw=0.8)
    ax.legend(fontsize=7)
    ax.set_title("최종 전략 요인 노출(일간 회귀 계수)", fontsize=9)
    ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(L.CH / "5_factor.png", dpi=130)
plt.close(fig)

fig, axs = plt.subplots(2, 1, figsize=(13, 6), sharex=False)
for ax, key in zip(axs, ["KR_LONG", "US"]):
    n = EXTRA[(key, "보유")]
    npass = EXTRA[(key, "npass")]
    ax.bar(n.index, n.values, width=20, color="#c0392b", label="보유 종목 수(지수 200일선 아래면 0)")
    ax.plot(npass.index, npass.values, color="#2980b9", lw=1, label="조건 전부 통과 종목 수")
    ax.set_title(LAB[key], fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(L.CH / "6_holdings.png", dpi=130)
plt.close(fig)

S3 = pd.DataFrame(ROWS)
fig, ax = plt.subplots(figsize=(8, 4))
for key, col in [("KR_LONG", "#c0392b"), ("KR", "#e67e22"), ("KRALL_LONG", "#8e44ad"), ("KRALL", "#2980b9"), ("US", "#34495e")]:
    d = S3[S3["구분"] == key].set_index("실험")
    xs = [0.06, 0.07, 0.08, 0.10, 0.15, 1.0]
    ys = [d.loc["손절 6%", "샤프"], d.loc["손절 7%", "샤프"], d.loc["최종(손절 8%)", "샤프"], d.loc["손절 10%", "샤프"],
          d.loc["손절 15%", "샤프"], d.loc["기본(손절 없음)", "샤프"]]
    ax.plot(range(len(xs)), ys, "o-", color=col, label=LAB[key])
ax.set_xticks(range(6), ["6%", "7%", "8%", "10%", "15%", "없음"])
ax.set_xlabel("손절 폭")
ax.set_ylabel("샤프(비용 뒤)")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
ax.set_title("손절 폭에 따른 샤프", fontsize=9)
fig.tight_layout()
fig.savefig(L.CH / "7_stop_grid.png", dpi=130)
plt.close(fig)
p("차트 7개: charts/1_cum_final.png, 2_ablation.png, 3_neighbors.png, 4_yearly.png, 5_factor.png, 6_holdings.png, 7_stop_grid.png")
p(f"\n소요 {time.time() - t0:.0f}s")
(L.RES / "3_rev3_console.txt").write_text("\n".join(OUT), encoding="utf-8")
L.touch_queue("보완3·차트까지")
L.log("보완 3·최종·차트 완료 → results/3_rev3_console.txt, 3_rev3_summary.csv, 3_rev3_factor.csv, charts/1~7")
