# -*- coding: utf-8 -*-
"""보완 3 + 최종
최종 설정 = 처음 가설 그대로(3년 연속 매출·영업이익 증가 + 60일 변동성 하위 50%, 월말 동일가중).
보완 1·2에서 어떤 변형도 한국 알파 t 0.8을 넘지 못해, 숫자를 보고 고른 변형 대신 가설 규칙을 최종으로 두고 끝까지 검증한다.
(1) 주변값 격자: 연속 햇수 N 2·3·4 × 저변동 기준 30·50·70% (샤프·CAGR)
(2) 강건성: 비용 2배, 앞/뒤 절반, 2024년까지, 무작위 대조 200번(저변동 하위 50% 안, 같은 달 같은 수, 비용 0 — 회전율 차이 제거)
(3) 한국 대형주(시총 상위 200)만, 한국 전 종목
(4) 롱숏 세기: 성장3(+저변동) − 역성장(최근 회계연도 매출·영업이익 둘 다 감소, +저변동) 월 수익 차이(비용 0) NW t
(5) 사후 확인(미래정보, 해석 전용 — 매매 규칙 아님): 5월 말 성장3 종목을 '다음 회계연도에도 매출·영업이익 둘 다 증가했는가'로
    나눠 12개월 수익 비교 → 주가가 성장 지속 자체에는 반응하는지(가격이 맞히기 어려운 부분만 보상하는지)
(6) 수익 원천: 요인 회귀(한국 시장·규모·가치·모멘텀 / 미국 FF5+모멘텀), 연도별 기여, 상위 5% 종목·월 제거, 많이 번 종목
(7) 미리 예측한 약한 구간: 2016·2022 가치 강세(2016은 기간 밖), 2020-04~12 급반등, 2025~2026 대형 반도체·조선 주도
(8) 차트 7개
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
import sg_lib as S  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
L, L2, E = S.L, S.L2, S.E
t0 = time.time()
OUT, ROWS, FROWS = [], [], []
RET, EXTRA, YEARLY = {}, {}, {}


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def add(tag, key, m, npk=None):
    m = dict(m)
    m.update(실험=tag, 구분=key)
    if npk is not None:
        m["평균 종목 수"] = float(npk.mean())
    ROWS.append(m)
    p(f"  {key:6s} {tag:34s} " + L.fmt(m) + (f" | 종목 {npk.mean():.0f}" if npk is not None else ""))


def cagr(r):
    r = r.dropna()
    return (1 + r).prod() ** (252 / len(r)) - 1 if len(r) else np.nan


def stock_month(c, W):
    """종목·월 단위 수익(비용 전) → DataFrame(t, code, w, r)"""
    idx = c["r"].index
    pos = {d: i for i, d in enumerate(idx)}
    rb = sorted(W)
    rows = []
    for k, t in enumerate(rb):
        w = W[t]
        if len(w) == 0:
            continue
        tn = rb[k + 1] if k + 1 < len(rb) else c["end"]
        sub = c["r"].iloc[pos[t] + 1:pos[tn] + 1][w.index].fillna(0.0).values
        tot = np.prod(1 + sub, axis=0) - 1
        for j, code in enumerate(w.index):
            rows.append((t, code, float(w[code]), float(tot[j])))
    return pd.DataFrame(rows, columns=["t", "code", "w", "r"])


def hold_ret(c, t, tn, names):
    """t 다음 날 ~ tn 까지 종목별 누적 수익(상장폐지 뒤는 0)"""
    idx = c["r"].index
    a, b = idx.searchsorted(t, side="right"), idx.searchsorted(tn, side="right")
    sub = c["r"].iloc[a:b].reindex(columns=names).fillna(0.0)
    return (1 + sub).prod() - 1


def next_fy_status(A, mkt, code_list, t, t_next):
    """t(5월 말)에 쓸 수 있던 최근 회계연도 다음 해가 t_next 전까지 나왔는지, 나왔다면 매출·영업이익 둘 다 늘었는지.
    반환 Series: 1 = 둘 다 증가, 0 = 하나라도 감소·적자, NaN = 다음 해 자료 없음"""
    out = {}
    sub = A[A["code"].isin(code_list)].dropna(subset=["sales", "op"])
    for code, g in sub.groupby("code"):
        g = g.sort_values("pend")
        cur = g[g["avail"] <= t]
        if cur.empty:
            continue
        last = cur.iloc[-1]
        nx = g[(g["pend"] > last["pend"] + pd.Timedelta(days=340)) & (g["pend"] <= last["pend"] + pd.Timedelta(days=390))
               & (g["avail"] <= t_next)]
        if nx.empty:
            out[code] = np.nan
            continue
        n = nx.iloc[0]
        out[code] = float((n["sales"] > last["sales"]) and (n["op"] > last["op"]) and (n["op"] > 0))
    return pd.Series(out, dtype=float)


S.touch_queue("보완3 시작")
MK = {"KR": L.ctx("KR"), "US": L.ctx("US"), "KRALL": L.ctx("KRALL")}
FAC = {"KR": L2.kr_factors(MK["KR"]), "KRALL": L2.kr_factors(MK["KRALL"]), "US": L2.us_factors()}
NAMES = pd.read_csv(L.D.CACHE / "larry" / "listing_info_v4.csv", dtype=str).drop_duplicates("code").set_index("code")["name"]
ANN = {"KR": S.kr_annual(), "KRALL": S.kr_annual(), "US": S.us_annual()}
LAB = {"KR": "한국 시총 상위 500(2017-04~)", "KRALL": "한국 전 종목(2017-04~)", "US": "미국 상위 1,000(2012~, 생존편향)"}
GRID = {}

for key in ("KR", "US", "KRALL"):
    c = MK[key]
    rb = [t for t in c["rebal"] if t >= pd.Timestamp(S.START[key])]
    G = {k: v.reindex(rb) for k, v in S.fund(c, key).items()}
    lp = S.lowvol_pct(c, rb)
    low = lp <= 0.5
    g3 = (G["s_run"] >= 3) & (G["o_run"] >= 3)
    p(f"\n[{key}] {LAB[key]} {rb[0].date()}~{c['end'].date()}")
    W0, n0 = S.pick(c, rb, g3 & low)
    bt, m = L.run(c, W0)
    add("최종(성장3 + 저변동 50%)", key, m, n0)
    r = bt["ret"]
    RET[(key, "최종")] = r
    bi = c["bench"].reindex(r.index).fillna(0.0)
    RET[(key, "지수")] = bi
    bew, mew = L.run(c, L.ew_universe(c, rb))
    RET[(key, "동일가중")] = bew["ret"]
    Wl, nl = S.pick(c, rb, low)
    btl, ml = L.run(c, Wl)
    RET[(key, "저변동만")] = btl["ret"]
    Wg, ng = S.pick(c, rb, g3)
    btg, mg = L.run(c, Wg)
    RET[(key, "성장3만")] = btg["ret"]
    add(c["bench_name"], key, E.metrics(bi, c["rf_d"], c["bench"]))
    add("유니버스 동일가중", key, mew)
    add("저변동만(대조)", key, ml, nl)
    add("성장3만", key, mg, ng)
    EXTRA[(key, "보유")] = bt["n"]
    EXTRA[(key, "npass")] = n0
    EXTRA[(key, "npass_g3")] = ng

    # (1) 주변값 격자
    grid = {}
    for N in (2, 3, 4):
        gN = (G["s_run"] >= N) & (G["o_run"] >= N)
        for q in (0.3, 0.5, 0.7):
            W, npk = S.pick(c, rb, gN & (lp <= q))
            _, mm = L.run(c, W)
            grid[(N, q)] = (mm["샤프"], mm["연수익(CAGR)"], mm["알파 t"], float(npk.mean()))
    GRID[key] = grid
    p("  주변값 격자(샤프 / CAGR / 알파 t / 종목 수): " + " · ".join(
        f"N{N}-{int(q * 100)}% {v[0]:.2f}/{v[1]:.1%}/{v[2]:.2f}/{v[3]:.0f}" for (N, q), v in grid.items()))
    for (N, q), v in grid.items():
        ROWS.append({"구분": key, "실험": f"격자 N{N} 저변동{int(q * 100)}%", "샤프": v[0], "연수익(CAGR)": v[1], "알파 t": v[2], "평균 종목 수": v[3]})

    # (2) 강건성
    _, mm = L.run(c, W0, cost=c["cost"] * 2)
    add("최종 비용 2배", key, mm)
    mid = r.index[len(r) // 2]
    for tag, rr in [("앞 절반", r[r.index <= mid]), ("뒤 절반", r[r.index > mid]), ("2024년까지(2025~ 제외)", r[r.index <= "2024-12-31"])]:
        mm = E.metrics(rr, c["rf_d"], c["bench"], name=tag)
        bb = bi.reindex(rr.index)
        ew = bew["ret"].reindex(rr.index)
        lv = btl["ret"].reindex(rr.index)
        add(tag, key, mm)
        p(f"      (같은 기간 {c['bench_name']} {cagr(bb):.1%} / 동일가중 {cagr(ew):.1%} / 저변동만 {cagr(lv):.1%})")
    rng = np.random.default_rng(1503)
    _, m0c = L.run(c, W0, cost=0.0)
    cg = []
    for it in range(200):
        Wr = {}
        for t in rb:
            n = len(W0[t])
            pool = [x for x in c["uni"][t] if bool(low.loc[t].get(x, False))]
            Wr[t] = pd.Series(1.0 / n, index=rng.choice(pool, min(n, len(pool)), replace=False)) if n else pd.Series(dtype=float)
        cg.append(cagr(E.backtest(c["r"], c["rf_d"], Wr, cost=0.0, end=c["end"])["ret"]))
    cg = np.array(cg)
    pct = (cg < m0c["연수익(CAGR)"]).mean()
    p(f"  무작위 대조 200번(저변동 하위 50% 안·같은 달 같은 수·비용 0): 중앙 {np.median(cg):.1%} (5~95% {np.quantile(cg, .05):.1%}~{np.quantile(cg, .95):.1%}) → 최종 비용0 {m0c['연수익(CAGR)']:.1%} 백분위 {pct:.1%}")
    EXTRA[(key, "무작위")] = dict(med=float(np.median(cg)), q05=float(np.quantile(cg, .05)), q95=float(np.quantile(cg, .95)), pct=float(pct),
                                me=float(m0c["연수익(CAGR)"]))
    ROWS.append({"구분": key, "실험": "무작위 200 비용0", "연수익(CAGR)": float(np.median(cg)), "5%": float(np.quantile(cg, .05)),
                 "95%": float(np.quantile(cg, .95)), "백분위": float(pct)})
    S.touch_queue(f"보완3 {key} 강건성 끝")

    # (3) 한국 대형주
    if key == "KR":
        big = pd.DataFrame(False, index=pd.DatetimeIndex(rb), columns=c["c"].columns)
        for t in rb:
            u = list(c["uni"][t])
            sz = c["size"].loc[t].reindex(u) if t in c["size"].index else pd.Series(np.nan, index=u)
            big.loc[t, sz.nlargest(200).index] = True
        for tag, mask in [("대형 200: 성장3 + 저변동", g3 & low & big), ("대형 200: 저변동만", low & big),
                          ("대형 200: 성장3만", g3 & big), ("대형 200: 동일가중", big)]:
            W, npk = S.pick(c, rb, mask)
            _, mm = L.run(c, W)
            add(tag, key, mm, npk)

    # (4) 롱숏 세기
    dec = (G["s_run"] == 0) & (G["o_run"] == 0)
    # 역성장: 최근 회계연도에 매출·영업이익 둘 다 감소(s_g1<0, o_g1<0)
    dec = dec & (G["s_g1"] < 0) & (G["o_g1"] < 0)
    for tag, lm, sm in [("성장3 − 역성장(둘 다 감소)", g3, dec), ("성장3+저변동 − 역성장+저변동", g3 & low, dec & low)]:
        Wa, na = S.pick(c, rb, lm)
        Wb, nb = S.pick(c, rb, sm)
        ra = E.backtest(c["r"], c["rf_d"], Wa, cost=0.0, end=c["end"])["ret"]
        rbb = E.backtest(c["r"], c["rf_d"], Wb, cost=0.0, end=c["end"])["ret"]
        dm = E.to_month(ra) - E.to_month(rbb)
        mu, tt = E.nw_t(dm.dropna())
        p(f"  롱숏 {tag}: 월 차이 평균 {mu:+.2%}(연 {mu * 12:+.1%}, NW t {tt:.2f}), 이긴 달 {(dm > 0).mean():.0%}, 롱 {cagr(ra):.1%} / 숏쪽 {cagr(rbb):.1%}, 종목 {na.mean():.0f}/{nb.mean():.0f}")
        ROWS.append({"구분": key, "실험": "롱숏 " + tag, "평균": mu, "t": tt, "롱 CAGR": cagr(ra), "숏 CAGR": cagr(rbb)})
        EXTRA[(key, "롱숏 " + tag)] = dict(mu=float(mu), t=float(tt))

    # (5) 사후 확인: 성장 지속 여부별 12개월 수익(미래정보 — 해석 전용)
    mays = [t for t in rb if t.month == 5]
    rows5 = []
    for i, t in enumerate(mays):
        tn = mays[i + 1] if i + 1 < len(mays) else None
        if tn is None:
            continue
        u = list(c["uni"][t])
        names = [x for x in u if bool(g3.loc[t].get(x, False))]
        if not names:
            continue
        st = next_fy_status(ANN[key], key, names, t, tn + pd.Timedelta(days=5))
        hr = hold_ret(c, t, tn, names)
        hu = hold_ret(c, t, tn, u)
        cont = [x for x in names if st.get(x, np.nan) == 1.0]
        brk = [x for x in names if st.get(x, np.nan) == 0.0]
        na_ = [x for x in names if np.isnan(st.get(x, np.nan))]
        rows5.append(dict(연도=t.year, 성장3수=len(names), 지속수=len(cont), 끊김수=len(brk), 자료없음수=len(na_),
                          지속=float(hr[cont].mean()) if cont else np.nan, 끊김=float(hr[brk].mean()) if brk else np.nan,
                          자료없음=float(hr[na_].mean()) if na_ else np.nan, 성장3전체=float(hr.mean()), 유니버스=float(hu.mean())))
    D5 = pd.DataFrame(rows5)
    D5.to_csv(S.RES / f"3_foresight_{key}.csv", index=False, encoding="utf-8-sig")
    if len(D5):
        dd = (D5["지속"] - D5["끊김"]).dropna()
        p(f"  사후 확인(5월 말 성장3, 12개월 보유, 비용 전): 지속 비율 {D5['지속수'].sum() / max(D5['지속수'].sum() + D5['끊김수'].sum(), 1):.1%}, "
          f"지속 평균 {D5['지속'].mean():+.1%} / 끊김 {D5['끊김'].mean():+.1%} / 자료 없음 {D5['자료없음'].mean():+.1%} / 성장3 전체 {D5['성장3전체'].mean():+.1%} / 유니버스 {D5['유니버스'].mean():+.1%}, "
          f"지속−끊김 해마다 평균 {dd.mean():+.1%}(이긴 해 {(dd > 0).sum()}/{len(dd)})")
        p("    해마다: " + " / ".join(f"{int(rw['연도'])} 지속 {rw['지속']:+.0%}({int(rw['지속수'])}) 끊김 {rw['끊김']:+.0%}({int(rw['끊김수'])}) 유니버스 {rw['유니버스']:+.0%}"
                                   for _, rw in D5.iterrows()))
        EXTRA[(key, "사후")] = D5

    # (6) 수익 원천
    f, cols = (FAC["US"], L2.US_COLS) if key == "US" else (FAC[key], L2.KR_COLS)
    for tag, rr in [("최종", r), ("저변동만", btl["ret"]), ("성장3만", btg["ret"])]:
        row = L2.freg(rr, f, cols)
        row.update({"구분": key, "대상": tag})
        FROWS.append(row)
        p(f"  요인 {tag}: " + L2.fstr(row, cols))
    SM = stock_month(c, W0)
    SM["contrib"] = SM["w"] * SM["r"]
    q95 = SM["contrib"].quantile(0.95)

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
    p(f"  상위 5% 종목·월({int((SM['contrib'] > q95).sum())}개, 기여 > {q95:.2%}) 제거: 비용 전 월 합산 CAGR {cg_full:.1%} → {cg_cut:.1%}")
    EXTRA[(key, "상위5%")] = dict(n=int((SM["contrib"] > q95).sum()), full=float(cg_full), cut=float(cg_cut), nobs=len(SM))
    top = SM.groupby("code")["contrib"].sum().sort_values(ascending=False)
    nm = (lambda x: f"{NAMES.get(x, x)}({x})") if key != "US" else (lambda x: x)
    p("  많이 번 종목 10(기여 합): " + ", ".join(f"{nm(k)} {v:+.1%}" for k, v in top.head(10).items()))
    p("  많이 잃은 종목 5: " + ", ".join(f"{nm(k)} {v:+.1%}" for k, v in top.tail(5).items()))
    p(f"  종목·월 {len(SM)}개, 승률 {(SM['r'] > 0).mean():.1%}, 평균 {SM['r'].mean():+.2%}, 이긴 것 평균 {SM.loc[SM['r'] > 0, 'r'].mean():+.2%}, 진 것 평균 {SM.loc[SM['r'] <= 0, 'r'].mean():+.2%}, "
      f"종목 수 {SM['code'].nunique()}")
    SM.to_csv(S.RES / f"3_stock_month_{key}.csv", index=False, encoding="utf-8-sig")

    # (7) 약한 구간
    for nm_, a, b_ in [("2020-04~12 급반등", "2020-04-01", "2020-12-31"), ("2022 하락·가치 강세", "2022-01-01", "2022-12-31"),
                       ("2018 하락", "2018-01-01", "2018-12-31"), ("2025~2026 대형주 급등", "2025-01-01", "2026-12-31")]:
        rr = r[(r.index >= a) & (r.index <= b_)]
        if len(rr) < 20:
            continue
        bb = bi.reindex(rr.index)
        ew = bew["ret"].reindex(rr.index)
        lv = btl["ret"].reindex(rr.index)
        p(f"  {nm_}: 전략 {(1 + rr).prod() - 1:+.1%} / {c['bench_name']} {(1 + bb).prod() - 1:+.1%} / 동일가중 {(1 + ew).prod() - 1:+.1%} / 저변동만 {(1 + lv).prod() - 1:+.1%}")
    Y = E.yearly({"최종": r, "저변동만": btl["ret"], "성장3만": btg["ret"], c["bench_name"]: bi, "동일가중": bew["ret"]})
    YEARLY[key] = Y
    Y.to_csv(S.RES / f"3_yearly_{key}.csv", encoding="utf-8-sig")
    p("  연도별(최종/지수/저변동만): " + " / ".join(f"{y} {Y.loc[y, '최종']:+.0%}({Y.loc[y, c['bench_name']]:+.0%}, {Y.loc[y, '저변동만']:+.0%})" for y in Y.index))
    S.touch_queue(f"보완3 {key} 끝")
    pd.DataFrame(ROWS).to_csv(S.RES / "3_rev3_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(FROWS).to_csv(S.RES / "3_rev3_factor.csv", index=False, encoding="utf-8-sig")

pd.to_pickle({"RET": RET, "EXTRA": EXTRA, "GRID": GRID}, S.WORK / "ret3.pkl")
pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in RET.items()}).to_csv(S.RES / "3_daily_returns.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- 차트
p("\n[차트]")
KEYS = ["KR", "KRALL", "US"]
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, key in zip(axs, KEYS):
    bn = MK[key]["bench_name"]
    for tag, col, lw in [("최종", "#c0392b", 2.0), ("저변동만", "#e67e22", 1.2), ("성장3만", "#8e44ad", 1.0), ("지수", "#34495e", 1.4),
                         ("동일가중", "#95a5a6", 1.0)]:
        s = RET[(key, tag)]
        lab = {"최종": "꾸준 성장 + 저변동(최종)", "저변동만": "저변동만", "성장3만": "꾸준 성장만", "지수": bn, "동일가중": "유니버스 동일가중"}[tag]
        ax.plot((1 + s).cumprod(), color=col, lw=lw, label=lab)
    ax.set_yscale("log")
    ax.set_title(LAB[key], fontsize=10)
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(S.CH / "1_cum_final.png", dpi=130)
plt.close(fig)

S1 = pd.read_csv(S.RES / "1_rev1_summary.csv")
order = ["기본 성장3 + 저변동", "성장3만", "저변동만(하위 50%)", "재무 있음 + 저변동(대조)","성장1 + 저변동", "성장2 + 저변동", "성장4 + 저변동", "성장5 + 저변동",
         "매출3만 + 저변동", "영업이익3만 + 저변동", "유니버스 동일가중"]
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
for ax, key in zip(axs, KEYS):
    d = S1[S1["구분"] == key].set_index("실험")["연수익(CAGR)"]
    d = d[~d.index.duplicated()]
    d = d.reindex([o for o in order if o in d.index])
    cols = ["#c0392b" if i == 0 else ("#e67e22" if "저변동만" in x or "재무 있음" in x else "#2980b9") for i, x in enumerate(d.index)]
    ax.barh(range(len(d)), d.values * 100, color=cols)
    ax.set_yticks(range(len(d)), d.index, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(LAB[key] + " — 조건 나누기(비용 뒤 CAGR %)", fontsize=9)
    ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(S.CH / "2_decompose.png", dpi=130)
plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for ax, key in zip(axs, KEYS):
    g = GRID[key]
    M = np.array([[g[(N, q)][0] for q in (0.3, 0.5, 0.7)] for N in (2, 3, 4)])
    im = ax.imshow(M, cmap="RdYlGn", vmin=-0.1, vmax=0.9)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(3), ["하위 30%", "하위 50%", "하위 70%"])
    ax.set_yticks(range(3), ["2년 연속", "3년 연속", "4년 연속"])
    ax.set_title(LAB[key] + " — 샤프(비용 뒤)", fontsize=9)
fig.colorbar(im, ax=axs, shrink=0.8)
fig.savefig(S.CH / "3_neighbors.png", dpi=130, bbox_inches="tight")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
for ax, key in zip(axs, ["KR", "US"]):
    Y = YEARLY[key]
    bn = MK[key]["bench_name"]
    x = np.arange(len(Y))
    ax.bar(x - 0.27, Y["최종"] * 100, 0.27, color="#c0392b", label="최종")
    ax.bar(x, Y["저변동만"] * 100, 0.27, color="#e67e22", label="저변동만")
    ax.bar(x + 0.27, Y[bn] * 100, 0.27, color="#34495e", label=bn)
    ax.set_xticks(x, Y.index, fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(LAB[key] + " 연도별 수익(%)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(S.CH / "4_yearly.png", dpi=130)
plt.close(fig)

FR = pd.DataFrame(FROWS)
fig, axs = plt.subplots(1, 2, figsize=(14, 4))
for ax, (keys, cols) in zip(axs, [(["KR", "KRALL"], L2.KR_COLS), (["US"], L2.US_COLS)]):
    wv = 0.8 / len(keys)
    for i, key in enumerate(keys):
        rr = FR[(FR["구분"] == key) & (FR["대상"] == "최종")].iloc[0]
        ax.bar(np.arange(len(cols)) + (i - (len(keys) - 1) / 2) * wv, [rr[c_] for c_ in cols], wv,
               label=f"{LAB[key]} 알파 {rr['알파(연)']:+.1%}(t {rr['알파t']:.1f})")
    nmap = {"Mkt-RF": "시장", "SMB": "규모", "HML": "가치", "RMW": "수익성", "CMA": "투자", "MOM": "모멘텀"}
    ax.set_xticks(range(len(cols)), [nmap[c_] for c_ in cols])
    ax.axhline(0, color="k", lw=0.8)
    ax.legend(fontsize=7)
    ax.set_title("최종 전략 요인 노출(일간 회귀 계수)", fontsize=9)
    ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(S.CH / "5_factor.png", dpi=130)
plt.close(fig)

# 6: 재무는 지속되는데 주가는? (지속 확률 + 사후 수익)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
for key, col in [("KR", "#c0392b"), ("US", "#34495e"), ("KRALL", "#8e44ad")]:
    P = pd.read_csv(S.RES / f"1_persistence_{key}.csv")
    axs[0].plot(P["N"], P["확률"] * 100, "o-", color=col, label=LAB[key])
axs[0].set_xlabel("과거 매출·영업이익 연속 증가 햇수(N 이상)")
axs[0].set_ylabel("다음 회계연도에도 둘 다 증가한 비율(%)")
axs[0].set_title("재무 성장의 지속성", fontsize=9)
axs[0].legend(fontsize=8)
axs[0].grid(alpha=0.3)
lab6, v_c, v_b, v_u = [], [], [], []
for key in KEYS:
    D5 = EXTRA.get((key, "사후"))
    if D5 is None or not len(D5):
        continue
    lab6.append(LAB[key].split("(")[0])
    v_c.append(D5["지속"].mean() * 100)
    v_b.append(D5["끊김"].mean() * 100)
    v_u.append(D5["유니버스"].mean() * 100)
x = np.arange(len(lab6))
axs[1].bar(x - 0.27, v_c, 0.27, color="#27ae60", label="다음 해도 성장(사후)")
axs[1].bar(x, v_b, 0.27, color="#c0392b", label="다음 해 성장 끊김(사후)")
axs[1].bar(x + 0.27, v_u, 0.27, color="#95a5a6", label="유니버스 평균")
axs[1].set_xticks(x, lab6)
axs[1].axhline(0, color="k", lw=0.8)
axs[1].set_title("3년 연속 성장 종목의 12개월 수익(5월 말 매수, 해마다 평균 %) — 미래정보 사용, 해석 전용", fontsize=9)
axs[1].legend(fontsize=8)
axs[1].grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(S.CH / "6_persistence_vs_price.png", dpi=130)
plt.close(fig)

fig, axs = plt.subplots(3, 1, figsize=(13, 8))
for ax, key in zip(axs, KEYS):
    ng = EXTRA[(key, "npass_g3")]
    n0 = EXTRA[(key, "npass")]
    ax.bar(n0.index, n0.values, width=20, color="#c0392b", label="최종 보유 종목 수(성장3 + 저변동)")
    ax.plot(ng.index, ng.values, color="#2980b9", lw=1, label="3년 연속 성장 통과 수")
    ax.set_title(LAB[key], fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(S.CH / "7_holdings.png", dpi=130)
plt.close(fig)
p("차트 7개: charts/1_cum_final.png, 2_decompose.png, 3_neighbors.png, 4_yearly.png, 5_factor.png, 6_persistence_vs_price.png, 7_holdings.png")
p(f"\n소요 {time.time() - t0:.0f}s")
(S.RES / "3_rev3_console.txt").write_text("\n".join(OUT), encoding="utf-8")
S.touch_queue("보완3·차트까지")
S.log("보완 3·최종·차트 완료 → results/3_rev3_console.txt, 3_rev3_summary.csv, 3_rev3_factor.csv, 3_foresight_*.csv, 3_yearly_*.csv, charts/1~7")
