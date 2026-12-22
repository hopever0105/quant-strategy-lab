# -*- coding: utf-8 -*-
"""0단계: 공용 코드 기준값 점검(규칙 9) + 데이터 검사 + 격자 만들기 + 미래정보 점검(d 까지 자른 자료로 격자 재계산) + 격자 예시 그림
출력: results/0_기준값점검.csv, results/0_데이터검사.csv, charts/0_격자예시_<시장>.png, work/rank_*·G_*
"""
import sys
import time

import numpy as np
import pandas as pd

import ig_lib as I

sys.stdout.reconfigure(encoding="utf-8")
C, E, CB = I.C, I.E, I.CB
L = C.L
p = I.p
t0 = time.time()
CHK, DCHK = [], []


def cagr(r):
    r = r.dropna()
    return (1 + r).prod() ** (252 / len(r)) - 1


for name in ["KR", "US"]:
    mk = C.market(name)
    p(f"=== {name}: {mk['U'].index[0].date()} ~ {mk['U'].index[-1].date()}, 종목 {mk['U'].shape[1]}, 수정주가 보정 {mk.get('n_breaks')}")
    # --- 기준값 점검(규칙 9)
    pp = L.dm_prep(mk, mk["C"].ffill())
    ew = L.ew_uni(mk, pp)["ret"]
    b = mk["bench"].reindex(ew.index).fillna(0)
    ye = (1 + ew).groupby(ew.index.year).prod() - 1
    yb = (1 + b).groupby(b.index.year).prod() - 1
    prev = 0.021 if name == "KR" else 0.104
    CHK.append({"시장": name, "점검": f"유니버스 동일가중 연수익(이전 1-4·1-8 {prev:.1%})", "이번": round(cagr(ew), 4), "기준": prev,
                "통과": abs(cagr(ew) - prev) < 0.0015})
    CHK.append({"시장": name, "점검": f"동일가중 − {mk['bench_name']} 연수익 차 평균 / 연수익 상관", "이번": round((ye - yb).mean(), 4),
                "기준": round(ye.corr(yb), 2), "통과": ye.corr(yb) > 0.7})
    R2 = pd.DataFrame({"IDX": mk["bench"]}).astype("float64")
    st = R2.index[R2.index >= mk["U"].index[0]][0]
    res = E.backtest(R2.loc[st:], mk["rf"], {st: pd.Series(1.0, index=["IDX"])}, cost=0.0)
    direct = cagr(mk["bench"].loc[st:].iloc[1:])
    CHK.append({"시장": name, "점검": f"{mk['bench_name']} 매수 후 보유 엔진 vs 직접", "이번": round(cagr(res["ret"]), 4),
                "기준": round(direct, 4), "통과": abs(cagr(res["ret"]) - direct) < 0.00005})
    c = mk["cost"]
    res2 = E.backtest(R2.loc[st:], mk["rf"], {st: pd.Series(1.0, index=["IDX"])}, cost=c)
    eng_won = ((1 + res["ret"].iloc[0]) - (1 + res2["ret"].iloc[0])) / (1 + res["ret"].iloc[0]) * 1e7
    CHK.append({"시장": name, "점검": "1,000만 원 매수 비용(원) 엔진 vs 직접", "이번": round(eng_won), "기준": round(1e7 * c),
                "통과": abs(eng_won - 1e7 * c) < 1})
    if name == "KR":
        CHK.append({"시장": name, "점검": "수정주가 보정 건수(이전 4,088)", "이번": mk["n_breaks"], "기준": 4088, "통과": mk["n_breaks"] == 4088})
    nd = C.next_day_map(mk)
    d0 = mk["U"].index[300]
    w = {nd[d0]: pd.Series(1.0, index=["IDX"])}
    rr = E.backtest(R2, mk["rf"], w, cost=0.0, end=mk["U"].index[310])["ret"]
    ok = rr.index[0] == mk["C"].index[mk["C"].index.get_loc(d0) + 2]
    CHK.append({"시장": name, "점검": "신호일 d → 첫 수익일 d+2(= d+1 종가 진입)", "이번": str(rr.index[0].date()), "기준": str(d0.date()) + " + 2거래일", "통과": bool(ok)})
    for r in CHK:
        if r["시장"] == name:
            p(f"  [기준값] {r['점검']}: {r['이번']} / {r['기준']} → {'통과' if r['통과'] else '실패'}")

    # --- 데이터 검사
    U = mk["U"]
    Rv = mk["R"].reindex(U.index).where(U)
    if name == "KR":
        lim = pd.Series(np.where(U.index < pd.Timestamp("2015-06-15"), 0.15, 0.30), index=U.index)
        DCHK.append({"시장": name, "항목": "유니버스 안 가격제한폭 초과(+0.5%p 여유)", "값": int((Rv.abs().gt(lim + 0.005, axis=0)).sum().sum())})
    else:
        DCHK.append({"시장": name, "항목": "유니버스 안 하루 ±50% 초과", "값": int((Rv.abs() > 0.5).sum().sum())})
    s = Rv.stack()
    DCHK.append({"시장": name, "항목": "종목 일간 수익 상위 5", "값": ", ".join(f"{a.date()} {bb} {v:+.0%}" for (a, bb), v in s.nlargest(5).items())})
    DCHK.append({"시장": name, "항목": "종목 일간 수익 하위 5", "값": ", ".join(f"{a.date()} {bb} {v:+.0%}" for (a, bb), v in s.nsmallest(5).items())})

    # --- 격자
    meta = pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")
    G = I.grids(mk, meta, name)
    gm = np.asarray(G[::25], dtype=np.float32)
    DCHK.append({"시장": name, "항목": "주간 표본 수 / 날짜 수 / 종목 수(1-8 과 같은 표본)", "값": f"{len(meta):,} / {meta['d'].nunique():,} / {meta['code'].nunique():,}"})
    DCHK.append({"시장": name, "항목": "지표별 결측(0.5 로 채움) 비율 %(마지막 날 / 15일 전체)",
                 "값": ", ".join(f"{k} {np.mean(gm[:, j, -1] == 0.5) * 100:.1f}/{np.mean(gm[:, j, :] == 0.5) * 100:.1f}" for j, k in enumerate(I.IND))})
    DCHK.append({"시장": name, "항목": "다음 21일 수익 분위수 1/50/99%", "값": ", ".join(f"{v:+.1%}" for v in meta["ret21"].quantile([0.01, 0.5, 0.99]))})
    DCHK.append({"시장": name, "항목": "다음 21일 수익 |값| > 200% 건수", "값": int((meta["ret21"].abs() > 2).sum())})
    DCHK.append({"시장": name, "항목": "레이블 y21 평균(중앙값 위 비율)", "값": round(float(meta["y21"].mean()), 4)})
    # 마지막 날 지표끼리 상관(평균 순위 상관) — 겹침 확인
    last = pd.DataFrame(gm[:, :, -1], columns=I.IND)
    cm = last.corr(method="spearman")
    cm.to_csv(I.OUT / f"0_지표상관_{name}.csv", encoding="utf-8-sig")
    hi = [(a, b_, cm.loc[a, b_]) for i_, a in enumerate(I.IND) for b_ in I.IND[i_ + 1:] if abs(cm.loc[a, b_]) > 0.7]
    DCHK.append({"시장": name, "항목": "마지막 날 지표 순위 상관 |ρ| > 0.7 쌍", "값": ", ".join(f"{a}-{b_} {v:+.2f}" for a, b_, v in hi)})

    # --- 미래정보 점검: 무작위 날짜 3개 — 자료를 d 까지 잘라 지표·백분위를 다시 계산해 그날 표본 격자와 비교
    rng = np.random.default_rng(0)
    ds = rng.choice(meta["d"].unique()[100:], 3, replace=False)
    mism, tot = 0, 0
    for d in ds:
        mk2 = dict(mk)
        for k_ in ("C", "H", "L", "O", "R", "AMT"):
            mk2[k_] = mk[k_].loc[:d]
        mk2["U"] = mk["U"].loc[:d]
        ind = I.indicators(mk2)
        U2 = mk2["U"].reindex(mk2["C"].index).fillna(False).astype(bool)
        sel = meta.index[meta["d"] == d]
        sel = rng.choice(sel, min(50, len(sel)), replace=False)
        codes = meta.loc[sel, "code"].values
        for j, k_ in enumerate(I.IND):
            v = ind[k_].where(U2).replace([np.inf, -np.inf], np.nan).iloc[-I.NDAY:].rank(axis=1, pct=True)
            v = v.reindex(columns=codes).T.values.astype("float16")
            v = np.where(np.isfinite(v), v, np.float16(0.5)).astype(np.float32)
            g = np.asarray(G[np.sort(sel)], dtype=np.float32)[np.argsort(np.argsort(sel))][:, j, :]
            mism += int((np.abs(v - g) > 2e-3).sum())
            tot += v.size
    CHK.append({"시장": name, "점검": "격자를 d 까지 자른 자료로 재계산 불일치 칸", "이번": f"{mism} / {tot:,}", "기준": "0", "통과": mism == 0,
                "비고": f"날짜 {', '.join(str(pd.Timestamp(x).date()) for x in ds)} 각 50표본 × 225칸"})
    p(f"  [미래정보] 격자 재계산 불일치 {mism} / {tot:,}")
    for r in DCHK:
        if r["시장"] == name:
            p(f"  [데이터] {r['항목']}: {r['값']}")
    p(f"  {time.time() - t0:.0f}초")

    # --- 격자 예시 그림
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    sel = np.sort(rng.choice(len(meta), 4, replace=False))
    fig, ax = plt.subplots(1, 4, figsize=(14, 4.2))
    for a, k in zip(ax, sel):
        a.imshow(np.asarray(G[k], dtype=np.float32), cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
        a.set_yticks(range(len(I.IND)))
        a.set_yticklabels(I.IND_KO if a is ax[0] else [""] * len(I.IND), fontsize=7)
        a.set_xticks([0, 7, 14])
        a.set_xticklabels(["d-14", "d-7", "d"], fontsize=8)
        a.set_title(f"{meta.loc[k, 'code']} {meta.loc[k, 'd'].date()}\n다음 21일 {meta.loc[k, 'ret21']:+.1%}", fontsize=9)
    fig.suptitle(f"{'한국' if name == 'KR' else '미국'} 15일 × 15지표 격자 예시(그날 유니버스 안 백분위, 빨강 = 높음)")
    fig.tight_layout()
    fig.savefig(I.CHART / f"0_격자예시_{name}.png", dpi=120)
    plt.close(fig)

pd.DataFrame(CHK).to_csv(I.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(I.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
