# -*- coding: utf-8 -*-
"""0단계: 공용 코드 기준값 점검(규칙 9) + 데이터 검사 + 60일 순서열 만들기 + 미래정보 점검(d 까지 자른 자료로 순서열 재계산)
출력: results/0_기준값점검.csv, results/0_데이터검사.csv, charts/0_격자예시_<시장>.png, work/rank_*·G_*
"""
import sys
import time

import numpy as np
import pandas as pd

import ls_lib as I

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
    CHK.append({"시장": name, "점검": f"유니버스 동일가중 연수익(이전 1-4·1-8·1-9 {prev:.1%})", "이번": round(cagr(ew), 4), "기준": prev,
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

    # --- 순서열
    meta = pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")
    S = I.seqs(mk, meta, name)
    sm = np.asarray(S[::40], dtype=np.float32)
    DCHK.append({"시장": name, "항목": "주간 표본 수 / 날짜 수 / 종목 수(1-8·1-9 와 같은 표본)", "값": f"{len(meta):,} / {meta['d'].nunique():,} / {meta['code'].nunique():,}"})
    DCHK.append({"시장": name, "항목": "60일 중 거래 안 한 날 비율 %(전체 / 마지막 날)", "값": f"{(1 - sm[:, :, 6].mean()) * 100:.2f} / {(1 - sm[:, -1, 6].mean()) * 100:.2f}"})
    DCHK.append({"시장": name, "항목": "채널별 평균 / 표준편차(거래한 날)",
                 "값": ", ".join(f"{I.FEAT_KO[k]} {sm[:, :, k][sm[:, :, 6] > 0].mean():+.3f}/{sm[:, :, k][sm[:, :, 6] > 0].std():.3f}" for k in range(6))})
    DCHK.append({"시장": name, "항목": "다음 21일 수익 분위수 1/50/99%", "값": ", ".join(f"{v:+.1%}" for v in meta["ret21"].quantile([0.01, 0.5, 0.99]))})
    DCHK.append({"시장": name, "항목": "레이블 y21 평균", "값": round(float(meta["y21"].mean()), 4)})
    # --- 미래정보 점검: 무작위 날짜 3개 — 자료를 d 까지 잘라 하루 패널을 다시 계산해 순서열과 비교
    rng = np.random.default_rng(0)
    ds = rng.choice(meta["d"].unique()[100:], 3, replace=False)
    mism, tot = 0, 0
    for d in ds:
        mk2 = dict(mk)
        for k_ in ("C", "H", "L", "O", "R", "AMT"):
            mk2[k_] = mk[k_].loc[:d]
        mk2["U"] = mk["U"].loc[:d]
        fn_bak = I.WORK / f"day_{name}.npz"
        tmp = I.WORK / f"day_{name}_chk.npz"
        import shutil
        shutil.move(fn_bak, tmp)                      # 잘린 자료로 다시 만들게 잠시 옮김
        try:
            dp = I.day_panels(mk2, name)
            (I.WORK / f"day_{name}.npz").unlink()
        finally:
            shutil.move(tmp, fn_bak)
        sel = meta.index[meta["d"] == d]
        sel = rng.choice(sel, min(50, len(sel)), replace=False)
        ci = pd.Series(np.arange(mk2["C"].shape[1]), index=mk2["C"].columns).reindex(meta.loc[sel, "code"].values).values.astype(int)
        last = len(mk2["C"].index) - 1
        for j, k in enumerate(sel):
            v = np.stack([dp[f][last - I.T + 1:last + 1, ci[j]] for f in range(I.NF)], 1).astype(np.float32)
            s_ = np.asarray(S[k], dtype=np.float32)
            mism += int((np.abs(v - s_) > 2e-3).sum())
            tot += v.size
    CHK.append({"시장": name, "점검": "순서열을 d 까지 자른 자료로 재계산 불일치 칸", "이번": f"{mism} / {tot:,}", "기준": "0", "통과": mism == 0,
                "비고": f"날짜 {', '.join(str(pd.Timestamp(x).date()) for x in ds)} 각 50표본 × 60일 × 7"})
    p(f"  [미래정보] 순서열 재계산 불일치 {mism} / {tot:,}")
    for r in DCHK:
        if r["시장"] == name:
            p(f"  [데이터] {r['항목']}: {r['값']}")
    p(f"  {time.time() - t0:.0f}초")

pd.DataFrame(CHK).to_csv(I.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(I.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
