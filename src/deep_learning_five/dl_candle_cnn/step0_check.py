# -*- coding: utf-8 -*-
"""0단계: 공용 코드 기준값 점검(규칙 9) + 데이터 검사 + 표본·그림 만들기 + 미래정보 점검 + 학습 속도 재기
출력: results/0_기준값점검.csv, results/0_데이터검사.csv, charts/0_그림예시.png, work/meta_*·X_*
"""
import sys
import time

import numpy as np
import pandas as pd

import cc_lib as C

sys.stdout.reconfigure(encoding="utf-8")
M, E, L, CB = C.M, C.E, C.L, C.CB
p = C.p
t0 = time.time()
CHK, DCHK = [], []


def cagr(r):
    r = r.dropna()
    return (1 + r).prod() ** (252 / len(r)) - 1


for name in ["KR", "US"]:
    mk = C.market(name)
    p(f"=== {name}: {mk['U'].index[0].date()} ~ {mk['U'].index[-1].date()}, 종목 {mk['U'].shape[1]}, 수정주가 보정 {mk.get('n_breaks')}")
    pp = L.dm_prep(mk, mk["C"].ffill())
    ew = L.ew_uni(mk, pp)["ret"]
    b = mk["bench"].reindex(ew.index).fillna(0)
    ye = (1 + ew).groupby(ew.index.year).prod() - 1
    yb = (1 + b).groupby(b.index.year).prod() - 1
    prev = 0.021 if name == "KR" else 0.104
    CHK.append({"시장": name, "점검": f"유니버스 동일가중 연수익(이전 1-4 {prev:.1%})", "이번": round(cagr(ew), 4), "기준": prev,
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
    # 다음 날 진입 점검: 엔진에 d+1 날짜로 넘긴 비중의 첫 수익일이 d+2 인지
    nd = C.next_day_map(mk)
    d0 = mk["U"].index[300]
    w = {nd[d0]: pd.Series(1.0, index=["IDX"])}
    rr = E.backtest(R2, mk["rf"], w, cost=0.0, end=mk["U"].index[310])["ret"]
    first = rr.index[0]
    ok = first == mk["C"].index[mk["C"].index.get_loc(d0) + 2]
    CHK.append({"시장": name, "점검": "신호일 d → 첫 수익일 d+2(= d+1 종가 진입)", "이번": str(first.date()), "기준": str(d0.date()) + " + 2거래일", "통과": bool(ok)})
    for r in CHK:
        if r["시장"] == name:
            p(f"  {r['점검']}: {r['이번']} / {r['기준']} → {'통과' if r['통과'] else '실패'}")

    # 데이터 검사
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
    # 시가·고가·저가 품질
    Cc = mk["C"].where(U.reindex(mk["C"].index).fillna(False))
    same = ((mk["H"] == mk["L"]) & Cc.notna()).sum().sum() / Cc.notna().sum().sum()
    DCHK.append({"시장": name, "항목": "유니버스 안 고가 = 저가(봉 모양 없음) 비율", "값": f"{same:.2%}"})
    # 연도별 고가=저가 비율(시가·고가·저가가 비어 종가로 채운 해 찾기)
    yy = ((mk["H"] == mk["L"]) & Cc.notna()).groupby(Cc.index.year).sum().sum(1) / Cc.notna().groupby(Cc.index.year).sum().sum(1)
    DCHK.append({"시장": name, "항목": "연도별 고가 = 저가 비율(%)", "값": ", ".join(f"{k} {v * 100:.1f}" for k, v in yy.items())})

    # 표본
    meta, X = C.samples(mk)
    DCHK.append({"시장": name, "항목": "주간 표본 수 / 날짜 수 / 종목 수", "값": f"{len(meta):,} / {meta['d'].nunique():,} / {meta['code'].nunique():,}"})
    DCHK.append({"시장": name, "항목": "그림 입력 결측률 o,h,l,c,ma,vol(%)",
                 "값": ", ".join(f"{v * 100:.1f}" for v in np.isnan(np.asarray(X[::50], dtype=np.float32)).mean((0, 2)))})
    DCHK.append({"시장": name, "항목": "다음 5일 수익 분위수 1/50/99%", "값": ", ".join(f"{v:+.1%}" for v in meta["ret"].quantile([0.01, 0.5, 0.99]))})
    DCHK.append({"시장": name, "항목": "다음 5일 수익 |값| > 100% 건수", "값": int((meta["ret"].abs() > 1).sum())})
    DCHK.append({"시장": name, "항목": "레이블 y 평균(중앙값 위 비율)", "값": round(float(meta["y"].mean()), 4)})

    # 미래정보 점검: 무작위 표본 20개의 그림 입력을 'd 까지 자른 자료'로 다시 계산해 같은지 + 레이블 직접 계산
    rng = np.random.default_rng(0)
    ix = rng.choice(len(meta), 20, replace=False)
    mism, lmis = 0, 0
    CC = mk["C"].astype("float64")
    for k in ix:
        d, code = meta.loc[k, "d"], meta.loc[k, "code"]
        cut = CC.loc[:d, code]
        cf = cut.ffill()
        ma = cf.rolling(20, min_periods=20).mean().iloc[-20:]
        h = mk["H"].loc[:d, code].iloc[-20:].astype("float64")
        l_ = mk["L"].loc[:d, code].iloc[-20:].astype("float64")
        c = cut.iloc[-20:]
        tr = c.notna()
        lo = min(l_[tr].min(), ma.min())
        hi = max(h[tr].max(), ma.max())
        cn = ((c - lo) / (hi - lo)).values
        xr = np.asarray(X[k][3], dtype=np.float64)
        m_ = np.nanmax(np.abs(np.nan_to_num(cn, nan=-9) - np.nan_to_num(xr, nan=-9)))
        mism += int(m_ > 2e-3)                      # float16 저장 오차 허용
        i = CC.index.get_loc(d)
        if i + 6 < len(CC.index):
            rr_ = (1 + mk["R"].astype("float64").fillna(0).iloc[i + 2:i + 7][code]).prod() - 1
            lmis += int(abs(rr_ - meta.loc[k, "ret"]) > 1e-9)
    CHK.append({"시장": name, "점검": "그림 종가 칸을 d 까지 자른 자료로 재계산 불일치 / 5일 레이블 직접 계산 불일치", "이번": f"{mism} / {lmis}",
                "기준": "0 / 0", "통과": mism == 0 and lmis == 0, "비고": "무작위 20표본"})
    p(f"  미래정보 점검 불일치 그림 {mism}, 레이블 {lmis}")
    for r in DCHK:
        if r["시장"] == name:
            p(f"  [데이터] {r['항목']}: {r['값']}")
    p(f"  {time.time() - t0:.0f}초")

    # 그림 예시
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    sel = rng.choice(len(meta), 6, replace=False)
    im = C.render(torch.from_numpy(np.asarray(X[np.sort(sel)], dtype=np.float32))).numpy()
    fig, ax = plt.subplots(2, 3, figsize=(10, 6))
    for a, k, g in zip(ax.ravel(), np.sort(sel), im):
        a.imshow(g[0], cmap="gray", origin="lower", interpolation="nearest")
        a.set_title(f"{meta.loc[k, 'code']} {meta.loc[k, 'd'].date()}\n다음 5일 {meta.loc[k, 'ret']:+.1%}", fontsize=9)
        a.axis("off")
    fig.suptitle(f"{'한국' if name == 'KR' else '미국'} 20일 차트 그림 예시(48×60, 아래 거래대금)")
    fig.tight_layout()
    fig.savefig(C.CHART / f"0_그림예시_{name}.png", dpi=120)
    plt.close(fig)

    # 학습 속도
    t1 = time.time()
    trn = np.arange(20000)
    meta2 = meta.iloc[:30000]
    C.fit_predict(X, meta2, trn, np.arange(20000, 22000), epochs=1, max_train=20000, verbose=True)
    p(f"  학습 속도: 표본 2만 1에폭 + 예측 {time.time() - t1:.0f}초")
    DCHK.append({"시장": name, "항목": "학습 속도(2만 표본 1에폭, 초)", "값": round(time.time() - t1)})

pd.DataFrame(CHK).to_csv(C.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(C.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
