# -*- coding: utf-8 -*-
"""0단계: 공용 코드 기준값 점검(규칙 9) + 데이터 검사 + 월말 표본·관리 포트폴리오 점검
① 유니버스 동일가중 연수익 재현(이전 한국 2.14%·미국 10.38%) ② 지수 매수 후 보유 엔진 vs 직접
③ 1,000만 원 매수 비용 엔진 vs 직접 ④ 수정주가 보정 건수(한국 4,088)
⑤ 데이터 검사: 가격제한폭 초과(한국)·±50% 초과(미국), 종목 일간 수익 상·하위 5, 월말 표본 수, 특징 결측률, 수익 분위수
⑥ 미래정보: 추가 특징(liq20·hi52)을 표본일까지 자른 자료로 재계산 비교 / 학습 월의 t1 이 검증 해 시작 − 5거래일 전인지
⑦ 관리 포트폴리오 계산이 numpy 최소제곱과 같은지(무작위 5개월)
출력: results/0_기준값점검.csv·0_데이터검사.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import ca_lib as A

sys.stdout.reconfigure(encoding="utf-8")
M, E, L, T = A.M, A.E, A.L, A.T
p = A.p
t0 = time.time()
CHK, DCHK = [], []


def cagr(r):
    r = r.dropna()
    return (1 + r).prod() ** (252 / len(r)) - 1


for name in ["KR", "US"]:
    mk = M.market(name)
    p(f"=== {name}: {mk['U'].index[0].date()} ~ {mk['U'].index[-1].date()}, 종목 {mk['U'].shape[1]}, 수정주가 보정 {mk.get('n_breaks')}")
    pp = L.dm_prep(mk, mk["C"].ffill())
    ew = L.ew_uni(mk, pp)["ret"]
    b = mk["bench"].reindex(ew.index).fillna(0)
    ye = (1 + ew).groupby(ew.index.year).prod() - 1
    yb = (1 + b).groupby(b.index.year).prod() - 1
    prev = 0.0214 if name == "KR" else 0.1038
    CHK.append({"시장": name, "점검": f"유니버스 동일가중 연수익(이전 {prev:.2%})", "이번": round(cagr(ew), 4), "기준": prev,
                "통과": abs(cagr(ew) - prev) < 0.0015})
    CHK.append({"시장": name, "점검": f"동일가중 − {mk['bench_name']} 연수익 차 평균 / 상관", "이번": round((ye - yb).mean(), 4),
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
    vr = mk["R"].astype("float64").reindex(U.index).where(U).std().median()
    DCHK.append({"시장": name, "항목": "종목 일간 변동성 중앙값 / 지수 일간 변동성(배수)",
                 "값": f"{vr:.4f} / {mk['bench'].std():.4f} ({vr / mk['bench'].std():.2f}배)"})

    df = T.base_frame(mk)
    feats = T.feats_for(name)
    mf = A.month_frame(mk, feats)
    DCHK.append({"시장": name, "항목": "월말 표본 수 / 월 수 / 종목 수 / 월 평균 종목",
                 "값": f"{len(mf):,} / {mf['d'].nunique():,} / {mf['code'].nunique():,} / {len(mf) / mf['d'].nunique():.0f}"})
    m0 = df.groupby(df["d"].dt.to_period("M"))["d"].transform("max") == df["d"]
    na = df.loc[m0, feats].isna().mean()
    DCHK.append({"시장": name, "항목": "특징 결측률(%, 월말 표본, 0으로 채움)", "값": ", ".join(f"{k} {v * 100:.1f}" for k, v in na.items())})
    DCHK.append({"시장": name, "항목": "다음 21일 수익 분위수 1/50/99%", "값": ", ".join(f"{v:+.1%}" for v in mf["ret"].quantile([0.01, 0.5, 0.99]))})
    DCHK.append({"시장": name, "항목": "극단값 자른 목표 y 최소/최대", "값": f"{mf['y'].min():+.1%} / {mf['y'].max():+.1%}"})

    # 미래정보 ①: 추가 특징 재계산
    rng = np.random.default_rng(0)
    ds = rng.choice(df["d"].unique()[300:], 8, replace=False)
    mism = tot = 0
    amt_full = T.amount(mk)
    for d in ds:
        d = pd.Timestamp(d)
        CF = mk["C"].loc[:d].ffill().astype("float64")
        a20 = amt_full.loc[:d].rolling(20, min_periods=15).mean().iloc[-1]
        hi = np.log(CF.iloc[-1] / CF.rolling(252, min_periods=200).max().iloc[-1])
        u = mk["U"].loc[d]
        cols = u[u].index
        g = df[df["d"] == d].set_index("code")
        lr = np.log(a20[cols].where(a20[cols] > 0)).rank(pct=True)
        hr = hi[cols].rank(pct=True)
        for c in g.index[:20]:
            tot += 2
            mism += int(abs(lr.get(c, np.nan) - g.loc[c, "liq20"]) > 1e-9) if np.isfinite(g.loc[c, "liq20"]) else 0
            mism += int(abs(hr.get(c, np.nan) - g.loc[c, "hi52"]) > 1e-9) if np.isfinite(g.loc[c, "hi52"]) else 0
    CHK.append({"시장": name, "점검": "추가 특징 d 까지 자른 자료로 재계산 불일치(liq20·hi52)", "이번": mism, "기준": 0, "통과": mism == 0,
                "비고": f"{tot}개 비교"})

    # 미래정보 ②: 학습 월 t1 vs 검증 시작
    pk = A.pack(mf, feats)
    cidx = mk["C"].index
    bad = 0
    for y in range(2005, 2027):
        tr, va, ok, te = A.split_months(pk, mf, cidx, y)
        t1max = mf[mf["d"].isin(pk["dates"][ok])]["t1"].max()
        k = cidx.searchsorted(pd.Timestamp(f"{y}-01-01"))
        bad += int(t1max >= cidx[k - 5])
        if len(tr) and pk["dates"][tr[-1]] >= pk["dates"][va[0]]:
            bad += 1
    CHK.append({"시장": name, "점검": "학습 월의 마지막 t1 ≥ 검증 해 시작 − 5거래일인 해 수", "이번": bad, "기준": 0, "통과": bad == 0, "비고": "2005~2026"})

    # 관리 포트폴리오 점검
    X = A.managed(pk, ridge=0.0)
    err = 0.0
    for i in rng.choice(len(pk["dates"]), 5, replace=False):
        m = pk["M"][i]
        Zt = np.hstack([np.ones((m.sum(), 1)), pk["Z"][i, m].astype("float64")])
        bl = np.linalg.lstsq(Zt, pk["Y"][i, m].astype("float64"), rcond=None)[0]
        err = max(err, float(np.abs(bl - X[i]).max()))
    CHK.append({"시장": name, "점검": "관리 포트폴리오(능형 0) vs numpy 최소제곱 최대 차이", "이번": f"{err:.1e}", "기준": "<1e-4", "통과": err < 1e-4})

    for r in CHK:
        if r["시장"] == name:
            p(f"  {r['점검']}: {r['이번']} / {r['기준']} → {'통과' if r['통과'] else '실패'}")
    for r in DCHK:
        if r["시장"] == name:
            p(f"  [데이터] {r['항목']}: {r['값']}")
    p(f"  {time.time() - t0:.0f}초")

pd.DataFrame(CHK).to_csv(A.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(A.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
