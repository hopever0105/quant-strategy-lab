# -*- coding: utf-8 -*-
"""0단계: 공용 코드 기준값 점검(규칙 9) + 데이터 검사 + 표본 만들기(캐시)
① 유니버스 동일가중 연수익 재현(이전 한국 2.1%·미국 10.4%), 동일가중−지수 연수익 차·상관
② 지수 매수 후 보유 엔진 vs 직접 ③ 1,000만 원 매수 비용 엔진 vs 직접 ④ 수정주가 보정 건수(한국 4,088)
⑤ 데이터 검사: 유니버스 안 가격제한폭 초과(한국)·±50% 초과(미국), 종목 일간 수익 상·하위 5, 표본 수, 특징 결측률
⑥ 미래정보 점검: 추가 특징을 하루 늦춰 다시 계산한 값과 비교해 '그날 이후 값'을 쓰지 않는지(무작위 20개 날짜·종목)
출력: results/0_*.csv, work/df_W_*.pkl
"""
import sys
import time

import numpy as np
import pandas as pd

import tr_lib as T

sys.stdout.reconfigure(encoding="utf-8")
M, E, L, D = T.M, T.E, T.L, T.D
t0 = time.time()
CHK, DCHK = [], []


def p(s):
    print(s, flush=True)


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
    prev = 0.021 if name == "KR" else 0.104
    CHK.append({"시장": name, "점검": f"유니버스 동일가중 연수익(이전 {prev:.1%})", "이번": round(cagr(ew), 4), "기준": prev,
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
    for r in CHK[-5:]:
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

    # 표본
    df = T.base_frame(mk)
    feats = T.feats_for(name, mkt=True)
    DCHK.append({"시장": name, "항목": "주간 표본 수 / 날짜 수 / 종목 수", "값": f"{len(df):,} / {df['d'].nunique():,} / {df['code'].nunique():,}"})
    na = df[feats].isna().mean()
    DCHK.append({"시장": name, "항목": "특징 결측률(%)", "값": ", ".join(f"{k} {v * 100:.1f}" for k, v in na.items())})
    DCHK.append({"시장": name, "항목": "다음 21일 수익 분위수 1/50/99%", "값": ", ".join(f"{v:+.1%}" for v in df["ret"].quantile([0.01, 0.5, 0.99]))})

    # 미래정보 점검: 표본일 d 의 추가 특징을 'd 까지 자른 자료'로 다시 계산해 같은지
    rng = np.random.default_rng(0)
    ds = rng.choice(df["d"].unique()[300:], 8, replace=False)
    mism = 0
    tot = 0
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
    p(f"  미래정보 점검 불일치 {mism}/{tot}")
    for r in DCHK:
        if r["시장"] == name:
            p(f"  [데이터] {r['항목']}: {r['값']}")
    p(f"  {time.time() - t0:.0f}초")

pd.DataFrame(CHK).to_csv(T.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(T.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
