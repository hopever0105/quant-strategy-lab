# -*- coding: utf-8 -*-
"""0단계: 공용 코드 기준값 점검(규칙 9) + 데이터 검사 + 경로 모양 만들기 + 미래정보 점검
출력: results/0_기준값점검.csv, results/0_데이터검사.csv, work/path_<시장>.npz
"""
import sys
import time

import numpy as np
import pandas as pd

import ar_lib as A

sys.stdout.reconfigure(encoding="utf-8")
C, E, CB = A.C, A.E, A.CB
L = C.L
p = A.p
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
    CHK.append({"시장": name, "점검": f"유니버스 동일가중 연수익(이전 1-4·1-8·1-9·1-10 {prev:.1%})", "이번": round(cagr(ew), 4), "기준": prev,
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
    for r_ in CHK:
        if r_["시장"] == name:
            p(f"  [기준값] {r_['점검']}: {r_['이번']} / {r_['기준']} → {'통과' if r_['통과'] else '실패'}")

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

    meta = A.meta_of(name)
    r, cpath = A.paths(name)
    DCHK.append({"시장": name, "항목": "주간 표본 수 / 날짜 수 / 종목 수(1-8~1-10 과 같은 표본)", "값": f"{len(meta):,} / {meta['d'].nunique():,} / {meta['code'].nunique():,}"})
    DCHK.append({"시장": name, "항목": "경로 모양 c 분위수 1/50/99% (마지막 날)", "값": ", ".join(f"{v:+.2f}" for v in np.quantile(cpath[:, -1], [0.01, 0.5, 0.99]))})
    DCHK.append({"시장": name, "항목": "마지막 5일 수익 합 분위수 1/50/99%", "값": ", ".join(f"{v:+.1%}" for v in np.quantile(r[:, -5:].sum(1), [0.01, 0.5, 0.99]))})
    DCHK.append({"시장": name, "항목": "다음 5일 수익 분위수 1/50/99%", "값": ", ".join(f"{v:+.1%}" for v in meta["ret"].quantile([0.01, 0.5, 0.99]))})
    # 미래정보 점검: 마지막 5일 수익 합을 가격 패널에서 d 까지의 종가로 직접 계산해 비교(무작위 2,000 표본)
    rng = np.random.default_rng(0)
    sel = rng.choice(len(meta), 2000, replace=False)
    Cc = mk["C"].astype("float64")
    Rr = mk["R"].astype("float64")
    pos = pd.Series(np.arange(len(Cc.index)), index=Cc.index)
    mism = 0
    for k in sel:
        d, code = meta["d"].iat[k], meta["code"].iat[k]
        i = pos[d]
        x = Rr[code].iloc[i - 4:i + 1].fillna(0).clip(-0.3, 0.3).values
        if abs(x.sum() - r[k, -5:].sum()) > 0.01:
            mism += 1
    CHK.append({"시장": name, "점검": "마지막 5일 수익 합 = 가격 패널 d−4…d 수익 합(무작위 2,000)", "이번": f"불일치 {mism}", "기준": "0(float16 반올림 0.01 허용)", "통과": mism == 0})
    p(f"  [미래정보] 마지막 5일 수익 불일치 {mism} / 2000")
    for r_ in DCHK:
        if r_["시장"] == name:
            p(f"  [데이터] {r_['항목']}: {r_['값']}")
    p(f"  {time.time() - t0:.0f}초")

pd.DataFrame(CHK).to_csv(A.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(A.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
