# -*- coding: utf-8 -*-
"""0단계: 공용 코드 기준값 점검(규칙 9) + 데이터 검사 + 잡음 제거 가격 만들기
출력: results/0_기준값점검.csv, 0_데이터검사.csv, 0_잡음제거_특성.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import dn_lib as L

sys.stdout.reconfigure(encoding="utf-8")
E = L.E
t0 = time.time()
chk = []

for name in ["KR", "US"]:
    mk = L.market(name)
    raw = L.denoised(mk, "raw")
    pp = L.dm_prep(mk, raw)
    # (1) 유니버스 동일가중 vs 지수 연수익
    ew = L.ew_uni(mk, pp)
    b = mk["bench"].reindex(ew["ret"].index).fillna(0.0)
    ye = (1 + ew["ret"]).groupby(ew["ret"].index.year).prod() - 1
    yb = (1 + b).groupby(b.index.year).prod() - 1
    d = (ye - yb)
    chk.append({"시장": name, "점검": f"유니버스 동일가중 − {mk['bench_name']} 연수익 차이",
                "값": f"평균 {d.mean():+.1%}, 상관 {ye.corr(yb):.2f}, 최대 {d.max():+.1%}({d.idxmax()}), 최소 {d.min():+.1%}({d.idxmin()})",
                "판정": "통과" if ye.corr(yb) > 0.8 and abs(d.mean()) < 0.08 else "확인 필요"})
    # (2) 듀얼 모멘텀 원래 결과 재현 (dual_momentum/results/1_요약.csv D 듀얼: 한국 −2.6%, 미국 9.3%)
    res, _ = L.dm_run(mk, pp, q=0.1)
    m = L.dm_metrics(mk, res, "D")
    ref = -0.026 if name == "KR" else 0.093
    chk.append({"시장": name, "점검": "듀얼 모멘텀 D(상위 10%) 재현 (이전 기록 대비)",
                "값": f"이번 {m['연수익(CAGR)']:.1%} / 이전 {ref:.1%}",
                "판정": "통과" if abs(m["연수익(CAGR)"] - ref) < 0.006 else "차이 있음(유니버스 재구성 차이 확인)"})
    ew_m = E.metrics(ew["ret"], mk["rf"], bench=mk["bench"], name="EW")
    ref2 = 0.021 if name == "KR" else 0.104
    chk.append({"시장": name, "점검": "유니버스 동일가중 재현", "값": f"이번 {ew_m['연수익(CAGR)']:.1%} / 이전 {ref2:.1%}",
                "판정": "통과" if abs(ew_m["연수익(CAGR)"] - ref2) < 0.006 else "차이 있음"})
    # (3) 지수 매수 후 보유: 엔진 vs 직접
    bi = mk["bench"].loc[pp["rebal"][0]:pp["end"]]
    Rb = pd.DataFrame({"IDX": bi})
    Wb = {t: pd.Series(1.0, index=["IDX"]) for t in pp["rebal"]}
    rb = E.backtest(Rb, mk["rf"] * 0, Wb, cost=0.0, end=pp["end"])["ret"]
    cg_e = E.metrics(rb, mk["rf"])["연수익(CAGR)"]
    ix = mk["idx"].loc[rb.index[0] - pd.Timedelta(days=10):pp["end"]]
    p0 = mk["idx"].loc[:pp["rebal"][0]].iloc[-1]
    p1 = mk["idx"].loc[pp["end"]]
    cg_d = (p1 / p0) ** (252 / len(rb)) - 1
    chk.append({"시장": name, "점검": f"{mk['bench_name']} 매수 후 보유 연수익: 엔진 vs 직접",
                "값": f"엔진 {cg_e:.4f} / 직접 {cg_d:.4f}", "판정": "통과" if round(cg_e, 2) == round(cg_d, 2) else "불일치"})
    # (4) 비용: 1,000만 원을 현금에서 한 종목으로(수익 0) → 비용 = 1,000만 × 비용률
    dd = mk["U"].index[:5]
    Rz = pd.DataFrame({"X": np.zeros(5)}, index=dd)
    rz = E.backtest(Rz, pd.Series(0.0, index=dd), {dd[0]: pd.Series(1.0, index=["X"])}, cost=mk["cost"], end=dd[-1])["ret"]
    loss = 1e7 * (1 - (1 + rz).prod())
    chk.append({"시장": name, "점검": "거래비용 1,000만 원 매수", "값": f"엔진 {loss:,.0f}원 / 직접 {1e7 * mk['cost']:,.0f}원",
                "판정": "통과" if abs(loss - 1e7 * mk["cost"]) < 1 else "불일치"})
    if name == "KR":
        chk.append({"시장": name, "점검": "수정주가 보정 건수", "값": f"{mk['n_breaks']}건 (이전 기록: 단절 4,083 + 단독 급등 5 = 4,088)",
                    "판정": "통과" if mk["n_breaks"] == 4088 else "다름"})
    else:
        chk.append({"시장": name, "점검": "미국 이상 가격 처리 건수", "값": f"{mk['nbad']}건", "판정": "기록"})
    print(name, "점검 끝", round(time.time() - t0), flush=True)

C = pd.DataFrame(chk)
C.to_csv(L.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print(C.to_string())

# ---- 데이터 검사(유니버스 안 가격제한폭 초과, 일간 수익 극단)
dc = []
for name in ["KR", "US"]:
    mk = L.market(name)
    R = mk["R"].astype("float64")
    U = mk["U"].reindex(R.index).fillna(False)
    row = {"시장": name, "종목 수(유니버스 한 번 이상)": R.shape[1], "기간": f"{mk['U'].index[0].date()} ~ {mk['U'].index[-1].date()}"}
    if name == "KR":
        lim = pd.Series(np.where(R.index < pd.Timestamp("2015-06-15"), 0.15, 0.30), index=R.index)
        over = R.abs().gt(lim + 0.005, axis=0) & U
        row["가격제한폭 초과(유니버스 안)"] = int(over.sum().sum())
    else:
        row["하루 ±50% 넘는 수익(유니버스 안)"] = int((R.abs().gt(0.5) & U).sum().sum())
    rr = R.where(U).stack()
    row["종목 일간 수익 상위 5"] = ", ".join(f"{i[0].date()} {i[1]} {v:+.0%}" for i, v in rr.nlargest(5).items())
    row["종목 일간 수익 하위 5"] = ", ".join(f"{i[0].date()} {i[1]} {v:+.0%}" for i, v in rr.nsmallest(5).items())
    dc.append(row)
D = pd.DataFrame(dc)
D.to_csv(L.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
print(D.T.to_string())

# ---- 잡음 제거 가격 만들기 + 특성
st = []
for name in ["KR", "US"]:
    mk = L.market(name)
    for meth, kw in [("med5", {}), ("kalman", {"lam": 0.1}), ("wave", {}), ("wave2s", {})]:
        P = L.denoised(mk, meth, **kw)
        s = L.noise_stats(mk, P)
        s.update({"시장": name, "방법": meth + (f" lam={kw['lam']}" if kw else "")})
        st.append(s)
        print(name, meth, s, round(time.time() - t0), flush=True)
S = pd.DataFrame(st)
S.to_csv(L.OUT / "0_잡음제거_특성.csv", index=False, encoding="utf-8-sig")
print(S.to_string())
print("총", round(time.time() - t0), "초")
