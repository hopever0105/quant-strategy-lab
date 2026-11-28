# -*- coding: utf-8 -*-
"""1회차(기본): 잡음 제거 가격으로 ④ 듀얼 모멘텀, ⑤ 볼린저 하단 되돌림을 다시 실행 (한국·미국)

같은 규칙, 신호 계산에 쓰는 가격만 바꾼다. 사고파는 가격·수익은 언제나 실제 종가.
- ⑤ 볼린저: 정제 가격으로 z(20일)·200일선 → 200일선 위 + z < −2 → 다음 날 종가 매수, z ≥ 0 또는 10일 청산, 20자리
           + 매일 횡단면 −z 순위(상위−하위 10%, 200일선 위만)
- ④ 듀얼 모멘텀: 정제 가격으로 12-1 모멘텀 → D(종목·시장 절대 모멘텀) 상위 10%, S4(60일 변동성 상위 20% 제외, 상위 20%)
           + 월별 10분위 상위−하위, 순위 IC
- 추가: 잡음 자체 = (로그 실제가 − 로그 정제가) / 20일 변동성. 매일 횡단면에서 큰 쪽 매도·작은 쪽 매수(되돌림)
- wave2s(양쪽 방향, 미래 가격 섞임)는 미래정보가 얼마나 부풀리는지 보는 비교용
출력: results/1_*.csv, work/rets1.pkl
"""
import sys
import time

import numpy as np
import pandas as pd

import dn_lib as L

sys.stdout.reconfigure(encoding="utf-8")
B, E = L.B, L.E
t0 = time.time()
METHODS = [("raw", {}), ("med5", {}), ("kalman", {"lam": 0.1}), ("wave", {}), ("wave2s", {})]
LAB = {"raw": "원래 가격", "med5": "5일 이동중앙값", "kalman": "칼만(수준+기울기)", "wave": "웨이블릿(한쪽 방향)", "wave2s": "웨이블릿 양쪽(미래정보, 비교용)"}

bb, xs, dm, res_xs, dchk = [], [], [], [], {}
rets = {}
for name in ["KR", "US"]:
    mk = L.market(name)
    cb = 25 if name == "KR" else 10
    ew = None
    for meth, kw in METHODS:
        P = L.denoised(mk, meth, **kw)
        lab = LAB[meth]
        # ---- ⑤ 볼린저
        z, up = B.features(mk, cf_source=P)
        r = B.run(mk, z, up)
        m = B.summarize(mk, r, f"{name} 볼린저 · {lab}")
        m.update({"시장": name, "방법": meth})
        bb.append(m)
        rets[f"{name}|bb|{meth}"] = r["ret"]
        if meth in ("raw", "kalman"):
            dchk[f"{name} 볼린저 {meth}"] = B.data_check(mk, r)
        sp, ic, tv = B.xs_test(mk, z, up, cond=True)
        st = B.xs_stats(sp, ic, cost_bps=cb, turn=tv)
        st.update({"시장": name, "방법": meth, "신호": "−z (200일선 위)"})
        xs.append(st)
        # ---- 잡음 자체(되돌림)
        if meth != "raw":
            vol = mk["R"].astype("float64").rolling(20, min_periods=15).std()
            res = (np.log(mk["C"].ffill().astype("float64")) - np.log(P.astype("float64"))) / vol
            sp, ic, tv = B.xs_test(mk, res.astype("float32"), up, cond=False)
            st = B.xs_stats(sp, ic, cost_bps=cb, turn=tv)
            st.update({"시장": name, "방법": meth, "신호": "−(실제가−정제가)/변동성"})
            res_xs.append(st)
        # ---- ④ 듀얼 모멘텀
        pp = L.dm_prep(mk, P)
        if ew is None:
            ewr = L.ew_uni(mk, pp)
            ew = ewr["ret"]
            m = L.dm_metrics(mk, ewr, f"{name} 유니버스 동일가중")
            m.update({"시장": name, "방법": "-", "변형": "동일가중"})
            dm.append(m)
            rets[f"{name}|ew"] = ew
        for var, kw2 in [("D 상위10%", dict(q=0.1)), ("S4 상위20%", dict(q=0.2, s4=True))]:
            rr, _ = L.dm_run(mk, pp, **kw2)
            m = L.dm_metrics(mk, rr, f"{name} 듀얼 {var} · {lab}")
            a, t = L.alpha_vs(rr["ret"], ew, mk["rf"])
            m.update({"시장": name, "방법": meth, "변형": var, "동일가중 대비 알파": a, "동일가중 대비 t": t})
            if meth != "raw":
                dd, dt = L.diff_test(rr["ret"], rets[f"{name}|dm|{var}|raw"])
                m.update({"원래 가격 대비 월차이(연)": dd, "원래 가격 대비 t": dt})
            dm.append(m)
            rets[f"{name}|dm|{var}|{meth}"] = rr["ret"]
            if meth in ("raw", "kalman") and var.startswith("S4"):
                dchk[f"{name} 듀얼 S4 {meth}"] = B.data_check(mk, rr)
        sp, ic = E.spread_ic(pp["mom"], pp["fwd"], pp["uni"])
        dm[-1].update({"10분위 상위−하위(월, 비용 전)": sp.mean(), "10분위 t": E.nw_t(sp)[1], "순위 IC": ic.mean(), "IC t": E.nw_t(ic)[1]})
        print(name, meth, "끝", round(time.time() - t0), flush=True)

pd.to_pickle(rets, L.WORK / "rets1.pkl")
BB = pd.DataFrame(bb); BB.to_csv(L.OUT / "1_볼린저.csv", index=False, encoding="utf-8-sig")
XS = pd.DataFrame(xs); XS.to_csv(L.OUT / "1_볼린저_횡단면.csv", index=False, encoding="utf-8-sig")
RX = pd.DataFrame(res_xs); RX.to_csv(L.OUT / "1_잡음되돌림_횡단면.csv", index=False, encoding="utf-8-sig")
DM = pd.DataFrame(dm); DM.to_csv(L.OUT / "1_듀얼모멘텀.csv", index=False, encoding="utf-8-sig")
DC = pd.DataFrame(dchk); DC.to_csv(L.OUT / "1_데이터검사.csv", encoding="utf-8-sig")
yr = {k: v for k, v in rets.items() if ("|raw" in k or "|kalman" in k or "|ew" in k)}
E.yearly(yr).to_csv(L.OUT / "1_연도별.csv", encoding="utf-8-sig")

pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 200)
print(BB[["전략", "연수익(CAGR)", "샤프", "최대낙폭", "알파 t", "연 거래 수", "승률", "건당 평균(비용 전)", "평균 보유일"]].round(3).to_string())
print(XS[["시장", "방법", "일평균 롱숏(bp)", "t값", "IC t", "상위 분위 일 회전율", "연수"]].round(3).to_string())
print(RX[["시장", "방법", "일평균 롱숏(bp)", "t값", "IC t", "상위 분위 일 회전율"]].round(3).to_string())
cols = ["전략", "연수익(CAGR)", "샤프", "최대낙폭", "알파 t", "동일가중 대비 알파", "동일가중 대비 t", "원래 가격 대비 월차이(연)", "원래 가격 대비 t", "연 회전율(편도)", "10분위 상위−하위(월, 비용 전)", "10분위 t", "IC t"]
print(DM[[c for c in cols if c in DM]].round(3).to_string())
print(DC.to_string())
print("총", round(time.time() - t0), "초")
