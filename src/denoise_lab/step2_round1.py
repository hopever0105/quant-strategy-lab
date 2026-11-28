# -*- coding: utf-8 -*-
"""2회차(보완 1): 1회차를 보고 생각한 것 전부
① 잡음 되돌림 = 단순 단기 반전인가? (−1일·−5일 수익/변동성 신호와 비교, 단기 반전으로 설명 안 되는 잔차의 t)
② 잡음 되돌림 신호 5일 평균 → 회전율·비용 뒤
③ 파라미터 주변값: 칼만 lam 0.01·0.1·1, 웨이블릿 창 32·64·128
④ 듀얼 모멘텀: 정제 가격 12-0(최근 1개월 안 뺌) vs 원래 12-1
⑤ 미국 볼린저 칼만 개선의 앞/뒤 절반(2013-01-01 기준)·비용 2배
⑥ 섞기: 원래 가격 z 로 진입 + 200일선 판정만 칼만 가격
⑦ 양쪽 웨이블릿을 1일·20일 늦게 써도 부풀림이 남는가(남으면 미래정보, 시차 문제 아님)
출력: results/2_*.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import dn_lib as L

sys.stdout.reconfigure(encoding="utf-8")
B, E = L.B, L.E
t0 = time.time()
SPLIT = pd.Timestamp("2013-01-01")


def xs(mk, alpha, mask, nq=10, delay=1, start=None, end=None):
    """일반 횡단면 검사: alpha 클수록 매수. 반환 일별 상위−하위, IC, 상위 분위 회전율"""
    U = mk["U"]
    a = alpha.reindex_like(U).where(mask.reindex_like(U).fillna(False) & U)
    fwd = mk["R"].reindex_like(U).astype("float64").shift(-(delay + 1))
    if start is not None:
        a = a.loc[a.index >= pd.Timestamp(start)]
    if end is not None:
        a = a.loc[a.index < pd.Timestamp(end)]
    fwd = fwd.loc[a.index]
    rk = a.rank(axis=1, pct=True)
    cnt = a.notna().sum(axis=1)
    top, bot = rk > 1 - 1 / nq, rk <= 1 / nq
    f = fwd.where(a.notna())
    sp = f.where(top).mean(axis=1) - f.where(bot).mean(axis=1)
    ic = rk.corrwith(f.rank(axis=1, pct=True), axis=1)
    ok = cnt >= nq * 5
    tt = top.astype(float)
    turn = (tt.diff().abs().sum(axis=1) / tt.sum(axis=1).replace(0, np.nan) / 2)
    return sp[ok].dropna(), ic[ok].dropna(), turn[ok].mean()


def st(mk, sp, ic, tv, **lab):
    cb = 25 if mk["name"] == "KR" else 10
    s = B.xs_stats(sp, ic, cost_bps=cb, turn=tv)
    s = {"일평균(bp)": s["일평균 롱숏(bp)"], "t값": s["t값"], "IC t": s["IC t"], "하루 회전율": tv,
         "비용 뒤 연율": s[f"비용 {cb}bp 뒤 연율"], "롱숏 샤프": s["롱숏 샤프"]}
    s.update(lab)
    return s


def resid(a, b, mask):
    """날짜마다 a 를 b 에 횡단면 회귀한 잔차"""
    a = a.where(mask); b = b.where(mask & a.notna()); a = a.where(b.notna())
    am = a.sub(a.mean(axis=1), axis=0); bm = b.sub(b.mean(axis=1), axis=0)
    beta = (am * bm).sum(axis=1) / (bm * bm).sum(axis=1)
    return am - bm.mul(beta, axis=0)


rows1, rows3, rows4, rows5, rows6, rows7 = [], [], [], [], [], []
for name in ["KR", "US"]:
    mk = L.market(name)
    U = mk["U"]
    allm = pd.DataFrame(True, index=U.index, columns=U.columns)
    LC = np.log(mk["C"].ffill().astype("float64"))
    vol = mk["R"].astype("float64").rolling(20, min_periods=15).std()
    raw = L.denoised(mk, "raw")
    kal = L.denoised(mk, "kalman", lam=0.1)
    med5 = L.denoised(mk, "med5")
    # ---- ① 단기 반전과 비교
    rev1 = -(LC - LC.shift(1)) / vol
    rev5 = -(LC - LC.shift(5)) / (vol * np.sqrt(5))
    sig = {"−1일 수익/변동성": rev1, "−5일 수익/변동성": rev5}
    for lab, P in [("칼만", kal), ("5일 중앙값", med5)]:
        sig[f"잡음 되돌림({lab})"] = -(LC - np.log(P.astype("float64"))) / vol
    for k, a in sig.items():
        sp, ic, tv = xs(mk, a, allm)
        rows1.append(st(mk, sp, ic, tv, 시장=name, 신호=k))
    m = U & sig["잡음 되돌림(칼만)"].notna() & rev1.notna() & rev5.notna()
    print(name, "① 상관(칼만 잡음 vs −1일, −5일):",
          round(sig["잡음 되돌림(칼만)"].where(m).corrwith(rev1.where(m), axis=1).mean(), 3),
          round(sig["잡음 되돌림(칼만)"].where(m).corrwith(rev5.where(m), axis=1).mean(), 3), flush=True)
    for lab, b in [("−1일", rev1), ("−5일", rev5)]:
        r_ = resid(sig["잡음 되돌림(칼만)"], b, m)
        sp, ic, tv = xs(mk, r_, allm)
        rows1.append(st(mk, sp, ic, tv, 시장=name, 신호=f"잡음 되돌림(칼만) 중 {lab} 반전으로 설명 안 되는 부분"))
        r2 = resid(b, sig["잡음 되돌림(칼만)"], m)
        sp, ic, tv = xs(mk, r2, allm)
        rows1.append(st(mk, sp, ic, tv, 시장=name, 신호=f"{lab} 반전 중 잡음 되돌림(칼만)으로 설명 안 되는 부분"))
    # 두 반전 모두 통제
    r12 = resid(resid(sig["잡음 되돌림(칼만)"], rev1, m), rev5, m)
    sp, ic, tv = xs(mk, r12, allm)
    rows1.append(st(mk, sp, ic, tv, 시장=name, 신호="잡음 되돌림(칼만) 중 −1일·−5일 둘 다로 설명 안 되는 부분"))
    # ---- ② 5일 평균
    for k in ["잡음 되돌림(칼만)", "−5일 수익/변동성"]:
        for w in [5, 10]:
            a = sig[k].rolling(w, min_periods=w).mean()
            sp, ic, tv = xs(mk, a, allm)
            rows1.append(st(mk, sp, ic, tv, 시장=name, 신호=f"{k} {w}일 평균"))
    for k in ["잡음 되돌림(칼만)", "−1일 수익/변동성"]:
        for a_, b_ in [(None, SPLIT), (SPLIT, None)]:
            sp, ic, tv = xs(mk, sig[k], allm, start=a_, end=b_)
            rows1.append(st(mk, sp, ic, tv, 시장=name, 신호=f"{k} {'앞(~2012)' if a_ is None else '뒤(2013~)'}"))
    print(name, "①② 끝", round(time.time() - t0), flush=True)

    # ---- ③ 파라미터 주변값
    ew = None
    pp0 = L.dm_prep(mk, raw)
    s4raw, _ = L.dm_run(mk, pp0, q=0.2, s4=True)
    for meth, kw in [("kalman", {"lam": 0.01}), ("kalman", {"lam": 0.1}), ("kalman", {"lam": 1.0}),
                     ("wave", {"win": 32}), ("wave", {}), ("wave", {"win": 128})]:
        P = L.denoised(mk, meth, **kw)
        lab = meth + "".join(f" {k}={v}" for k, v in kw.items()) + (" win=64" if meth == "wave" and not kw else "")
        z, up = B.features(mk, cf_source=P)
        sp, ic, tv = B.xs_test(mk, z, up, cond=True)
        r = B.run(mk, z, up)
        a = -(LC - np.log(P.astype("float64"))) / vol
        sp2, ic2, tv2 = xs(mk, a, allm)
        pp = L.dm_prep(mk, P)
        s4, _ = L.dm_run(mk, pp, q=0.2, s4=True)
        dd, dt = L.diff_test(s4["ret"], s4raw["ret"])
        ns = L.noise_stats(mk, P)
        rows3.append({"시장": name, "방법": lab, "정제가 변동성 비율": ns["일간 변동성 비율(정제/원래, 중앙값)"], "시차(일)": ns["따라오는 시차(일)"],
                      "볼린저 횡단면 bp": sp.mean() * 1e4, "볼린저 횡단면 t": B.xs_stats(sp, ic)["t값"], "볼린저 횡단면 회전율": tv,
                      "볼린저 이벤트 연수익": E.metrics(r["ret"], mk["rf"])["연수익(CAGR)"],
                      "잡음 되돌림 bp": sp2.mean() * 1e4, "잡음 되돌림 t": B.xs_stats(sp2, ic2)["t값"], "잡음 되돌림 회전율": tv2,
                      "듀얼 S4 연수익": E.metrics(s4["ret"], mk["rf"])["연수익(CAGR)"], "듀얼 S4 원래 대비(연)": dd, "듀얼 S4 원래 대비 t": dt})
        print(name, "③", lab, round(time.time() - t0), flush=True)

    # ---- ④ 듀얼 12-0
    for lab, P, skip in [("원래 12-1", raw, 21), ("원래 12-0", raw, 0), ("칼만 12-0", kal, 0), ("5일 중앙값 12-0", med5, 0),
                         ("칼만 12-1", kal, 21), ("원래 12-1(5일 건너뜀)", raw, 5), ("칼만 12-1(5일 건너뜀)", kal, 5)]:
        pp = L.dm_prep(mk, P, skip=skip)
        for var, kw2 in [("D 상위10%", dict(q=0.1)), ("S4 상위20%", dict(q=0.2, s4=True))]:
            rr, _ = L.dm_run(mk, pp, **kw2)
            m_ = L.dm_metrics(mk, rr, f"{name} {var} {lab}")
            base = s4raw["ret"] if var.startswith("S4") else L.dm_run(mk, pp0, q=0.1)[0]["ret"]
            dd, dt = L.diff_test(rr["ret"], base)
            sp, ic = E.spread_ic(pp["mom"], pp["fwd"], pp["uni"])
            rows4.append({"시장": name, "변형": var, "신호": lab, "연수익": m_["연수익(CAGR)"], "샤프": m_["샤프"], "최대낙폭": m_["최대낙폭"],
                          "연 회전율": m_.get("연 회전율(편도)"), "원래 12-1 대비(연)": dd, "원래 12-1 대비 t": dt,
                          "10분위 월(비용 전)": sp.mean(), "10분위 t": E.nw_t(sp)[1], "IC": ic.mean(), "IC t": E.nw_t(ic)[1]})
    print(name, "④ 끝", round(time.time() - t0), flush=True)

    # ---- ⑤ 볼린저 칼만 vs 원래: 앞/뒤 절반, 비용 2배
    zr, upr = B.features(mk, cf_source=raw)
    zk, upk = B.features(mk, cf_source=kal)
    for lab, (z, up) in [("원래", (zr, upr)), ("칼만", (zk, upk)), ("⑥ 원래 z + 칼만 200일선", (zr, upk)), ("칼만 z + 원래 200일선", (zk, upr))]:
        for pl, ex in [("전체", {}), ("앞(~2012)", dict(end=SPLIT - pd.Timedelta(days=1))), ("뒤(2013~)", dict(start=SPLIT)),
                       ("전체 비용 2배", dict(cost=mk["cost"] * 2)), ("전체 비용 0", dict(cost=0.0))]:
            if lab.startswith("칼만 z") and pl != "전체":
                continue
            r = B.run(mk, z, up, **ex)
            s = B.summarize(mk, r, f"{name} {lab} {pl}")
            s.update({"시장": name, "신호": lab, "구간": pl})
            (rows6 if lab.startswith(("⑥", "칼만 z")) else rows5).append(s)
    print(name, "⑤⑥ 끝", round(time.time() - t0), flush=True)

    # ---- ⑦ 양쪽 웨이블릿 늦게 쓰기
    w2 = L.denoised(mk, "wave2s")
    for lag in [0, 1, 20, 60]:
        P = w2.shift(lag)
        z, up = B.features(mk, cf_source=P)
        sp, ic, tv = B.xs_test(mk, z, up, cond=True)
        a = -(LC - np.log(P.astype("float64"))) / vol
        sp2, ic2, tv2 = xs(mk, a, allm)
        rows7.append({"시장": name, "늦춘 날": lag, "볼린저 −z 횡단면 bp": sp.mean() * 1e4, "볼린저 t": B.xs_stats(sp, ic)["t값"],
                      "잡음 되돌림 bp": sp2.mean() * 1e4, "잡음 되돌림 t": B.xs_stats(sp2, ic2)["t값"]})
    print(name, "⑦ 끝", round(time.time() - t0), flush=True)

pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 60)
for fn, rows in [("2_반전비교", rows1), ("2_파라미터", rows3), ("2_듀얼_12-0", rows4), ("2_볼린저_구간비용", rows5),
                 ("2_볼린저_섞기", rows6), ("2_양쪽웨이블릿_늦추기", rows7)]:
    df = pd.DataFrame(rows)
    df.to_csv(L.OUT / f"{fn}.csv", index=False, encoding="utf-8-sig")
    keep = [c for c in df.columns if c not in ("전략", "시작", "끝", "월 초과 평균(연)", "월 초과 t", "베타", "평균 보유 종목", "거래 수")]
    print("=====", fn)
    print(df[keep].round(3).to_string())
print("총", round(time.time() - t0), "초")
