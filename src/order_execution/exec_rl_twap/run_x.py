# -*- coding: utf-8 -*-
"""S-006 실행: python run_x.py check | round <이름> | oos | robust | us
회차별 결과는 results/회차별.csv 에 쌓인다(학습 내 평가 2025-01~06 만). 검증은 oos 에서 1번.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_x as S  # noqa: E402

RES = HERE / "results"
RES.mkdir(exist_ok=True)

# 회차별 설정 (시도 이름 → 설정). 'base' 는 비교 기준 계열.
CONFIGS = {
    "QL_기본": dict(actions="A0", feats=("inv",), reward="price"),
    # 보완1: 하나씩 바꿔 QL_기본과 비교 (+0.25bp 이상이면 유지)
    "QL_A1속도배수": dict(actions="A1", feats=("inv",), reward="price"),
    "QL_+가격거래량": dict(actions="A0", feats=("inv", "px", "vol"), reward="price"),
    "QL_충격만보상": dict(actions="A0", feats=("inv",), reward="impact"),
    "QL_학습100회": dict(actions="A0", feats=("inv",), reward="price", epochs=100),
    "QL_일정대비상태": dict(actions="A0", feats=("inv", "sched"), reward="price"),
    # 보완2: 보완1 유지분(가격·거래량 + 일정 대비 상태) 합친 것이 새 기준, 학습 방식 고치기
    "QL_합침": dict(actions="A0", feats=("inv", "px", "vol", "sched"), reward="price"),
    "QL_합침_배치512": dict(actions="A0", feats=("inv", "px", "vol", "sched"), reward="price", batch=512),
    "QL_합침_표본평균": dict(actions="A0", feats=("inv", "px", "vol", "sched"), reward="price", lr="count", batch=512),
    "QL_합침_표본평균_충격만": dict(actions="A0", feats=("inv", "px", "vol", "sched"), reward="impact", lr="count", batch=512),
    "QL_합침_표본평균_A1": dict(actions="A1", feats=("inv", "px", "vol", "sched"), reward="price", lr="count", batch=512),
    # 보완3: 새 기준 = QL_합침_표본평균_충격만
    "QL3_A1속도배수": dict(actions="A1", feats=("inv", "px", "vol", "sched"), reward="impact", lr="count", batch=512),
    "QL3_행동넓게": dict(actions="A0넓게", feats=("inv", "px", "vol", "sched"), reward="impact", lr="count", batch=512),
    "QL3_가격상태뺌": dict(actions="A0", feats=("inv", "vol", "sched"), reward="impact", lr="count", batch=512),
    "QL3_학습100회": dict(actions="A0", feats=("inv", "px", "vol", "sched"), reward="impact", lr="count", batch=512, epochs=100),
    # 보완3 유지분 둘(A1·가격 상태 뺌) 합친 것 — 학습 내 평가로 A1 단독과 비교해 최종 고름
    "QL_최종후보": dict(actions="A1", feats=("inv", "vol", "sched"), reward="impact", lr="count", batch=512),
}


def load(part=0.05, us=False):
    E, chk = S.prepare(us=us, part=part)
    return E, chk


def eval_fixed(E):
    n = len(E["Q"])
    out = {}
    out["TWAP"] = S.run_schedule(E, S.twap(n, 6))
    out["TWAP7"] = S.run_schedule(E, S.twap(n, 7))
    out["VWAP40"] = S.run_schedule(E, E["prof"])
    out["무작위"] = S.run_schedule(E, S.random_schedule(E))
    return out


def summarize(E, avgs, tag):
    base = avgs["TWAP"]
    rows = []
    for k, v in avgs.items():
        st, _ = S.compare(E, v, base)
        rows.append(dict(구간=tag, 방식=k, TWAP대비_bp=round(st["평균bp"], 3), t=round(st["t"], 2),
                         이긴날=round(st["이긴날"], 3), 실행손실_bp=round(S.shortfall(E, v), 2), 날수=st["날수"]))
    return rows


def cmd_check():
    t0 = time.time()
    E, chk = load()
    sp = S.split(E)
    chk.update({f"종목일_{k}": int(v.sum()) for k, v in sp.items()})
    # 구간 가격 검사: 구간 사이 수익률 상·하위
    P = E["P"]
    br = P[:, 1:] / P[:, :-1] - 1
    chk["구간사이_수익률_30pct초과"] = int((np.abs(br) > 0.30).sum())
    chk["구간사이_수익률_상위1"] = float(np.nanmax(br))
    chk["구간사이_수익률_하위1"] = float(np.nanmin(br))
    # 기준값 점검: 비용 산식 손계산 vs 엔진
    i = 0
    sig, V, Q, Pb = E["sig"][i], E["V"][i, 0], E["Q"][i], E["P"][i, 0]
    q = Q / 6
    hand = Pb * (1 - 0.5 * sig * np.sqrt(q / V))
    eng = S.exec_bucket(S.sub(E, np.arange(len(E["Q"])) == 0), 0, np.array([q]), np.array([0.0]), 0.5, 0.25)[0]
    chk["기준값_충격_손계산"] = float(hand)
    chk["기준값_충격_엔진"] = float(eng)
    chk["기준값_비용_1000만원"] = "1,000만원 × (0.5 × σ × √(q/V)) — 손계산과 엔진 일치 여부 위 두 값"
    sys.path.insert(0, str(HERE.parents[2] / "quant"))
    import data_v  # S-004 의 규칙 9 점검 (load() 동일가중 vs 코스피)
    for k, v in data_v.baseline_check().items():
        chk[f"기준값_{k}"] = v
    pd.Series(chk).to_csv(RES / "데이터검사.csv", encoding="utf-8-sig", header=["값"])
    for k, v in chk.items():
        print(f"{k}: {v}")
    print(f"시간 {time.time() - t0:.0f}초")


def run_round(names, tag):
    E, _ = load()
    sp = S.split(E)
    Ef, Ei = S.sub(E, sp["fit"]), S.sub(E, sp["ins"])
    avgs = eval_fixed(Ei)
    rows = []
    for nm in names:
        cfg = CONFIGS[nm]
        t0 = time.time()
        m = S.QL(**cfg).fit(Ef)
        F = m.schedule(Ei)
        avgs[nm] = S.run_schedule(Ei, F, m.eta, m.gam)
        np.save(RES / f"Q_{nm}.npy", m.Q)
        pd.DataFrame(F.mean(0)[None], columns=[f"b{b}" for b in range(7)], index=[nm]).to_csv(
            RES / f"평균일정_{nm}.csv", encoding="utf-8-sig")
        print(f"{nm}: 학습 {time.time() - t0:.0f}초, 평균 일정 {np.round(F.mean(0), 3)}")
    rows = summarize(Ei, avgs, "학습내평가")
    df = pd.DataFrame(rows)
    df.insert(0, "회차", tag)
    fn = RES / "회차별.csv"
    old = pd.read_csv(fn) if fn.exists() else pd.DataFrame()
    pd.concat([old, df]).to_csv(fn, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


if __name__ == "__main__" and sys.argv[1] == "check":
    cmd_check()


# ---------------- 검증(맨 끝 1번) · 강건성 · 미국 ----------------
FINAL = "QL_최종후보"
N_TRIALS = 18   # QL 설정 16 + TWAP7 + VWAP40 (무작위는 대조라 안 셈)


def bonf_t(n=N_TRIALS):
    from scipy.stats import norm
    return float(norm.ppf(1 - 0.025 / n))


def fit_final(Etr, **over):
    cfg = dict(CONFIGS[FINAL])
    cfg.update(over)
    return S.QL(**cfg).fit(Etr)


def decompose(E, F, eta, gam):
    """TWAP 대비 차이 = 가격 시점 몫(충격 0 으로 계산) + 충격 몫(나머지)"""
    n = len(E["Q"])
    tw = S.twap(n, 6)
    a_full = S.run_schedule(E, F, eta, gam) / S.run_schedule(E, tw, eta, gam) - 1
    a_time = S.run_schedule(E, F, 0, 0) / S.run_schedule(E, tw, 0, 0) - 1
    return float(np.mean(a_full) * 1e4), float(np.mean(a_time) * 1e4), float(np.mean(a_full - a_time) * 1e4)


def cmd_oos():
    E, _ = load()
    sp = S.split(E)
    Etr, Eo = S.sub(E, sp["fit"] | sp["ins"]), S.sub(E, sp["oos"])
    m = fit_final(Etr)
    F = m.schedule(Eo)
    np.save(RES / "Q_최종_학습전체.npy", m.Q)
    avgs = eval_fixed(Eo)
    avgs["QL_최종"] = S.run_schedule(Eo, F, m.eta, m.gam)
    m2 = fit_final(S.sub(E, sp["fit"]))
    avgs["QL_최종_학습적합만"] = S.run_schedule(Eo, m2.schedule(Eo), m2.eta, m2.gam)
    rows = summarize(Eo, avgs, "검증")
    df = pd.DataFrame(rows)
    # Q-러닝 vs VWAP40 짝 비교
    st, sv = S.compare(Eo, avgs["QL_최종"], avgs["VWAP40"])
    extra = dict(QL대비VWAP40_bp=st["평균bp"], QL대비VWAP40_t=st["t"], QL대비VWAP40_이긴날=st["이긴날"],
                 보정문턱_t=bonf_t(), 시도횟수=N_TRIALS)
    full, tim, imp = decompose(Eo, F, m.eta, m.gam)
    extra.update(분해_전체bp=full, 분해_가격시점bp=tim, 분해_충격bp=imp)
    fv = Eo["prof"]
    full, tim, imp = decompose(Eo, fv, m.eta, m.gam)
    extra.update(VWAP40분해_전체bp=full, VWAP40분해_가격시점bp=tim, VWAP40분해_충격bp=imp)
    # 날짜별 Δ 상·하위 5일, 연·반기별
    _, s_ql = S.compare(Eo, avgs["QL_최종"], avgs["TWAP"])
    _, s_vw = S.compare(Eo, avgs["VWAP40"], avgs["TWAP"])
    day = pd.DataFrame({"QL_최종": s_ql, "VWAP40": s_vw, "QL−VWAP40": sv})
    day.to_csv(RES / "검증_날짜별.csv", encoding="utf-8-sig")
    extra["QL_상위5일"] = "; ".join(f"{d.date()} {v:.1f}" for d, v in s_ql.nlargest(5).items())
    extra["QL_하위5일"] = "; ".join(f"{d.date()} {v:.1f}" for d, v in s_ql.nsmallest(5).items())
    per = day.groupby(day.index.to_period("Q")).mean().round(2)
    per.to_csv(RES / "검증_분기별.csv", encoding="utf-8-sig")
    sched = pd.DataFrame({"QL_최종": F.mean(0), "VWAP40": fv.mean(0), "실제비율": (Eo["V"] / Eo["V"].sum(1, keepdims=True)).mean(0)},
                         index=["09", "10", "11", "12", "13", "14", "동시호가"])
    sched.to_csv(RES / "검증_평균일정.csv", encoding="utf-8-sig")
    df.to_csv(RES / "검증_요약.csv", index=False, encoding="utf-8-sig")
    pd.Series(extra).to_csv(RES / "검증_추가.csv", encoding="utf-8-sig", header=["값"])
    np.save(RES / "검증_일정_QL.npy", F)
    print(df.to_string(index=False))
    for k, v in extra.items():
        print(k, v if isinstance(v, str) else round(v, 3))
    print(per.to_string())
    print(sched.round(3).to_string())


def _one(E, sp, tag, part=0.05, eta=0.5, gam=0.25, seed=42):
    Etr, Eo = S.sub(E, sp["fit"] | sp["ins"]), S.sub(E, sp["oos"])
    m = fit_final(Etr, eta=eta, gam=gam, seed=seed)
    n = len(Eo["Q"])
    tw = S.run_schedule(Eo, S.twap(n, 6), eta, gam)
    vw = S.run_schedule(Eo, Eo["prof"], eta, gam)
    ql = S.run_schedule(Eo, m.schedule(Eo), eta, gam)
    a, _ = S.compare(Eo, ql, tw)
    b, _ = S.compare(Eo, vw, tw)
    c, _ = S.compare(Eo, ql, vw)
    return dict(시험=tag, QL_TWAP대비bp=round(a["평균bp"], 2), QL_t=round(a["t"], 2), VWAP40_TWAP대비bp=round(b["평균bp"], 2),
                QL_VWAP40대비bp=round(c["평균bp"], 2), QL_VWAP40대비t=round(c["t"], 2), TWAP_실행손실bp=round(S.shortfall(Eo, tw), 1))


def cmd_robust():
    rows = []
    E, _ = load()
    sp = S.split(E)
    rows.append(_one(E, sp, "최종(η0.5·γ0.25·주문5%)"))
    for sd in [1, 2, 3, 4]:
        rows.append(_one(E, sp, f"시드 {sd}", seed=sd))
    rows.append(_one(E, sp, "일시 충격 절반 η0.25", eta=0.25))
    rows.append(_one(E, sp, "일시 충격 2배 η1.0", eta=1.0))
    rows.append(_one(E, sp, "영구 충격 없음 γ0", gam=0))
    for pt in [0.01, 0.10]:
        E2, _ = load(part=pt)
        rows.append(_one(E2, S.split(E2), f"주문 {int(pt * 100)}%", part=pt))
    # 검증 앞·뒤 절반 (최종 설정)
    E3 = E
    d = pd.DatetimeIndex(E3["d"])
    mid = pd.Timestamp("2026-03-01")
    for nm, msk in [("검증 앞(2025-07~2026-02)", (d > S.VAL_END) & (d < mid)), ("검증 뒤(2026-03~10)", d >= mid)]:
        sp2 = dict(fit=sp["fit"], ins=sp["ins"], oos=msk)
        rows.append(_one(E3, sp2, nm))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "강건성.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


def cmd_us():
    E, chk = load(us=True)
    sp = S.split(E)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in chk.items()}, {k: int(v.sum()) for k, v in sp.items()})
    r = _one(E, sp, "미국 400 티커(생존편향)")
    pd.DataFrame([r]).to_csv(RES / "미국_검증.csv", index=False, encoding="utf-8-sig")
    pd.Series(chk).to_csv(RES / "미국_데이터검사.csv", encoding="utf-8-sig", header=["값"])
    print(r)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "oos":
        cmd_oos()
    elif c == "robust":
        cmd_robust()
    elif c == "us":
        cmd_us()
    elif c == "round":
        run_round(sys.argv[3].split(","), sys.argv[2])
