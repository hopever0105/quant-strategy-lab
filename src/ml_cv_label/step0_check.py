# -*- coding: utf-8 -*-
"""0단계: 공용 코드 기준값 점검(규칙 9) + ml_cv 모듈 점검 + 데이터 검사
① 한국: 유니버스 동일가중(월말) vs 코스피 연수익 차이, 이전 기록(denoise_lab·dual_momentum 2.1%)과 재현 / 수정주가 보정 건수
② 미국: SPY 매수 후 보유 엔진 vs 직접, 동일가중 재현(10.4%)
③ 거래비용: 1,000만 원 매수 비용 엔진 vs 직접
④ 모듈: 트리플 배리어 손계산 대조(무작위 30건), purge 뒤 학습·검증 레이블 겹침 0, 보통 K-fold 겹침 수
⑤ 가짜 자료(예측력 0) 누수 시연: 느리게 변하는 특징 + 21일 겹치는 레이블 → 섞은 K-fold / 섞지 않은 K-fold / purged / walk-forward AUC
⑥ 데이터 검사: 유니버스 안 가격제한폭 초과, 일간 수익 상·하위 5, 레이블 분포
출력: results/0_*.csv, work/log0.txt
"""
import sys
import time

import numpy as np
import pandas as pd

import ml_cv as M

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(M.STRAT / "denoise_lab"))
import dn_lib as L   # noqa: E402  (month_ends·uni_at·dm_prep·ew_uni 재사용)

E = M.E
t0 = time.time()
CHK, DCHK = [], []


def p(s):
    print(s, flush=True)


def cagr(r):
    r = r.dropna()
    return (1 + r).prod() ** (252 / len(r)) - 1


for name in ["KR", "US"]:
    mk = M.market(name)
    p(f"=== {name}: {mk['U'].index[0].date()} ~ {mk['U'].index[-1].date()}, 종목 {mk['U'].shape[1]}, 보정 {mk.get('n_breaks')}")
    pp = L.dm_prep(mk, mk["C"].ffill())
    ew = L.ew_uni(mk, pp)["ret"]
    b = mk["bench"].reindex(ew.index).fillna(0)
    ye = (1 + ew).groupby(ew.index.year).prod() - 1
    yb = (1 + b).groupby(b.index.year).prod() - 1
    dif = ye - yb
    prev = 0.021 if name == "KR" else 0.104
    CHK.append({"시장": name, "점검": f"유니버스 동일가중 연수익(이전 {prev:.1%})", "이번": round(cagr(ew), 4), "기준": prev, "통과": abs(cagr(ew) - prev) < 0.0015})
    CHK.append({"시장": name, "점검": f"동일가중 − {mk['bench_name']} 연수익 차 평균·상관", "이번": round(dif.mean(), 4), "기준": round(ye.corr(yb), 2),
                "통과": ye.corr(yb) > 0.7})
    # 지수 매수 후 보유: 엔진 vs 직접
    R2 = pd.DataFrame({"IDX": mk["bench"]}).astype("float64")
    st = R2.index[R2.index >= mk["U"].index[0]][0]
    res = E.backtest(R2.loc[st:], mk["rf"], {st: pd.Series(1.0, index=["IDX"])}, cost=0.0)
    direct = cagr(mk["bench"].loc[st:].iloc[1:])
    CHK.append({"시장": name, "점검": f"{mk['bench_name']} 매수 후 보유 엔진 vs 직접", "이번": round(cagr(res["ret"]), 4), "기준": round(direct, 4),
                "통과": abs(cagr(res["ret"]) - direct) < 0.00005})
    # 비용
    c = mk["cost"]
    res2 = E.backtest(R2.loc[st:], mk["rf"], {st: pd.Series(1.0, index=["IDX"])}, cost=c)
    eng = (1 + res["ret"].iloc[0]) - (1 + res2["ret"].iloc[0])
    eng_won = eng / (1 + res["ret"].iloc[0]) * 1e7
    CHK.append({"시장": name, "점검": "1,000만 원 매수 비용(원) 엔진 vs 직접", "이번": round(eng_won), "기준": round(1e7 * c), "통과": abs(eng_won - 1e7 * c) < 1})
    for r in CHK[-4:]:
        p(f"  {r['점검']}: {r['이번']} / {r['기준']} → {'통과' if r['통과'] else '실패'}")

    # 데이터 검사
    U = mk["U"]
    Rv = mk["R"].reindex(U.index).where(U)
    if name == "KR":
        lim = pd.Series(np.where(U.index < pd.Timestamp("2015-06-15"), 0.15, 0.30), index=U.index)
        over = (Rv.abs().gt(lim + 0.005, axis=0)).sum().sum()
        DCHK.append({"시장": name, "항목": "유니버스 안 가격제한폭 초과(+0.5%p 여유)", "값": int(over)})
    else:
        DCHK.append({"시장": name, "항목": "유니버스 안 하루 ±50% 초과", "값": int((Rv.abs() > 0.5).sum().sum())})
    s = Rv.stack()
    top = s.nlargest(5)
    bot = s.nsmallest(5)
    DCHK.append({"시장": name, "항목": "종목 일간 수익 상위 5", "값": ", ".join(f"{a.date()} {b} {v:+.0%}" for (a, b), v in top.items())})
    DCHK.append({"시장": name, "항목": "종목 일간 수익 하위 5", "값": ", ".join(f"{a.date()} {b} {v:+.0%}" for (a, b), v in bot.items())})
    for r in DCHK[-3:]:
        p(f"  {r['항목']}: {r['값']}")

    # ④ 트리플 배리어 손계산 대조
    ev = M.event_dates(mk, "W")
    ev = ev[(ev >= pd.Timestamp("2001-01-01"))]
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(ev[:-10], 6, replace=False))
    lb = M.triple_barrier(mk, pick, h=21)
    CF = mk["C"].ffill().astype("float64")
    vol = mk["R"].astype("float64").rolling(20, min_periods=15).std()
    smp = lb.sample(30, random_state=1)
    bad = 0
    for _, r in smp.iterrows():
        i = CF.index.get_loc(r["d"]) + 1
        base = CF[r["code"]].iloc[i]
        w = vol.loc[r["d"], r["code"]] * np.sqrt(21)
        yy, tt, rr = None, None, None
        for k in range(1, 22):
            x = CF[r["code"]].iloc[i + k] / base - 1
            if x >= w or x <= -w:
                yy, tt, rr = (1 if x >= w else -1), CF.index[i + k], x
                break
        if yy is None:
            x = CF[r["code"]].iloc[i + 21] / base - 1
            yy, tt, rr = int(np.sign(x)), CF.index[i + 21], x
        if not (yy == r["y"] and tt == r["t1"] and abs(rr - r["ret"]) < 1e-9):
            bad += 1
    CHK.append({"시장": name, "점검": "트리플 배리어 손계산 대조 30건 불일치 수", "이번": bad, "기준": 0, "통과": bad == 0})
    p(f"  트리플 배리어 손계산 불일치 {bad}/30")

    # purge 점검(월 표본 2000~ 전체로)
    evm = M.event_dates(mk, "W")
    lbw = M.triple_barrier(mk, evm, h=21)
    lbw.to_pickle(M.WORK / f"tb_W_{name}.pkl")
    ov_p, ov_k = [], []
    for tr, te in M.PurgedKFold(5, 0.01).split(lbw["d"], lbw["t1"]):
        ov_p.append(M.check_no_overlap(lbw["d"], lbw["t1"], tr, te))
    for tr, te in M.PurgedKFold(5, 0.0, purge=False).split(lbw["d"], lbw["t1"]):
        ov_k.append(M.check_no_overlap(lbw["d"], lbw["t1"], tr, te))
    wf = [M.check_no_overlap(lbw["d"], lbw["t1"], tr, te) for tr, te, y in M.walk_forward(lbw["d"], lbw["t1"], range(2005, 2027), cidx=mk["C"].index)]
    CHK.append({"시장": name, "점검": "purged K-fold 학습·검증 레이블 겹침(5겹 합)", "이번": sum(ov_p), "기준": 0, "통과": sum(ov_p) == 0})
    CHK.append({"시장": name, "점검": "walk-forward 학습·검증 레이블 겹침(해마다 합)", "이번": sum(wf), "기준": 0, "통과": sum(wf) == 0})
    CHK.append({"시장": name, "점검": "참고: 섞지 않은 보통 K-fold 겹침 표본 수", "이번": sum(ov_k), "기준": "-", "통과": True})
    p(f"  겹침: purged {sum(ov_p)}, walk-forward {sum(wf)}, 보통 K-fold {sum(ov_k)}")
    vc = lbw["hit"].value_counts(normalize=True)
    DCHK.append({"시장": name, "항목": "주간 트리플 배리어(h21, 1σ√h) 표본 수·위/아래/시간 비율·평균 보유일",
                 "값": f"{len(lbw):,}개, 위 {vc.get(1, 0):.1%} / 아래 {vc.get(-1, 0):.1%} / 시간 {vc.get(0, 0):.1%}, 평균 {lbw['days'].mean():.1f}일"})
    uq = M.avg_uniqueness(lbw, mk["C"].index)
    DCHK.append({"시장": name, "항목": "평균 고유도(겹침 반영 표본 가중)", "값": f"{uq.mean():.3f}"})
    p(f"  {DCHK[-2]['값']}, 평균 고유도 {uq.mean():.3f}")

# ⑤ 가짜 자료 누수 시연
p("=== 가짜 자료 누수 시연")
import lightgbm as lgb   # noqa: E402
rng = np.random.default_rng(42)
T, N, H = 3000, 40, 21
dates = pd.bdate_range("2000-01-03", periods=T + H + 300)
rows = []
for j in range(N):
    r = rng.normal(0, 0.02, len(dates))
    slow = pd.Series(rng.normal(0, 1, len(dates))).cumsum().rolling(60, min_periods=1).mean().values   # 느리게 변하는 특징(예측력 0)
    mom = pd.Series(r).rolling(21).sum().values
    fwd = pd.Series(r[::-1]).rolling(H).sum().values[::-1]
    fwd = np.concatenate([fwd[1:], [np.nan]])                                                           # t+1 ~ t+H
    for t in range(300, 300 + T):
        rows.append((dates[t], j, slow[t], mom[t], 1 if fwd[t] > 0 else 0, dates[t + H]))
fk = pd.DataFrame(rows, columns=["d", "code", "slow", "mom", "y", "t1"]).sort_values(["d", "code"]).reset_index(drop=True)
Xf, yf = fk[["slow", "mom"]].values, fk["y"].values
prm = dict(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=50, verbose=-1, random_state=0)
SYN = []
for lab, gen in [("섞은 K-fold", M.shuffled_kfold(len(fk), 5)),
                 ("섞지 않은 K-fold(purge 없음)", M.PurgedKFold(5, 0.0, purge=False).split(fk["d"], fk["t1"])),
                 ("purged K-fold + embargo 1%", M.PurgedKFold(5, 0.01).split(fk["d"], fk["t1"]))]:
    a = []
    for tr, te in gen:
        m = lgb.LGBMClassifier(**prm).fit(Xf[tr], yf[tr])
        a.append(M.auc(yf[te], m.predict_proba(Xf[te])[:, 1]))
    SYN.append({"방법": lab, "AUC 평균": np.mean(a), "AUC 최소": np.min(a), "AUC 최대": np.max(a)})
    p(f"  {lab}: AUC {np.mean(a):.3f} ({np.min(a):.3f}~{np.max(a):.3f})")
a = []
yrs = sorted(set(fk["d"].dt.year))[3:]
for tr, te, y in M.walk_forward(fk["d"], fk["t1"], yrs, cidx=dates):
    m = lgb.LGBMClassifier(**prm).fit(Xf[tr], yf[tr])
    a.append(M.auc(yf[te], m.predict_proba(Xf[te])[:, 1]))
SYN.append({"방법": "walk-forward(확장, 해마다)", "AUC 평균": np.mean(a), "AUC 최소": np.min(a), "AUC 최대": np.max(a)})
p(f"  walk-forward: AUC {np.mean(a):.3f} ({np.min(a):.3f}~{np.max(a):.3f})")

pd.DataFrame(CHK).to_csv(M.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(M.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(SYN).to_csv(M.OUT / "0_가짜자료_누수시연.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
