# -*- coding: utf-8 -*-
"""보완 1 = 2회차 (결과기록 ⑤ '보완 1' ①~⑧)
① 요인 회귀(+저변동 요인)·예측과 60일 변동성 순위 상관·특징 중요도(고정 vs 트리플 배리어)
② 월 표본 CV 비교(겹침 적음) — 섞은 / 섞지 않은 / purged / walk-forward
③ 평균 고유도 가중  ④ 트리플 배리어 초과 경로·선 폭 2σ  ⑤ 로지스틱·단순 규칙  ⑥ 이동 8년 창  ⑦ 버퍼(상위 30% 안이면 유지)
⑧ 모든 변형: 앞(2005~2012)/뒤(2013~2026), 비용 2배
출력: results/2_*.csv, work/pred2_*.pkl, work/log2.txt
"""
import sys
import time

import numpy as np
import pandas as pd

import cv_bt as C
import ml_cv as M

sys.stdout.reconfigure(encoding="utf-8")
E = M.E
t0 = time.time()
ST, FR, CV, IMP = [], [], [], []


def p(s):
    print(s, flush=True)


def ic_of(d, s, r):
    g = pd.DataFrame({"d": d, "s": s, "r": r})
    ic = g.groupby("d").apply(lambda x: x["s"].rank().corr(x["r"].rank()) if len(x) > 20 else np.nan).dropna()
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic))


for name in ["KR", "US"]:
    mk = M.market(name)
    cidx = mk["C"].index
    f, fcols = C.factors(mk)
    ev = M.event_dates(mk, "W")
    X = M.price_features(mk, ev)
    tb = pd.read_pickle(M.WORK / f"tb_W_{name}.pkl")
    fx = pd.read_pickle(M.WORK / f"fx_W_{name}.pkl")
    fwd = fx[["d", "code", "ret"]].rename(columns={"ret": "fwd"})
    ew = None
    p(f"=== {name} ({time.time() - t0:.0f}초)")

    def run(tag, db, buffer=None, score="p"):
        global ew
        mm = C.month_points(db) if score == "p" else db
        W, WS = C.weights_from(mm, score=score, buffer=buffer)
        if ew is None:
            ew = C.ew_ret(mk, min(W))
        out = []
        for cm in (1.0, 2.0):
            met, res = C.evaluate(mk, W, WS, ew, name, tag, cost_mult=cm)
            out.append((met, res))
            ST.append(met)
        met, res = out[0]
        fr = C.freg(res["ret"], f, fcols)
        fr.update({"시장": name, "설정": tag})
        FR.append(fr)
        p(f"  {tag}: 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} MDD {met['최대낙폭']:.0%} 변동성 {met['변동성']:.1%} | 동일가중 대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) "
          f"앞 {met['앞 연수익']:.1%}(t {met['앞 동일가중 대비 t']:.2f}) 뒤 {met['뒤 연수익']:.1%}(t {met['뒤 동일가중 대비 t']:.2f}) | 회전율 {met['연 회전율(편도)']:.1f} 비용2배 {out[1][0]['연수익(CAGR)']:.1%} "
          f"| 롱숏 월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) | 요인 알파 {fr['알파(연)']:+.1%}(t {fr['알파t']:.2f}) LVOL {fr['LVOL']:+.2f}(t {fr['LVOL_t']:.1f})")
        return met

    # ---- 1회차 예측 재사용(고정·트리플 배리어)
    pr = {}
    for lab in ["고정 기간", "트리플 배리어"]:
        db = pd.read_pickle(M.WORK / f"pred1_{name}_{lab}.pkl")
        pr[lab] = db
        run(f"{lab} (1회차)", db)
        # 예측과 60일 변동성 순위 상관
        cr = db.dropna(subset=["p"]).groupby("d").apply(lambda g: g["p"].rank().corr(g["vol60"].rank())).mean()
        IMP.append({"시장": name, "설정": lab, "항목": "예측과 60일 변동성 순위 상관(날짜 평균)", "값": cr})
        p(f"    예측 vs 60일 변동성 순위 상관 {cr:+.2f}")
    # ① 특징 중요도: 2025년 학습 모델(2001~2024 학습)
    for lab, lb in [("고정 기간", fx), ("트리플 배리어", tb)]:
        df = C.labeled(X, lb)
        tr = df[(df["d"] >= "2001-01-01") & (df["t1"] < "2024-12-20")]
        m = C.lgb_fit(tr[M.FEATS].values, tr["y"].values)
        imp = pd.Series(m.booster_.feature_importance("gain"), index=M.FEATS)
        imp = imp / imp.sum()
        for k, v in imp.sort_values(ascending=False).items():
            IMP.append({"시장": name, "설정": lab, "항목": f"특징 중요도(이득 비중) {k}", "값": v})
        p(f"    {lab} 중요도 상위: " + ", ".join(f"{k} {v:.0%}" for k, v in imp.sort_values(ascending=False).iloc[:5].items()))

    # ③ 고유도 가중
    df_tb = C.labeled(X, tb)
    w = M.avg_uniqueness(df_tb, cidx)
    db = C.wf_predict(df_tb, cidx, weights=w)
    db.to_pickle(M.WORK / f"pred2_{name}_tb_w.pkl")
    run("트리플 배리어 + 고유도 가중", db)
    # ④ 초과 경로·2σ
    tbx = M.triple_barrier(mk, ev, h=21, excess=True)
    tbx.to_pickle(M.WORK / f"tbx_W_{name}.pkl")
    db = C.wf_predict(C.labeled(X, tbx), cidx)
    db.to_pickle(M.WORK / f"pred2_{name}_tbx.pkl")
    run("트리플 배리어 초과 경로", db)
    tb2 = M.triple_barrier(mk, ev, h=21, pt=2.0, sl=2.0)
    vc = tb2["hit"].value_counts(normalize=True)
    p(f"    2σ 레이블: 위 {vc.get(1, 0):.1%} 아래 {vc.get(-1, 0):.1%} 시간 {vc.get(0, 0):.1%}")
    db = C.wf_predict(C.labeled(X, tb2), cidx)
    db.to_pickle(M.WORK / f"pred2_{name}_tb2.pkl")
    run("트리플 배리어 선 폭 2σ", db)
    # ⑤ 로지스틱·단순 규칙
    db = C.wf_predict(df_tb, cidx, fit=C.logit_fit)
    db.to_pickle(M.WORK / f"pred2_{name}_tb_logit.pkl")
    run("트리플 배리어 로지스틱", db)
    mm = C.month_points(pr["트리플 배리어"]).copy()
    mm["rule"] = ((1 - mm["r21"]) + (1 - mm["vol60"])) / 2
    run("단순 규칙(−21일 수익·−60일 변동성 순위 평균)", mm, score="rule")
    mm["lv"] = 1 - mm["vol60"]
    run("단순 규칙(−60일 변동성만)", mm, score="lv")
    # ⑥ 이동 8년
    db = C.wf_predict(df_tb, cidx, window=8, years=range(2009, 2027))
    db.to_pickle(M.WORK / f"pred2_{name}_tb_roll8.pkl")
    run("트리플 배리어 이동 8년 창(2009~)", db)
    # ⑦ 버퍼
    run("트리플 배리어 + 버퍼(상위 30% 안이면 유지)", pr["트리플 배리어"], buffer=0.3)
    run("고정 기간 + 버퍼", pr["고정 기간"], buffer=0.3)

    # ② 월 표본 CV
    evm = M.event_dates(mk, "M")
    Xm = M.price_features(mk, evm)
    for lab, lb in [("고정 기간", M.fixed_label(mk, evm)), ("트리플 배리어", M.triple_barrier(mk, evm))]:
        df = C.labeled(Xm, lb)
        dev = df[(df["d"] >= "2001-01-01") & (df["d"] < "2013-01-01")].reset_index(drop=True)
        Xd, yd = dev[M.FEATS].values, dev["y"].values
        for cvlab, gen in [("섞은 K-fold", M.shuffled_kfold(len(dev), 5)),
                           ("섞지 않은 K-fold", M.PurgedKFold(5, 0.0, purge=False).split(dev["d"], dev["t1"])),
                           ("purged K-fold", M.PurgedKFold(5, 0.01).split(dev["d"], dev["t1"]))]:
            a, oof = [], np.full(len(dev), np.nan)
            for tr, te in gen:
                m = C.lgb_fit(Xd[tr], yd[tr])
                oof[te] = m.predict_proba(Xd[te])[:, 1]
                a.append(M.auc(yd[te], oof[te]))
            icm, ict = ic_of(dev["d"].values, oof, dev["ret"].values)
            CV.append({"시장": name, "표본": "월", "레이블": lab, "검증": cvlab, "AUC": np.mean(a), "IC(자기 레이블 수익)": icm, "IC t": ict})
            p(f"  [월 표본·{lab}] {cvlab}: AUC {np.mean(a):.4f}, IC {icm:.3f}(t {ict:.1f})")
        dbm = C.wf_predict(df, cidx, years=range(2005, 2027))
        for seg, s0, s1 in [("walk-forward 2005~2012", "2005", "2013"), ("walk-forward 2013~2026", "2013", "2027")]:
            s = dbm[(dbm["d"] >= s0) & (dbm["d"] < s1) & dbm["p"].notna()]
            icm, ict = ic_of(s["d"].values, s["p"].values, s["ret"].values)
            CV.append({"시장": name, "표본": "월", "레이블": lab, "검증": seg, "AUC": M.auc(s["y"], s["p"]), "IC(자기 레이블 수익)": icm, "IC t": ict})
            p(f"  [월 표본·{lab}] {seg}: AUC {M.auc(s['y'], s['p']):.4f}, IC {icm:.3f}(t {ict:.1f})")
    p(f"  ({time.time() - t0:.0f}초)")
    pd.DataFrame(ST).to_csv(M.OUT / "2_변형.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(FR).to_csv(M.OUT / "2_요인회귀.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(CV).to_csv(M.OUT / "2_월표본_CV.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(IMP).to_csv(M.OUT / "2_중요도_변동성상관.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
