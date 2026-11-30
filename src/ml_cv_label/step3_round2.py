# -*- coding: utf-8 -*-
"""보완 2 = 3회차 (결과기록 ⑤ '보완 2' ①~⑥)
① 후보 = 트리플 배리어 + 고유도 가중 + 버퍼 30% (한국·미국), 시드 0·1·2, 비용 2배, 2025 제외, 요인 회귀, 연도별
② 변동성 중립: 월말마다 60일 변동성 5분위 안에서 예측 순위 → 상위 10%·롱숏 (모델이 저변동 말고 아는 것)
③ 학습 창 공정 비교(2009~ 같은 기간): 확장 vs 이동 8년
④ 누수 나누기(주간, 개발 2001~2012, 고정 레이블): 행 섞기 / 날짜 묶음 섞기(같은 날은 한 묶음) / 시간 순서
⑤ embargo 0·1%·5% (한국 주간 개발 구간, 고정 레이블)
⑥ 한국 롱숏 분해: 상위 − 동일가중, 동일가중 − 하위 (비용 전 월)
출력: results/3_*.csv, work/pred3_*.pkl, work/log3.txt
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
ST, FR, CV, YR, DEC = [], [], [], {}, []


def p(s):
    print(s, flush=True)


def seed_fit(seed):
    prm = dict(C.PRM, random_state=seed)
    return lambda X, y, w=None: C.lgb_fit(X, y, w, prm=prm)


def excl_year(r, y):
    r = r[r.index.year != y]
    return (1 + r).prod() ** (252 / len(r)) - 1


def run(mk, name, tag, mm, ew, f, fcols, score="p", buffer=None, extra=True):
    W, WS = C.weights_from(mm, score=score, buffer=buffer)
    met, res = C.evaluate(mk, W, WS, ew, name, tag)
    met2, _ = C.evaluate(mk, W, WS, ew, name, tag, cost_mult=2.0)
    met["비용 2배 연수익"] = met2["연수익(CAGR)"]
    met["2025 제외 연수익"] = excl_year(res["ret"], 2025)
    fr = C.freg(res["ret"], f, fcols)
    met["요인 알파"], met["요인 알파 t"], met["LVOL 노출"] = fr["알파(연)"], fr["알파t"], fr["LVOL"]
    fr.update({"시장": name, "설정": tag})
    FR.append(fr)
    ST.append(met)
    p(f"  {tag}: 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} MDD {met['최대낙폭']:.0%} | 동일가중 대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) "
      f"앞 t {met['앞 동일가중 대비 t']:.2f} 뒤 t {met['뒤 동일가중 대비 t']:.2f} | 회전율 {met['연 회전율(편도)']:.1f} 비용2배 {met['비용 2배 연수익']:.1%} 2025제외 {met['2025 제외 연수익']:.1%} "
      f"| 롱숏 월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) | 요인 알파 {fr['알파(연)']:+.1%}(t {fr['알파t']:.2f}) LVOL {fr['LVOL']:+.2f}")
    return met, res, W, WS


def date_group_kfold(d, n=5, seed=0):
    dv = pd.DatetimeIndex(d).values
    ud = np.unique(dv)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ud))
    for g in np.array_split(perm, n):
        te = np.isin(dv, ud[g])
        yield np.where(~te)[0], np.where(te)[0]


for name in ["KR", "US"]:
    mk = M.market(name)
    cidx = mk["C"].index
    f, fcols = C.factors(mk)
    ev = M.event_dates(mk, "W")
    X = M.price_features(mk, ev)
    tb = pd.read_pickle(M.WORK / f"tb_W_{name}.pkl")
    df_tb = C.labeled(X, tb)
    w = M.avg_uniqueness(df_tb, cidx)
    p(f"=== {name} ({time.time() - t0:.0f}초)")

    # ① 후보: 시드 3개
    preds = []
    for sd in [0, 1, 2]:
        fn = M.WORK / f"pred3_{name}_tbw_s{sd}.pkl"
        if sd == 0 and (M.WORK / f"pred2_{name}_tb_w.pkl").exists():
            db = pd.read_pickle(M.WORK / f"pred2_{name}_tb_w.pkl")
        elif fn.exists():
            db = pd.read_pickle(fn)
        else:
            db = C.wf_predict(df_tb, cidx, fit=seed_fit(sd), weights=w)
            db.to_pickle(fn)
        preds.append(db)
    mm0 = C.month_points(preds[0])
    ew = C.ew_ret(mk, mm0["d"].min())
    outs = []
    for sd, db in enumerate(preds):
        mm = C.month_points(db)
        met, res, W, WS = run(mk, name, f"후보 시드 {sd}", mm, ew, f, fcols, buffer=0.3)
        outs.append(res)
    avg = preds[0][["d", "code"] + M.FEATS].copy()
    avg["p"] = np.mean([d["p"].values for d in preds], axis=0)
    mma = C.month_points(avg)
    met, res, W, WS = run(mk, name, "후보 시드 평균 예측", mma, ew, f, fcols, buffer=0.3)
    YR[f"{name} 후보(시드 평균)"] = (1 + res["ret"]).groupby(res["ret"].index.year).prod() - 1
    YR[f"{name} 동일가중"] = (1 + ew).groupby(ew.index.year).prod() - 1
    b = mk["bench"].reindex(ew.index).fillna(0)
    YR[f"{name} 지수"] = (1 + b).groupby(b.index.year).prod() - 1
    pd.to_pickle({"res": res, "ew": ew}, M.WORK / f"bt3_{name}_cand.pkl")
    # ⑥ 롱숏 분해
    Rr = mk["R"].astype("float64").fillna(0.0)
    end = mk["U"].index[-1]
    top = E.backtest(Rr, mk["rf"], W, cost=0.0, end=end)["ret"]
    bot = E.backtest(Rr, mk["rf"], WS, cost=0.0, end=end)["ret"]
    ewg = C.ew_ret(dict(mk, cost=0.0), mm0["d"].min()) if False else ew
    tm, bm, em = E.to_month(top), E.to_month(bot), E.to_month(ew.reindex(top.index).fillna(0))
    for lab, s in [("상위 − 동일가중", tm - em), ("동일가중 − 하위", em - bm), ("상위 − 하위", tm - bm)]:
        m_, t_ = E.nw_t(s.dropna())
        DEC.append({"시장": name, "다리": lab, "월평균(비용 전, 동일가중은 비용 후)": m_, "t": t_})
        p(f"    롱숏 분해 {lab}: 월 {m_:+.2%} (t {t_:.2f})")

    # ② 변동성 중립
    mm = mma.copy()
    mm["vq"] = mm.groupby("d")["vol60"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    mm["pn"] = mm.groupby(["d", "vq"])["p"].rank(pct=True)
    run(mk, name, "후보 변동성 중립(5분위 안 순위)", mm, ew, f, fcols, score="pn", buffer=0.3)
    run(mk, name, "후보 변동성 중립, 버퍼 없음", mm, ew, f, fcols, score="pn")
    fxp = C.month_points(pd.read_pickle(M.WORK / f"pred1_{name}_고정 기간.pkl")).copy()
    fxp["vq"] = fxp.groupby("d")["vol60"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    fxp["pn"] = fxp.groupby(["d", "vq"])["p"].rank(pct=True)
    run(mk, name, "고정 기간 변동성 중립, 버퍼 없음", fxp, ew, f, fcols, score="pn")

    # ③ 2009~ 같은 기간 확장 vs 이동 8년 (트리플 배리어, 가중 없음, 버퍼 없음)
    e1 = pd.read_pickle(M.WORK / f"pred1_{name}_트리플 배리어.pkl")
    e1 = e1[e1["d"] >= "2009-01-01"]
    r8 = pd.read_pickle(M.WORK / f"pred2_{name}_tb_roll8.pkl")
    mm1, mm8 = C.month_points(e1), C.month_points(r8)
    ew9 = C.ew_ret(mk, mm1["d"].min())
    run(mk, name, "2009~ 확장 창", mm1, ew9, f, fcols)
    run(mk, name, "2009~ 이동 8년 창", mm8, ew9, f, fcols)

    # ④ 누수 나누기, ⑤ embargo
    fx = pd.read_pickle(M.WORK / f"fx_W_{name}.pkl")
    dev = C.labeled(X, fx)
    dev = dev[(dev["d"] >= "2001-01-01") & (dev["d"] < "2013-01-01")].reset_index(drop=True)
    Xd, yd = dev[M.FEATS].values, dev["y"].values
    gens = [("행 섞기(같은 날·이웃 날 모두 샘)", M.shuffled_kfold(len(dev), 5)),
            ("날짜 묶음 섞기(이웃 날만 샘)", date_group_kfold(dev["d"], 5)),
            ("시간 순서 5구간(purge 없음)", M.PurgedKFold(5, 0.0, purge=False).split(dev["d"], dev["t1"]))]
    if name == "KR":
        gens += [("purged embargo 0%", M.PurgedKFold(5, 0.0).split(dev["d"], dev["t1"])),
                 ("purged embargo 1%", M.PurgedKFold(5, 0.01).split(dev["d"], dev["t1"])),
                 ("purged embargo 5%", M.PurgedKFold(5, 0.05).split(dev["d"], dev["t1"]))]
    for lab, gen in gens:
        a = []
        for tr, te in gen:
            m = C.lgb_fit(Xd[tr], yd[tr])
            a.append(M.auc(yd[te], m.predict_proba(Xd[te])[:, 1]))
        CV.append({"시장": name, "검증": lab, "AUC": np.mean(a), "AUC 최소": np.min(a), "AUC 최대": np.max(a)})
        p(f"  [CV 주간 고정 2001~2012] {lab}: AUC {np.mean(a):.4f} ({np.min(a):.4f}~{np.max(a):.4f})")
    p(f"  ({time.time() - t0:.0f}초)")
    pd.DataFrame(ST).to_csv(M.OUT / "3_후보와변형.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(FR).to_csv(M.OUT / "3_요인회귀.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(CV).to_csv(M.OUT / "3_누수나누기_embargo.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(DEC).to_csv(M.OUT / "3_롱숏분해.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(YR).to_csv(M.OUT / "3_연도별.csv", encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
