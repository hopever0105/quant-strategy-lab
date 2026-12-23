# -*- coding: utf-8 -*-
"""S-004 실행: 기본 → 보완 1·2·3 (학습 내 평가 구간에서만 비교, 개선 1% 미만이면 원래 설정 유지) → 검증 구간 1번

사용: python run_v.py rounds   (기본~보완3, 결과 results/회차별.csv, results/설정.json)
      python run_v.py oos      (최종 설정으로 학습 전체 다시 적합 → 검증 구간 1번)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_v as M  # noqa: E402

RES = HERE / "results"
KEEP = 0.01          # 상대 개선 1% 미만이면 원래 설정 유지 (샤프 +0.05 문턱 대신 — 이 항목은 수익률이 아니라 예측 오차라서)


def setup():
    Pn = M.prepare()
    f = M.features(Pn)
    di, ci = M.sample_index(Pn, f)
    sp = M.split_masks(Pn, di)
    return Pn, f, di, ci, sp


def predict(cfg, Pn, f, di, ci, fit_m, pred_m, cache):
    fam = cfg["fam"]
    if fam == "flat":
        return np.full((pred_m.sum(), 7), 1 / 7)
    if fam == "base":
        k = cfg["key"]
        P = f[k][di[pred_m], ci[pred_m]]
        P = np.where(np.isfinite(P), P, f["m20"][di[pred_m], ci[pred_m]])
        return M.normalize(P)
    if fam == "lgbm":
        P, imp = M.run_lgbm(Pn, f, di, ci, fit_m, pred_m, use_cal=cfg.get("cal", False), use_mkt=cfg.get("mkt", False),
                            resid=cfg.get("resid", False), weight_special=cfg.get("wsp", 1.0), params=cfg.get("params"))
        cache["imp_" + cfg["name"]] = imp
        bl = cfg.get("blend", 0)
        if bl:
            B = M.normalize(f["m20"][di[pred_m], ci[pred_m]])
            P = M.normalize((1 - bl) * P + bl * B)
        return P
    if fam == "cnn":
        if "X" not in cache:
            cache["X"] = M.seq_tensor(Pn, f, di, ci)
            cache["S"] = M.side_tensor(Pn, f, di, ci)
        return M.run_cnn(Pn, f, di, ci, fit_m, pred_m, side=cfg.get("side", False), resid=cfg.get("resid", False),
                         loss=cfg.get("loss", "l1"), epochs=cfg.get("epochs", 12), X=cache["X"], S=cache["S"])
    if fam == "ens":
        Ps = [predict(c, Pn, f, di, ci, fit_m, pred_m, cache) for c in cfg["parts"]]
        return M.normalize(np.mean(Ps, 0))
    raise ValueError(fam)


def rounds():
    t0 = time.time()
    Pn, f, di, ci, sp = setup()
    fit_m, iv = sp["fit"], sp["ival"]
    print(f"표본: 적합 {fit_m.sum():,} / 학습 내 평가 {iv.sum():,} / 검증 {sp['oos'].sum():,} (종목일)")
    cache, log = {}, []
    best = {}

    def trial(rnd, cfg, why):
        P = predict(cfg, Pn, f, di, ci, fit_m, iv, cache)
        l1, bp = M.evaluate(Pn, di[iv], ci[iv], P)
        row = dict(회차=rnd, 이름=cfg["name"], 계열=cfg["fam"], 바꾼것=why, L1=float(l1.mean()), VWAP차이_bp=float(bp.mean()),
                   설정=json.dumps({k: v for k, v in cfg.items() if k != "parts"}, ensure_ascii=False))
        fam = cfg["fam"] if cfg["fam"] in ("base", "lgbm", "cnn") else "lgbm"
        cur = best.get(fam)
        if cur is None:
            row["판단"] = "기준"
            best[fam] = (cfg, row["L1"])
        else:
            imp = 1 - row["L1"] / cur[1]
            row["상대개선"] = imp
            if imp >= KEEP:
                row["판단"] = f"유지(개선 {imp*100:.1f}%)"
                best[fam] = (cfg, row["L1"])
            else:
                row["판단"] = f"되돌림(개선 {imp*100:.1f}% < 1%)"
        log.append(row)
        print(f"[{rnd}] {cfg['name']:<22} L1 {row['L1']:.2f}  VWAP {row['VWAP차이_bp']:.2f}bp  {row['판단']}  ({time.time()-t0:.0f}s)")
        pd.DataFrame(log).to_csv(RES / "회차별.csv", index=False, encoding="utf-8-sig")
        return row

    # 기본
    trial("기본", dict(name="균등1/7", fam="flat"), "대조: 모든 구간 같은 비율")
    best.pop("lgbm", None)
    trial("기본", dict(name="기준_평균20", fam="base", key="m20"), "기준 모델: 최근 20일 같은 구간 평균")
    trial("기본", dict(name="LGBM_기본", fam="lgbm"), "과거 비율·크기·어제 거래량·어제 수익률")
    trial("기본", dict(name="CNN_기본", fam="cnn"), "1D-CNN 인코더 1개(20일×7구간+결측+거래량)")
    # 보완 1
    for k in ("m10", "m40", "m60"):
        trial("보완1", dict(name=f"기준_평균{k[1:]}", fam="base", key=k), "평균 기간 바꾸기")
    trial("보완1", dict(best["lgbm"][0], name="LGBM_+달력+시장", cal=True, mkt=True), "만기일·MSCI·월말·연휴·요일 + 코스피·나스닥 밤 수익률")
    trial("보완1", dict(best["cnn"][0], name="CNN_인코더2개", side=True), "두 번째 인코더(달력·시장) 추가 — 책의 인코더 2개 구조")
    # 보완 2
    trial("보완2", dict(name="기준_중앙20", fam="base", key="med20"), "평균 대신 중앙값(튀는 날 영향 줄이기)")
    trial("보완2", dict(best["lgbm"][0], name="LGBM_잔차학습", resid=True), "목표를 '비율 − 20일 평균'으로")
    trial("보완2", dict(best["lgbm"][0], name="LGBM_천천히600", params=dict(learning_rate=0.03, rounds=600, num_leaves=15)), "학습률↓·나무 수↑·잎 수↓")
    trial("보완2", dict(best["cnn"][0], name="CNN_잔차", resid=True), "출력 = 20일 평균(로그) + 보정")
    trial("보완2", dict(best["cnn"][0], name="CNN_교차엔트로피", loss="ce"), "손실을 L1 대신 교차엔트로피")
    # 보완 3
    trial("보완3", dict(best["lgbm"][0], name="LGBM_특수일가중3", wsp=3.0), "만기일·MSCI 날 가중 3배(드문 날 더 배우기)")
    trial("보완3", dict(best["lgbm"][0], name="LGBM_기준반반", blend=0.5), "LGBM 과 20일 평균 반반")
    trial("보완3", dict(name="앙상블_LGBM+CNN", fam="ens", parts=[best["lgbm"][0], best["cnn"][0]]), "LGBM·CNN 평균")
    final = {k: v[0] for k, v in best.items()}
    json.dump(dict(final=final, trials=len(log)), open(RES / "설정.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k in [k for k in cache if k.startswith("imp_")]:
        cache[k].to_csv(RES / f"중요도_{k[4:]}.csv", encoding="utf-8-sig")
    print("최종 설정:", {k: v["name"] for k, v in final.items()}, "시도", len(log))


def oos():
    Pn, f, di, ci, sp = setup()
    S = json.load(open(RES / "설정.json", encoding="utf-8"))
    final, ntr = S["final"], S["trials"]
    learn, om = sp["learn"], sp["oos"]
    cache = {}
    cfgs = {"균등1/7": dict(name="균등1/7", fam="flat"),
            "기준_최종": final["base"], "LGBM_기본": dict(name="LGBM_기본", fam="lgbm"),
            "LGBM_최종": final["lgbm"], "CNN_기본": dict(name="CNN_기본", fam="cnn"), "CNN_최종": final["cnn"]}
    if final["base"]["key"] != "m20":
        cfgs["기준_평균20"] = dict(name="기준_평균20", fam="base", key="m20")
    preds, losses = {}, {}
    for nm, c in cfgs.items():
        preds[nm] = predict(c, Pn, f, di, ci, learn, om, cache)
        losses[nm] = M.evaluate(Pn, di[om], ci[om], preds[nm])
        print(nm, f"L1 {losses[nm][0].mean():.2f} VWAP {losses[nm][1].mean():.2f}bp")
    np.savez_compressed(RES / "검증_예측.npz", di=di[om], ci=ci[om], **{k.replace('/', '_'): v for k, v in preds.items()})
    for k in [k for k in cache if k.startswith("imp_")]:
        cache[k].to_csv(RES / f"검증중요도_{k[4:]}.csv", encoding="utf-8-sig")
    ref = "기준_평균20" if "기준_평균20" in cfgs else "기준_최종"
    from scipy.stats import norm
    crit = norm.ppf(1 - 0.05 / (2 * ntr))
    rows = []
    for nm in cfgs:
        l1, bp = losses[nm]
        d1, t1 = M.dm_test(Pn, di[om], losses[ref][0], l1)
        d2, t2 = M.dm_test(Pn, di[om], losses[ref][1], bp)
        rows.append(dict(모델=nm, L1=l1.mean(), VWAP차이_bp=bp.mean(), L1_기준대비개선pct=(1 - l1.mean() / losses[ref][0].mean()) * 100,
                         VWAP_기준대비개선pct=(1 - bp.mean() / losses[ref][1].mean()) * 100, L1개선_t=t1, VWAP개선_t=t2,
                         시도횟수=ntr, 보정_t문턱=crit))
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "검증_요약.csv", index=False, encoding="utf-8-sig")
    print(tab.round(3).to_string())
    # 특수일·국면·기간별
    dd = Pn["days"][di[om]]
    cal = Pn["cal"].reindex(dd)
    ks = Pn["ks_level"].dropna()
    ma = ks.rolling(200).mean()
    above = (ks > ma).shift(1).reindex(dd).fillna(False).values
    nq = np.abs(Pn["nq_prev"][di[om]])
    groups = {"전체": np.ones(len(dd), bool), "동시만기일": cal["동시만기"].values == 1, "월만기일": cal["월만기"].values == 1,
              "MSCI변경일(근사)": cal["MSCI"].values == 1, "월말": cal["월말"].values == 1, "연휴전": cal["연휴전"].values == 1,
              "연휴후": cal["연휴후"].values == 1, "나스닥밤_2pct이상": nq >= 0.02, "평일": (cal[["동시만기", "월만기", "MSCI", "월말", "연휴전", "연휴후"]].sum(1) == 0).values,
              "코스피_200일선위": above, "코스피_200일선아래": ~above,
              "2025하반기": dd < pd.Timestamp("2026-01-01"), "2026": dd >= pd.Timestamp("2026-01-01")}
    gr = []
    for g, m in groups.items():
        r = dict(구분=g, 종목일=int(m.sum()), 날수=int(pd.Series(dd[m]).nunique()))
        for nm in cfgs:
            r[f"{nm}_L1"] = losses[nm][0][m].mean() if m.sum() else np.nan
            r[f"{nm}_bp"] = losses[nm][1][m].mean() if m.sum() else np.nan
        gr.append(r)
    pd.DataFrame(gr).to_csv(RES / "검증_구분별.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(gr)[["구분", "종목일", "날수", f"{ref}_L1", "LGBM_최종_L1", "CNN_최종_L1", f"{ref}_bp", "LGBM_최종_bp"]].round(2).to_string())


if __name__ == "__main__":
    {"rounds": rounds, "oos": oos}[sys.argv[1]]()
