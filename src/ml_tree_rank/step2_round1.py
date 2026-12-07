# -*- coding: utf-8 -*-
"""2회차(보완 1): 기본 결과를 보고 떠오른 보완점 전부
① 회전율: 버퍼 0.3(보유 종목이 상위 30% 안이면 계속 보유) — reg_all·rank_all·결합
② 시드 평균: 시드 0·1·2 예측 평균(reg_all·rank_all) — 한 번 학습의 운을 뺌
③ 시장 특징 추가(mkt_tr·mkt_v60·mkt_r21): 국면에 따라 특징 효과가 바뀌는 상호작용을 학습하게
④ 위험 조정 목표(reg_radj): 다음 21일 수익 / 60일 일간 변동성(원값)의 날짜별 순위 — 미국에서 저변동 규칙이 이긴 이유가 '위험 대비'라면 이 목표가 잡을 것
⑤ 결합: ML 예측 순위와 저변동(−vol60) 순위의 평균(comb_lv), 저변동 절반 안에서 ML 상위(lv_half)
⑥ 단순 규칙 대조: 잔차 변동성 낮은 10%(ivol_rule) — 한국 중요도 25% 인 ivol 하나로 얼마나 되는지
출력: results/2_전략.csv·2_IC연도별.csv, work/pred2_*.pkl, work/log2.txt
"""
import sys
import time

import numpy as np
import pandas as pd

import tr_lib as T

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB = T.M, T.E, T.CB
t0 = time.time()
ROWS, ICY = [], []


def p(s):
    print(s, flush=True)


def get(name, tag, df, feats, kind, cidx, seed=0, target="rk"):
    fn = T.WORK / f"pred2_{name}_{tag}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    f1 = T.WORK / f"pred1_{name}_{tag.replace('_s0', '')}.pkl"
    if seed == 0 and f1.exists() and tag.endswith("_s0"):
        return pd.read_pickle(f1)
    t1 = time.time()
    pr = T.wf(df, feats, kind, cidx, prm={"random_state": seed}, target=target)
    pr.to_pickle(fn)
    p(f"{name} {tag} 학습·예측 {time.time() - t1:.0f}초")
    return pr


def rank_score(pr, col="p"):
    return pr.groupby("d")[col].rank(pct=True)


for name in ["KR", "US"]:
    mk = M.market(name)
    cidx = mk["C"].index
    df = T.base_frame(mk)
    # 위험 조정 목표: 표본일 d 의 60일 일간 변동성(원값, d 까지)
    vol = mk["R"].astype("float64").rolling(60, min_periods=40).std()
    vs = vol.stack()
    vs.index.names = ["d", "code"]
    df = df.merge(vs.rename("v60raw").reset_index(), on=["d", "code"], how="left")
    df["radj"] = df["ret"] / df["v60raw"].where(df["v60raw"] > 0)
    df["rk_radj"] = df.groupby("d")["radj"].rank(pct=True)
    df["rk_radj"] = df["rk_radj"].fillna(0.5)
    fa = T.feats_for(name)
    fm = T.feats_for(name, mkt=True)
    preds = {}
    # ② 시드 평균
    for kind, base in [("reg", "reg_all"), ("rank", "rank_all")]:
        ps = [get(name, f"{base}_s{s}", df, fa, kind, cidx, seed=s) for s in (0, 1, 2)]
        avg = ps[0][["d", "code", "ret", "rk", "t1"]].copy()
        avg["p"] = np.mean([rank_score(x).values for x in ps], axis=0)
        preds[f"{base}_avg3"] = avg
        preds[f"{base}_s0"] = ps[0]
    # ③ 시장 특징
    preds["reg_mkt"] = get(name, "reg_mkt", df, fm, "reg", cidx)
    preds["rank_mkt"] = get(name, "rank_mkt", df, fm, "rank", cidx)
    # ④ 위험 조정 목표
    preds["reg_radj"] = get(name, "reg_radj", df, fa, "reg", cidx, target="rk_radj")
    # ⑤ 결합
    base = preds["rank_all_avg3"].merge(df[["d", "code", "vol60", "ivol"]], on=["d", "code"], how="left")
    lv = base[["d", "code", "ret", "rk", "t1"]].copy()
    lv["p"] = np.where(base["p"].notna(), 1 - base["vol60"], np.nan)
    preds["lowvol"] = lv
    cb = base[["d", "code", "ret", "rk", "t1"]].copy()
    cb["p"] = 0.5 * base.groupby("d")["p"].rank(pct=True) + 0.5 * (1 - base["vol60"])
    preds["comb_lv"] = cb
    lh = base[["d", "code", "ret", "rk", "t1"]].copy()
    lh["p"] = np.where(base["vol60"] <= 0.5, base.groupby("d")["p"].rank(pct=True), base.groupby("d")["p"].rank(pct=True) - 2)
    preds["lv_half"] = lh
    # ⑥ 잔차 변동성 낮은 10%
    iv = base[["d", "code", "ret", "rk", "t1"]].copy()
    iv["p"] = np.where(base["p"].notna(), 1 - base["ivol"], np.nan)
    preds["ivol_rule"] = iv
    preds["cand13"] = T.cand13(name)

    mm0 = CB.month_points(preds["rank_all_avg3"])
    ew = CB.ew_ret(mk, mm0["d"].min())
    plan = [(t, None) for t in preds] + [(t, 0.3) for t in ["reg_all_avg3", "rank_all_avg3", "comb_lv", "rank_mkt", "reg_radj", "lowvol"]]
    for tag, buf in plan:
        pr = preds[tag]
        lab = tag + ("_buf30" if buf else "")
        met, res, W, WS = T.strat(mk, pr, ew, lab, buffer=buf)
        met2, _, _, _ = T.strat(mk, pr, ew, lab, buffer=buf, cost_mult=2.0)
        met["비용 2배 연"] = met2["연수익(CAGR)"]
        ROWS.append(met)
        if buf is None:
            _, _, ic = T.month_ic(pr)
            for y, v in ic.groupby(ic.index.year).mean().items():
                ICY.append({"시장": name, "모델": tag, "연도": y, "월 IC": v})
        p(f"{name} {lab:20s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
          f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
          f"회전 {met['연 회전율(편도)']:.1f} 거래 {met['거래 수']:.0f} 비용2배 {met['비용 2배 연']:.1%} 롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) "
          f"롱숏비용뒤 {met['롱숏 연 비용 뒤']:+.1%} IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")
        pd.DataFrame(ROWS).to_csv(T.OUT / "2_전략.csv", index=False, encoding="utf-8-sig")
    ewm = E.metrics(ew, mk["rf"], bench=mk["bench"], name="동일가중")
    p(f"{name} 동일가중 연 {ewm['연수익(CAGR)']:.1%} 샤프 {ewm['샤프']:.2f}")
    ROWS.append(dict(ewm, 시장=name, 설정="유니버스 동일가중"))
    pd.DataFrame(ROWS).to_csv(T.OUT / "2_전략.csv", index=False, encoding="utf-8-sig")

pd.DataFrame(ICY).to_csv(T.OUT / "2_IC연도별.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
