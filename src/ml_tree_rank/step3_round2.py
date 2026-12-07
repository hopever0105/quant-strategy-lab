# -*- coding: utf-8 -*-
"""3회차(보완 2): 시장 특징이 한국 성과를 크게 올린 것(연 18%, t 6)을 의심부터 한다 + 미국 보완
① 누수 점검: 시장 특징(mkt_tr·mkt_v60·mkt_r21)을 표본일 d 까지 자른 지수로 다시 계산해 표본 값과 비교(무작위 40일)
② 위약(placebo): 시장 특징 묶음을 날짜끼리 무작위로 섞어 학습 → 개선이 '국면 정보' 때문이면 사라져야 함
③ 하나씩: 시장 특징 하나만 추가(tr / v60 / r21) → 어느 국면 정보가 일하는지
④ 5일 늦춘 시장 특징: 하루 이틀 차이에 민감한 우연이면 크게 줄어듦
⑤ 시드 평균: reg_mkt(한국·미국)·rank_mkt(한국) 시드 0·1·2
⑥ 위험 조정 목표 + 시장 특징(reg_radj_mkt): 미국에서 둘 다 도움이 됐으므로 합침
⑦ 수익 원천: 요인 회귀(시장·규모·모멘텀·반전·저변동 등) + 국면별(지수 200일선 위/아래) 고른 종목의 평균 특징 백분위(무엇을 바꿔 고르는지)
⑧ 연도별 수익(후보들)
모든 전략은 버퍼 0.3(보완 1에서 정함). 출력: results/3_*.csv, work/pred3_*.pkl, work/log3.txt
"""
import sys
import time

import numpy as np
import pandas as pd

import tr_lib as T

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB = T.M, T.E, T.CB
t0 = time.time()
ROWS, LEAK, FR, TILT, YR = [], [], [], [], []
BUF = 0.3


def p(s):
    print(s, flush=True)


def get(name, tag, df, feats, kind, cidx, seed=0, target="rk"):
    for fn in [T.WORK / f"pred3_{name}_{tag}.pkl", T.WORK / f"pred2_{name}_{tag}.pkl"]:
        if fn.exists():
            return pd.read_pickle(fn)
    t1 = time.time()
    pr = T.wf(df, feats, kind, cidx, prm={"random_state": seed}, target=target)
    pr.to_pickle(T.WORK / f"pred3_{name}_{tag}.pkl")
    p(f"{name} {tag} 학습·예측 {time.time() - t1:.0f}초")
    return pr


def rank_avg(ps):
    out = ps[0][["d", "code", "ret", "rk", "t1"]].copy()
    out["p"] = np.mean([x.groupby("d")["p"].rank(pct=True).values for x in ps], axis=0)
    return out


def mkt_feats(mk, lag=0):
    ix = mk["idx"].astype("float64")
    b = mk["bench"].reindex(mk["R"].index).astype("float64")
    mf = pd.DataFrame({"mkt_tr": ix / ix.rolling(200, min_periods=200).mean() - 1,
                       "mkt_v60": b.rolling(60, min_periods=40).std(),
                       "mkt_r21": ix / ix.shift(21) - 1})
    return mf.shift(lag) if lag else mf


for name in ["KR", "US"]:
    mk = M.market(name)
    cidx = mk["C"].index
    df = T.base_frame(mk)
    vol = mk["R"].astype("float64").rolling(60, min_periods=40).std().stack()
    vol.index.names = ["d", "code"]
    df = df.merge(vol.rename("v60raw").reset_index(), on=["d", "code"], how="left")
    df["rk_radj"] = df.groupby("d")["ret"].transform(lambda s: s) / df["v60raw"].where(df["v60raw"] > 0)
    df["rk_radj"] = df.groupby("d")["rk_radj"].rank(pct=True).fillna(0.5)
    fa = T.feats_for(name)
    fm = T.feats_for(name, mkt=True)

    # ① 누수 점검
    rng = np.random.default_rng(1)
    dd = np.sort(df["d"].dropna().unique())
    dd = dd[dd >= np.datetime64("2002-01-01")]
    ix_full, b_full = mk["idx"].astype("float64"), mk["bench"].astype("float64")
    bad = 0
    for d in rng.choice(dd, 40, replace=False):
        d = pd.Timestamp(d)
        ix = ix_full.loc[:d]
        b = b_full.reindex(mk["R"].index).loc[:d]
        v = {"mkt_tr": ix.iloc[-1] / ix.iloc[-200:].mean() - 1, "mkt_v60": b.iloc[-60:].std(), "mkt_r21": ix.iloc[-1] / ix.iloc[-22] - 1}
        row = df.loc[df["d"] == d, T.MKTF].iloc[0]
        for k in T.MKTF:
            ok = np.isclose(row[k], v[k], rtol=1e-6, atol=1e-9) or (np.isnan(row[k]) and np.isnan(v[k]))
            bad += 0 if ok else 1
    LEAK.append({"시장": name, "점검": "시장 특징 3개를 표본일까지 자른 지수로 다시 계산(무작위 40일)", "불일치": f"{bad}/120",
                 "지수 마지막 날": str(ix_full.index.max().date()), "지수 결측 날(유니버스 날 기준)": int(ix_full.reindex(mk["U"].index).isna().sum())})
    p(f"{name} 누수 점검 불일치 {bad}/120, 지수 결측 {LEAK[-1]['지수 결측 날(유니버스 날 기준)']}일")

    preds = {}
    # ② 위약: 날짜별 시장 특징 묶음을 무작위로 섞음
    mfd = df[["d"] + T.MKTF].drop_duplicates("d").set_index("d")
    perm = mfd.copy()
    perm[:] = mfd.values[np.random.default_rng(0).permutation(len(mfd))]
    dfp = df.drop(columns=T.MKTF).merge(perm.reset_index(), on="d", how="left")
    preds["reg_mkt_placebo"] = get(name, "reg_mkt_placebo", dfp, fm, "reg", cidx)
    del dfp
    # ③ 하나씩
    for k in T.MKTF:
        preds[f"reg_+{k}"] = get(name, f"reg_only_{k}", df, fa + [k], "reg", cidx)
    # ④ 5일 늦춤
    lag = mkt_feats(mk, lag=5).reindex(mfd.index)
    lag.columns = [c + "_l5" for c in lag.columns]
    dfl = df.merge(lag.reset_index().rename(columns={"index": "d"}), on="d", how="left")
    preds["reg_mkt_lag5"] = get(name, "reg_mkt_lag5", dfl, fa + list(lag.columns), "reg", cidx)
    del dfl
    # ⑤ 시드 평균
    preds["reg_all_avg3"] = rank_avg([pd.read_pickle(T.WORK / f"pred1_{name}_reg_all.pkl")] +
                                     [pd.read_pickle(T.WORK / f"pred2_{name}_reg_all_s{s}.pkl") for s in (1, 2)])
    preds["reg_mkt_avg3"] = rank_avg([get(name, "reg_mkt", df, fm, "reg", cidx)] +
                                     [get(name, f"reg_mkt_s{s}", df, fm, "reg", cidx, seed=s) for s in (1, 2)])
    if name == "KR":
        preds["rank_mkt_avg3"] = rank_avg([get(name, "rank_mkt", df, fm, "rank", cidx)] +
                                          [get(name, f"rank_mkt_s{s}", df, fm, "rank", cidx, seed=s) for s in (1, 2)])
    else:
        preds["rank_mkt"] = get(name, "rank_mkt", df, fm, "rank", cidx)
    # ⑥ 위험 조정 목표 + 시장 특징
    preds["reg_radj"] = get(name, "reg_radj", df, fa, "reg", cidx)
    preds["reg_radj_mkt"] = get(name, "reg_radj_mkt", df, fm, "reg", cidx, target="rk_radj")
    lv = preds["reg_all_avg3"].merge(df[["d", "code", "vol60"]], on=["d", "code"], how="left")
    lv["p"] = np.where(lv["p"].notna(), 1 - lv["vol60"], np.nan)
    preds["lowvol"] = lv.drop(columns="vol60")

    mm0 = CB.month_points(preds["reg_all_avg3"])
    ew = CB.ew_ret(mk, mm0["d"].min())
    f, fcols = CB.factors(mk)
    feat_cols = ["beta", "ivol", "vol60", "mom12_1", "r21", "hi52", "liq20"] + (["mcap"] if name == "KR" else [])
    for tag, pr in preds.items():
        met, res, W, WS = T.strat(mk, pr, ew, tag, buffer=BUF)
        met2, _, _, _ = T.strat(mk, pr, ew, tag, buffer=BUF, cost_mult=2.0)
        met["비용 2배 연"] = met2["연수익(CAGR)"]
        ROWS.append(met)
        p(f"{name} {tag:16s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
          f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
          f"회전 {met['연 회전율(편도)']:.1f} 거래 {met['거래 수']:.0f} 비용2배 {met['비용 2배 연']:.1%} 롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) "
          f"IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")
        if tag in ("reg_all_avg3", "reg_mkt_avg3", "rank_mkt_avg3", "rank_mkt", "reg_radj", "reg_radj_mkt", "lowvol", "reg_mkt_placebo"):
            fr = CB.freg(res["ret"], f, fcols)
            FR.append(dict(fr, 시장=name, 설정=tag))
            p(f"   요인 회귀 알파 {fr['알파(연)']:+.1%}(t {fr['알파t']:.2f}) R2 {fr['R2']:.2f} " +
              " ".join(f"{c} {fr[c]:+.2f}({fr[c + '_t']:.1f})" for c in fcols))
            r = res["ret"]
            yr = (1 + r).groupby(r.index.year).prod() - 1
            for y, v in yr.items():
                YR.append({"시장": name, "설정": tag, "연도": y, "수익": v, "동일가중": (1 + ew.reindex(r.index).fillna(0)).groupby(r.index.year).prod().get(y, np.nan) - 1})
            # 국면별 고른 종목 특징
            mm = CB.month_points(pr).merge(df[["d", "code"] + feat_cols + ["mkt_tr"]], on=["d", "code"], how="left")
            for d, g in mm.groupby("d"):
                g = g.sort_values("p", ascending=False)
                top = g.iloc[: max(int(len(g) * 0.1), 5)]
                row = {"시장": name, "설정": tag, "d": d, "국면": "200일선 위" if g["mkt_tr"].iloc[0] > 0 else "200일선 아래"}
                for c in feat_cols:
                    row[c] = top[c].mean()
                TILT.append(row)
        pd.DataFrame(ROWS).to_csv(T.OUT / "3_전략.csv", index=False, encoding="utf-8-sig")
    tl = pd.DataFrame(TILT)
    tl = tl[tl["시장"] == name].groupby(["설정", "국면"])[feat_cols].mean()
    p(f"{name} 국면별 상위 10% 평균 특징 백분위(0.5 = 보통)\n" + tl.round(2).to_string())

pd.DataFrame(LEAK).to_csv(T.OUT / "3_누수점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(FR).to_csv(T.OUT / "3_요인회귀.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(TILT).groupby(["시장", "설정", "국면"]).mean(numeric_only=True).to_csv(T.OUT / "3_국면별_고른종목특징.csv", encoding="utf-8-sig")
pd.DataFrame(YR).to_csv(T.OUT / "3_연도별.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
