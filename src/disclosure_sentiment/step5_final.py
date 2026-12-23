# -*- coding: utf-8 -*-
"""최종: 검증 구간(2022-01~2026-09)을 이번에 한 번만 본다 + 전체(2017~) 지표·깎은 샤프·연도별·강건성·요인 회귀·쏠림·중요도
비교: 최종(주가+재무+공시+시장 국면, 21일·4주) / 같은 설정 공시 뺌 / 1회차 기본(5일·매주) / 유니버스 동일가중
참고(판정 아님): 단순 공시 규칙 — 매주 직전 5거래일 좋은 공시가 있고 21거래일 나쁜 공시가 없는 유니버스 종목 동일가중
출력: results/5_최종.csv·5_연도별.csv·5_강건성.csv·5_요인.csv·5_중요도.csv·5_깎은샤프.csv, work/daily_final.pkl
"""
import sys
import time

import numpy as np
import pandas as pd

import ds_lib as S
import run_lib as RL

sys.stdout.reconfigure(encoding="utf-8")
p = S.p
t0 = time.time()
mk = S.mkt()
df = S.frame()
cfg = pd.read_pickle(S.WORK / "cfg_final.pkl")["cfg"]
cpf = dict(cfg, feats=[f for f in cfg["feats"] if f not in S.DISC])
b1 = dict(feats=S.PRICE + S.FIN + S.DISC, target="rk5", every=1)
END = pd.Timestamp("2026-10-23")
SEG = {"학습 2017~2021": ("2017-01-01", "2022-01-01"), "검증 2022~2026-09": ("2022-01-01", END), "전체 2017~": ("2017-01-01", END)}
rows, daily = [], {}
for nm, c in [("최종", cfg), ("같은 설정 공시 뺌", cpf), ("1회차 기본(5일·매주)", b1)]:
    for sg, (a, b) in SEG.items():
        m, r, ic = RL.run(df, f"{nm} · {sg}", c, seg=(a, b))
        m2, _, _ = RL.run(df, nm, c, seg=(a, b), cost_mult=2.0)
        m.update({"모델": nm, "구간": sg, "비용 2배 연": m2["연수익(CAGR)"], "비용 2배 샤프": m2["샤프"], "IC 수": len(ic)})
        rows.append(m)
        p(RL.line(m) + f"  비용2배 {m2['연수익(CAGR)']:+.1%}")
        if sg == "전체 2017~":
            daily[nm] = r
ew = S.ew_ret(pd.Timestamp("2017-01-01"))
for sg, (a, b) in SEG.items():
    e = ew[(ew.index >= a) & (ew.index < b)]
    me = S.E.metrics(e, mk["rf"], bench=mk["bench"], name="동일가중")
    me.update({"모델": "유니버스 동일가중", "구간": sg, "설정": f"동일가중 · {sg}"})
    rows.append(me)
    p(f"동일가중 {sg}: 연 {me['연수익(CAGR)']:+.1%} 샤프 {me['샤프']:.3f} 낙폭 {me['최대낙폭']:.0%}")
daily["동일가중"] = ew[ew.index >= "2017-01-01"]
kos = mk["bench"][(mk["bench"].index >= "2017-01-01") & (mk["bench"].index < END)]
daily["코스피"] = kos

# IC 차 (검증 구간): 공시 기여
for sg, (a, b) in SEG.items():
    _, _, i1 = RL.run(df, "x", cfg, seg=(a, b))
    _, _, i0 = RL.run(df, "x", cpf, seg=(a, b))
    dl = (i1 - i0).dropna()
    t = dl.mean() / dl.std() * np.sqrt(len(dl))
    rows.append({"설정": f"IC 차 공시 기여 · {sg}", "IC": dl.mean(), "IC t": t, "구간": sg, "모델": "IC 차"})
    p(f"IC 차(공시 기여) {sg}: {dl.mean():+.4f} (짝 t {t:.2f}, {len(dl)}개)")
pd.DataFrame(rows).to_csv(S.OUT / "5_최종.csv", index=False, encoding="utf-8-sig")

# 깎은 샤프: 시도 수 = 1회차 3 + 보완 1 5 + 보완 2 4 + 보완 3 3
tr = []
m1 = pd.read_csv(S.OUT / "1_모델.csv")
tr += list(m1.loc[m1["설정"].isin(["주가", "주가+재무", "주가+재무+공시"]), "샤프"])
for i in (2, 3, 4):
    t_ = pd.read_csv(S.OUT / f"{i}_시도.csv")
    t_ = t_[~t_["설정"].astype(str).str.startswith("기준")]          # 기준 줄은 1회차와 같은 설정이라 다시 세지 않음
    tr += list(t_.loc[t_["시도 수에 셈"] == True, "샤프"])  # noqa: E712
n = len(tr)
dsr_rows = []
for nm in ["최종", "같은 설정 공시 뺌"]:
    r = daily[nm]
    for sg, (a, b) in [("전체 2017~", SEG["전체 2017~"]), ("검증 2022~2026-09", SEG["검증 2022~2026-09"])]:
        rr = r[(r.index >= a) & (r.index < b)]
        pr_, sr0, dsr = S.deflated(rr, np.array(tr) / np.sqrt(252), n)
        ex = rr - mk["rf"].reindex(rr.index).fillna(0)
        dsr_rows.append(dict(모델=nm, 구간=sg, 시도수=n, 원래샤프=ex.mean() / ex.std() * np.sqrt(252), 깎는기준=sr0, 깎은샤프=dsr, 확률=pr_))
        p(f"깎은 샤프 {nm} {sg}: 시도 {n} 원래 {dsr_rows[-1]['원래샤프']:.2f} 기준 {sr0:.2f} 깎은 {dsr:.2f} 확률 {pr_:.2f}")
pd.DataFrame(dsr_rows).to_csv(S.OUT / "5_깎은샤프.csv", index=False, encoding="utf-8-sig")

# 연도별
yr = pd.DataFrame({k: (1 + v).groupby(v.index.year).prod() - 1 for k, v in daily.items()})
yr["최종 − 동일가중"] = yr["최종"] - yr["동일가중"]
yr["최종 − 공시 뺌"] = yr["최종"] - yr["같은 설정 공시 뺌"]
yr.to_csv(S.OUT / "5_연도별.csv", encoding="utf-8-sig")
p("연도별(최종/공시 뺌/동일가중/코스피):")
for y, r in yr.iterrows():
    p(f"  {y}: {r['최종']:+.1%} / {r['같은 설정 공시 뺌']:+.1%} / {r['동일가중']:+.1%} / {r['코스피']:+.1%}")
p(f"최종이 동일가중을 이긴 해: {(yr['최종 − 동일가중'] > 0).sum()}/{len(yr)}, 공시 뺌을 이긴 해: {(yr['최종 − 공시 뺌'] > 0).sum()}/{len(yr)}")

# 강건성(전체 2017~)
rb = []
full = SEG["전체 2017~"]
for nm, c in [("버퍼 30%", dict(cfg, buffer=0.3)), ("상위 20%", dict(cfg, q=0.2)), ("나쁜 공시 거름", dict(cfg, filt=["neg21", "dil63"])),
              ("시드 3개 평균", dict(cfg, seeds=(0, 1, 2))), ("공시 뺌 · 버퍼 30%", dict(cpf, buffer=0.3))]:
    m, r, ic = RL.run(df, nm, c, seg=full)
    rb.append(dict(m, 구분=nm))
    p("강건성 " + RL.line(m))
r = daily["최종"]
for nm, a, b in [("앞 2017~2020", "2017-01-01", "2021-01-01"), ("뒤 2021~2026-09", "2021-01-01", END), ("2025 제외", None, None)]:
    if a is None:
        rr = r[r.index.year != 2025]
    else:
        rr = r[(r.index >= a) & (r.index < b)]
    e = ew.reindex(rr.index).fillna(0)
    al, t = S.L.alpha_vs(rr, e, mk["rf"])
    rb.append({"구분": nm, "샤프": S.sharpe(rr), "연수익(CAGR)": (1 + rr).prod() ** (252 / len(rr)) - 1, "동일가중 대비 알파": al, "동일가중 대비 t": t})
    p(f"강건성 {nm}: 연 {rb[-1]['연수익(CAGR)']:+.1%} 샤프 {rb[-1]['샤프']:.2f} EW대비 {al:+.1%}(t {t:.2f})")
# 쏠림: 매수 종목·기간 수익 상위 5% 제거
pr = RL.predict(df, cfg)
ds = sorted(pr["d"].unique())[::4]
pk = pr[pr["d"].isin(ds)].copy()
pk["q"] = pk.groupby("d")["p"].rank(pct=True, ascending=False)
top = pk[pk["q"] <= 0.1]
allm = top.groupby("d")["ret"].mean().mean()
cut = top["ret"].quantile(0.95)
trim = top[top["ret"] < cut].groupby("d")["ret"].mean().mean()
um = pk.groupby("d")["ret"].mean().mean()
rb.append({"구분": "매수 종목 21일 수익 평균 / 상위 5% 제거 / 유니버스 평균", "값": f"{allm:+.2%} / {trim:+.2%} / {um:+.2%}"})
p(f"쏠림: 매수 종목 21일 평균 {allm:+.2%}, 상위 5% 제거 {trim:+.2%}, 유니버스 {um:+.2%}")
# 단순 공시 규칙(참고)
U = mk["U"]
W = {}
for d, g in df[df["d"] >= "2017-01-01"].groupby("d"):
    c = g.loc[(g["pos5"] > 0) & (g["neg21"] == 0), "code"]
    if len(c) >= 5:
        W[d] = pd.Series(1.0 / len(c), index=c.values)
Rr = mk["R"].astype("float64").fillna(0.0)
res = S.E.backtest(Rr, mk["rf"], W, cost=mk["cost"], end=Rr.index[-1])
rs = res["ret"]
for nm, (a, b) in SEG.items():
    rr = rs[(rs.index >= a) & (rs.index < b)]
    al, t = S.L.alpha_vs(rr, ew.reindex(rr.index).fillna(0), mk["rf"])
    rb.append({"구분": f"단순 공시 규칙 {nm}", "샤프": S.sharpe(rr), "연수익(CAGR)": (1 + rr).prod() ** (252 / len(rr)) - 1,
               "동일가중 대비 알파": al, "동일가중 대비 t": t, "연 회전율(편도)": res["turn"].mean() * 52})
    p(f"단순 공시 규칙 {nm}: 연 {rb[-1]['연수익(CAGR)']:+.1%} 샤프 {rb[-1]['샤프']:.2f} EW대비 {al:+.1%}(t {t:.2f}) 평균 종목 {np.mean([len(v) for v in W.values()]):.0f}")
daily["단순 공시 규칙"] = rs[rs.index >= "2017-01-01"]
pd.DataFrame(rb).to_csv(S.OUT / "5_강건성.csv", index=False, encoding="utf-8-sig")

# 요인 회귀(전체)
f, cols = S.CB.factors(mk)
fr = []
for nm in ["최종", "같은 설정 공시 뺌", "단순 공시 규칙"]:
    row = S.CB.freg(daily[nm], f, cols)
    row["모델"] = nm
    fr.append(row)
    p(f"요인 {nm}: 알파 {row['알파(연)']:+.1%}(t {row['알파t']:.2f}) " + " ".join(f"{c} {row[c]:+.2f}" for c in cols))
pd.DataFrame(fr).to_csv(S.OUT / "5_요인.csv", index=False, encoding="utf-8-sig")

# 중요도: 2021년까지 학습한 최종 모델 하나의 TreeSHAP 평균|값|
import lightgbm as lgb
d2 = df.dropna(subset=["rk"])
d2 = d2[(d2["d"] >= "2015-01-01") & (d2["t1"] < "2021-12-20")]
X = d2[cfg["feats"]].values.astype("float32")
mdl = lgb.LGBMRegressor(**S.T.PRM).fit(X, d2["rk"].values)
te = df[(df["d"] >= "2022-01-01")]
sv = mdl.predict(te[cfg["feats"]].values.astype("float32"), pred_contrib=True)[:, :-1]
imp = pd.Series(np.abs(sv).mean(0), index=cfg["feats"]).sort_values(ascending=False)
grp = {"주가": S.PRICE, "재무": S.FIN, "공시": S.DISC, "시장": ["mkt_tr", "mkt_v60", "mkt_r21"]}
share = {g: imp[[c for c in v if c in imp.index]].sum() / imp.sum() for g, v in grp.items()}
p("SHAP 묶음 비중: " + ", ".join(f"{g} {v:.1%}" for g, v in share.items()))
p("SHAP 상위 10: " + ", ".join(f"{k} {v:.4f}" for k, v in imp.head(10).items()))
p("공시 특징 SHAP: " + ", ".join(f"{k} {imp[k]:.4f}" for k in S.DISC))
pd.DataFrame({"특징": imp.index, "SHAP 평균|값|": imp.values}).to_csv(S.OUT / "5_중요도.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(daily, S.WORK / "daily_final.pkl")
p(f"끝 {time.time() - t0:.0f}초")
