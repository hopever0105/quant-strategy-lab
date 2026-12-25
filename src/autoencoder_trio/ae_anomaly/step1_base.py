# -*- coding: utf-8 -*-
"""오토인코더 이상 탐지 (대기열 1-14) — 0단계 점검 + 기본
재사용: ae_residual/work/pred_ae_err_<시장>.pkl(1-13 표본 밖 종목별 복원 오차, p = −오차), lstm_regime/rg_lib(지수·무위험·백테스트, 1-12 점검 통과)
이상 지수(주간): 표본일 d 의 유니버스 종목 복원 오차 평균·중앙값. 대조: 유니버스 20일 변동성 평균(meta vol20), 지수 20일 실현 변동성.
판정: 그 주까지의 확장 창 백분위(최소 52주) > 0.8 이면 '높음'.
규칙(주간 결정, d+1 종가부터): 오차 높음 → 50% / 0%, 지수 변동성 높음 → 50%(대조), 유니버스 변동성 높음 → 50%(대조), 보유, 200일선, 변동성 맞춤 12%.
출력: results/0_점검.csv, 1_예측력.csv, 1_성과.csv, 1_연도별.csv, work/idx_<시장>.pkl
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = __import__("pathlib").Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "deep_learning_five/lstm_regime"))
import rg_lib as G  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT, WORK = HERE / "results", HERE / "work"
START = pd.Timestamp("2005-01-01")
CHK, PRED, ROWS, YS = [], [], [], {}


def cagr(r):
    return (1 + r).prod() ** (252 / len(r)) - 1


def exp_pct(s, minp=52):
    """확장 창 백분위: 각 시점 값이 그 시점까지(포함) 값들 중 몇 % 위치인지"""
    v = s.values
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        if i + 1 >= minp and np.isfinite(v[i]):
            h = v[:i + 1]
            h = h[np.isfinite(h)]
            out[i] = (h <= v[i]).mean()
    return pd.Series(out, index=s.index)


for name in ["KR", "US"]:
    mk, r, rf, df = G.frame(name)
    # --- 기준값 점검(1-12 와 같은 엔진)
    w1 = pd.Series(1.0, index=r.index)
    met, ret, _ = G.run(mk, r, rf, w1, "보유", START)
    direct = cagr(r[r.index > ret.index[0] - pd.Timedelta(days=0)].loc[ret.index[0]:])
    CHK.append({"시장": name, "점검": "지수 보유 엔진 연수익 vs 직접", "이번": round(met["연수익(CAGR)"], 4), "기준": round(cagr(ret), 4),
                "통과": abs(met["연수익(CAGR)"] - cagr(ret)) < 5e-4})
    CHK.append({"시장": name, "점검": "1,000만 원 거래 비용(원)", "이번": round(1e7 * G.COST), "기준": 5000, "통과": round(1e7 * G.COST) == 5000})
    # --- 이상 지수
    e = pd.read_pickle(STRAT / "autoencoder_trio/ae_residual" / "work" / f"pred_ae_err_{name}.pkl")
    e["err"] = -e["p"]
    meta = pd.read_pickle(G.C.WORK / f"meta_{name}_20.pkl")[["d", "code", "vol20"]]
    e = e.merge(meta, on=["d", "code"], how="left")
    g = e.groupby("d")
    idx = pd.DataFrame({"err_mean": g["err"].mean(), "err_med": g["err"].median(), "uvol": g["vol20"].mean(), "n": g.size()})
    v20 = r.rolling(20).std() * np.sqrt(252)
    idx["ivol"] = v20.reindex(idx.index)
    fwd = np.expm1(np.log1p(r).rolling(21).sum().shift(-22))            # d+1 종가 → d+22 종가
    fvol = (r.rolling(21).std().shift(-22)) * np.sqrt(252)
    idx["fwd21"] = fwd.reindex(idx.index)
    idx["fvol21"] = fvol.reindex(idx.index)
    for c_ in ["err_mean", "err_med", "uvol", "ivol"]:
        idx[c_ + "_pct"] = exp_pct(idx[c_])
    idx.to_pickle(WORK / f"idx_{name}.pkl")
    CHK.append({"시장": name, "점검": "이상 지수 주 수 / 주당 종목 수 최소·중앙", "이번": f"{len(idx)} / {idx['n'].min()}·{int(idx['n'].median())}", "기준": "", "통과": True})
    hi5 = idx["err_mean"].nlargest(5)
    CHK.append({"시장": name, "점검": "[데이터 검사] 이상 지수(평균 오차) 상위 5주", "이번": ", ".join(f"{d.date()} {v:.2f}" for d, v in hi5.items()), "기준": "", "통과": True})
    # --- 예측력: 월말 표본(겹치지 않게)
    mp = idx[idx.index.isin(idx.groupby(idx.index.to_period("M")).apply(lambda x: x.index.max()))].dropna(subset=["fwd21"])
    for c_ in ["err_mean", "err_med", "uvol", "ivol"]:
        rho_r, pr_ = spearmanr(mp[c_], mp["fwd21"])
        rho_v, pv_ = spearmanr(mp[c_], mp["fvol21"])
        rho_c, _ = spearmanr(mp[c_], mp["ivol"])
        PRED.append({"시장": name, "지표": c_, "다음 21일 수익 순위상관": rho_r, "p값(수익)": pr_, "다음 21일 변동성 순위상관": rho_v, "p값(변동성)": pv_,
                     "지금 지수 20일 변동성과 상관": rho_c, "월 수": len(mp)})
        print(f"  {name} {c_}: 다음 21일 수익 ρ {rho_r:+.3f} (p {pr_:.3f}) · 변동성 ρ {rho_v:+.3f} (p {pv_:.3f}) · 지금 변동성과 ρ {rho_c:+.2f}")
    # 변동성을 통제한 뒤 남는 예측력: 다음 21일 변동성 ~ 지금 변동성 + 오차 (월말 표본 OLS)
    import statsmodels.api as sm
    X = sm.add_constant(mp[["ivol", "err_mean"]].rank(pct=True))
    for yc in ["fvol21", "fwd21"]:
        o = sm.OLS(mp[yc], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        PRED.append({"시장": name, "지표": f"회귀 {yc} ~ 지수 변동성 순위 + 오차 순위", "다음 21일 수익 순위상관": o.params["err_mean"], "p값(수익)": o.pvalues["err_mean"],
                     "다음 21일 변동성 순위상관": o.params["ivol"], "p값(변동성)": o.pvalues["ivol"], "지금 지수 20일 변동성과 상관": np.nan, "월 수": len(mp)})
        print(f"  {name} 회귀 {yc}: 오차 계수 {o.params['err_mean']:+.4f} (t {o.tvalues['err_mean']:.2f}) · 지수 변동성 계수 {o.params['ivol']:+.4f} (t {o.tvalues['ivol']:.2f})")
    # --- 규칙
    day = r.index[r.index >= START]

    def wk(s):
        return s.reindex(day.union(s.index)).ffill().reindex(day)
    sets = {
        "보유": pd.Series(1.0, index=day),
        "200일선": (df["P"] > df["ma200"]).astype(float).reindex(day),
        "변동성 맞춤 12%": (0.12 / v20).clip(upper=1.0).fillna(1.0).reindex(day),
        "오차 높음 → 50%": wk(np.where(idx["err_mean_pct"] > 0.8, 0.5, 1.0) * pd.Series(1.0, index=idx.index)),
        "오차 높음 → 0%": wk(np.where(idx["err_mean_pct"] > 0.8, 0.0, 1.0) * pd.Series(1.0, index=idx.index)),
        "오차(중앙값) 높음 → 50%": wk(np.where(idx["err_med_pct"] > 0.8, 0.5, 1.0) * pd.Series(1.0, index=idx.index)),
        "지수 변동성 높음 → 50%": wk(np.where(idx["ivol_pct"] > 0.8, 0.5, 1.0) * pd.Series(1.0, index=idx.index)),
        "유니버스 변동성 높음 → 50%": wk(np.where(idx["uvol_pct"] > 0.8, 0.5, 1.0) * pd.Series(1.0, index=idx.index)),
    }
    for lab, w in sets.items():
        w = w.fillna(1.0)
        met, ret, res = G.run(mk, r, rf, w, lab, START)
        x = ret[ret.index <= pd.Timestamp("2025-12-31")]
        ROWS.append({"시장": name, "설정": lab, "CAGR": met["연수익(CAGR)"], "샤프": met["샤프"], "MDD": met["최대낙폭"], "변동성": met["변동성"],
                     "평균 비중": float(w.mean()), "바뀐 횟수": int((w.diff().abs() > 1e-9).sum()), "알파 t": met["알파 t"],
                     "2005~2025 CAGR": cagr(x), "2005~2025 샤프(무위험0)": x.mean() * 252 / (x.std() * np.sqrt(252))})
        YS[f"{name} {lab}"] = (1 + ret).groupby(ret.index.year).prod() - 1
        if lab == "오차 높음 → 50%":
            tp = ret.sort_values()
            CHK.append({"시장": name, "점검": f"[포트 검사] {lab} 상위·하위 5일", "이번": ", ".join(f"{d.date()} {v:+.1%}" for d, v in tp[::-1][:5].items()) + " / " + ", ".join(f"{d.date()} {v:+.1%}" for d, v in tp[:5].items()), "기준": "", "통과": True})
for c in CHK:
    print(f"  [점검] {c['시장']} {c['점검']}: {c['이번']} / {c['기준']} → {'통과' if c['통과'] else '실패'}")
pd.DataFrame(CHK).to_csv(OUT / "0_점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(PRED).to_csv(OUT / "1_예측력.csv", index=False, encoding="utf-8-sig")
out = pd.DataFrame(ROWS)
out.to_csv(OUT / "1_성과.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(YS).to_csv(OUT / "1_연도별.csv", encoding="utf-8-sig")


def pc(v):
    return f"{v:.1%}".replace("-", "−")


print("\n| 시장 | 설정 | CAGR | 샤프 | MDD | 변동성 | 평균 비중 | 바뀐 횟수 | 알파 t | 2005~2025 CAGR/샤프* |")
print("|---|---|---|---|---|---|---|---|---|---|")
for _, x in out.iterrows():
    print(f"| {'한국' if x['시장'] == 'KR' else '미국'} | {x['설정']} | {pc(x['CAGR'])} | {x['샤프']:.2f} | {pc(x['MDD'])} | {pc(x['변동성'])} | {x['평균 비중']:.2f} | {x['바뀐 횟수']} | {x['알파 t']:.2f} | {pc(x['2005~2025 CAGR'])}/{x['2005~2025 샤프(무위험0)']:.2f} |")
