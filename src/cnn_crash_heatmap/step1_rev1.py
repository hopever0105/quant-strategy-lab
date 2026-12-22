# -*- coding: utf-8 -*-
"""
보완 1 (기본 결과를 보고 고친 것 전부)
 1) 다음 날 체결(미래정보 규칙): 신호 종가 -> 다음 거래일 종가에 비중 변경
 2) 시드 5개(42~46) 평균 CNN: 같은 시드로 다시 학습해도 원본과 상관 0.63 -> 초깃값 잡음 줄이기 + 시드별 AUC 흩어짐
 3) 문턱값을 표본 밖 방식으로: 학습 구간 예측(표본 안) 80% 분위 대신, 그날 전까지 나온 표본 밖 예측의 확장 창 80% 분위
    (모델마다 '위험 높음' 비율이 10~20%로 제각각이던 것 맞추기)
 4) 단순 위험 지표 대조: SPY 20일 변동성 / EWMA 변동성(λ 0.94) / VIX 수준 / SPY 5일 변동성
 5) 증분 정보: 매년 로지스틱(변동성 하나) vs (변동성 + CNN 확률) -> CNN이 변동성 위에 더하는 AUC
 6) 현금 이자(3개월 국채), 비용 2배(0.10%)
 7) 무작위 대조: CNN '위험 높음' 신호를 시간축으로 통째 돌려 밀기(원형 이동) 1,000번 -> 몰림 구조는 같고 시점만 무작위
"""
import os
import sys
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hm_lib as H

out = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


px = H.load_px()
D = H.build(px)
X, y, has_y, dates, ret = D["X"], D["y"], D["has_y"], D["dates"], D["ret"]
spy_ret = ret["SPY"]
SEEDS = [42, 43, 44, 45, 46]
runs = {s: pickle.load(open(os.path.join(H.WORK, f"cnn_base_s{s}.pkl"), "rb")) for s in SEEDS if os.path.exists(os.path.join(H.WORK, f"cnn_base_s{s}.pkl"))}
P(f"[예측] CNN 기본 시드 {len(runs)}개: {list(runs)}")
prob_s = pd.DataFrame({s: r["prob"] for s, r in runs.items()})
probk_s = pd.DataFrame({s: r["prob_keep"] for s, r in runs.items()})
mask = prob_s.notna().all(axis=1).values & has_y
test = dates[prob_s.notna().all(axis=1).values]
idx = np.isin(dates, test)
cash = H.cash_daily(test)

# 점수들
vol20 = spy_ret.rolling(20).std().reindex(dates)
vol5 = spy_ret.rolling(5).std().reindex(dates)
ewma = np.sqrt((spy_ret ** 2).ewm(alpha=0.06).mean()).reindex(dates)
vix = H.load_vix(dates)
prob_lr = pd.read_pickle(os.path.join(H.WORK, "logit_base.pkl"))
cnn_avg = prob_s.rank(pct=True).mean(axis=1)            # 시드마다 눈금이 달라 순위로 바꿔 평균
cnnk_avg = probk_s.rank(pct=True).mean(axis=1)
scores = {"CNN 전체(시드5 평균)": cnn_avg, "CNN 고른 자산(시드5 평균)": cnnk_avg, "로지스틱(그림)": prob_lr,
          "SPY 20일 변동성": vol20, "SPY 5일 변동성": vol5, "EWMA 변동성(λ0.94)": ewma, "VIX": vix}
for s in runs:
    scores[f"CNN 전체 시드{s}"] = prob_s[s]

# 5) 증분 정보: 해마다 로지스틱 (변동성) vs (변동성 + CNN 확률) - CNN 확률은 표본 밖 예측이라 그 전 해 표본 밖 값으로만 학습
inc = {"변동성만": pd.Series(np.nan, index=dates), "변동성+CNN": pd.Series(np.nan, index=dates), "변동성+VIX": pd.Series(np.nan, index=dates)}
feat = pd.DataFrame({"lv": np.log(vol20), "cnn": cnn_avg, "vix": np.log(vix)}, index=dates)
for yr in range(2013, dates.max().year + 1):
    tr = np.where((dates.year < yr) & (dates.year >= 2012) & has_y & feat.notna().all(axis=1).values)[0]
    tr = tr[tr < np.where(dates.year == yr)[0][0] - 5]
    te = np.where((dates.year == yr) & feat.notna().all(axis=1).values)[0]
    if len(tr) < 200 or len(te) == 0:
        continue
    for k, cols in (("변동성만", ["lv"]), ("변동성+CNN", ["lv", "cnn"]), ("변동성+VIX", ["lv", "vix"])):
        m = LogisticRegression(max_iter=2000).fit(feat.iloc[tr][cols].values, y[tr])
        inc[k].iloc[te] = m.predict_proba(feat.iloc[te][cols].values)[:, 1]
for k, v in inc.items():
    scores[f"증분: {k}(2013~)"] = v

cls = {}
for k, sc in scores.items():
    v = sc.values
    mk = mask & ~np.isnan(v)
    cls[k] = {"AUC": roc_auc_score(y[mk], v[mk]), "날 수": int(mk.sum())}
# 같은 2013~ 표본에서 비교
mk13 = mask & (dates.year >= 2013) & ~np.isnan(inc["변동성+CNN"].values)
for k in ["CNN 전체(시드5 평균)", "SPY 20일 변동성", "VIX"]:
    cls[k]["AUC(2013~ 같은 날)"] = roc_auc_score(y[mk13], scores[k].values[mk13])
for k in inc:
    cls[f"증분: {k}(2013~)"]["AUC(2013~ 같은 날)"] = roc_auc_score(y[mk13], inc[k].values[mk13])
cls = pd.DataFrame(cls).T
cls.index.name = "점수"
P("\n[급락 예측력] AUC (2012-01~ 표본 밖, 정답 5일 안 SPY −3%)")
P(H.md_table(cls))
seed_auc = [cls.loc[f"CNN 전체 시드{s}", "AUC"] for s in runs]
P(f"  시드별 CNN AUC: " + ", ".join(f"{s}: {a:.3f}" for s, a in zip(runs, seed_auc)) + f" → 평균 {np.mean(seed_auc):.3f} ± {np.std(seed_auc, ddof=1):.3f}")
cc = prob_s.corr(method="spearman").values
P(f"  시드끼리 예측 순위상관 평균 {cc[np.triu_indices_from(cc, 1)].mean():.3f}")
cls.to_csv(os.path.join(H.RES, "1_rev1_분류.csv"), encoding="utf-8-sig")


# 3) 문턱값: 표본 밖 확장 창 분위 (그날 전까지 값으로, 최소 250일; 처음 250일은 학습 구간 분위)
def hi_oos(sc, q=0.8, insample=None):
    s = pd.Series(sc.values, index=dates)
    thr = s.expanding(250).quantile(q).shift(1)   # 모델 점수는 2012년부터만 값이 있어 자동으로 표본 밖 값만 씀, 변동성·VIX는 2007년부터
    if insample is not None:
        thr = thr.fillna(pd.Series(insample, index=dates))
    return (s > thr).values


def hi_ins(run_list, key="thr", pk="prob", q=0.8):
    """시드마다 학습 구간 분위로 위험 높음 -> 시드 과반이면 위험"""
    votes = []
    for r in run_list:
        th = np.array([r[key][q].get(t.year, np.nan) for t in dates])
        votes.append(r[pk].values > th)
    return np.mean(votes, axis=0) > 0.5


ma200 = px["SPY"].rolling(200).mean()
above = (px["SPY"] > ma200).reindex(dates).fillna(False).values
hi = {
    "CNN(표본 안 문턱, 시드 과반)": hi_ins(list(runs.values())),
    "CNN(표본 밖 문턱)": hi_oos(cnn_avg),
    "CNN 시드42만(표본 안 문턱, 원본 방식)": hi_ins([runs[42]]),
    "고른자산 CNN(표본 밖 문턱)": hi_oos(cnnk_avg),
    "로지스틱(표본 밖 문턱)": hi_oos(prob_lr),
    "20일 변동성(확장 분위)": hi_oos(vol20),
    "EWMA 변동성(확장 분위)": hi_oos(ewma),
    "VIX(확장 분위)": hi_oos(vix),
    "변동성+CNN 로지스틱(확장 분위)": hi_oos(inc["변동성+CNN"]),
}
P("\n'위험 높음' 날 비율(표본 밖 구간): " + ", ".join(f"{k} {hi[k][idx].mean() * 100:.1f}%" for k in hi))

rows, rets = {}, {}


def add(name, hold, delay=1, cost=0.0005, use_cash=True):
    r, inm, ntr = H.bt(hold[idx].astype(float), spy_ret, test, cost=cost, delay=delay, cash=cash if use_cash else None)
    rets[name] = r
    st = H.perf(r)
    st["시장 보유 비율"] = inm
    st["매매 횟수"] = ntr
    rows[name] = st
    return r


ones = np.ones(len(dates), dtype=bool)
add("SPY 보유", ones)
add("200일선 위에서만", above)
for k, h in hi.items():
    add(f"200일선 + {k} 낮을 때만", above & ~h)
    add(f"{k} 낮을 때만(200일선 없음)", ~h)
# 체결 시점·비용·현금 영향 (주요 3개)
for k, h in (("200일선 위에서만", above), ("200일선 + CNN(표본 안 문턱, 시드 과반) 낮을 때만", above & ~hi["CNN(표본 안 문턱, 시드 과반)"]),
             ("200일선 + 20일 변동성(확장 분위) 낮을 때만", above & ~hi["20일 변동성(확장 분위)"])):
    add(f"{k} · 신호 종가 체결·현금 0(원본)", h, delay=0, use_cash=False)
    add(f"{k} · 비용 0.10%", h, cost=0.001)
tab = pd.DataFrame(rows).T
tab.index.name = "전략 (다음 날 체결, 편도 0.05%, 현금 = 3개월 국채; 따로 적은 것 제외)"
for k in tab.index:
    tab.loc[k, "SPY 대비 연초과"], tab.loc[k, "SPY 대비 t"] = H.diff_t(rets[k], rets["SPY 보유"])
    tab.loc[k, "200일선 대비 연초과"], tab.loc[k, "200일선 대비 t"] = H.diff_t(rets[k], rets["200일선 위에서만"])
tab = tab.sort_values("샤프", ascending=False)
tab.to_csv(os.path.join(H.RES, "1_rev1_성과.csv"), encoding="utf-8-sig")
pd.DataFrame(rets).to_csv(os.path.join(H.RES, "1_rev1_일수익.csv"), encoding="utf-8-sig")
P("\n[보완 1 성과] 2012-01~2026-10 (샤프 높은 순)")
P(H.md_table(tab[["CAGR", "변동성", "샤프", "MDD", "시장 보유 비율", "매매 횟수", "SPY 대비 연초과", "SPY 대비 t", "200일선 대비 연초과", "200일선 대비 t"]],
             pct_cols=("CAGR", "변동성", "MDD", "시장 보유 비율", "SPY 대비 연초과", "200일선 대비 연초과"), digits=3))

# 7) 무작위 대조: 위험 신호 원형 이동
rng = np.random.default_rng(11)
P("\n[무작위 대조] '위험 높음' 신호를 시간축으로 원형 이동 1,000번 (200일선 + 신호, 다음 날 체결)")
rrow = {}
for k in ["CNN(표본 안 문턱, 시드 과반)", "CNN(표본 밖 문턱)", "20일 변동성(확장 분위)", "VIX(확장 분위)"]:
    h = hi[k][idx]
    ab = above[idx]
    real = H.perf(rets[f"200일선 + {k} 낮을 때만"])
    sh, mdd = [], []
    for _ in range(1000):
        sft = np.roll(h, rng.integers(250, len(h) - 250))
        r, _, _ = H.bt((ab & ~sft).astype(float), spy_ret, test, cost=0.0005, delay=1, cash=cash)
        st = H.perf(r)
        sh.append(st["샤프"])
        mdd.append(st["MDD"])
    rrow[k] = {"실제 샤프": real["샤프"], "무작위 샤프 평균": np.mean(sh), "샤프 백분위": float((np.array(sh) < real["샤프"]).mean()),
               "실제 MDD": real["MDD"], "무작위 MDD 평균": np.mean(mdd), "MDD 백분위(얕을수록 높음)": float((np.array(mdd) < real["MDD"]).mean())}
rt = pd.DataFrame(rrow).T
rt.index.name = "신호"
rt.to_csv(os.path.join(H.RES, "1_rev1_무작위.csv"), encoding="utf-8-sig")
P(H.md_table(rt, pct_cols=("샤프 백분위", "실제 MDD", "무작위 MDD 평균", "MDD 백분위(얕을수록 높음)")))

yk = ["SPY 보유", "200일선 위에서만", "200일선 + CNN(표본 안 문턱, 시드 과반) 낮을 때만", "200일선 + CNN(표본 밖 문턱) 낮을 때만",
      "200일선 + 20일 변동성(확장 분위) 낮을 때만", "200일선 + VIX(확장 분위) 낮을 때만", "20일 변동성(확장 분위) 낮을 때만(200일선 없음)"]
yt = H.yearly({k: rets[k] for k in yk})
yt.to_csv(os.path.join(H.RES, "1_rev1_연도별.csv"), encoding="utf-8-sig")
P("\n[연도별]\n" + H.md_table(yt, pct_cols="all"))
with open(os.path.join(H.RES, "1_rev1_console.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
print("[완료]")
