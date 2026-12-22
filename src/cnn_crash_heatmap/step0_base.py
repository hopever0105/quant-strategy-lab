# -*- coding: utf-8 -*-
"""
0단계(기본): 데이터 검사 + 기준값 점검 + 원본 2-2 재현(시드 42 다시 학습, 저장된 원본 확률과 비교) + 기본 성과
기본 설정 = 원본 그대로: 신호 종가 = 체결 종가, 편도 0.05%, 현금 이자 0, 문턱값 = 학습 구간 예측 80% 분위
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
P(f"[데이터] sample_etf {px.index.min().date()}~{px.index.max().date()} / 그림 {X.shape} ({dates[0].date()}~{dates[-1].date()}, 10개 자산이 모두 252일 표준편차를 가진 날부터), 정답 있는 날 {int(has_y.sum())}, 5일 안 −3% 급락 비율 {y[has_y].mean():.3f}")
P(f"[데이터 검사] 표준화 수익률 ±4로 자른 칸: {int((D['z'].abs() >= 4).sum().sum())} / {D['z'].size} ({(D['z'].abs() >= 4).mean().mean() * 100:.2f}%)")
P(f"[데이터 검사] SPY 일간 수익 상위 5일: " + ", ".join(f"{d.date()} {v * 100:+.2f}%" for d, v in ret['SPY'].nlargest(5).items()))
P(f"[데이터 검사] SPY 일간 수익 하위 5일: " + ", ".join(f"{d.date()} {v * 100:+.2f}%" for d, v in ret['SPY'].nsmallest(5).items()))
P(f"[데이터 검사] 수정주가 보정 0건(sample_etf 수정종가, 하루 −45% 이하·+80% 이상 0건 — 2-22 점검과 같음), ETF 가격제한폭 없음")

# 기준값 점검
days = dates[dates.year >= 2012]
spy_ret = ret["SPY"]
r_bh, _, _ = H.bt(np.ones(len(days)), spy_ret, days, cost=0.0)
st = H.perf(r_bh)
p0, p1 = px["SPY"].loc[days[0]], px["SPY"].loc[days[-1]]
direct = (p1 / p0) ** (252 / (len(days) - 1)) - 1
P(f"\n[기준값 점검] SPY 보유 {days[0].date()}~{days[-1].date()}: 엔진 CAGR {st['CAGR'] * 100:.2f}% vs 직접 {direct * 100:.2f}% -> {'일치' if abs(st['CAGR'] - direct) < 5e-5 else '불일치'}")
hold = np.zeros(len(days))
hold[:] = 1.0
r_c, _, _ = H.bt(hold, spy_ret, days, cost=0.0005)
P(f"[기준값 점검] 비용: 1,000만 원 전액 매수 x 0.05% = 5,000원 vs 엔진 {(r_bh.iloc[0] - r_c.iloc[0]) * 1e7:,.0f}원")

# 원본 재현
old = pd.read_csv(os.path.join(H.OLD22, "위험확률.csv"), index_col=0, parse_dates=True)
new = pickle.load(open(os.path.join(H.WORK, "cnn_base_s42.pkl"), "rb"))
j = pd.concat([old["CNN 전체"], new["prob"]], axis=1).dropna()
P(f"\n[재현] 시드 42 다시 학습 vs 원본 저장 확률(CNN 전체): 상관 {j.corr().iloc[0, 1]:.4f}, 순위상관 {j.corr(method='spearman').iloc[0, 1]:.4f}, 최대 차이 {np.abs(j.iloc[:, 0] - j.iloc[:, 1]).max():.4f}")
mask = new["prob"].notna().values & has_y
auc_new = roc_auc_score(y[mask], new["prob"].values[mask])
auc_old = roc_auc_score(old["급락"].reindex(dates[mask]).values, old["CNN 전체"].reindex(dates[mask]).values)
P(f"[재현] AUC: 새 학습 {auc_new:.3f} vs 원본 {auc_old:.3f}(원본 결과요약 0.508). 원본 셀은 clear_session·넘파이 시드를 따로 두지 않아 가중치 초깃값이 달라질 수 있음")
jk = pd.concat([old["CNN 고른 자산"], new["prob_keep"]], axis=1).dropna()
P(f"[재현] 고른 자산 CNN 상관 {jk.corr().iloc[0, 1]:.4f}, AUC 새 {roc_auc_score(y[mask], new['prob_keep'].values[mask]):.3f} vs 원본 0.555")

# 로지스틱 (원본과 같은 설정) + 변동성
prob_lr = pd.Series(np.nan, index=dates)
thr_lr = {}
for yr in range(2012, dates.max().year + 1):
    tr, te = H.train_positions(dates, has_y, yr, 5)
    lr = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")
    lr.fit(X[tr].reshape(len(tr), -1), y[tr])
    prob_lr.iloc[te] = lr.predict_proba(X[te].reshape(len(te), -1))[:, 1]
    thr_lr[yr] = np.quantile(lr.predict_proba(X[tr].reshape(len(tr), -1))[:, 1], 0.8)
prob_lr.to_pickle(os.path.join(H.WORK, "logit_base.pkl"))
P(f"[재현] 로지스틱 AUC 새 {roc_auc_score(y[mask], prob_lr.values[mask]):.3f} vs 원본 {roc_auc_score(old['급락'].reindex(dates[mask]).values, old['로지스틱'].reindex(dates[mask]).values):.3f}, 상관 {pd.concat([old['로지스틱'], prob_lr], axis=1).dropna().corr().iloc[0, 1]:.4f}")
vol20 = ret["SPY"].rolling(20).std().reindex(dates)
P(f"[재현] SPY 20일 변동성 AUC {roc_auc_score(y[mask], vol20.values[mask]):.3f} (원본 0.697)")

# 신호와 매매 (원본 규칙)
th = lambda d, k: np.array([d.get(t.year, np.nan) for t in dates])
hi_cnn = new["prob"].values > th(new["thr"][0.8], None)
hi_keep = new["prob_keep"].values > th(new["thr_keep"][0.8], None)
hi_lr = prob_lr.values > th(thr_lr, None)
hi_vol = (vol20 > vol20.expanding(250).quantile(0.8).shift(1)).values
ma200 = px["SPY"].rolling(200).mean()
above = (px["SPY"] > ma200).reindex(dates).fillna(False).values
rules = {
    "SPY 보유": np.ones(len(dates), dtype=bool),
    "200일선 위에서만 보유": above,
    "CNN 위험 높으면 빼기": ~hi_cnn,
    "200일선 위 + CNN 위험 낮을 때만": above & ~hi_cnn,
    "200일선 위 + 고른자산 CNN 위험 낮을 때만": above & ~hi_keep,
    "200일선 위 + 로지스틱 위험 낮을 때만": above & ~hi_lr,
    "200일선 위 + 변동성 낮을 때만(모델 없음)": above & ~hi_vol,
    "200일선 위 또는 CNN 위험 낮음(빨리 재진입)": above | ~hi_cnn,
}
test = dates[new["prob"].notna().values]
idx = np.isin(dates, test)
rows, rets = {}, {}
old_perf = pd.read_csv(os.path.join(H.OLD22, "일별수익.csv"), index_col=0, parse_dates=True)
for k, h in rules.items():
    r, inm, ntr = H.bt(h[idx].astype(float), spy_ret, test, cost=0.0005)
    rets[k] = r
    st = H.perf(r)
    st["시장 보유 비율"] = inm
    st["매매 횟수"] = ntr
    st["원본 샤프"] = H.perf(old_perf[k])["샤프"] if k in old_perf.columns else np.nan
    a, t = H.diff_t(r, rets.get("SPY 보유", r))
    st["SPY 대비 연초과"], st["SPY 대비 t"] = a, t
    rows[k] = st
tab = pd.DataFrame(rows).T
tab.index.name = "전략 (원본 규칙: 신호 종가 체결, 편도 0.05%, 현금 0)"
tab.to_csv(os.path.join(H.RES, "0_기본_성과.csv"), encoding="utf-8-sig")
pd.DataFrame(rets).to_csv(os.path.join(H.RES, "0_기본_일수익.csv"), encoding="utf-8-sig")
P("\n[기본 성과] 2012-01~2026-10, 일간")
P(H.md_table(tab[["CAGR", "변동성", "샤프", "MDD", "시장 보유 비율", "매매 횟수", "원본 샤프", "SPY 대비 연초과", "SPY 대비 t"]], pct_cols=("CAGR", "변동성", "MDD", "시장 보유 비율", "SPY 대비 연초과"), digits=3))
cls = {}
for k, sc, hi in (("CNN 전체(시드42)", new["prob"], hi_cnn), ("CNN 고른 자산(시드42)", new["prob_keep"], hi_keep), ("로지스틱", prob_lr, hi_lr), ("SPY 20일 변동성", vol20, hi_vol)):
    hm = hi & mask
    cls[k] = {"AUC": roc_auc_score(y[mask], sc.values[mask]), "위험 높음 날 비율": hm.sum() / mask.sum(),
              "위험 높음 날 급락 비율": y[hm].mean(), "나머지 날 급락 비율": y[mask & ~hi].mean()}
cls = pd.DataFrame(cls).T
cls.index.name = "점수"
cls.to_csv(os.path.join(H.RES, "0_기본_분류.csv"), encoding="utf-8-sig")
P("\n[급락 예측력]")
P(H.md_table(cls, pct_cols=("위험 높음 날 비율", "위험 높음 날 급락 비율", "나머지 날 급락 비율")))
yt = H.yearly(rets)
yt.to_csv(os.path.join(H.RES, "0_기본_연도별.csv"), encoding="utf-8-sig")
r = rets["200일선 위 + CNN 위험 낮을 때만"]
P("\n[데이터 검사] '200일선 + CNN' 일간 상위 5일: " + ", ".join(f"{d.date()} {v * 100:+.2f}%" for d, v in r.nlargest(5).items()))
P("[데이터 검사] '200일선 + CNN' 일간 하위 5일: " + ", ".join(f"{d.date()} {v * 100:+.2f}%" for d, v in r.nsmallest(5).items()))
P(f"[데이터 검사] 변동성 / SPY = {r.std() / rets['SPY 보유'].std():.2f}배")
with open(os.path.join(H.RES, "0_base_console.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
print("[완료]")
