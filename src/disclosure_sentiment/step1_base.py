# -*- coding: utf-8 -*-
"""1회차(기본): LightGBM 세 모델 — 주가만 / 주가+재무 / 주가+재무+공시 — 다음 5일 수익 순위, 해마다 재학습(2017~)
평가는 학습 구간(2017~2021)만 본다(검증 2022~ 은 3회 보완 뒤 한 번 — 과최적화 막는 법 ②).
- 주간 IC(예측 vs 다음 5일 수익 스피어만) 평균·t, 공시 모델 − 재무 모델 IC 차의 짝 t
- 매주 상위 10% 동일가중, 비용 편도 0.25% → 학습 구간 샤프·연수익·동일가중 대비 알파 t, 비용 2배
출력: results/1_모델.csv, work/pred1_<모델>.pkl
"""
import sys
import time

import numpy as np
import pandas as pd

import ds_lib as S

sys.stdout.reconfigure(encoding="utf-8")
p = S.p
t0 = time.time()
TR = ("2017-01-01", "2022-01-01")

df = S.frame()
MODELS = {"주가": S.PRICE, "주가+재무": S.PRICE + S.FIN, "주가+재무+공시": S.PRICE + S.FIN + S.DISC}
rows, ics = [], {}
for tag, feats in MODELS.items():
    fn = S.WORK / f"pred1_{tag}.pkl"
    if "공시" not in tag and fn.exists():        # 공시 없는 모델은 공시 자료와 무관 → 저장본 재사용
        pr = pd.read_pickle(fn)
    else:
        pr = S.wf5(df, feats)
        pd.to_pickle(pr, fn)
    tr = pr[(pr["d"] >= TR[0]) & (pr["d"] < TR[1])]
    ic = S.week_ic(tr)
    ics[tag] = ic
    m, r = S.evaluate(pr, tag, seg=TR)
    m2, _ = S.evaluate(pr, tag, seg=TR, cost_mult=2.0)
    m["주간 IC"], m["주간 IC t"] = S.ic_stats(ic)
    m["비용 2배 연"] = m2["연수익(CAGR)"]
    m["비용 2배 샤프"] = m2["샤프"]
    rows.append(m)
    p(f"{tag:10s} 학습 IC {m['주간 IC']:.4f}(t {m['주간 IC t']:.1f}) 연 {m['연수익(CAGR)']:.1%} 샤프 {m['샤프']:.2f} "
      f"낙폭 {m['최대낙폭']:.0%} EW대비 {m['동일가중 대비 알파']:+.1%}(t {m['동일가중 대비 t']:.2f}) 회전 {m['연 회전율(편도)']:.1f} "
      f"비용2배 {m['비용 2배 연']:.1%}  {time.time() - t0:.0f}초")
for a, b in [("주가+재무+공시", "주가+재무"), ("주가+재무", "주가")]:
    dlt = (ics[a] - ics[b]).dropna()
    p(f"IC 차 {a} − {b}: {dlt.mean():+.4f} (짝 t {dlt.mean() / dlt.std() * np.sqrt(len(dlt)):.2f}, {len(dlt)}주)")
    rows.append({"설정": f"IC 차 {a} − {b}", "주간 IC": dlt.mean(), "주간 IC t": dlt.mean() / dlt.std() * np.sqrt(len(dlt))})
ew = S.ew_ret(pd.Timestamp("2017-01-01"))
ewt = ew[(ew.index >= TR[0]) & (ew.index < TR[1])]
rows.append({"설정": "유니버스 동일가중(학습 구간)", "샤프": S.sharpe(ewt), "연수익(CAGR)": (1 + ewt).prod() ** (252 / len(ewt)) - 1})
p(f"동일가중 학습 구간 샤프 {S.sharpe(ewt):.2f}")
pd.DataFrame(rows).to_csv(S.OUT / "1_모델.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
