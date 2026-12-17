# -*- coding: utf-8 -*-
"""기본 실행 + 3회 보완, 두 방식 같이 (KODEX 반도체 기준, 비용 0.10%로 점수 비교).
 B(이후, 2026-12-04 규칙): 보완마다 학습 구간(2014-2021) 샤프만 비교, +0.05 이상 오를 때만 유지, 검증 구간은 맨 끝 1번.
 A(이전): 보완점 전부를 전체 구간 샤프로 보고 오르면 반영(문턱 없음).
결과: results/시도기록.csv, results/회차표.csv"""
import json
import numpy as np, pandas as pd
from lib import HERE, load_panel, run, metrics, TRAIN_END, SEL_COST

p = load_panel(); TRIALS = []

def ev(cfg, method, rnd, what):
    d, t = run(p, cfg, "091160", SEL_COST)
    tr = d[:TRAIN_END]
    m_tr = metrics(tr, t[t.date <= TRAIN_END], "학습"); m_all = metrics(d, t, "전체")
    TRIALS.append({"방식": method, "회차": rnd, "시도": what, "설정": json.dumps(cfg, ensure_ascii=False),
                   "학습_샤프": m_tr["샤프"], "전체_샤프": m_all["샤프"], "학습_매매수": m_tr.get("매매수"),
                   "학습_1회비용후": m_tr.get("1회평균_비용후"), "학습_t": m_tr.get("t_비용후"),
                   "학습_일간샤프": tr.mean() / tr.std() if tr.std() > 0 else 0, "전체_일간샤프": d.mean() / d.std()})
    return m_tr["샤프"], m_all["샤프"]

ROUNDS = {
    1: [("변동성 국면: 최근 20일 변동성이 확장 창 상위 1/3 일 때만", [{"vol": "3rd"}]),
        ("확률 비례 금액(기준선 0.5 → 맨 위 1.0)", [{"size": True}])],
    2: [("변동성 경계 주변값(상위 1/2·상위 1/4 — 변동성 필터를 이미 쓴 경우만 바꿈)", [{"vol": "half"}, {"vol": "quarter"}]),
        ("확률 기준선 주변값(70%·90% 분위)", [{"thr": 0.7}, {"thr": 0.9}])],
    3: [("SOXX 200일선 위일 때만", [{"up200": True}]),
        ("변동성 측정 창 주변값(10일·40일)", [{"vw": 10}, {"vw": 40}])],
}

base = {}
log = []
for method in ["B", "A"]:
    cur = dict(base)
    s_tr, s_all = ev(cur, method, 0, "기본")
    log.append({"방식": method, "회차": "기본", "바꾼 것": "기본(로지스틱 상위 20% 시가 매수·종가 매도, 비용 0.10%)", "학습_샤프": s_tr, "전체_샤프": s_all, "설정": dict(cur)})
    for rnd, cands in ROUNDS.items():
        changes = []
        for what, opts in cands:
            best = None
            for o in opts:
                c = {**cur, **o}
                a, b = ev(c, method, rnd, f"{what} {o}")
                score = a if method == "B" else b
                if best is None or score > best[0]:
                    best = (score, o, a, b)
            ref = s_tr if method == "B" else s_all
            need = 0.05 if method == "B" else 0.0
            if best[0] - ref >= need and best[0] > ref:
                cur = {**cur, **best[1]}; s_tr, s_all = best[2], best[3]
                changes.append(f"유지: {what} {best[1]} ({'학습' if method=='B' else '전체'} 샤프 {ref:.2f}→{best[0]:.2f})")
            else:
                changes.append(f"되돌림: {what} (최고 {best[1]} {best[0]:.2f}, 기준 {ref:.2f})")
        log.append({"방식": method, "회차": f"보완{rnd}", "바꾼 것": " / ".join(changes), "학습_샤프": s_tr, "전체_샤프": s_all, "설정": dict(cur)})
    print(f"[{method}] 최종 설정 {cur}  학습 샤프 {s_tr:.2f}, 전체 샤프 {s_all:.2f}")

tr = pd.DataFrame(TRIALS); tr.to_csv(HERE / "results" / "시도기록.csv", index=False, encoding="utf-8-sig")
lg = pd.DataFrame(log); lg["설정"] = lg["설정"].map(lambda x: json.dumps(x, ensure_ascii=False))
lg.to_csv(HERE / "results" / "회차표.csv", index=False, encoding="utf-8-sig")
print("시도 횟수: B", (tr.방식 == "B").sum(), "/ A", (tr.방식 == "A").sum())
for _, r in lg.iterrows():
    print(f"  {r.방식} {r.회차}: 학습 {r.학습_샤프:.2f} 전체 {r.전체_샤프:.2f} | {r['바꾼 것']}")
