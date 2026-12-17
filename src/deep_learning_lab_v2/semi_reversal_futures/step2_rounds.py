# -*- coding: utf-8 -*-
"""기본 실행 + 3회 보완. 두 방식 같이:
 B(이후 방식, 2026-12-04 규칙): 보완마다 학습 구간 샤프만 비교, +0.05 이상 오를 때만 유지, 검증 구간은 맨 끝 1번.
 A(이전 방식): 보완점 전부를 전체 구간 샤프로 보고 오르면 반영(문턱 없음).
결과: results/시도기록.csv, results/회차표.csv"""
import json
import numpy as np, pandas as pd
from lib import HERE, run, metrics, split, TRAIN_END

p = pd.read_pickle(HERE / "results" / "panel.pkl")
TRIALS = []

def ev(cfg, method, rnd, what):
    d, g, t = run(p, cfg)
    tr = d[:TRAIN_END]
    m_tr = metrics(tr, t, "학습"); m_all = metrics(d, t, "전체")
    TRIALS.append({"방식": method, "회차": rnd, "시도": what, "설정": json.dumps(cfg, ensure_ascii=False),
                   "학습_샤프": m_tr["샤프"], "전체_샤프": m_all["샤프"], "학습_매매수": m_tr.get("매매수"),
                   "학습_1회비용후": m_tr.get("1회평균_비용후"), "학습_t": m_tr.get("t_비용후"),
                   "학습_일간샤프": tr.mean() / tr.std() if tr.std() > 0 else 0, "전체_일간샤프": d.mean() / d.std()})
    return m_tr["샤프"], m_all["샤프"]

ROUNDS = {
    1: [("시가 갭이 실제로 위로 열린 날만(gap_up)", [{"gap_up": True}]),
        ("만기일(둘째 목요일) 제외", [{"no_expiry": True}]),
        ("신호를 SOXX−SPY(반도체 초과 수익)로", [{"excess": True}])],
    2: [("기준 분위 주변값 70%·90%", [{"q": 70}, {"q": 90}]),
        ("변동성 높은 국면(20일 변동성 상위 1/3)만", [{"vol_hi": True}]),
        ("코스피 200일선 국면(위만·아래만)", [{"regime": "above"}, {"regime": "below"}])],
    3: [("SOXX 크기 비례 금액(1~2배)", [{"size": True}]),
        ("코스피200 선물 매수로 시장 헤지", [{"hedge": True}]),
        ("종목 하나만(SK하이닉스·삼성전자)", [{"codes": ["000660"]}, {"codes": ["005930"]}])],
}

base = {"q": 80}
log = []
for method in ["B", "A"]:
    cur = dict(base)
    s_tr, s_all = ev(cur, method, 0, "기본")
    log.append({"방식": method, "회차": "기본", "바꾼 것": "기본(SOXX 80% 분위, 두 종목 선물, 시가 매도·종가 매수)", "학습_샤프": s_tr, "전체_샤프": s_all, "설정": dict(cur)})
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
