# -*- coding: utf-8 -*-
"""보완 3(최종): 학습을 다시 하지 않고 이미 저장한 예측으로 정리 (results/3_성과.csv·3_시드.csv·3_구간.csv)
① 시드 15개 평균: base(0~4)·r3_s59(5~9)·r3_s1014(10~14) 예측 확률을 평균 → AUC·이진·비례
② 시드 묶음 사이 흩어짐: 세 묶음의 AUC·이진 샤프 범위
③ 2026 제외(코스피 2026 자료 확인 필요): 2005~2025 만으로 보유·200일선·LSTM 15시드·변동성 맞춤
④ 200일선 주변값: 150·250일선, 200일선 ±2% 띠(띠 안에서는 직전 비중 유지 — 휩쏘 줄이기)
⑤ V자 반등 구간: 2009-03~2009-12, 2020-03-23~2020-12, 2025-04-08~2025-12 수익(보유 대비 놓친 몫)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import rg_lib as G

sys.stdout.reconfigure(encoding="utf-8")
START = pd.Timestamp("2005-01-01")
END25 = pd.Timestamp("2025-12-31")
rows, seedrows, segrows = [], [], []


def stat(ret, a=None, b=None):
    x = ret
    if a is not None:
        x = x[x.index >= pd.Timestamp(a)]
    if b is not None:
        x = x[x.index <= pd.Timestamp(b)]
    cg = (1 + x).prod() ** (252 / len(x)) - 1
    sh = (x.mean() * 252) / (x.std() * np.sqrt(252))
    mdd = float(((1 + x).cumprod() / (1 + x).cumprod().cummax() - 1).min())
    tot = (1 + x).prod() - 1
    return cg, sh, mdd, tot


def band_rule(P, ma, band):
    up = P > ma * (1 + band)
    dn = P < ma * (1 - band)
    w = pd.Series(np.nan, index=P.index)
    w[up] = 1.0
    w[dn] = 0.0
    return w.ffill().fillna(1.0)


for name in ["KR", "US"]:
    mk, r, rf, df = G.frame(name)
    preds = {t: pd.read_pickle(G.WORK / f"pred_{t}_{name}.pkl") for t in ["base", "r3_s59", "r3_s1014"]}
    p15 = pd.concat(preds.values(), axis=1).mean(axis=1)
    m = pd.concat([p15.rename("p"), df[["P", "y"]]], axis=1)
    m = m[m.index >= START]
    # ② 묶음별 + 15 평균 AUC
    for t, pr in list(preds.items()) + [("15시드 평균", p15)]:
        q = pd.concat([pr.rename("p"), df["y"]], axis=1).dropna()
        q = q[q.index >= START]
        auc = roc_auc_score(q["y"], q["p"])
        met, ret, _ = G.run(mk, r, rf, (pr > 0.5).astype(float).reindex(m.index), f"{t} 이진", START)
        seedrows.append({"시장": name, "묶음": t, "AUC": auc, "확률 평균": q["p"].mean(),
                         "100% 비율": (q["p"] > 0.5).mean(), "이진 샤프": met["샤프"], "이진 MDD": met["최대낙폭"]})
    P = df["P"]
    vol20 = r.rolling(20).std() * np.sqrt(252)
    sets = {
        "보유": pd.Series(1.0, index=m.index),
        "200일선": (P > P.rolling(200).mean()).astype(float),
        "150일선": (P > P.rolling(150).mean()).astype(float),
        "250일선": (P > P.rolling(250).mean()).astype(float),
        "200일선 ±2% 띠": band_rule(P, P.rolling(200).mean(), 0.02),
        "LSTM 15시드 이진": (m["p"] > 0.5).astype(float),
        "LSTM 15시드 비례": (2 * m["p"] - 0.5).clip(0, 1),
        "변동성 맞춤 12%": (0.12 / vol20).clip(upper=1.0).fillna(1.0),
    }
    for lab, w in sets.items():
        w = w.reindex(m.index)
        met, ret, res = G.run(mk, r, rf, w, lab, START)
        nchg = int((w.diff().abs() > 1e-9).sum())
        cg25, sh25, mdd25, _ = stat(ret, None, END25)
        rows.append({"시장": name, "설정": lab, "CAGR": met["연수익(CAGR)"], "샤프": met["샤프"], "MDD": met["최대낙폭"],
                     "변동성": met["변동성"], "평균 비중": float(w.mean()), "바뀐 횟수": nchg,
                     "알파 t": met["알파 t"], "2005~2025 CAGR": cg25, "2005~2025 샤프(무위험0)": sh25, "2005~2025 MDD": mdd25})
        for seg_name, a, b in [("2009 반등", "2009-03-02", "2009-12-31"), ("2020 반등", "2020-03-23", "2020-12-31"),
                               ("2025 반등", "2025-04-08", "2025-12-31"), ("2008 하락", "2008-01-01", "2008-12-31"),
                               ("2022 하락", "2022-01-01", "2022-12-31")]:
            segrows.append({"시장": name, "설정": lab, "구간": seg_name, "누적 수익": stat(ret, a, b)[3]})
        if lab == "LSTM 15시드 이진":
            top = ret.sort_values()
            print(f"[포트 검사] {name} {lab} 상위 5일 " + ", ".join(f"{d:%Y-%m-%d} {v:+.1%}" for d, v in top[::-1][:5].items())
                  + " / 하위 5일 " + ", ".join(f"{d:%Y-%m-%d} {v:+.1%}" for d, v in top[:5].items()))
    # 비용 점검: 1,000만 원 거래 비용
    print(f"[비용 점검] {name} 1,000만 원 × 편도 {G.COST:.2%} = {1e7 * G.COST:,.0f}원")

out = pd.DataFrame(rows)
out.to_csv(G.OUT / "3_성과.csv", index=False, encoding="utf-8-sig")
sd = pd.DataFrame(seedrows)
sd.to_csv(G.OUT / "3_시드.csv", index=False, encoding="utf-8-sig")
sg = pd.DataFrame(segrows).pivot_table(index=["시장", "설정"], columns="구간", values="누적 수익", sort=False)
sg.to_csv(G.OUT / "3_구간.csv", encoding="utf-8-sig")


def pc(x):
    return f"{x:.1%}".replace("-", "−")


print("\n| 시장 | 설정 | CAGR | 샤프 | MDD | 변동성 | 평균 비중 | 바뀐 횟수 | 알파 t | 2005~2025 CAGR/샤프*/MDD |")
print("|---|---|---|---|---|---|---|---|---|---|")
for _, x in out.iterrows():
    print(f"| {'한국' if x['시장'] == 'KR' else '미국'} | {x['설정']} | {pc(x['CAGR'])} | {x['샤프']:.2f} | {pc(x['MDD'])} | {pc(x['변동성'])} | "
          f"{x['평균 비중']:.2f} | {x['바뀐 횟수']} | {x['알파 t']:.2f} | {pc(x['2005~2025 CAGR'])}/{x['2005~2025 샤프(무위험0)']:.2f}/{pc(x['2005~2025 MDD'])} |")
print("\n| 시장 | 시드 묶음 | AUC | 확률 평균 | 100% 비율 | 이진 샤프 | 이진 MDD |")
print("|---|---|---|---|---|---|---|")
for _, x in sd.iterrows():
    print(f"| {'한국' if x['시장'] == 'KR' else '미국'} | {x['묶음']} | {x['AUC']:.3f} | {x['확률 평균']:.3f} | {x['100% 비율']:.2f} | {x['이진 샤프']:.2f} | {pc(x['이진 MDD'])} |")
print("\n| 시장 | 설정 | " + " | ".join(sg.columns) + " |")
print("|---|---" + "|---" * len(sg.columns) + "|")
for (mkt, lab), v in sg.iterrows():
    print(f"| {'한국' if mkt == 'KR' else '미국'} | {lab} | " + " | ".join(pc(z) for z in v.values) + " |")
