# -*- coding: utf-8 -*-
"""0단계(기준값 점검·데이터 검사·미래정보 점검) + 기본 실행: LSTM(시드 5개) vs 로지스틱 vs 200일선 vs 보유
python step1_base.py <태그> [kind=lstm] [hid=16] [shuf=0] [seeds=0,1,2,3,4]   (태그 base 면 0단계 점검도 함)
비중: 이진 = 확률 > 0.5 면 100%, 아니면 0% / 비례 = clip(2p − 0.5, 0, 1). 2005-01 부터, 다음 날 종가 체결, 편도 0.05%, 현금은 무위험 수익
출력: results/<태그>_성과.csv·_연도별.csv·work/pred_<태그>_<시장>.pkl, (base) results/0_*.csv
"""
import sys

import numpy as np
import pandas as pd

import rg_lib as G

sys.stdout.reconfigure(encoding="utf-8")
tag = sys.argv[1]
kv = dict(a.split("=", 1) for a in sys.argv[2:])
kind = kv.get("kind", "lstm")
seeds = tuple(int(x) for x in kv.get("seeds", "0,1,2,3,4").split(","))
START = pd.Timestamp("2005-01-01")
E, C = G.E, G.C
rows, ys, CHK, DCHK = [], {}, [], []


def cagr(r):
    return (1 + r).prod() ** (252 / len(r)) - 1


for name in ["KR", "US"]:
    mk, r, rf, df = G.frame(name)
    S, good = G.seq_array(df)
    if tag == "base":
        # 기준값 점검: 보유 엔진 vs 직접, 1,000만 원 비용
        R2 = pd.DataFrame({"IDX": r})
        st = r.index[r.index >= START][0]
        res = E.backtest(R2, rf, {st: pd.Series([1.0], index=["IDX"])}, cost=0.0)
        direct = cagr(r[r.index > st])
        CHK.append({"시장": name, "점검": f"{mk['bench_name']} 보유 엔진 vs 직접 연수익", "이번": round(cagr(res["ret"]), 5), "기준": round(direct, 5), "통과": abs(cagr(res["ret"]) - direct) < 5e-5})
        res2 = E.backtest(R2, rf, {st: pd.Series([1.0], index=["IDX"])}, cost=G.COST)
        won = ((1 + res["ret"].iloc[0]) - (1 + res2["ret"].iloc[0])) / (1 + res["ret"].iloc[0]) * 1e7
        CHK.append({"시장": name, "점검": "1,000만 원 매수 비용(원) 엔진 vs 직접", "이번": round(won), "기준": round(1e7 * G.COST), "통과": abs(won - 1e7 * G.COST) < 1})
        # 현금 처리: 비중 0 이면 무위험 수익과 같아야 함
        res0 = E.backtest(R2, rf, {st: pd.Series([0.0], index=["IDX"])}, cost=0.0)
        d0 = float((res0["ret"] - rf.reindex(res0["ret"].index)).abs().max())
        CHK.append({"시장": name, "점검": "비중 0 일 때 일간 수익 − 무위험 최대 차", "이번": d0, "기준": 0, "통과": d0 < 1e-12})
        # 다음 날 진입
        nd = C.next_day_map(mk)
        W = G.weights_from(pd.Series([1.0], index=[st]), nd)
        rr = E.backtest(R2, rf, W, cost=0.0)["ret"]
        CHK.append({"시장": name, "점검": "신호일 d → 첫 수익일 d+2", "이번": str(rr.index[0].date()), "기준": str(r.index[r.index.get_loc(st) + 2].date()), "통과": rr.index[0] == r.index[r.index.get_loc(st) + 2]})
        # 데이터 검사
        DCHK.append({"시장": name, "항목": f"{mk['bench_name']} 기간·일수", "값": f"{r.index[0].date()} ~ {r.index[-1].date()}, {len(r):,}일"})
        DCHK.append({"시장": name, "항목": "일간 수익 |값| > 10% 일수", "값": int((r.abs() > 0.10).sum())})
        DCHK.append({"시장": name, "항목": "일간 수익 상위 5일", "값": ", ".join(f"{d.date()} {v:+.1%}" for d, v in r.nlargest(5).items())})
        DCHK.append({"시장": name, "항목": "일간 수익 하위 5일", "값": ", ".join(f"{d.date()} {v:+.1%}" for d, v in r.nsmallest(5).items())})
        DCHK.append({"시장": name, "항목": "목표 y 평균(2005~, 다음 21일 초과 > 0 비율)", "값": round(float(df.loc[df.index >= START, "y"].mean()), 3)})
        # 미래정보 점검: 무작위 5일, 자료를 d 까지 잘라 특징 다시 계산
        rng = np.random.default_rng(0)
        mis = 0
        for i in rng.choice(np.where(good)[0], 5, replace=False):
            d = df.index[i]
            mk2 = dict(mk)
            mk2["bench"] = mk["bench"].loc[:d]
            r2 = mk2["bench"].astype("float64").fillna(0.0)
            P2 = (1 + r2).cumprod()
            v = np.array([(r2.iloc[-1] * 20).clip(-3, 3), r2.rolling(20).std().iloc[-1] * np.sqrt(252) / 0.3, (P2.iloc[-1] / P2.rolling(200).mean().iloc[-1] - 1) * 3,
                          (P2.iloc[-1] / P2.rolling(50).mean().iloc[-1] - 1) * 5, (P2.iloc[-1] / P2.rolling(252, min_periods=60).max().iloc[-1] - 1) * 2,
                          (P2.iloc[-1] / P2.iloc[-21] - 1) * 5, r2.rolling(60).std().iloc[-1] * np.sqrt(252) / 0.3])
            mis += int(np.abs(v - S[i, -1]).max() > 1e-5)
            fwd = (1 + r.iloc[i + 2:i + 23]).prod() - 1
            mis += int(abs(fwd - df["fwd"].iloc[i]) > 1e-9)
        CHK.append({"시장": name, "점검": "특징(d 까지 자른 자료)·목표(d+2~d+22) 직접 계산 불일치", "이번": mis, "기준": 0, "통과": mis == 0, "비고": "무작위 5일 × 2"})
    # 예측
    fn = G.WORK / f"pred_{tag}_{name}.pkl"
    if fn.exists():
        pr = pd.read_pickle(fn)
    else:
        if kind == "logit":
            pr, coefs = G.walk(df, S, good, kind="logit")
            pd.DataFrame(coefs, index=["r", "v20", "d200", "d50", "dd", "r20", "v60"]).T.to_csv(G.OUT / f"coef_logit_{name}.csv", encoding="utf-8-sig")
        else:
            pr, _ = G.walk(df, S, good, kind="lstm", seeds=seeds, hid=int(kv.get("hid", 16)), shuffle_time=kv.get("shuf", "0") == "1")
        pd.to_pickle(pr, fn)
    m = pd.concat([pr.rename("p"), df[["y", "P", "ma200"]]], axis=1)
    m = m[m.index >= START]
    acc = float(((m["p"] > 0.5) == (m["y"] > 0.5))[m["y"].notna() & m["p"].notna()].mean())
    from sklearn.metrics import roc_auc_score
    ok = m["y"].notna() & m["p"].notna()
    auc = float(roc_auc_score(m.loc[ok, "y"], m.loc[ok, "p"]))
    G.p(f"  [{name} {tag}] 정확도 {acc:.3f}, AUC {auc:.3f}, 확률 평균 {m['p'].mean():.3f}, 100% 보유 비율 {(m['p'] > 0.5).mean():.2f}")
    sets = {f"{tag} 이진": (m["p"] > 0.5).astype(float), f"{tag} 비례": (2 * m["p"] - 0.5).clip(0, 1)}
    if tag == "base":
        sets["보유"] = pd.Series(1.0, index=m.index)
        sets["200일선"] = (m["P"] > m["ma200"]).astype(float)
    for lab, w in sets.items():
        met, ret, res = G.run(mk, r, rf, w, lab, START)
        bh = r.reindex(ret.index).fillna(0)
        met.update({"시장": name, "설정": lab, "평균 비중": float(w.mean()), "비중 바뀐 횟수": len(res["turn"]),
                    "정확도": acc if tag in lab else np.nan, "AUC": auc if tag in lab else np.nan,
                    "보유 대비 연 초과": cagr(ret) - cagr(bh)})
        rows.append(met)
        ys[f"{name} {lab}"] = (1 + ret).groupby(ret.index.year).prod() - 1
        if lab.endswith("이진") or lab in ("보유", "200일선"):
            CHK.append({"시장": name, "점검": f"[포트 검사] {lab} 일간 상위·하위 5일", "이번": ", ".join(f"{d.date()} {v:+.1%}" for d, v in ret.nlargest(5).items()) + " / " + ", ".join(f"{d.date()} {v:+.1%}" for d, v in ret.nsmallest(5).items()), "기준": "", "통과": True})
        G.p(f"  [{name}] {lab}: CAGR {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} MDD {met['최대낙폭']:.1%} 변동성 {met['변동성']:.1%} | 평균 비중 {w.mean():.2f} 바뀐 횟수 {len(res['turn'])}")
out = pd.DataFrame(rows)
out.to_csv(G.OUT / f"{tag}_성과.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ys).to_csv(G.OUT / f"{tag}_연도별.csv", encoding="utf-8-sig")
if CHK:
    pd.DataFrame(CHK).to_csv(G.OUT / f"0_점검_{tag}.csv", index=False, encoding="utf-8-sig")
    for c in CHK:
        G.p(f"  [점검] {c['시장']} {c['점검']}: {c['이번']} / {c['기준']} → {'통과' if c['통과'] else '실패'}")
if DCHK:
    pd.DataFrame(DCHK).to_csv(G.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
    for c in DCHK:
        G.p(f"  [데이터] {c['시장']} {c['항목']}: {c['값']}")
