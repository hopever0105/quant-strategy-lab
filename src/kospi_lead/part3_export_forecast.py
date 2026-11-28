# -*- coding: utf-8 -*-
"""3부. 수출을 먼저 예측 → 코스피 비중(2단계).
1단계: 관세청 수출(3개월 합계) 전년 대비 증가율의 h개월 뒤 값(h=6·9·12)을 그달 말에 알 수 있는 값으로 예측.
       앞 절반(2001~2013) 단순 회귀 NW t ≥ 2 인 입력만 능형회귀(ridge, 표준화, alpha=1)로 묶음.
       예측은 매달 '그때 정답이 나와 있는 표본'만으로 다시 적합(확장 창, 정답 공개 시차 1개월 포함).
2단계: 예측 > 0(수준) 또는 예측 > 지금 수출 증가율(개선) 이면 다음 달 코스피, 아니면 현금.
결과: results/part3_*.csv, part3.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from signals import END, TEST, TRAIN, backtest, market, metrics, nw, raw, signals  # noqa: E402

RES = HERE / "results"
HS = (6, 9, 12)
ALPHA = 1.0
START_FC = "2005-12-31"     # 확장 창 예측 시작(앞 5년은 적합용)


def r4(d):
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def features(M):
    S = signals(M=M)
    S["코스피 1년 수익"] = np.log(M["코스피"]).diff(12)
    return S


def target(M, h):
    x3 = np.log(M["수출_관세청"].rolling(3).sum()).diff(12)
    return x3.shift(-h), x3.shift(1)        # h개월 뒤 값, 그달 말에 아는 지금 값(발표 1개월 시차)


def screen(F, y, h):
    out = {}
    for c in F.columns:
        j = pd.concat([y.rename("y"), F[c].rename("x")], axis=1).loc[TRAIN[0]:TRAIN[1]].dropna()
        if len(j) < 60:
            continue
        b, t = nw(j["y"].values, j["x"].values, h + 12)
        out[c] = dict(상관=j["y"].corr(j["x"]), t=t[1], 표본=len(j))
    return pd.DataFrame(out).T


def ridge_fit(X, y, alpha):
    mu, sd = X.mean(), X.std().replace(0, 1)
    Z = ((X - mu) / sd).values
    ym = y.mean()
    b = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y.values - ym))
    return mu, sd, ym, b


def forecast(F, y, cols, h):
    """확장 창: t 시점 예측에는 정답(t'+h)이 t 이전에 공개된 표본 t' ≤ t − h − 1 만 사용."""
    pred = {}
    idx = F.loc[START_FC:END].index
    for t in idx:
        cutoff = t - pd.DateOffset(months=h + 1)
        tr = pd.concat([F[cols], y.rename("y")], axis=1).loc[:cutoff]
        tr = tr.dropna(subset=["y"])
        keep = [c for c in cols if tr[c].notna().mean() >= 0.8]
        if len(tr) < 48 or not keep:
            continue
        X = tr[keep].fillna(tr[keep].mean())
        mu, sd, ym, b = ridge_fit(X, tr["y"], ALPHA)
        x = F.loc[t, keep].fillna(mu)
        pred[t] = ym + float((((x - mu) / sd).values) @ b)
    return pd.Series(pred)


def oos(pred, y, cur, a, b):
    j = pd.concat([pred.rename("p"), y.rename("y"), cur.rename("c")], axis=1).loc[a:b].dropna()
    hm = y.expanding(60).mean().shift(1).reindex(j.index)        # 과거 평균(그때까지)
    sse = ((j["y"] - j["p"]) ** 2).sum()
    return dict(R2_과거평균대비=1 - sse / ((j["y"] - hm) ** 2).sum(),
                R2_지금값유지대비=1 - sse / ((j["y"] - j["c"]) ** 2).sum(),
                방향적중=float((np.sign(j["p"]) == np.sign(j["y"])).mean()),
                지금값유지_방향적중=float((np.sign(j["c"]) == np.sign(j["y"])).mean()),
                상관=j["p"].corr(j["y"]), 표본=len(j))


def main():
    M = raw()
    R = market(M)
    F = features(M)
    out, scr_all, fc_all, st_rows, series = {}, [], {}, [], {}
    for h in HS:
        y, cur = target(M, h)
        sc = screen(F, y, h)
        sc["h"] = h
        scr_all.append(sc.reset_index().rename(columns={"index": "입력"}))
        sel = sc.index[sc["t"].abs() >= 2.0].tolist()
        for ver, cols in [("코스피 포함", sel), ("코스피 제외", [c for c in sel if c != "코스피 1년 수익"])]:
            if not cols:
                continue
            p = forecast(F, y, cols, h)
            fc_all[(h, ver)] = p
            ev_tr = oos(p, y, cur, START_FC, TRAIN[1])
            ev_te = oos(p, y, cur, *TEST)
            out[f"h{h}_{ver}"] = dict(입력=cols, 앞절반_확장창=r4(ev_tr), 뒤절반=r4(ev_te))
            # 2단계
            for rule, s in [("예측>0", (p > 0).astype(float)), ("예측>지금", (p > cur.reindex(p.index)).astype(float))]:
                s = s.where(p.notna())
                for seg, (a, b) in [("앞 절반", (START_FC, TRAIN[1])), ("뒤 절반", TEST)]:
                    r, sw = backtest(s, R, a, b)
                    m = metrics(r, R, sw)
                    bh, _ = backtest(pd.Series(1.0, index=R.index), R, a, b)
                    cash = R["cash"].reindex(r.index).fillna(0)
                    bb, tt = nw((r - cash).values, (bh - cash).values, 3)
                    m.update(보유대비월알파=bb[0], 알파t=tt[0], 보유샤프=metrics(bh, R)["샤프"], 보유CAGR=metrics(bh, R)["CAGR"])
                    st_rows.append(dict(h=h, 판=ver, 규칙=rule, 구간=seg, **r4(m)))
                    series[(h, ver, rule, seg)] = r
    S = pd.concat(scr_all)
    S.to_csv(RES / "part3_screen.csv", index=False, encoding="utf-8-sig")
    ST = pd.DataFrame(st_rows)
    ST.to_csv(RES / "part3_stage2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({f"h{k[0]}|{k[1]}": v for k, v in fc_all.items()}).to_pickle(RES / "part3_forecasts.pkl")
    # 앞 절반 샤프로 2단계 하나 고르기(미리 정한 방법) → 뒤 절반 성과
    tr = ST[ST["구간"] == "앞 절반"].sort_values("샤프", ascending=False).iloc[0]
    te = ST[(ST["구간"] == "뒤 절반") & (ST["h"] == tr["h"]) & (ST["판"] == tr["판"]) & (ST["규칙"] == tr["규칙"])].iloc[0]
    out["2단계_앞절반최고"] = dict(h=int(tr["h"]), 판=tr["판"], 규칙=tr["규칙"], 앞절반샤프=tr["샤프"], 뒤절반=te.to_dict())
    # 1단계 예측이 코스피 정보 말고 더 아는가: 코스피 제외 예측 vs 코스피 1년 수익의 상관
    for h in HS:
        k = ("코스피 제외")
        if (h, k) in fc_all:
            p = fc_all[(h, k)].loc[TEST[0]:TEST[1]]
            out[f"h{h}_코스피제외예측과_코스피1년수익_상관"] = round(float(p.corr(F["코스피 1년 수익"].reindex(p.index))), 3)
    json.dump(out, open(RES / "part3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(S.sort_values(["h", "t"], ascending=[True, False]).groupby("h").head(8).round(3).to_string())
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("_입력")}, ensure_ascii=False, indent=1, default=str)[:6000])
    print(ST[ST["구간"] == "뒤 절반"].round(3).to_string())


if __name__ == "__main__":
    main()
