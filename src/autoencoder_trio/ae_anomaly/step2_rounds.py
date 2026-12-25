# -*- coding: utf-8 -*-
"""보완 1·2·3 (python step2_rounds.py <1|2|3>)
보완 1: 블록별 오차 수준 차이 고치기 — ① 최근 104주 이동 백분위 ② 블록 안 확장 z(블록 시작 13주는 판정 안 함) ③ 오차 변화(지금 − 직전 13주 평균)의 104주 백분위
        ④ 변동성과 겹침 빼기: 오차 높음 그리고 지수 변동성은 높지 않음(둘 다 104주 백분위)
보완 2: 문턱 0.7·0.9, 지수 변동성 또는 오차(둘 중 하나) 높음, 비용 2배(편도 0.10%), 앞(2005~2015)/뒤(2016~)
보완 3: 반등·하락 구간(2008, 2009-03~12, 2020-03-23~12, 2022, 2025-04-08~12), 2026 제외, 최종 연도별
출력: results/r<n>_성과.csv (보완 3 은 r3_구간.csv·r3_연도별.csv 추가)
"""
import sys

import numpy as np
import pandas as pd

HERE = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "deep_learning_five/lstm_regime"))
import rg_lib as G  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RND = sys.argv[1]
OUT, WORK = HERE / "results", HERE / "work"
START = pd.Timestamp("2005-01-01")
ROWS, SEG, YS = [], [], {}


def roll_pct(s, n=104, minp=52):
    return s.rolling(n, min_periods=minp).apply(lambda v: (v <= v[-1]).mean(), raw=True)


def block_z(s):
    blk = ((s.index.year - 2005) // 3)
    out = pd.Series(np.nan, index=s.index)
    for b in np.unique(blk):
        x = s[blk == b]
        m = x.expanding(13).mean()
        sd = x.expanding(13).std()
        out[x.index] = (x - m) / sd
    return out


def stat(ret, a=None, b=None):
    x = ret
    if a:
        x = x[x.index >= pd.Timestamp(a)]
    if b:
        x = x[x.index <= pd.Timestamp(b)]
    cg = (1 + x).prod() ** (252 / len(x)) - 1
    sh = x.mean() * 252 / (x.std() * np.sqrt(252))
    mdd = float(((1 + x).cumprod() / (1 + x).cumprod().cummax() - 1).min())
    return cg, sh, mdd, (1 + x).prod() - 1


for name in ["KR", "US"]:
    mk, r, rf, df = G.frame(name)
    idx = pd.read_pickle(WORK / f"idx_{name}.pkl")
    idx["err_rp"] = roll_pct(idx["err_mean"])
    idx["err_bz"] = block_z(idx["err_mean"])
    idx["err_chg"] = roll_pct(idx["err_mean"] - idx["err_mean"].shift(1).rolling(13).mean())
    idx["ivol_rp"] = roll_pct(idx["ivol"])
    day = r.index[r.index >= START]
    v20 = r.rolling(20).std() * np.sqrt(252)

    def wk(cond, lo=0.5):
        s = pd.Series(np.where(cond, lo, 1.0), index=idx.index)
        return s.reindex(day.union(s.index)).ffill().reindex(day).fillna(1.0)
    base = {"보유": pd.Series(1.0, index=day), "200일선": (df["P"] > df["ma200"]).astype(float).reindex(day),
            "변동성 맞춤 12%": (0.12 / v20).clip(upper=1.0).fillna(1.0).reindex(day)}
    if RND == "1":
        sets = {**base,
                "오차 104주 백분위 > 0.8 → 50%": wk(idx["err_rp"] > 0.8),
                "오차 블록 안 z > 0.84 → 50%": wk(idx["err_bz"] > 0.84),
                "오차 변화 104주 백분위 > 0.8 → 50%": wk(idx["err_chg"] > 0.8),
                "오차 높음·지수 변동성 안 높음 → 50%": wk((idx["err_rp"] > 0.8) & (idx["ivol_rp"] <= 0.8)),
                "지수 변동성 104주 백분위 > 0.8 → 50%": wk(idx["ivol_rp"] > 0.8)}
        costs = [1.0]
    else:
        sets = {**base,
                "지수 변동성 104주 > 0.8 → 50%": wk(idx["ivol_rp"] > 0.8),
                "오차 104주 > 0.7 → 50%": wk(idx["err_rp"] > 0.7),
                "오차 104주 > 0.9 → 50%": wk(idx["err_rp"] > 0.9),
                "오차 104주 > 0.8 → 50%": wk(idx["err_rp"] > 0.8),
                "지수 변동성 또는 오차 > 0.8 → 50%": wk((idx["ivol_rp"] > 0.8) | (idx["err_rp"] > 0.8)),
                "지수 변동성 104주 > 0.9 → 50%": wk(idx["ivol_rp"] > 0.9),
                "오차 변화 > 0.7 → 50%": wk(idx["err_chg"] > 0.7),
                "오차 변화 > 0.8 → 50%": wk(idx["err_chg"] > 0.8),
                "오차 변화 > 0.9 → 50%": wk(idx["err_chg"] > 0.9),
                "오차 변화 > 0.8 → 0%": wk(idx["err_chg"] > 0.8, lo=0.0),
                "오차 변화 무작위 대조(같은 비율, 시드 0)": wk(pd.Series(np.random.default_rng(0).random(len(idx)), index=idx.index)
                                                     > 1 - float((idx["err_chg"] > 0.8).mean()))}
        costs = [1.0, 2.0] if RND == "2" else [1.0]
    for lab, w in sets.items():
        for cm in costs:
            met, ret, _ = G.run(mk, r, rf, w, lab, START, cost=G.COST * cm)
            a = stat(ret, None, "2015-12-31")
            b = stat(ret, "2016-01-01")
            c = stat(ret, None, "2025-12-31")
            ROWS.append({"시장": name, "설정": lab, "비용배수": cm, "CAGR": met["연수익(CAGR)"], "샤프": met["샤프"], "MDD": met["최대낙폭"],
                         "변동성": met["변동성"], "평균 비중": float(w.mean()), "바뀐 횟수": int((w.diff().abs() > 1e-9).sum()), "알파 t": met["알파 t"],
                         "앞 CAGR": a[0], "앞 샤프*": a[1], "앞 MDD": a[2], "뒤 CAGR": b[0], "뒤 샤프*": b[1], "뒤 MDD": b[2],
                         "2005~2025 CAGR": c[0], "2005~2025 샤프*": c[1]})
            if cm == 1.0 and RND == "3":
                for sn, s0, s1 in [("2008 하락", "2008-01-01", "2008-12-31"), ("2009 반등", "2009-03-02", "2009-12-31"),
                                   ("2020 반등", "2020-03-23", "2020-12-31"), ("2022 하락", "2022-01-01", "2022-12-31"),
                                   ("2025 반등", "2025-04-08", "2025-12-31")]:
                    SEG.append({"시장": name, "설정": lab, "구간": sn, "누적": stat(ret, s0, s1)[3]})
                YS[f"{name} {lab}"] = (1 + ret).groupby(ret.index.year).prod() - 1
            if cm == 1.0 and "오차" in lab and RND == "1":
                tp = ret.sort_values()
                print(f"  [포트 검사] {name} {lab}: 상위 " + ", ".join(f"{d.date()} {v:+.1%}" for d, v in tp[::-1][:5].items())
                      + " / 하위 " + ", ".join(f"{d.date()} {v:+.1%}" for d, v in tp[:5].items()))
out = pd.DataFrame(ROWS)
out.to_csv(OUT / f"r{RND}_성과.csv", index=False, encoding="utf-8-sig")
if RND == "3":
    sg = pd.DataFrame(SEG).pivot_table(index=["시장", "설정"], columns="구간", values="누적", sort=False)
    sg.to_csv(OUT / "r3_구간.csv", encoding="utf-8-sig")
    pd.DataFrame(YS).to_csv(OUT / "r3_연도별.csv", encoding="utf-8-sig")


def pc(v):
    return f"{v:.1%}".replace("-", "−")


print("\n| 시장 | 설정 | 비용 | CAGR | 샤프 | MDD | 변동성 | 평균 비중 | 바뀐 횟수 | 앞 CAGR/샤프*/MDD | 뒤 CAGR/샤프*/MDD | 2005~2025 CAGR/샤프* |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, x in out.iterrows():
    print(f"| {'한국' if x['시장'] == 'KR' else '미국'} | {x['설정']} | {x['비용배수']:.0f}배 | {pc(x['CAGR'])} | {x['샤프']:.2f} | {pc(x['MDD'])} | {pc(x['변동성'])} | {x['평균 비중']:.2f} | {x['바뀐 횟수']} | "
          f"{pc(x['앞 CAGR'])}/{x['앞 샤프*']:.2f}/{pc(x['앞 MDD'])} | {pc(x['뒤 CAGR'])}/{x['뒤 샤프*']:.2f}/{pc(x['뒤 MDD'])} | {pc(x['2005~2025 CAGR'])}/{x['2005~2025 샤프*']:.2f} |")
if RND == "3":
    print("\n| 시장 | 설정 | " + " | ".join(sg.columns) + " |")
    print("|---|---" + "|---" * len(sg.columns) + "|")
    for (m_, l_), v in sg.iterrows():
        print(f"| {'한국' if m_ == 'KR' else '미국'} | {l_} | " + " | ".join(pc(z) for z in v.values) + " |")
