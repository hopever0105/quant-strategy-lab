# -*- coding: utf-8 -*-
"""최종 평가: 검증 구간은 여기서 처음이자 한 번만 본다. 디플레이티드 샤프, 강건성, 수익 원천, 연도별, A/B 비교."""
import json
import numpy as np, pandas as pd
import statsmodels.api as sm
from lib import HERE, run, metrics, split, deflated_sharpe, TRAIN_END, NAME

R = HERE / "results"
p = pd.read_pickle(R / "panel.pkl")
lg = pd.read_csv(R / "회차표.csv"); tr = pd.read_csv(R / "시도기록.csv")
final = {m: json.loads(lg[(lg.방식 == m)].iloc[-1]["설정"]) for m in ["A", "B"]}
base = {"q": 80}
rows = []; out = {}
def fmt(m): return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
for name, cfg in [("기본", base), ("B 최종", final["B"]), ("A 최종", final["A"])]:
    d, g, t = run(p, cfg)
    a, b, c = split(d, t)
    for m in (a, b, c):
        rows.append({"설정": name, **fmt(m)})
    out[name] = (d, g, t, a, b, c)
pd.DataFrame(rows).to_csv(R / "최종_구간별.csv", index=False, encoding="utf-8-sig")

# 디플레이티드 샤프: 각 방식 시도들의 전체 구간 일간 샤프 분산, 시도 수
comp = []
for m, name in [("B", "B 최종"), ("A", "A 최종")]:
    d = out[name][0]
    srs = tr[tr.방식 == m]["전체_일간샤프"].values
    n = int((tr.방식 == m).sum())
    dsr, sr0, hair = deflated_sharpe(d, srs, n)
    a, b, c = out[name][3:]
    t = out[name][2]
    # 판정
    if m == "B":
        verdict = "쓸 만함" if (b["샤프"] > 0 and dsr >= 0.95) else ("보조" if a.get("t_비용후", 0) >= 2 else "효과 없음")
    else:
        verdict = "쓸 만함" if (c.get("t_비용후", 0) >= 2 and c["샤프"] >= 0.5) else ("보조" if c.get("t_비용후", 0) >= 1.5 else "효과 없음")
    comp.append({"방식": "A 이전" if m == "A" else "B 이후", "설정": json.dumps(final[m], ensure_ascii=False),
                 "연수익": c["연수익"], "샤프": c["샤프"], "깎은샤프": hair, "DSR확률": dsr, "깎는기준SR0": sr0,
                 "최대낙폭": c["최대낙폭"], "시도횟수": n, "학습샤프": a["샤프"], "검증샤프": b["샤프"],
                 "검증_1회비용후": b.get("1회평균_비용후"), "검증_t": b.get("t_비용후"), "전체_t": c.get("t_비용후"),
                 "매매수": c.get("매매수"), "판정": verdict})
cp = pd.DataFrame(comp); cp.to_csv(R / "이전이후_비교.csv", index=False, encoding="utf-8-sig")
print(cp.round(4).to_string())

# ---- 강건성(B 최종 기준 + 기본) ----
fb = final["B"]
rb = []
def add(label, cfg, period=None):
    d, g, t = run(p, cfg)
    if period:
        d = d[period[0]:period[1]]
    m = metrics(d, t, label); rb.append(fmt(m))
add("B 최종", fb)
add("비용 2배", {**fb, "cost_mult": 2})
add("수수료만(시가·종가 단일가 체결, 호가 손실 0)", {**fb, "cost_mult": 0.0})
add("앞 절반 2010-2017", fb, ("2010", "2017"))
add("뒤 절반 2018-2026", fb, ("2018", "2026"))
add("2025-2026 제외", fb, ("2010", "2024"))
add("분위 80%(주변값)", {**fb, "q": 80}); add("분위 70%(주변값)", {**fb, "q": 70})
add("현물 공매도(왕복 0.25%)", {**fb, "inst": "spot"})
add("현물 공매도 비용 전", {**fb, "inst": "spot", "cost_mult": 0.0})
add("선물 비용 전", {**fb, "cost_mult": 0.0})
add("기본 규칙 현물 비용 전", {"q": 80, "inst": "spot", "cost_mult": 0.0})
add("기본 규칙 선물 비용 전", {"q": 80, "cost_mult": 0.0})
rbdf = pd.DataFrame(rb); rbdf.to_csv(R / "강건성.csv", index=False, encoding="utf-8-sig")
print(rbdf[["구간", "연수익", "샤프", "최대낙폭", "매매수", "1회평균_비용전", "1회평균_비용후", "t_비용후"]].round(4).to_string())

# 무작위 진입 대조: B 최종과 같은 매매일 수를 같은 연도 분포로 무작위 1,000번
d, g, t = run(p, fb)
days = pd.Series(sorted(p.date.unique()))
pp = p.set_index(["date", "code"])
rng = np.random.default_rng(42)
tdays = t.groupby(t.date.dt.year)["date"].nunique()
real = d.mean()
sims = []
for _ in range(1000):
    pick = []
    for y, k in tdays.items():
        pool = days[days.dt.year == y]
        pick += list(rng.choice(pool, size=min(k, len(pool)), replace=False))
    sub = p[p.date.isin(pick)]
    rr = (-(sub.f_intra) - sub.f_cost).groupby(sub.date).sum() / 2
    sims.append(rr.reindex(days, fill_value=0).mean())
sims = np.array(sims)
print(f"[무작위 진입] 실제 일평균 {real*1e4:.2f}bp vs 무작위 평균 {sims.mean()*1e4:.2f}bp, 무작위가 실제 이상인 비율 p={np.mean(sims >= real):.3f}")
pd.DataFrame({"무작위_일평균": sims}).to_csv(R / "무작위진입.csv", index=False)

# 연도별(B 최종·기본·A 최종)
yr = pd.DataFrame({k: (1 + v[0]).groupby(v[0].index.year).prod() - 1 for k, v in out.items()})
yr["B 매매수"] = out["B 최종"][2].groupby(out["B 최종"][2].date.dt.year).size()
yr.to_csv(R / "연도별.csv", encoding="utf-8-sig")
print(yr.round(4).to_string())
print(f"이긴 해(B 최종, 매매 있는 해): {(yr['B 최종'][yr['B 매매수'] > 0] > 0).sum()} / {(yr['B 매매수'] > 0).sum()}")

# 수익 원천: 매매일 순수익을 코스피200 선물 장중 수익에 회귀(시장 장중 노출), 갭 크기·종목별
tt = t.copy()
X = sm.add_constant(tt["k200_intra"].fillna(0)); res = sm.OLS(tt["net"], X).fit()
print(f"[수익 원천] 매매 1회 순수익 = {res.params['const']*100:.3f}% (t {res.tvalues['const']:.2f}) + {res.params['k200_intra']:.2f} x 코스피200 선물 장중 (t {res.tvalues['k200_intra']:.2f}), R² {res.rsquared:.2f}")
k200_on = tt["k200_intra"].mean()
print(f"  매매일 코스피200 선물 장중 평균 {k200_on*100:.3f}% (매도 쪽 이익의 시장 몫 ≈ {-res.params['k200_intra']*k200_on*100:.3f}%p), 1회 순수익 평균 {tt.net.mean()*100:.3f}%")
for c, gdf in tt.groupby("code"):
    print(f"  종목 {NAME[c]}: {len(gdf)}회, 1회 비용후 {gdf.net.mean()*100:.3f}%, t {gdf.net.mean()/gdf.net.std()*len(gdf)**.5:.2f}")
srt = tt.sort_values("net", ascending=False); k = max(1, int(len(tt) * 0.05))
print(f"  상위 5% 매매({k}회) 빼면 1회 평균 {srt.net.iloc[k:].mean()*100:.3f}% (원래 {tt.net.mean()*100:.3f}%)")
# 갭: 신호일 선물 갭 vs 현물 갭
sig_days = p[(p.soxx > p.q80)]
print(f"[갭 비교] SOXX 80% 초과 날 평균 갭: 선물 {sig_days.f_gap.mean()*100:.2f}% / 현물 {sig_days.s_gap.mean()*100:.2f}%, 장중: 선물 {sig_days.f_intra.mean()*100:.3f}% / 현물 {sig_days.s_intra.mean()*100:.3f}%")
pd.to_pickle(out, R / "final_out.pkl")
