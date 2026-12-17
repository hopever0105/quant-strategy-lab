# -*- coding: utf-8 -*-
"""최종 평가: 검증 구간(2022~)은 여기서 처음이자 한 번만 본다. 디플레이티드 샤프, 강건성, 수익 원천, 연도별, A/B 비교."""
import json
import numpy as np, pandas as pd
import statsmodels.api as sm
from lib import HERE, load_panel, run, metrics, split, deflated_sharpe, TRAIN_END, NAME, SEL_COST

R = HERE / "results"; p = load_panel()
lg = pd.read_csv(R / "회차표.csv"); tr = pd.read_csv(R / "시도기록.csv")
final = {m: json.loads(lg[(lg.방식 == m)].iloc[-1]["설정"]) for m in ["A", "B"]}
SPEC = {"vol": "3rd", "size": True}   # 대기열이 지정한 규칙 그대로(변동성 상위 1/3 + 확률 비례)
cfgs = {"기본(3-3 규칙)": {}, "지정 규칙(상위 1/3+확률 비례)": SPEC, "B 최종": final["B"], "A 최종": final["A"]}
def fmt(m): return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
rows = []; out = {}
for cost in (0.0010, 0.0015, 0.0005):
    for name, cfg in cfgs.items():
        d, t = run(p, cfg, "091160", cost)
        a, b, c = split(d, t)
        for m in (a, b, c):
            rows.append({"비용": f"{cost:.2%}", "설정": name, **fmt(m)})
        if cost == SEL_COST: out[name] = (d, t, a, b, c)
pd.DataFrame(rows).to_csv(R / "최종_구간별.csv", index=False, encoding="utf-8-sig")

# 보유 참고
d0 = p[p.code == "091160"].set_index("date")["intra"]
# (ETF 보유는 종가 수익이 필요 — 장중 수익 아닌 보유 참고는 3-3 결과 인용: KODEX 반도체 보유 CAGR 14.40%, 샤프 0.56, MDD -54.66%)

# 디플레이티드 샤프 + 판정
comp = []
for m, name in [("B", "B 최종"), ("A", "A 최종")]:
    d, t, a, b, c = out[name]
    srs = tr[tr.방식 == m]["전체_일간샤프"].values; n = int((tr.방식 == m).sum())
    dsr, sr0, hair = deflated_sharpe(d, srs, n)
    if m == "B":
        verdict = "쓸 만함" if (b["샤프"] > 0 and dsr >= 0.95) else ("보조" if a.get("t_비용후", 0) >= 2 else "효과 없음")
    else:
        verdict = "쓸 만함" if (c.get("t_비용후", 0) >= 2 and c["샤프"] >= 0.5) else ("보조" if c.get("t_비용후", 0) >= 1.5 else "효과 없음")
    d15, t15 = run(p, final[m], "091160", 0.0015); a15, b15, c15 = split(d15, t15)
    comp.append({"방식": "A 이전" if m == "A" else "B 이후", "설정": json.dumps(final[m], ensure_ascii=False),
                 "연수익@0.10": c["연수익"], "샤프@0.10": c["샤프"], "깎은샤프": hair, "DSR확률": dsr, "깎는기준SR0": sr0,
                 "최대낙폭": c["최대낙폭"], "시도횟수": n, "학습샤프": a["샤프"], "검증샤프": b["샤프"],
                 "검증_1회비용후": b.get("1회평균_비용후"), "검증_t": b.get("t_비용후"), "전체_t": c.get("t_비용후"), "매매수": c.get("매매수"),
                 "검증_매매수": b.get("매매수"), "연수익@0.15": c15["연수익"], "샤프@0.15": c15["샤프"], "검증샤프@0.15": b15["샤프"], "판정": verdict})
cp = pd.DataFrame(comp); cp.to_csv(R / "이전이후_비교.csv", index=False, encoding="utf-8-sig")
print(cp.round(4).T.to_string())
# 기본·지정 규칙도 깎은 샤프(참고: 시도 수 10 기준 B 시도들의 분산)
for nm in ["기본(3-3 규칙)", "지정 규칙(상위 1/3+확률 비례)"]:
    d = out[nm][0]; srs = tr[tr.방식 == "B"]["전체_일간샤프"].values
    dsr, sr0, hair = deflated_sharpe(d, srs, 10)
    print(f"[참고] {nm}: 전체 샤프 {out[nm][4]['샤프']:.2f}, 검증 샤프 {out[nm][3]['샤프']:.2f}, 깎은 샤프 {hair:.2f}, DSR확률 {dsr:.2f}")

# ---- 강건성(B 최종 기준) ----
fb = final["B"]; rb = []
def add(label, cfg, code="091160", cost=0.0010, period=None):
    d, t = run(p, cfg, code, cost)
    if period: d = d[period[0]:period[1]]; t = t[(t.date >= period[0]) & (t.date <= period[1] + "-12-31")] if len(period[1]) == 4 else t
    m = metrics(d, t, label); m["설정"] = json.dumps(cfg, ensure_ascii=False); rb.append(fmt(m))
add("B 최종 0.10%", fb); add("B 최종 0.15%", fb, cost=0.0015); add("B 최종 0.20%", fb, cost=0.0020); add("B 최종 0.05%", fb, cost=0.0005)
add("앞 절반 2014-2019", fb, period=("2014", "2019")); add("뒤 절반 2020-2026", fb, period=("2020", "2026"))
add("2020·2026 제외(둘 다 뺀 연도만)", {**fb}, period=None)
d, t = run(p, fb, "091160", 0.0010); keep = ~d.index.year.isin([2020, 2026]); tt = t[~t.date.dt.year.isin([2020, 2026])]
m = metrics(d[keep], tt, "2020·2026 제외"); m["설정"] = json.dumps(fb, ensure_ascii=False); rb[-1] = fmt(m)
for k, v in [("변동성 상위 1/4→1/3", {"vol": "3rd"}), ("변동성 상위 1/4→1/2", {"vol": "half"}), ("확률 기준 0.7", {"thr": 0.7}), ("확률 기준 0.9", {"thr": 0.9}),
             ("변동성 창 20일", {"vw": 20}), ("변동성 창 40일", {"vw": 40}), ("SOXX 200일선 조건 끔", {"up200": False}), ("확률 비례 끔", {"size": False})]:
    add("주변값: " + k, {**fb, **v})
add("TIGER 반도체(학습에 안 쓴 상품)", fb, code="091230")
add("TIGER 반도체 0.15%", fb, code="091230", cost=0.0015)
pd.DataFrame(rb).to_csv(R / "강건성.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rb)[["구간", "연수익", "샤프", "최대낙폭", "매매수", "1회평균_비용후", "t_비용후"]].round(4).to_string())

# 연도별
yr = {}
for nm in cfgs:
    d = run(p, cfgs[nm], "091160", 0.0010)[0]
    yr[nm] = (1 + d).groupby(d.index.year).prod() - 1
yr = pd.DataFrame(yr); yr.to_csv(R / "연도별.csv", encoding="utf-8-sig"); print((yr * 100).round(2).to_string())

# 변동성 구간별 1회 수익(3-3 표와 같은 방식: 기본 규칙 신호일을 변동성 3구간으로, 전체 구간 3분위라 설명용)
dd = p[p.code == "091160"].reset_index(drop=True); sig = dd["pct"] > 0.8
cuts = np.quantile(dd.loc[sig, "vol20"], [1 / 3, 2 / 3])
lab = np.where(dd.vol20 < cuts[0], "1 낮음", np.where(dd.vol20 < cuts[1], "2 중간", "3 높음"))
vt = []
for b in ["1 낮음", "2 중간", "3 높음"]:
    for per, sl in [("전체", slice(None)), ("학습 2014-2021", dd.date <= TRAIN_END), ("검증 2022-2026", dd.date > TRAIN_END)]:
        m = sig & (lab == b) & (sl if not isinstance(sl, slice) else True)
        x = dd.loc[m, "intra"]
        vt.append({"변동성 구간": b, "기간": per, "매매수": len(x), "1회평균_비용전": x.mean(), "t": x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan,
                   "1회평균_0.10%후": x.mean() - 0.001})
pd.DataFrame(vt).to_csv(R / "변동성구간.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(vt).round(4).to_string())

# 무작위 진입 대조 (B 최종의 신호 외 필터 — 변동성·200일선 — 를 통과한 날 중 같은 횟수를 무작위로)
rng = np.random.default_rng(0)
sigB = (dd["pct"] > fb.get("thr", 0.8)) & dd[f"hi{fb.get('vw',20)}_{fb['vol']}"].fillna(False).astype(bool) & ((dd.soxx_up200 > 0.5) if fb.get("up200") else True)
elig = dd[dd[f"hi{fb.get('vw',20)}_{fb['vol']}"].fillna(False).astype(bool) & ((dd.soxx_up200 > 0.5) if fb.get("up200") else True)]
n = int(sigB.sum()); real = dd.loc[sigB, "intra"].mean()
sims = np.array([elig["intra"].sample(n, random_state=int(s)).mean() for s in rng.integers(0, 10**9, 5000)])
sims_all = np.array([dd["intra"].sample(n, random_state=int(s)).mean() for s in rng.integers(0, 10**9, 5000)])
print(f"[무작위] 신호 {n}회 평균 장중 {real:.3%} | 같은 필터 통과일 중 무작위 평균 {sims.mean():.3%}(표준편차 {sims.std():.3%}), 실제보다 큰 비율 {(sims >= real).mean():.4f} | 전체일 중 무작위 평균 {sims_all.mean():.3%}, 실제보다 큰 비율 {(sims_all >= real).mean():.4f}")
pd.DataFrame({"무작위_같은필터": sims, "무작위_전체일": sims_all}).to_csv(R / "무작위진입.csv", index=False, encoding="utf-8-sig")
# 확률 신호 없이 변동성·200일선 필터 통과일에 매일 매수한 값(필터만의 효과)
print(f"[필터만] B 최종의 변동성·200일선 필터 통과일 {len(elig)}일 매일 매수 평균 장중 {elig['intra'].mean():.3%} (신호까지 더하면 {real:.3%}); 전체일 매일 매수 {dd['intra'].mean():.3%}")

# 수익 원천: KODEX 200 장중 수익 회귀(시장 노출) + 상위 5% 매매 제거
dB, tB = run(p, fb, "091160", 0.0010)
mk = dd.set_index("date")["mkt_intra"].reindex(dB.index)
ok = mk.notna(); X = sm.add_constant(mk[ok]); res = sm.OLS(dB[ok], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
print(f"[시장 회귀] 일간: 알파 {res.params['const']*252:.2%}/년(t {res.tvalues['const']:.2f}), 베타 {res.params['mkt_intra']:.2f}(t {res.tvalues['mkt_intra']:.1f}), R2 {res.rsquared:.3f}")
# 신호 있는 날만: 시장 장중 평균
sd = dB != 0
print(f"[시장] 신호일 KODEX 200 장중 평균 {mk[sd].mean():.3%}, 전략 1회 평균(비용 전) {tB.gross.mean():.3%} → 시장 빼면 {(tB.gross.values - mk[sd].values).mean():.3%}")
top = tB.nlargest(max(1, int(len(tB) * 0.05)), "net")
rest = tB.drop(top.index)
print(f"[상위 5% 제거] 매매 {len(tB)}회 중 상위 {len(top)}회 제거 → 1회 평균 비용 후 {rest.net.mean():.3%}(원래 {tB.net.mean():.3%}), t {rest.net.mean()/rest.net.std()*np.sqrt(len(rest)):.2f}")
yrs = tB.groupby(tB.date.dt.year).net.agg(["count", "sum"]); yrs["기여비중"] = yrs["sum"] / yrs["sum"].sum()
print(yrs.round(4).to_string())
pd.to_pickle({n_: (v[0], v[1]) for n_, v in out.items()}, R / "final_out.pkl")
print("\n[참고] 3-3 의 보유(참고): KODEX 반도체 종가 보유 CAGR 14.40%·샤프 0.56·MDD -54.66%")
