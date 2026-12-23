from core import *; MY = Path(W).parent
import re; src = open(HERE / "kr.py", encoding="utf-8").read(); exec(re.search(r"^F = \{.*$", src, re.M).group(0)); M = {k: month_scores(v) for k, v in F.items()}
X = pd.read_pickle(W / "etf.pkl"); X = X[X.e == "102110"]; o = pd.read_pickle(Q / "cache/ohlc_clean.pkl"); C = o["c"].astype(float); C = C.where(C > 0); days = C.index; me = pd.Series(days, days).groupby(days.to_period("M")).last(); X["m"] = X.d.dt.to_period("M"); B, miss = {}, []
for m, g in X.groupby("m"):
    if not ("2013-04" <= str(m) <= "2026-08"): continue
    d = me[m]; g = g[g.d == g.d.max()].drop_duplicates("c").set_index("c")["w"]; ok = [c for c in g.index if c in C.columns and np.isfinite(C.at[d, c])]; miss.append((str(m), len(g), round(100 - g[ok].sum() / g.sum() * 100, 2), (d - X[X.m == m].d.max()).days)); B[d] = g[ok] / g[ok].sum()
z = pd.DataFrame(miss, columns=["달", "종목", "가격없는비중", "날짜차"]); print("달", len(z), z.describe().round(2).to_string()); 
use = sorted(set().union(*[set(b.index) for b in B.values()])); live = C[use].notna(); px = C[use].ffill(); Pk = DB.sql("select BAS_DD d, CLSPRC_IDX c from krx_index_daily where IDX_CLSS='KOSPI' and IDX_NM='코스피 200' and BAS_DD<='2026-08-31'"); Pk = pd.Series(Pk.c.astype(float).values, pd.to_datetime(Pk.d)).sort_index(); Pk = Pk.groupby(Pk.index.to_period("M")).last(); K2 = (Pk / Pk.shift(1) - 1)
i0 = run(B, px, live, 0.)[0]; x = (i0 - K2).dropna(); print("바탕 지수(비용 없음) 대 코스피200: 달", len(x), "상관", round(np.corrcoef(i0[x.index], K2[x.index])[0, 1], 5), "추적오차", round(x.std() * 12 ** .5 * 100, 2), "연 차이", round(x.mean() * 1200, 2), "t", round(tstat(x), 2)); print("해마다", (x.groupby(x.index.year).sum() * 100).round(2).to_dict())
i1, i2 = run(B, px, live, .0025)[0], run(B, px, live, .005)[0]; O = []; R = []
kr = pd.read_pickle(W / "kr.pkl")
for n, ks in {"고른 셋": ["37", "51", "57"], "6개 평균": list(F)}.items():
    w = {d: pd.Series(tilt(b.values, score([M[k] for k in ks], d.to_period("M"), b.index)), b.index) for d, b in B.items()}; check("실제 구성 " + n, w, B); r, t = run(w, px, live, .0025); s, _ = run(w, px, live, .005); O.append(dict(판="실제 구성 " + n, **summ(r, i1, s, i2, t))); e = (r - K2).dropna(); R.append(dict(판=n + " 비용 뒤 − 코스피200(비용 없음)", 달=len(e), 연=e.mean() * 1200, t=tstat(e), 추적오차=e.std() * 12 ** .5 * 100, **{"2015~": e["2015":].mean() * 1200, "2015~t": tstat(e["2015":])}))
print("점수 있는 종목 비율", {k: round(np.mean([M[k][d.to_period("M")].reindex(b.index).notna().mean() for d, b in B.items() if d.to_period("M") in M[k]]), 3) for k in F}); print(pd.DataFrame(O).round(3).T.to_string()); print(pd.DataFrame(R).round(3).T.to_string()); pd.to_pickle((O, R), W / "real.pkl"); pd.concat([pd.DataFrame(O), pd.DataFrame(R)]).to_csv(MY / "results/5_실제구성_바탕.csv", index=False, encoding="utf-8-sig")
# 원래 바탕을 같은 기간(2013-05~)으로 자른 값은 kr.py 규칙 그대로
