"""새로 짠 계산기. 앞 과제(enhanced_index, enhanced_index_check, enhanced_index_us) 함수를 부르지 않는다. 보유는 주식 수로 든다"""
from guard import *; import _paths, ap_lib as DB; from scipy.stats import rankdata
Q = ST.parents[1] / "quant"; FIRST, LAST = pd.Period("2005-02"), pd.Period("2026-08")
def month_scores(files):
    """달마다 마지막 예측일의 점수. 파일이 여럿이면 모두에 있는 종목만 평균"""
    s = [pd.read_pickle(ST / f)[["d", "code", "p"]].dropna().set_index(["d", "code"])["p"] for f in files]; q = pd.concat(s, axis=1, join="inner").mean(axis=1); d = q.index.get_level_values(0); m = d.to_period("M"); last = pd.Series(d, index=m).groupby(level=0).max(); q = q[d == last.reindex(m).values]
    return {k: g.droplevel(0) for k, g in q.groupby(q.index.get_level_values(0).to_period("M"))}
def pct(v):
    o = np.full(len(v), np.nan); k = np.isfinite(v); o[k] = rankdata(v[k]) / max(k.sum(), 1); return o
def score(models, month, names):
    X = [pct(m[month].reindex(names).values.astype(float)) if month in m else np.full(len(names), np.nan) for m in models]; X = [x for x in X if np.isfinite(x).any()]
    if not X: return np.zeros(len(names))
    a = np.sum(X, axis=0) / len(X); k = np.isfinite(a); z = np.zeros(len(names)); z[k] = 2 * (rankdata(np.round(a[k], 12)) - .5) / k.sum() - 1; return z
def tilt(b, z, lim=.005):
    """합이 0 이 되는 상수를 꺾이는 점 사이 직선에서 정확히 구한다"""
    f = lambda q: np.minimum(lim, np.maximum(-np.minimum(lim, b), lim * (z - q))).sum(); K = np.unique(np.r_[z - 1, z + np.minimum(1, b / lim)]); v = np.array([f(q) for q in K]); i = np.where(v >= 0)[0][-1]; q = K[i] if v[i] == 0 else K[i] + (K[i + 1] - K[i]) * v[i] / (v[i] - v[i + 1])
    return b + np.minimum(lim, np.maximum(-np.minimum(lim, b), lim * (z - q)))
def run(targets, px, live, cost, rf=None):
    """targets: {월말: 비중(Series)}. 다음 거래일 종가에 바꾼다. 월수익과 한쪽 회전율을 돌려준다"""
    days = px.index; V = px.values; L = live.values; ci = {c: i for i, c in enumerate(px.columns)}; nav, trd = {}, {}; sh = np.zeros(px.shape[1]); cash = 1.; ends = pd.Series(np.arange(len(days)), days).groupby(days.to_period("M")).max(); prev = None
    val = lambda t: np.nansum(np.where(sh != 0, sh * V[t], 0))
    for d, w in targets.items():
        t = days.get_loc(d) + 1
        if t >= len(days): break
        if prev is not None and rf is not None: cash *= np.prod(1 + rf[prev + 1:t + 1])
        tot = val(t) + cash; x = np.zeros(px.shape[1]); x[[ci[c] for c in w.index]] = w.values; x = np.where(L[t], x, 0.); now = np.where(sh != 0, sh * V[t], 0) / tot; tr = np.abs(x - now).sum(); tot2 = tot * (1 - cost * tr); sh = np.where(x > 0, x * tot2 / V[t], 0.); cash = tot2 * (1 - x.sum()); m = days[t].to_period("M"); trd[m] = tr / 2; e = ends[m]; nav[m] = val(e) + cash * (np.prod(1 + rf[t + 1:e + 1]) if rf is not None else 1); prev = t
    n = pd.Series(nav); return (n / n.shift(1) - 1)[FIRST:LAST], pd.Series(trd)[FIRST:LAST]
def tstat(x, lag=6):
    x = np.asarray(x, float); n = len(x); u = x - x.mean(); s = 0.
    for i in range(-lag, lag + 1): a = abs(i); s += (1 - a / (lag + 1)) * np.dot(u[a:], u[:n - a])
    return x.mean() / np.sqrt(s / n ** 2)
def summ(r, ix, r2, ix2, tr):
    x, y = (r - ix).dropna(), (r2 - ix2).dropna(); a, b = x["2015":], y["2015":]; c = x["2021-10":]; g = x.groupby(x.index.year).sum()
    return dict(연초과=x.mean() * 1200, t=tstat(x), 추적오차=x.std() * 12 ** .5 * 100, **{"2015~": a.mean() * 1200, "2015~t": tstat(a), "최근5년": c.mean() * 1200, "최근5년t": tstat(c), "비용2배": y.mean() * 1200, "2015~비용2배": b.mean() * 1200}, 회전율=tr.sum() / len(x) * 12, 이긴해=f"{(g > 0).sum()}/{len(g)}", 연수익=((1 + r).prod() ** (12 / len(r)) - 1) * 100, 지수연수익=((1 + ix).prod() ** (12 / len(ix)) - 1) * 100)
RULE = []
def check(nm, W_, B_):
    s = max(abs(w.sum() - 1) for w in W_.values()); hi = max((W_[d] - B_[d]).max() for d in W_); lo = min((W_[d] - B_[d]).min() for d in W_); ng = sum((w < 0).sum() for w in W_.values()); ov = sum(((W_[d] - B_[d]).abs() > .005 + 1e-9).sum() for d in W_); cnt = {len(w) for w in W_.values()}
    RULE.append(dict(판=nm, 달=len(W_), 종목수=f"{min(cnt)}~{max(cnt)}", 합_1에서_최대차=s, 가장더담음=hi * 100, 가장덜담음=lo * 100, 한도넘은칸=int(ov), 음수칸=int(ng))); print(RULE[-1], flush=True)
