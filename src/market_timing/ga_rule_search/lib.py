# -*- coding: utf-8 -*-
"""공용: 일간 자료, 이동평균 사전계산, 규칙 평가(벡터화), 유전 알고리즘, 성과·디플레이티드 샤프."""
import numpy as np, pandas as pd
from scipy import stats
from _paths import RES, CH, WORK

TRAIN = ("2001-01-01", "2015-12-31")
INNER_FIT = ("2001-01-01", "2010-12-31")
INNER_VAL = ("2011-01-01", "2015-12-31")
TEST = ("2016-01-01", "2026-12-31")
S_RANGE = (1, 30); L_RANGE = (20, 250); X_RANGE = (1, 10)
HI_N = 20


def daily():
    return pd.read_pickle(WORK / "daily.pkl")


class Market:
    """가격 p·수익 r·무위험 rf (같은 날짜). 이동평균은 1~250일 전부 미리 계산."""
    def __init__(self, p, r, rf, cost=0.001):
        p = p.astype(float); self.idx = p.index
        self.p = p.values; self.r = r.values; self.rf = rf.values; self.cost = cost
        cs = np.concatenate([[0.0], np.cumsum(self.p)])
        T = len(self.p); L = L_RANGE[1]
        self.ma = np.full((L + 1, T), np.nan)
        for n in range(1, L + 1):
            m = np.full(T, np.nan); m[n - 1:] = (cs[n:] - cs[:-n]) / n
            self.ma[n] = m
        self.hi = pd.Series(self.p).rolling(HI_N).max().values

    def pos(self, s, l, x):
        """(N,) 유전자 → (N,T) 다음 날 보유 여부(0/1)"""
        s = np.asarray(s); l = np.asarray(l); x = np.asarray(x)
        cond = (self.ma[s] > self.ma[l]) & (self.p[None, :] >= self.hi[None, :] * (1 - x[:, None] / 100.0))
        cond = cond & ~np.isnan(self.ma[l])
        held = np.zeros_like(cond, dtype=float); held[:, 1:] = cond[:, :-1]
        return held

    def excess(self, s, l, x, cost=None):
        """(N,T) 무위험 초과 일수익(현금일 때 0), 비용 차감"""
        c = self.cost if cost is None else cost
        h = self.pos(s, l, x)
        sw = np.abs(np.diff(np.concatenate([np.zeros((h.shape[0], 1)), h], axis=1), axis=1))
        return h * (self.r - self.rf)[None, :] - c * sw, sw

    def mask(self, a, b):
        return (self.idx >= a) & (self.idx <= b)


def sharpe(x, ppy=252):
    x = np.asarray(x, float)
    sd = x.std(axis=-1, ddof=1)
    return np.where(sd > 0, x.mean(axis=-1) / np.where(sd > 0, sd, 1) * np.sqrt(ppy), 0.0)


def score(mk, genes, period, cost=None):
    g = np.atleast_2d(genes)
    ex, _ = mk.excess(g[:, 0], g[:, 1], g[:, 2], cost)
    m = mk.mask(*period)
    return sharpe(ex[:, m])


def fix(g, rng=None):
    g = np.array(g, int)
    g[..., 0] = np.clip(g[..., 0], *S_RANGE); g[..., 1] = np.clip(g[..., 1], *L_RANGE); g[..., 2] = np.clip(g[..., 2], *X_RANGE)
    bad = g[..., 1] <= g[..., 0]
    g[..., 1] = np.where(bad, np.minimum(g[..., 0] + 20, L_RANGE[1]), g[..., 1])
    return g


def rand_genes(n, rng):
    return fix(np.stack([rng.integers(S_RANGE[0], S_RANGE[1] + 1, n), rng.integers(L_RANGE[0], L_RANGE[1] + 1, n), rng.integers(X_RANGE[0], X_RANGE[1] + 1, n)], 1))


def ga(fitness, seed, pop=20, gens=50, keep=5, pmut=0.2):
    """fitness: (N,3)->(N,) . 반환 dict(best, best_fit, history, evaluated(dict gene->fit), final_pop)"""
    rng = np.random.default_rng(seed)
    cache = {}
    def f(G):
        key = [tuple(x) for x in G]
        new = [k for k in dict.fromkeys(key) if k not in cache]
        if new:
            v = fitness(np.array(new))
            for k, vv in zip(new, v): cache[k] = float(vv)
        return np.array([cache[k] for k in key])
    P = rand_genes(pop, rng); hist = []
    for gnr in range(gens):
        fit = f(P); o = np.argsort(-fit); P = P[o]; fit = fit[o]
        hist.append((gnr, fit[0], np.median(fit), len(cache)))
        par = P[:keep]
        kids = []
        while len(kids) < pop - keep:
            a, b = par[rng.integers(keep)], par[rng.integers(keep)]
            ch = np.where(rng.random(3) < 0.5, a, b)
            for j, step in enumerate((3, 25, 2)):
                if rng.random() < pmut:
                    ch[j] = ch[j] + rng.integers(-step, step + 1)
            kids.append(fix(ch))
        P = np.vstack([par, np.array(kids)])
    fit = f(P); o = np.argsort(-fit)
    return dict(best=P[o[0]], best_fit=fit[o[0]], top=P[o[:keep]], history=hist, evaluated=cache)


def perf(ex, idx, rf=None, ppy=252):
    ex = pd.Series(ex, index=idx)
    tot = ex if rf is None else ex + rf
    eq = (1 + tot).cumprod()
    cagr = eq.iloc[-1] ** (ppy / len(tot)) - 1
    mdd = (eq / eq.cummax() - 1).min()
    t = ex.mean() / ex.std(ddof=1) * np.sqrt(len(ex))
    return dict(연수익=cagr, 샤프=ex.mean() / ex.std(ddof=1) * np.sqrt(ppy), 낙폭=mdd, t=t)


def deflated_sharpe(r, sr_trials_ann, n_trials, ppy=252):
    """Bailey·López de Prado(2014). 시도 샤프(연율)의 분산으로 SR0. 반환 (확률, SR0 연율, 깎은 샤프 연율)."""
    r = pd.Series(r).dropna(); T = len(r)
    sr = r.mean() / r.std()
    g3 = stats.skew(r); g4 = stats.kurtosis(r, fisher=False)
    v = np.var(np.asarray(sr_trials_ann) / np.sqrt(ppy), ddof=1) if len(sr_trials_ann) > 1 else 0.0
    em = 0.5772156649; N = max(n_trials, 2)
    sr0 = np.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z)), float(sr0 * np.sqrt(ppy)), float((sr - sr0) * np.sqrt(ppy))


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
    return plt
