from guard import *; add("sig_lab"); import lab as L; os.chdir(HERE)
d = pd.read_pickle(W / "S_KR.pkl"); S, CAP, RK, U, me, M, col, idx = (d[k] for k in ("S", "CAP", "RK", "U", "me", "M", "col", "idx")); T, N = U.shape; Rv, okv, rfv = d["R"].values.astype(float), d["ok"].values, d["rf"].reindex(idx).fillna(0).values
i0 = int(np.where(me >= "2005-01-01")[0][0]); u = U & (RK <= 200); u[:i0] = False; B = np.where(u, CAP, 0.); B = B / np.maximum(B.sum(1, keepdims=True), 1); SEC = pd.read_pickle(W / "sector.pkl"); SECv = pd.factorize(SEC.values)[0]; END = "2026-08-31"; BIG = [list(col).index(c) for c in ("005930", "000660")]
rk = lambda A, m=u: pd.DataFrame(np.where(m, A, np.nan)).rank(axis=1, pct=True).values
def z_(A): r = rk(A); n = np.isfinite(r).sum(1, keepdims=True); return np.where(u, np.nan_to_num((r - .5 / np.maximum(n, 1)) * 2 - 1), 0.)   # -1~1, 가운데 0, 없는 점수 0
Zm = z_((rk(S["37"]) + rk(S["51"]) + rk(S["57"])) / 3); PASS = (rk(S["_vol"]) <= .8) & (rk(S["_mom"]) >= .5); Ze = z_(np.where(PASS, 1 + np.nan_to_num(rk(S["_er"])), 0.))
def solve(b, z, c, tot=0.):
    """기울기 a = clip(c(z-λ), -min(c,b), c), 합 tot. c 는 종목마다 달라도 됨"""
    lo, hi = -3., 3.; f = lambda q: np.clip(c * (z - q), -np.minimum(c, b), c)
    for _ in range(60):
        q = (lo + hi) / 2
        if f(q).sum() > tot: lo = q
        else: hi = q
    a = f((lo + hi) / 2); return a
def tilt(Z, lim=.005, sector=False, fix=False, shape=None, group=None, half=False):
    Wm = np.zeros((T, N)); prev = None
    for i in range(i0, T):
        j = np.where(u[i])[0]; b, z = B[i, j], Z[i, j]; c = np.full(len(j), lim)
        if shape == "꼬리": z = np.where(z >= .6, 1., np.where(z <= -.6, -1., 0.))
        if shape == "비중비례": c = np.minimum(lim, b)
        if fix: c = np.where(np.isin(j, BIG), 0., c)
        g = SECv[j] if sector else group[i, j] if group is not None else np.zeros(len(j), int); a = np.zeros(len(j))
        for k in np.unique(g):
            q = g == k
            if q.sum() > 1 and (c[q] > 0).sum() > 1: a[q] = solve(b[q], z[q], c[q])
        A = np.zeros(N); A[j] = a
        if half and prev is not None: A = .5 * A + .5 * np.where(u[i], prev, 0.); A = np.maximum(A, -B[i]); A[j] -= 0; e = A[j].sum(); p = A[j] > 0; A[j] -= np.where(p, A[j] / max(A[j][p].sum(), 1e-12) * e, 0) if e > 0 else 0; A[j] += (-e) * B[i, j] if e < 0 else 0
        prev = A; Wm[i] = B[i] + A[:]
    assert abs(Wm[i0:].sum(1) - 1).max() < 1e-6 and Wm.min() > -1e-9, (Wm[i0:].sum(1).min(), Wm[i0:].sum(1).max(), Wm.min()); return Wm
def port(w, c=1.):
    g = np.arange(i0, T); r, t = L._pw(Rv, okv, rfv, w[g], (M[g] + 1).astype(np.int64), .0025 * c); return pd.Series(r, idx)["2005-02-01":END], pd.Series(t, idx)["2005-02-01":END]
IX = {c: port(B, c)[0] for c in (1., 2.)}; IXt = port(B)[1]
SEG = {"전체": ("2005", "2026"), "학습": ("2005", "2014"), "2015~": ("2015", "2026"), "최근5년": ("2021-10", "2026")}
def nw(e): e = np.asarray(e, float); f = L.nw(e, lag=6); return f.params[0] * 1200, f.tvalues[0]
mIX = {c: mon(v) for c, v in IX.items()}
def ev(w, name="", full=True):
    r, t = port(w); r2, _ = port(w, 2.); D, D2 = mon(r) - mIX[1.], mon(r2) - mIX[2.]; o = dict(판=name, 연수익=((1 + r).prod() ** (252 / len(r)) - 1) * 100)
    for k, (a, b) in SEG.items(): x = D[a:b]; o[k + "초과"], o[k + "t"] = nw(x); o[k + "TE"] = x.std() * 12 ** .5 * 100; o[k + "IR"] = x.mean() / x.std() * 12 ** .5; y = D2[a:b]; o[k + "2배"] = y.mean() * 1200; o[k + "2배IR"] = y.mean() / y.std() * 12 ** .5
    q = (1 + r).cumprod() / (1 + IX[1.]).cumprod(); h = np.maximum(q.cummax(), 1); o["상대낙폭"] = (q / h - 1).min() * 100; o["회전율"] = t.sum() / (len(r) / 252); act = np.abs(w - B)[i0:].sum(1) / 2; o["액티브비중"] = act.mean() * 100; yy = D.groupby(D.index.year).sum(); o["이긴해"] = f"{(yy > 0).sum()}/{len(yy)}"; o["2015~이긴해"] = f"{(yy.loc[2015:] > 0).sum()}/{len(yy.loc[2015:])}"; return o, D
def show(rows, cols=None): x = pd.DataFrame(rows); print((x[cols] if cols else x).round(2).to_string(index=False), flush=True); return x
C1 = ["판", "연수익", "전체초과", "전체t", "전체TE", "전체IR", "전체2배", "학습초과", "학습2배IR", "2015~초과", "2015~t", "2015~IR", "2015~2배", "최근5년초과", "최근5년t", "상대낙폭", "회전율", "액티브비중", "이긴해", "2015~이긴해"]
