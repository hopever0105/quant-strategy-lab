# -*- coding: utf-8 -*-
"""지표·신호 하나를 같은 절차로 시험하는 공용 틀 (S-012~). KRX 요청 없음.
쓰는 법: 전략 폴더의 sig.py 가 IDEAS(각 시장 mk → 점수·매매 규칙)를 정의하고, run.py(이 폴더)가 단계별로 돌린다.
유니버스: 한국 월말 시총 상위 500(상장폐지 포함), 미국 60일 거래대금 상위 1,000·$5 이상(생존편향)."""
import sys, json, time
from pathlib import Path
LAB = Path(__file__).resolve().parent; STRAT = LAB.parent; sys.path.insert(0, str(STRAT / "kr_mid_band"))
import warnings; warnings.filterwarnings("ignore")
import mb_lib as MB  # noqa: E402
from mb_lib import np, pd, K, CR, nw, monthly, deflated_sharpe, SPLIT, _band  # noqa: E402
from numba import njit  # noqa: E402
SEG = {"학습": ("2001-01-01", SPLIT[0]), "검증": (SPLIT[1], "2026-12-31"), "전체": ("2001-01-01", "2026-12-31")}
MK = ("KR", "US"); KOR = {"KR": "한국", "US": "미국"}


def pack(nm):
    """유니버스에 한 번이라도 든 종목만 남긴 작은 자료"""
    fn = LAB / "work" / f"pack_{nm}.pkl"
    if fn.exists(): return pd.read_pickle(fn)
    m = MB.market(nm); rk = m["RK"] if nm == "KR" else m["RA"]; u = rk <= (500 if nm == "KR" else 1000); c = u.columns[u.any()]
    d = {k: m[k][c].astype("float64") for k in "COHL"}; d["amt"] = m["amt"][c].astype("float64"); d["RK"] = rk[c].astype("float64"); d["U"] = u[c]
    d.update({k: m[k] for k in ("lim", "rf", "bench", "cost", "name", "n_breaks")}); pd.to_pickle(d, fn); return d


def load(nm):
    """지표 계산용: C·O·H·L 은 앞값 채움(거래정지일), V = 거래대금 ÷ 종가"""
    m = pack(nm)
    if nm == "US": m["U"] = m["U"].copy(); m["RK"] = m["RK"].copy(); m["U"]["DHY"] = False; m["RK"]["DHY"] = np.nan   # 수정종가가 27년 내내 하루 +0.5%씩 부풀려진 자료 오류(2000~2002 유니버스 604일) → 뺌
    r = dict(m); r["ok"] = m["C"].notna()
    for k in "COHL": r[k] = m[k].ffill()
    r["raw"] = {k: m[k] for k in "COHL"}; r["V"] = (m["amt"] / m["C"]).where(m["amt"] > 0).fillna(0.); r["R"] = r["C"].pct_change(fill_method=None)
    idx = r["C"].index; s = pd.Series(idx, index=idx); g = lambda p: s.groupby(idx.to_period(p)).last()
    M = [d for d in g("M") if d >= pd.Timestamp("2000-12-01") and d != idx[-1]]; Wk = [d for d in g("W") if d >= pd.Timestamp("2000-12-25") and d < idx[-2]]
    r["M"], r["W"] = (np.array([idx.get_loc(d) for d in x]) for x in (M, Wk)); r["D"] = np.unique(np.r_[r["M"], r["W"]]); r["pos"] = {s: i for i, s in enumerate(r["D"])}
    return r


from numba import prange  # noqa: E402
def _w(x, v): return pd.DataFrame(v, index=x.index, columns=x.columns)
def _a(x): return x.values.astype(np.float64)
@njit(parallel=True, cache=True)
def _mm(X, n):
    T, N = X.shape; O = np.full((T, N), np.nan)
    for j in prange(N):
        s = 0.; c = 0.; k = 0
        for t in range(T):
            for x, g in ((X[t, j], 1.), (X[t - n, j] if t >= n else np.nan, -1.)):
                if x == x: y = g * x - c; z = s + y; c = (z - s) - y; s = z; k += int(g)
            if k == n: O[t, j] = s / n
            if k == 0: s = 0.; c = 0.
    return O
@njit(parallel=True, cache=True)
def _ms(X, n):
    T, N = X.shape; O = np.full((T, N), np.nan)
    for j in prange(N):
        for t in range(n - 1, T):
            a = 0.
            for i in range(t - n + 1, t + 1): a += X[i, j]
            if a != a: continue
            a /= n; b = 0.
            for i in range(t - n + 1, t + 1): b += (X[i, j] - a) ** 2
            O[t, j] = np.sqrt(b / (n - 1))
    return O
@njit(parallel=True, cache=True)
def _mx(X, n, g):
    T, N = X.shape; O = np.full((T, N), np.nan)
    for j in prange(N):
        q = np.empty(T, np.int64); h = 0; e = 0; bad = -1
        for t in range(T):
            x = X[t, j]
            if x != x: bad = t; h = 0; e = 0; continue
            while e > h and X[q[e - 1], j] * g <= x * g: e -= 1
            q[e] = t; e += 1
            if q[h] <= t - n: h += 1
            if t - bad >= n: O[t, j] = X[q[h], j]
    return O
def sma(x, n): return _w(x, _mm(_a(x), n))
def std(x, n): return _w(x, _ms(_a(x), n))
def hh(x, n): return _w(x, _mx(_a(x), n, 1.))
def ll(x, n): return _w(x, _mx(_a(x), n, -1.))


@njit(parallel=True, cache=True)
def _ew(X, a, n):
    """pandas ewm(adjust=False, min_periods=n) 와 같은 재귀(중간 NaN 은 앞값 유지)"""
    T, N = X.shape; O = np.full((T, N), np.nan)
    for j in prange(N):
        y = np.nan; k = 0; old = 1.
        for t in range(T):
            x = X[t, j]
            if x == x:
                k += 1
                if y != y: y = x
                else: old *= 1 - a; y = (old * y + a * x) / (old + a)
                old = 1.
            elif y == y: old *= 1 - a
            if k >= n: O[t, j] = y
    return O
@njit(parallel=True, cache=True)
def _wma(X,n):
    T,N=X.shape; O=np.full((T,N),np.nan); W=n*(n+1)/2
    for j in prange(N):
        for t in range(n-1,T):
            a=0.
            for i in range(n): a+=X[t-i,j]*(n-i)
            O[t,j]=a/W
    return O
def wma(x, n): return _w(x, _wma(_a(x), n))
@njit(parallel=True, cache=True)
def _since(X,n,g):
    T,N=X.shape; O=np.full((T,N),np.nan)
    for j in prange(N):
        for t in range(n,T):
            b=-1; v=0.
            for i in range(t-n,t+1):
                x=X[i,j]*g
                if x!=x: b=-1; break
                if b<0 or x>=v: v=x; b=i
            if b>=0: O[t,j]=t-b
    return O
def since(x, n, g=1.): return _w(x, _since(_a(x), n, g))   # 최근 n+1일 최고(g=1)·최저(g=-1)가 며칠 전인지
def ema(x, n): return _w(x, _ew(_a(x), 2 / (n + 1), n))
def rma(x, n): return _w(x, _ew(_a(x), 1 / n, n))


@njit(parallel=True, cache=True)
def _rk(X, U):
    """행마다 백분위(동점 평균) — pandas rank(pct=True) 와 같음"""
    T, N = X.shape; O = np.full((T, N), np.nan)
    for t in prange(T):
        j = np.flatnonzero(U[t] & (X[t] == X[t])); m = len(j)
        if m == 0: continue
        v = X[t][j]; o = np.argsort(v); i = 0
        while i < m:
            k = i
            while k + 1 < m and v[o[k + 1]] == v[o[i]]: k += 1
            r = ((i + k) / 2 + 1) / m
            for z in range(i, k + 1): O[t, j[o[z]]] = r
            i = k + 1
    return O
def tr(m): p = m["C"].shift(1); return np.maximum(m["H"], p) - np.minimum(m["L"], p)
def rsi(c, n=14): return K.rsi(c, n)
def up(a, b=0): d = a - b; return (d > 0) & (d.shift(1) <= 0)      # a 가 b 를 상향 돌파
def dn(a, b=0): d = a - b; return (d < 0) & (d.shift(1) >= 0)
def xr(m, x): return _w(x, _rk(np.where(np.isinf(_a(x)), np.nan, _a(x)), m["U"].values))          # 그날 유니버스 안 백분위


def at(m, x):
    """날짜 × 종목 점수 → 표본일(주말·월말) 백분위 행렬"""
    x = x if isinstance(x, np.ndarray) else x.reindex(columns=m["C"].columns).values
    x = x[m["D"]].astype(np.float64); return _rk(np.where(np.isinf(x), np.nan, x), m["U"].values[m["D"]] & m["ok"].values[m["D"]]).astype("float32")


REFN = {"mom": "12-1 모멘텀", "hi": "52주 고점 근접", "vol": "60일 변동성", "rev21": "1개월 수익", "rev5": "1주 수익", "size": "규모(클수록 1)", "rsi": "RSI 14", "stk": "스토캐스틱 %K", "d200": "200일선 이격", "liq": "회전율(미국은 거래대금 급증)"}
def refs(m):
    nm = m["name"]; fn = LAB / "work" / f"refs_{nm}.pkl"
    if fn.exists(): return pd.read_pickle(fn)
    C = m["C"]; a20 = m["amt"].rolling(20, min_periods=10).mean()
    if nm == "KR": q = a20 / pd.read_pickle(STRAT / "dual_momentum/work/mcap_kr.pkl").reindex(columns=C.columns).reindex(C.index, method="ffill", limit=25)
    else: q = a20 / m["amt"].rolling(120, min_periods=80).mean()
    X = dict(mom=C.shift(21) / C.shift(252), hi=C / hh(C, 252), vol=m["R"].rolling(60, min_periods=40).std(), rev21=C / C.shift(21), rev5=C / C.shift(5), size=-m["RK"], rsi=rsi(C), stk=(C - ll(m["L"], 14)) / (hh(m["H"], 14) - ll(m["L"], 14)), d200=C / sma(C, 200), liq=q)
    X = {k: at(m, v) for k, v in X.items()}; X["up"] = (C > sma(C, 200)).values[m["D"]]; X["iv"] = (1 / m["R"].rolling(60, min_periods=40).std().clip(lower=.005)).fillna(0).values[m["D"]].astype("float32")
    ix = (1 + m["bench"]).cumprod()
    for n in (100, 200): X[f"reg{n}"] = (ix > ix.rolling(n).mean()).values[m["D"]]
    pd.to_pickle(X, fn); return X


@njit(cache=True)
def _pw(R, ok, rf, T, at_, cost):
    n, N = R.shape; w = np.zeros(N); cash = 1.; ret = np.zeros(n); turn = np.zeros(n); row = np.full(n, -1)
    for i in range(len(at_)): row[at_[i]] = i
    for t in range(at_[0], n):
        g = cash * rf[t]
        for j in range(N):
            if w[j] != 0.: g += w[j] * R[t, j]
        cash = cash * (1 + rf[t]) / (1 + g)
        for j in range(N):
            if w[j] != 0.: w[j] = w[j] * (1 + R[t, j]) / (1 + g)
        if row[t] >= 0:
            d = 0.; s = 0.
            for j in range(N):
                x = T[row[t], j] if ok[t, j] else 0.
                d += abs(x - w[j]); w[j] = x; s += x
            g = (1 + g) * (1 - cost * d) - 1; turn[t] = d / 2; cash = 1 - s
        ret[t] = g
    return ret, turn


def port(m, W_, freq="M", cost=None, step=1):
    """W_: 표본일 × 종목 비중(합 ≤ 1). 신호일 다음 거래일 종가에 교체"""
    s = m[freq][::step]; T = np.stack([W_[m["pos"][i]] for i in s]).astype(np.float64); idx = m["C"].index
    if "_R" not in m: m["_R"] = m["R"].fillna(0.).values; m["_ok"] = m["ok"].values
    r, u = _pw(m["_R"], m["_ok"], m["rf"].values, T, (s + 1).astype(np.int64), m["cost"] if cost is None else cost)
    r = pd.Series(r, index=idx).iloc[s[0] + 2:]; return dict(r=r, turn=pd.Series(u, index=idx).reindex(r.index), n=pd.Series((T > 0).sum(1), index=idx[s + 1]))


def stat(m, p, base=None, seg=None):
    o = MB.stat(m, p, base, seg); return o


def pool(m, X, c):
    """거름망을 통과한 종목(신호 쓰기 전)"""
    u = m["U"].values[m["D"]] & m["ok"].values[m["D"]]
    if c.get("novol"): u &= X["vol"] <= .8
    if c.get("noliq"): u &= X["liq"] <= .8
    if c.get("up"): u &= X["up"]
    if c.get("mom"): u &= X["mom"] >= .5
    return u


def weights(m, X, S, c, sel=None):
    """S: 점수(백분위, 클수록 매수) 또는 bool(매매 규칙이 보유 중인 종목). c: q 비율, freq, buf(버퍼 배수), iv, reg, 거름망"""
    u = pool(m, X, c); f = c.get("freq", "M"); q = c.get("q", .2); W_ = np.zeros(u.shape, "float64"); prev = np.zeros(u.shape[1], bool)
    for s in m[f][::c.get("step", 1)]:
        i = m["pos"][s]
        if sel is not None: k = sel[i]
        elif S.dtype == bool: k = S[i] & u[i]
        else:
            x = np.where(u[i] & np.isfinite(S[i]), S[i], -9.); n = int(round((x > -9).sum() * q)); o = np.argsort(-x, kind="stable"); k = np.zeros(len(x), bool)
            if n:
                if c.get("buf"):
                    z = np.zeros(len(x), bool); z[o[:int(n * c["buf"])]] = True; keep = prev & z & (x > -9); a = [j for j in o[:n] if not keep[j]][:max(0, n - keep.sum())]; k = keep.copy(); k[a] = True
                else: k[o[:n]] = True
        prev = k
        if c.get("reg") and not X[f"reg{c['reg']}"][i]: continue
        w = X["iv"][i] * k if c.get("iv") else k.astype(float); t = w.sum()
        if t > 0: W_[i] = w / t * min(1., k.sum() / 20)
    return W_


@njit(cache=True)
def _hold(n, a, b, T, N):
    A = np.zeros((T, N), np.bool_)
    for i in range(len(n)):
        for t in range(a[i] - 1, max(a[i], b[i] - 1)): A[t, n[i]] = True
    return A


def held(m, ev, start="2001-01-02"):
    """매매 규칙(진입·청산·최대 보유일) → 거래 목록, 표본일 보유 여부"""
    e, x, h = ev; mk = dict(C=m["raw"]["C"], O=m["raw"]["O"], H=m["raw"]["H"], L=m["raw"]["L"], lim=m["lim"])
    t = K.trade_returns(CR.gen_trades(mk, CR._S(e.fillna(False).astype(bool) & m["U"] & m["ok"], exit=x.fillna(False).astype(bool), maxhold=h, prio=m["RK"]), start=start), m["cost"])
    return t, _hold(t.n.values.astype(np.int64), t.t.values.astype(np.int64), t.t_exit.values.astype(np.int64), m["C"].shape[0], m["C"].shape[1])[m["D"]]


def ev_stat(m, t):
    """거래 단위: 비용 뒤 평균·중앙값, 같은 기간 유니버스 평균 종목 대비(진입일 묶음, 보유 기간 시차 t)"""
    if len(t) < 100: return dict(거래=len(t))
    if "_Cc" not in m: r = m["R"].fillna(0.); m["_Cc"] = ((1 + r.where(r.abs() <= 3, 0.)).cumprod()).where(m["C"].notna()).values   # 하루 +300% 넘는 자료 오류는 0 으로 보고 이은 가격(거래 단위 비교에만 씀)
    C = m["_Cc"]; n, a, b = (t[k].values.astype(np.int64) for k in ("n", "t", "t_exit")); o = np.ones(len(t)); top = 500. if m["name"] == "KR" else 1000.
    z = pd.Series(C[b, n] / C[a, n] - 1 - _band(C, m["RK"].values, np.zeros(C.shape, np.int8), a, b, n, o, o * top, False)); g = z.groupby(a).mean().dropna(); L = max(5, min(120, int(t.hold.mean() * 1.5))); d = pd.DatetimeIndex(m["C"].index)[g.index]; q = dict(거래=len(t), 보유일=t.hold.mean(), 비용뒤평균=t.ret.mean(), 중앙값=t.ret.median(), 승률=(t.ret > 0).mean(), 거래당초과=z.mean())
    for k, x in (("전체", g), ("학습", g[d <= SPLIT[0]]), ("검증", g[d >= SPLIT[1]])):
        if len(x) > 30: f = nw(x.values, lag=L); q[k] = f.params[0]; q[k + "t"] = f.tvalues[0]
    return q


def fwd(m, freq):
    """표본일 다음 거래일 종가 → 다음 표본일의 다음 거래일 종가 수익(+300%에서 자름)"""
    s = m[freq]; C = m["C"].values; F = np.full((len(s), C.shape[1]), np.nan); ok = m["ok"].values
    for i in range(len(s) - 1): F[i] = np.where(ok[s[i] + 1], C[s[i + 1] + 1] / C[s[i] + 1] - 1, np.nan)
    return np.clip(F, -1, 3)


def tser(m, freq, s, ann):
    idx = m["C"].index[m[freq]]; s = pd.Series(s, index=idx).dropna(); o = {}
    for k, x in (("전체", s), ("학습", s[s.index <= SPLIT[0]]), ("검증", s[s.index >= SPLIT[1]])):
        if len(x) > 20: f = nw(x.values); o[k] = f.params[0] * ann; o[k + "t"] = f.tvalues[0]
    return o


def xs(m, X, S, freq):
    """순위 신호: 순위 상관(IC), 상위−하위 20%, 기존 신호를 통제한 Fama-MacBeth 계수"""
    P = [m["pos"][s] for s in m[freq]]; F = fwd(m, freq); S = S[P]; ann = 12 if freq == "M" else 52; ic, ls, fm, fs = [], [], [], []; CT = [X[k][P] for k in ("mom", "hi", "vol", "rev21", "rev5", "size", "liq")]
    for i in range(len(P)):
        k = np.isfinite(F[i]) & np.isfinite(S[i])
        if k.sum() < 60: [a.append(np.nan) for a in (ic, ls, fm, fs)]; continue
        a, f = S[i, k], F[i, k]; ic.append(np.corrcoef(a, pd.Series(f).rank().values)[0, 1]); lo, hi_ = np.quantile(a, [.2, .8]); ls.append(f[a >= hi_].mean() - f[a <= lo].mean())
        A = np.column_stack([np.ones(k.sum()), a]); fs.append(np.linalg.lstsq(A, f, rcond=None)[0][1]); A = np.column_stack([A] + [np.nan_to_num(c[i, k], nan=.5) for c in CT]); fm.append(np.linalg.lstsq(A, f, rcond=None)[0][1])
    return {"순위상관": tser(m, freq, ic, 1), "상위−하위": tser(m, freq, ls, ann), "단독 계수": tser(m, freq, fs, ann), "통제 뒤 계수": tser(m, freq, fm, ann)}


def corr(m, X, S):
    P = [m["pos"][s] for s in m["M"]]; S = S[P].astype(float); return {k: float(np.nanmean([pd.Series(S[i]).corr(pd.Series(X[k][P[i]])) for i in range(0, len(P), 3)])) for k in REFN}
