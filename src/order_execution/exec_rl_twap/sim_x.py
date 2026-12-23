# -*- coding: utf-8 -*-
"""S-006 매도 집행 TWAP vs Q-러닝 — 데이터·시뮬레이터·방식·Q-러닝

데이터: S-004 패널(strategies/intraday_volume/model_v.prepare) 재사용 — 7구간(09~14시 봉, 마감 동시호가) 거래량·가격.
시뮬레이터: 제곱근 일시 충격 η·σ·√(q_b/V_b) + 선형 영구 충격 γ·σ·S/ADV (전략_명세.md 참고).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
IV = HERE.parent / "intraday_volume"
sys.path.insert(0, str(IV))
import model_v  # noqa: E402

FIT_END, VAL_END = pd.Timestamp("2024-12-31"), pd.Timestamp("2025-06-30")
NB = 7


def prepare(us=False, part=0.05):
    if us:
        import us_v  # noqa
        Pn = pd.read_pickle(IV / "cache" / "panel_us.pkl")
        vol = Pn["vol"].copy()
        tot = np.nansum(vol, axis=2)
        sh = vol / np.where(tot > 0, tot, np.nan)[..., None]
        valid = np.isfinite(sh).all(axis=2) & (sh[..., 6] > 0.005)
        sh[~valid] = np.nan
        good_day = (valid & Pn["uni"]).sum(1) >= 50
        Pn["sh"], Pn["valid"], Pn["good_day"], Pn["tot"] = sh, valid, good_day, np.where(valid, tot, np.nan)
    else:
        Pn = model_v.prepare()
    days = pd.DatetimeIndex(Pn["days"])
    px, vol, sh, tot = Pn["px"], Pn["vol"], Pn["sh"], Pn["tot"]
    codes = list(Pn["codes"])
    if not us:
        # 전날 종가·변동성은 공식 일봉 종가(ohlc_panel.load)로 — 시봉 마지막 칸은 잡음이 커서 쓰지 않음
        sys.path.insert(0, str(HERE.parents[2] / "quant"))
        import ohlc_panel
        c = ohlc_panel.load(log=lambda *a: None)["c"]
        c = c.loc[: days[-1]]
        r = c.pct_change(fill_method=None)
        r = r.where(r.abs() <= 0.30)
        sg = r.rolling(20, min_periods=15).std().shift(1)
        pc = c.shift(1)
        sig = sg.reindex(index=days, columns=codes).values
        prev = pc.reindex(index=days, columns=codes).values
    else:
        close = px[..., 6]
        prev = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
        ret = close / prev - 1
        ret = np.where(np.abs(ret) > 0.35, np.nan, ret)
        sig = pd.DataFrame(ret).rolling(20, min_periods=10).std().shift(1).values
    adv, cadv = model_v.rolling_nanmean(tot, 20)
    adv = np.where(cadv >= 10, adv, np.nan)
    prof, cprof = model_v.rolling_nanmean(sh, 40)
    prof = np.where(cprof >= 15, prof, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = prof / np.nansum(prof, axis=2, keepdims=True)
    dev = px / prev[..., None] - 1
    limit_bad = (np.abs(dev) > 0.30).any(axis=2)
    ok = (Pn["uni"] & Pn["valid"] & Pn["good_day"][:, None] & np.isfinite(sig) & (sig > 0)
          & np.isfinite(adv) & (adv > 0) & np.isfinite(prof).all(axis=2) & np.isfinite(prev)
          & (prev > 0) & ~limit_bad & (vol > 0).all(axis=2))
    di, ci = np.nonzero(ok)
    E = dict(
        d=days[di].values, di=di, code=np.array(Pn["codes"])[ci],
        P=px[di, ci], V=vol[di, ci], prev=prev[di, ci], sig=sig[di, ci], adv=adv[di, ci],
        prof=prof[di, ci],
    )
    E["Q"] = part * E["adv"]
    check = dict(
        종목일_전체=int((Pn["uni"] & Pn["valid"] & Pn["good_day"][:, None]).sum()),
        가격제한폭_넘는_종목일_제외=int((limit_bad & Pn["uni"] & Pn["valid"]).sum()),
        남은_종목일=int(ok.sum()), 날짜수=int(len(np.unique(di))),
        σ_중앙값=float(np.median(E["sig"])), 주문_구간거래량대비_중앙값_TWAP=float(np.median((E["Q"][:, None] / 6) / E["V"][:, :6])),
        주문_구간거래량대비_99분위_TWAP=float(np.quantile((E["Q"][:, None] / 6) / E["V"][:, :6], 0.99)),
    )
    return E, check


def split(E):
    d = pd.DatetimeIndex(E["d"])
    return dict(fit=d <= FIT_END, ins=(d > FIT_END) & (d <= VAL_END), oos=d > VAL_END)


def sub(E, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and v.shape[:1] == m.shape else v) for k, v in E.items()}


# ---------------- 시뮬레이터 ----------------
def exec_bucket(E, b, q_sh, S_before, eta, gam, idx=slice(None)):
    """구간 b 에서 q_sh 주를 팔 때 체결가 (충격 합 최대 50%)"""
    P, V, sig, adv = E["P"][idx, b], E["V"][idx, b], E["sig"][idx], E["adv"][idx]
    imp = eta * sig * np.sqrt(np.maximum(q_sh, 0) / V) + gam * sig * S_before / adv
    return P * (1 - np.minimum(imp, 0.5))


def run_schedule(E, frac, eta=0.5, gam=0.25):
    """frac: (n,7) 각 구간 판매 비중(합 1) → 평균 체결가"""
    Q = E["Q"]
    S = np.zeros(len(Q))
    rev = np.zeros(len(Q))
    for b in range(NB):
        q = frac[:, b] * Q
        rev += q * exec_bucket(E, b, q, S, eta, gam)
        S += q
    return rev / Q


def twap(n, k=6):
    f = np.zeros((n, NB))
    f[:, :k] = 1.0 / k
    if k == 7:
        f[:] = 1.0 / 7
    return f


# ---------------- Q-러닝 ----------------
class QL:
    """표 Q-러닝. 결정은 구간 0~5 시작 때, 구간 6(동시호가)은 남은 것 전부."""

    def __init__(self, actions="A0", feats=("inv",), reward="price", eta=0.5, gam=0.25,
                 epochs=30, alpha=0.1, batch=4096, seed=42, inv_bins=(0.2, 0.4, 0.6, 0.8), lr="const"):
        self.actions, self.feats, self.reward = actions, tuple(feats), reward
        self.eta, self.gam, self.epochs, self.alpha, self.batch = eta, gam, epochs, alpha, batch
        self.rng = np.random.default_rng(seed)
        self.inv_bins = np.array(inv_bins)
        self.A = {"A0": np.array([0, 0.1, 0.2, 0.4]), "A1": np.array([0, 0.5, 1.0, 1.5, 2.0]),
                  "A0넓게": np.array([0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8])}[actions]
        dims = [6]
        for f in self.feats:
            dims.append({"inv": len(inv_bins) + 1, "px": 3, "vol": 3, "sched": 3}[f])
        self.dims = dims
        self.Q = np.zeros(dims + [len(self.A)])
        self.N = np.zeros(self.Q.shape)
        self.lr = lr

    def greedy(self, s):
        """탐욕 행동. lr='count' 면 한 번도 안 해 본 행동은 고르지 않음(전부 처음이면 중간 행동)"""
        q = self.Q[s]
        if self.lr == "count":
            n = self.N[s]
            q = np.where(n > 0, q, -np.inf)
            a = q.argmax(1)
            none = ~np.isfinite(q).any(1)
            a[none] = len(self.A) // 2
            return a
        return q.argmax(1)

    def vmax(self, s):
        q = self.Q[s]
        if self.lr == "count":
            q = np.where(self.N[s] > 0, q, -np.inf)
            m = q.max(1)
            return np.where(np.isfinite(m), m, 0.0)
        return q.max(1)

    # 상태
    def state(self, E, idx, b, rem, S):
        out = [np.full(len(idx), b)]
        for f in self.feats:
            if f == "inv":
                out.append(np.digitize(rem, self.inv_bins))
            elif f == "px":
                if b == 0:
                    out.append(np.ones(len(idx), int))
                else:
                    z = np.log(E["P"][idx, b - 1] / E["prev"][idx]) / E["sig"][idx]
                    out.append(np.digitize(z, [-0.5, 0.5]))
            elif f == "vol":
                if b == 0:
                    out.append(np.ones(len(idx), int))
                else:
                    z = E["V"][idx, b - 1] / (E["adv"][idx] * E["prof"][idx, b - 1])
                    out.append(np.digitize(z, [0.7, 1.4]))
            elif f == "sched":   # VWAP 일정 대비 남은 수량: 앞섬/맞음/뒤짐
                want = E["prof"][idx, b:].sum(1)
                out.append(np.digitize(rem - want, [-0.05, 0.05]))
        return tuple(out)

    def qty(self, E, idx, b, rem, a):
        """행동 → 이번 구간 판매 비중(Q 대비)"""
        m = self.A[a]
        if self.actions.startswith("A0"):
            f = rem * m
        else:
            pace = E["prof"][idx, b] / E["prof"][idx, b:].sum(1)
            f = rem * np.minimum(1.0, m * pace)
        return np.minimum(f, rem)

    def step_reward(self, E, idx, b, f, S):
        q = f * E["Q"][idx]
        px = exec_bucket(E, b, q, S * E["Q"][idx], self.eta, self.gam, idx)
        if self.reward == "price":
            r = f * (px / E["prev"][idx] - 1) * 1e4
        else:   # 충격만: 체결가 ÷ 그 구간 가격
            r = f * (px / E["P"][idx, b] - 1) * 1e4
        return r, px

    def _update(self, s, a, tgt):
        key = s + (a,)
        cur = self.Q[key]
        err = tgt - cur
        flat = np.ravel_multi_index(key, self.Q.shape)
        sm = np.bincount(flat, weights=err, minlength=self.Q.size)
        ct = np.bincount(flat, minlength=self.Q.size)
        if self.lr == "count":   # 표본 평균(방문 횟수로 나눈 학습률) — 잡음 큰 보상에서 수렴
            Nf = self.N.reshape(-1)
            Nf += ct
            self.Q += (np.where(ct > 0, sm / np.maximum(Nf, 1), 0)).reshape(self.Q.shape)
        else:
            upd = np.where(ct > 0, sm / np.maximum(ct, 1), 0)
            self.Q += (self.alpha * upd).reshape(self.Q.shape)

    def _episode_learn(self, E, idx, eps):
        """학습용: 구간 5 의 목표는 r5 + r6(강제 매도) 로 처리"""
        n = len(idx)
        rem = np.ones(n)
        S = np.zeros(n)
        hist = []
        for b in range(6):
            s = self.state(E, idx, b, rem, S)
            a = self.greedy(s)
            rnd = self.rng.random(n) < eps
            a = np.where(rnd, self.rng.integers(0, len(self.A), n), a)
            f = self.qty(E, idx, b, rem, a)
            r, _ = self.step_reward(E, idx, b, f, S)
            hist.append((s, a, r))
            rem = rem - f
            S = S + f
        r6, _ = self.step_reward(E, idx, 6, rem, S)
        # 뒤에서부터가 아니라 표준 Q-러닝 순서(앞에서부터)로 갱신하되 다음 상태 값은 현재 표에서 읽음
        for b in range(6):
            s, a, r = hist[b]
            if b < 5:
                tgt = r + self.vmax(hist[b + 1][0])
            else:
                tgt = r + r6
            self._update(s, a, tgt)

    def fit(self, E):
        n = len(E["Q"])
        for ep in range(self.epochs):
            eps = max(0.05, 1.0 - ep / (0.6 * self.epochs))
            order = self.rng.permutation(n)
            for i in range(0, n, self.batch):
                self._episode_learn(E, order[i:i + self.batch], eps)
        return self

    def schedule(self, E):
        """탐욕 정책으로 판 비중 (n,7)"""
        n = len(E["Q"])
        idx = np.arange(n)
        rem = np.ones(n)
        S = np.zeros(n)
        F = np.zeros((n, NB))
        for b in range(6):
            s = self.state(E, idx, b, rem, S)
            a = self.greedy(s)
            f = self.qty(E, idx, b, rem, a)
            F[:, b] = f
            rem = rem - f
            S = S + f
        F[:, 6] = rem
        return F


def random_schedule(E, seed=7):
    """무작위 대조: 구간마다 남은 양의 0·10·20·40% 무작위"""
    rng = np.random.default_rng(seed)
    n = len(E["Q"])
    rem = np.ones(n)
    F = np.zeros((n, NB))
    A = np.array([0, 0.1, 0.2, 0.4])
    for b in range(6):
        f = rem * A[rng.integers(0, 4, n)]
        F[:, b] = f
        rem = rem - f
    F[:, 6] = rem
    return F


# ---------------- 평가 ----------------
def nw_t(x, lag=5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    m = x.mean()
    e = x - m
    v = e @ e / n
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1)
        v += 2 * w * (e[L:] @ e[:-L]) / n
    return m / np.sqrt(v / n)


def compare(E, avg, avg_base):
    """종목일 Δbp → 날짜 평균 → 평균·t·이긴 날 비율"""
    dlt = (avg / avg_base - 1) * 1e4
    s = pd.Series(dlt, index=pd.DatetimeIndex(E["d"])).groupby(level=0).mean()
    return dict(평균bp=float(s.mean()), t=float(nw_t(s.values)), 이긴날=float((s > 0).mean()),
                종목일평균bp=float(np.mean(dlt)), 날수=int(len(s))), s


def shortfall(E, avg):
    """전날 종가 대비 실행 손실(bp, + 가 손해)"""
    return float(np.mean((1 - avg / E["prev"]) * 1e4))
