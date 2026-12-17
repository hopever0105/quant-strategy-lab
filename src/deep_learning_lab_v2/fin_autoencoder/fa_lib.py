# -*- coding: utf-8 -*-
"""1-18 재무 오토인코더 페어 트레이딩 — 공통 코드 (실매매 없음, KRX 요청 없음)

출발점: deep_learning_lab/code/04_autoencoder_pairs.py [추가 전략 4-2] 재무 특성 비교.
  4-2 는 kor_value_daily(2022-11~) 재무라 비교 기간이 8개뿐이었다 → DART 연간 재무(dart_fs, 2013~2025 사업연도)로
  2015-01 ~ 2026-07 반기 시작 약 23개 기간으로 늘린다.
가격: oneil_canslim/cs_lib.ctx('KR') (quant/ohlc_panel.load() 기반, 상장폐지 포함, 수정주가 보정 4,088건).
유니버스: 기간 시작 직전 월말 시총 상위 500(ctx uni) 중 직전 252거래일 평균 거래대금 상위 100, 형성 기간 자료 98% 이상.
재무: dart_fs 연간, 사업연도 다음 해 4월 1일부터 사용(ackman_13f/ack_lib.kr_fin 과 같은 규칙), 2년 넘게 묵은 값 제외.
  시총은 신호일(기간 시작 전 거래일) 이전 마지막 월말 시총(ctx size).
짝 매매: 4-2 와 같음 — 형성 기간 로그가격 회귀 잔차 z, |z|>진입이면 진입, 0 지나면 수렴 청산, |z|≥손절이면 손절(그 기간 재진입 금지),
  신호는 그날 종가, 수익은 다음 날부터. 짝 10자리 같은 비중(못 채운 자리는 현금 0). 비용 = |포지션 변화| × 한쪽 비용.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
OUT = HERE / "results"
CHART = HERE / "charts"
WORK = HERE / "work"
for _d in (OUT, CHART, WORK):
    _d.mkdir(exist_ok=True)
sys.path.insert(0, str(STRAT / "oneil_canslim"))

QUEUE = STRAT.parent / "자동실행_대기열.md"

try:
    from statsmodels.tsa.stattools import coint as _coint
except ImportError:  # pragma: no cover
    _coint = None


def p(s):
    print(s, flush=True)


def touch_queue(stage):
    """A표 1-18 상태 칸을 '실행중 <지금> (stage)' 로"""
    t = QUEUE.read_text(encoding="utf-8").splitlines()
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    for i, line in enumerate(t):
        if line.startswith("| 1-18 |"):
            parts = line.split("|")
            parts[-2] = f" 실행중 {now} ({stage}) "
            t[i] = "|".join(parts)
    QUEUE.write_text("\n".join(t) + "\n", encoding="utf-8")


def log(msg):
    with open(HERE / "진행기록.md", "a", encoding="utf-8") as f:
        f.write(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {msg}\n")


# ---------------------------------------------------------------- 데이터
def load():
    fn = WORK / "data.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    import cs_lib as L
    import cs_data as F
    c = L.ctx("KR")
    con = F._con()
    A = pd.read_sql("SELECT 종목코드, 계정, 기준일, 값 FROM dart_fs WHERE 계정 IN "
                    "('sales','op','ni','cfo','capex','equity','liab','assets')", con)
    A["기준일"] = pd.to_datetime(A["기준일"])
    A["fy"] = A["기준일"].dt.year
    fin = A.pivot_table(index=["종목코드", "fy"], columns="계정", values="값", aggfunc="first").reset_index()
    fin = fin.rename(columns={"종목코드": "code"})
    fin["code"] = fin["code"].astype(str)
    fin["avail"] = pd.to_datetime((fin["fy"] + 1).astype(str) + "-04-01")
    sec = pd.read_sql("SELECT CMP_CD, SEC_NM_KOR, 기준일 FROM kor_sector", con).sort_values("기준일") \
        .drop_duplicates("CMP_CD", keep="last").set_index("CMP_CD")["SEC_NM_KOR"].to_dict()
    nm = pd.read_sql("SELECT DISTINCT CMP_CD, CMP_KOR FROM kor_sector", con).drop_duplicates("CMP_CD") \
        .set_index("CMP_CD")["CMP_KOR"].to_dict()
    d = dict(c=c, fin=fin, sec=sec, nm=nm)
    pd.to_pickle(d, fn)
    return d


def starts(D, y0=2015, y1=2026):
    idx = D["c"]["r"].index
    out = []
    for y in range(y0, y1 + 1):
        for m in (1, 7):
            k = idx.searchsorted(pd.Timestamp(f"{y}-{m:02d}-01"))
            if k < len(idx) and len(idx) - k >= 20:
                out.append(idx[k])
    return out


FIN_VAL = ["logmcap", "ep", "bp", "sp"]                 # 4-2 와 같은 뜻(시총·PER·PBR·PSR → 이익/시총 등 역수, 순위라 방향만 다름)
FIN_QUAL = ["roe", "opm", "de", "cfoa"]                 # 보완 2: 질(수익성·부채·현금흐름)


def fin_snap(D, s_prev, codes, cols):
    c, fin = D["c"], D["fin"]
    f = fin[(fin["avail"] <= s_prev) & fin["code"].isin(set(codes))].sort_values("fy").groupby("code").tail(1).set_index("code")
    f = f[f["fy"] >= s_prev.year - 2]
    size = c["size"]
    mc = size.loc[size.index[size.index <= s_prev][-1]].reindex(codes).astype(float)
    g = pd.DataFrame(index=pd.Index(codes, name="code"))
    g["logmcap"] = np.log(mc.where(mc > 0))
    won = 1e8   # dart_fs 단위 억 원
    g["ep"] = f["ni"].reindex(codes) * won / mc
    g["bp"] = f["equity"].reindex(codes) * won / mc
    g["sp"] = f["sales"].reindex(codes) * won / mc
    eq = f["equity"].reindex(codes).where(f["equity"].reindex(codes) > 0)
    sa = f["sales"].reindex(codes).where(f["sales"].reindex(codes) > 0)
    g["roe"] = f["ni"].reindex(codes) / eq
    g["opm"] = f["op"].reindex(codes) / sa
    g["de"] = f["liab"].reindex(codes) / eq
    g["cfoa"] = f["cfo"].reindex(codes) / f["assets"].reindex(codes).where(f["assets"].reindex(codes) > 0)
    g["has_fin"] = f["ni"].reindex(codes).notna()
    return g[cols + ["has_fin"]]


def fin_matrix(g, cols, ncol_ret, weight):
    fin = g[cols].astype(float).rank(pct=True) - 0.5
    fin = fin.fillna(0.0)
    return fin.values / (fin.values.std(0) + 1e-9) * np.sqrt(ncol_ret / len(cols)) * weight


# ---------------------------------------------------------------- 잠재공간·거리
def ae_latent(x, seed, latent=6, epochs=300, batch=16):
    """4-2 와 같은 구조: 입력 → 32(tanh) → 6(tanh) → 32(tanh) → 입력, Adam 1e-3, MSE (torch 로 옮김)"""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    X = torch.tensor(x, dtype=torch.float32)
    enc = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, latent), nn.Tanh())
    dec = nn.Sequential(nn.Linear(latent, 32), nn.Tanh(), nn.Linear(32, x.shape[1]))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            b = X[perm[i:i + batch]]
            opt.zero_grad()
            loss = ((dec(enc(b)) - b) ** 2).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return enc(X).numpy()


def euclid(z):
    z = (z - z.mean(0)) / (z.std(0) + 1e-9)
    sq = (z ** 2).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * z @ z.T, 0))


def rank_avg(dists):
    """여러 시드 거리 → 짝 거리 순위 평균(시드마다 척도가 달라서 순위로 합침)"""
    n = dists[0].shape[0]
    iu = np.triu_indices(n, 1)
    acc = np.zeros(len(iu[0]))
    for d in dists:
        acc += pd.Series(d[iu]).rank().values
    out = np.zeros((n, n))
    out[iu] = acc / len(dists)
    return out + out.T


# ---------------------------------------------------------------- 짝 고르기·매매
class Period:
    def __init__(self, D, s, F=252, trade=126, top=100, mkt_remove=False):
        c = D["c"]
        R = c["r"]
        days = R.index
        sp = days.get_loc(s)
        self.s, self.s_prev = s, days[sp - 1]
        self.form = days[sp - F: sp]
        self.trade = days[sp: sp + trade]
        me = [t for t in c["uni"] if t <= self.s_prev][-1]
        u = [x for x in c["uni"][me] if x in R.columns]
        amt = c["amt"].loc[days[sp - 252: sp], u].mean()
        u = amt.nlargest(top).index.tolist()
        fr = R.loc[self.form, u].astype(float)
        u = [x for x in u if fr[x].notna().mean() > 0.98]
        fr = R.loc[self.form, u].astype(float).fillna(0.0)
        u = [x for x in u if fr[x].std() > 0]
        self.codes = u
        fr = fr[u]
        self.fr = fr
        if mkt_remove:
            fr = fr.sub(fr.mean(1), axis=0)
        self.x = ((fr - fr.mean()) / fr.std()).T.values
        lp = np.log(c["cf"][u].astype(float))
        self.logp_form = lp.loc[self.form]
        self.logp_trade = lp.loc[self.trade]
        self.r_trade = R.loc[self.trade, u].astype(float)
        self.sec = [D["sec"].get(x) for x in u]
        self._p = {}
        self._arr = {}

    def coint_p(self, a, b):
        key = (a, b)
        if key not in self._p:
            la, lb = self.logp_form[a], self.logp_form[b]
            ok = la.notna() & lb.notna()
            if ok.sum() < 60 or _coint is None:
                self._p[key] = 1.0
            else:
                try:
                    self._p[key] = float(_coint(la[ok].values, lb[ok].values)[1])
                except Exception:
                    self._p[key] = 1.0
        return self._p[key]

    def pick(self, dist, rule, n=10, ntry=60, pmax=0.05):
        codes = self.codes
        iu = np.triu_indices(len(codes), 1)
        order = np.argsort(dist[iu], kind="stable")
        used, pairs, tried = set(), [], 0
        for o in order:
            a, b = iu[0][o], iu[1][o]
            if a in used or b in used:
                continue
            if "업종" in rule:
                if self.sec[a] is None or self.sec[a] != self.sec[b]:
                    continue
            pv = np.nan
            if "공적분" in rule:
                if tried >= ntry:
                    break
                tried += 1
                pv = self.coint_p(codes[a], codes[b])
                if not (pv < pmax):
                    continue
            pairs.append((codes[a], codes[b], pv))
            used.update([a, b])
            if len(pairs) == n:
                break
        return pairs

    def arrays(self, a, b):
        if (a, b) not in self._arr:
            la_f, lb_f = self.logp_form[a], self.logp_form[b]
            ok = la_f.notna() & lb_f.notna()
            beta, alpha = np.polyfit(lb_f[ok].values, la_f[ok].values, 1)
            resid = la_f - (alpha + beta * lb_f)
            mu, sd = resid.mean(), resid.std()
            z = ((self.logp_trade[a] - (alpha + beta * self.logp_trade[b])) - mu) / sd
            ra = self.r_trade[a].fillna(0.0).values
            rb = self.r_trade[b].fillna(0.0).values
            self._arr[(a, b)] = (z.ffill().fillna(0.0).values, ra, rb)
        return self._arr[(a, b)]


def sim(zv, ra, rb, entry=2.0, stop=4.0, cost=0.002):
    """4-2 d2_sim 과 같은 규칙. 반환: 일별 순수익, 매매 목록"""
    stop = np.inf if stop is None else stop
    pos = np.zeros(len(zv))
    cur, blocked, e_i = 0, False, None
    trades = []
    for i in range(len(zv) - 1):
        if cur == 0 and not blocked:
            if entry < zv[i] < stop:
                cur, e_i = -1, i
            elif -stop < zv[i] < -entry:
                cur, e_i = 1, i
        elif cur != 0:
            reason = None
            if (cur == -1 and zv[i] <= 0) or (cur == 1 and zv[i] >= 0):
                reason = "수렴"
            elif abs(zv[i]) >= stop:
                reason, blocked = "손절", True
            if reason:
                trades.append([e_i, i, reason])
                cur = 0
        pos[i] = cur
    if cur != 0:
        trades.append([e_i, len(zv) - 1, "기간끝"])
    held = np.concatenate([[0.0], pos[:-1]])
    gross = held * 0.5 * (ra - rb)
    cst = np.abs(np.diff(np.concatenate([[0.0], pos]))) * cost
    cst = np.concatenate([[0.0], cst[:-1]])
    net = gross - cst
    out = []
    for i0, i1, reason in trades:
        seg = net[i0 + 1: i1 + 2]
        out.append({"사유": reason, "보유일": i1 - i0, "수익": float(np.prod(1 + seg) - 1) if len(seg) else 0.0})
    return net, out


def book(P, pairs, entry=2.0, stop=4.0, cost=0.002, n=10):
    nets, tr = [], []
    for a, b, _ in pairs:
        net, t = sim(*P.arrays(a, b), entry, stop, cost)
        nets.append(net)
        tr.extend(t)
    tot = np.sum(nets, axis=0) / n if nets else np.zeros(len(P.trade))
    return pd.Series(tot, index=P.trade), tr


# ---------------------------------------------------------------- 성과
def cat(lst):
    r = pd.concat(lst).sort_index()
    return r[~r.index.duplicated(keep="first")]


def stats(r, trades=None, per=None, bench=None):
    r = r.dropna()
    n = len(r)
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / n) - 1 if n else np.nan
    vol = r.std() * np.sqrt(252)
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    o = {"CAGR": cagr, "변동성": vol, "샤프": sh, "MDD": mdd, "누적수익": eq.iloc[-1] - 1}
    if per is not None and len(per):
        pv = np.array(per)
        o["기간수"] = len(pv)
        o["플러스 기간"] = float((pv > 0).mean())
        o["기간 평균"] = float(pv.mean())
        o["기간 t"] = float(pv.mean() / (pv.std(ddof=1) / np.sqrt(len(pv)))) if pv.std(ddof=1) > 0 else np.nan
    if trades is not None:
        t = pd.DataFrame(trades)
        o["매매 수"] = len(t)
        o["승률"] = (t["수익"] > 0).mean() if len(t) else np.nan
        o["1회 평균"] = t["수익"].mean() if len(t) else np.nan
        o["손절 비율"] = (t["사유"] == "손절").mean() if len(t) else np.nan
    if bench is not None:
        import statsmodels.api as sm
        b = bench.reindex(r.index).fillna(0.0)
        m = sm.OLS(r.values, sm.add_constant(b.values)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        o["알파(연)"] = m.params[0] * 252
        o["알파 t"] = m.tvalues[0]
        o["시장 베타"] = m.params[1]
    return o


def md(df, pct=(), digits=2):
    d = df.copy()
    for col in d.columns:
        if col in pct:
            d[col] = d[col].map(lambda v: "-" if pd.isna(v) else f"{v * 100:.{digits}f}%")
        elif pd.api.types.is_numeric_dtype(d[col]):
            d[col] = d[col].map(lambda v: "-" if pd.isna(v) else f"{v:.{digits}f}")
    cols = [d.index.name or ""] + list(d.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for i, row in d.iterrows():
        lines.append("| " + " | ".join([str(i)] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines)


PCT = ("CAGR", "변동성", "MDD", "누적수익", "플러스 기간", "기간 평균", "승률", "1회 평균", "손절 비율", "알파(연)")


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def run_grid(D, cfg, label_fn=None, verbose=True):
    """cfg: dict(F, mkt_remove, seeds, fin_sets{name:cols}, fin_w[list], methods[list], rules[list],
                  entries, stops, cost, ntry, random_n, y0)
    반환: res{key: [Series]}, per{key:[기간수익]}, trs{key:[trades]}, pairs_log, fin_cov"""
    from sklearn.decomposition import PCA
    res, per, trs, plog, cov = {}, {}, {}, [], []
    t0 = time.time()
    for s in starts(D, cfg.get("y0", 2015)):
        P = Period(D, s, F=cfg.get("F", 252), mkt_remove=cfg.get("mkt_remove", False))
        x = P.x
        dists = {}
        need_ae = any(m.startswith("AE") for m in cfg["methods"])
        if need_ae:
            dists["AE(수익률)"] = rank_avg([euclid(ae_latent(x, sd)) for sd in cfg["seeds"]]) if len(cfg["seeds"]) > 1 \
                else euclid(ae_latent(x, cfg["seeds"][0]))
        if "PCA(수익률)" in cfg["methods"]:
            dists["PCA(수익률)"] = euclid(PCA(n_components=6, random_state=0).fit_transform(x))
        if "상관계수" in cfg["methods"]:
            dists["상관계수"] = 1 - np.corrcoef(x)
        for fname, cols in cfg.get("fin_sets", {}).items():
            g = fin_snap(D, P.s_prev, P.codes, cols)
            cov.append({"기간시작": s.date(), "재무묶음": fname, "종목수": len(P.codes), "재무있음": int(g["has_fin"].sum())})
            for w in cfg.get("fin_w", [0.5]):
                fz = fin_matrix(g, cols, x.shape[1], w)
                xf = np.hstack([x, fz])
                tag = f"{fname}·w{w}"
                if f"AE(수익률+재무)" in cfg["methods"]:
                    dists[f"AE(수익률+{tag})"] = rank_avg([euclid(ae_latent(xf, sd)) for sd in cfg["seeds"]]) if len(cfg["seeds"]) > 1 \
                        else euclid(ae_latent(xf, cfg["seeds"][0]))
                if "PCA(수익률+재무)" in cfg["methods"]:
                    dists[f"PCA(수익률+{tag})"] = euclid(PCA(n_components=6, random_state=0).fit_transform(xf))
            if "재무만" in cfg["methods"]:
                fz = fin_matrix(g, cols, len(cols), 1.0)
                dists[f"재무만({fname})"] = euclid(fz)
        if cfg.get("random_n", 0):
            rng = np.random.default_rng(int(s.strftime("%Y%m%d")))
            for k in range(cfg["random_n"]):
                rd = rng.random((len(P.codes), len(P.codes)))
                dists[f"무작위#{k}"] = np.triu(rd, 1) + np.triu(rd, 1).T
        for meth, dist in dists.items():
            for rule in cfg["rules"]:
                pairs = P.pick(dist, rule, ntry=cfg.get("ntry", 60))
                for entry in cfg.get("entries", [2.0]):
                    for stop in cfg.get("stops", [4.0]):
                        for cost in cfg.get("costs", [0.002]):
                            key = (meth, rule, entry, stop, cost)
                            ser, tr = book(P, pairs, entry, stop, cost)
                            res.setdefault(key, []).append(ser)
                            per.setdefault(key, []).append(float(np.prod(1 + ser.values) - 1))
                            trs.setdefault(key, []).extend(tr)
                if not meth.startswith("무작위"):
                    for a, b, pv in pairs:
                        plog.append({"기간시작": s.date(), "방법": meth, "규칙": rule, "A": f"{D['nm'].get(a, '')}({a})",
                                     "B": f"{D['nm'].get(b, '')}({b})", "같은업종": D["sec"].get(a) == D["sec"].get(b),
                                     "공적분p": pv, "형성상관": float(np.corrcoef(P.fr[a], P.fr[b])[0, 1])})
        if verbose:
            p(f"  {s.date()} 완료 (거리 {len(dists)}종, {time.time() - t0:.0f}초)")
    return res, per, trs, pd.DataFrame(plog), pd.DataFrame(cov)


def table(D, res, per, trs, keys=None, bench=True):
    b = D["c"]["bench"] if bench else None
    rows = {}
    for k in (keys or res):
        r = cat(res[k])
        rows[" · ".join(str(v) for v in k)] = stats(r, trs.get(k), per.get(k), b)
    t = pd.DataFrame(rows).T
    t.index.name = "방법 · 규칙 · 진입 · 손절 · 비용"
    return t
