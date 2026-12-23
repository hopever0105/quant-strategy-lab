# -*- coding: utf-8 -*-
"""python run.py <전략 폴더> tests KR|US → rounds → final KR|US → doc"""
import sys, importlib.util as iu
from lab import *
F = STRAT / sys.argv[1]; STEP = sys.argv[2]; RES, CH, W = (F / k for k in ("results", "charts", "work"))
for d in (RES, CH, W): d.mkdir(parents=True, exist_ok=True)
sp = iu.spec_from_file_location("sig", F / "sig.py"); sig = iu.module_from_spec(sp); sp.loader.exec_module(sig)
FREQ, PRIM, PAR = sig.FREQ, sig.PRIMARY, getattr(sig, "PARAMS", {}); BASE = dict(freq=FREQ, **getattr(sig, "BASE", {}))
w = lambda x: json.dumps(x, ensure_ascii=False)


def tests(nm):
    m = load(nm); X = refs(m); S = {}; r1, r2 = [], []; base = None
    for lab, par in {"": {}, **PAR}.items():
        sc = sig.scores(m, **par); ev = sig.events(m, **par) if hasattr(sig, "events") else {}
        for k, x in sc.items():
            s = at(m, x); S[k + lab and k + ("|" + lab if lab else "")] = s
            if not lab:
                for f in ("M", "W"):
                    for t, q in xs(m, X, s, f).items(): r1.append(dict(시장=nm, 신호=k, 주기=f, 시험=t, **q))
                r2.append(dict(시장=nm, 신호=k, **corr(m, X, s)))
        for k, e in ev.items():
            t, h = held(m, e); S[k + ("|" + lab if lab else "")] = h
            r1.append(dict(시장=nm, 신호=k + (f" ({lab})" if lab else ""), 주기="거래", 시험="규칙", **ev_stat(m, t)))
    pd.to_pickle(S, W / f"S_{nm}.pkl"); pd.DataFrame(r1).to_csv(RES / f"1_tests_{nm}.csv", index=False, encoding="utf-8-sig"); pd.DataFrame(r2).to_csv(RES / f"1_corr_{nm}.csv", index=False, encoding="utf-8-sig")
    D = pd.DataFrame(r1); A = D[D["주기"] != "거래"]; print(nm)
    if len(A): print(A.assign(v=(A["전체"] * np.where(A["시험"] == "순위상관", 1, 100)).round(3).astype(str) + "(" + A["전체t"].round(1).astype(str) + ") 검" + A["검증t"].round(1).astype(str)).pivot(index=["신호", "주기"], columns="시험", values="v").to_string())
    B = D[D["주기"] == "거래"]
    if len(B): print(B[[c for c in ("신호", "거래", "보유일", "비용뒤평균", "중앙값", "승률", "전체", "전체t", "학습t", "검증", "검증t") if c in B]].round(4).to_string())
    if r2: print(pd.DataFrame(r2).round(2).to_string())


def get(S, c):
    """설정 c 의 신호 행렬(부호·주변값 반영)"""
    k = c["sig"]; neg = k.startswith("⊖"); k = k.lstrip("⊖"); x = S[k + ("|" + c["par"] if c.get("par") else "")]; return 1 - x if neg else x


def rounds():
    D = {n: (load(n), None, pd.read_pickle(W / f"S_{n}.pkl")) for n in MK}; D = {n: (m, refs(m), S) for n, (m, _, S) in D.items()}; seg = SEG["학습"]; out, SR = [], []
    def ev(n, nm, c, cur, ref=""):
        s = {k: stat(m, port(m, weights(m, X, get(S, c), c), c["freq"], step=c.get("step", 1)), None, seg) for k, (m, X, S) in D.items()}; a = np.nan_to_num((s["KR"]["샤프"] + s["US"]["샤프"]) / 2, nan=-9.); SR.append(a)
        out.append(dict(회차=n, 바꾼것=nm, 한국=s["KR"]["샤프"], 미국=s["US"]["샤프"], 평균=a, 개선=0 if cur is None else a - cur, 판정=ref, 한국연=s["KR"]["연수익"], 미국연=s["US"]["연수익"], 한국회전=s["KR"]["회전율"], 미국회전=s["US"]["회전율"], 한국종목=s["KR"]["종목수"], 미국종목=s["US"]["종목수"])); return a
    S = D["KR"][2]; names = [k for k in S if "|" not in k]; c = dict(BASE, sig=PRIM); cur = ev("기본", PRIM, c, None, "기준")
    R1 = {}
    for k in names:
        for z in ([k] if S[k].dtype == bool else [k, "⊖" + k]):
            if z != PRIM: R1[("반대로: " + k) if z != k else k] = dict(sig=z)
    oth = "W" if FREQ == "M" else "M"
    R2 = {**{"주변값 " + p: dict(par=p) for p in PAR}, {"M": "매달 교체", "W": "매주 교체"}[oth]: dict(freq=oth), "상위 10%": dict(q=.1), "상위 30%": dict(q=.3), "버퍼(상위 40% 안이면 유지)": dict(buf=2)}
    R3 = {"60일 변동성 상위 20% 제외": dict(novol=1), "회전율 상위 20% 제외": dict(noliq=1), "200일선 위 종목만": dict(up=1), "지수 100일선 아래면 현금": dict(reg=100), "변동성 역수 비중": dict(iv=1)}
    for i, ro in enumerate((R1, R2, R3), 1):
        left = dict(ro)
        while left:
            if i == 2 and S[c["sig"].lstrip("⊖")].dtype == bool: left = {a: b for a, b in left.items() if not {"q", "buf"} & set(b)}
            left = {a: b for a, b in left.items() if not ("par" in b and (c["sig"].lstrip("⊖") + "|" + b["par"] not in S or np.array_equal(S[c["sig"].lstrip("⊖")], S[c["sig"].lstrip("⊖") + "|" + b["par"]], equal_nan=S[c["sig"].lstrip("⊖")].dtype != bool)))}
            if not left: break
            v = {k: ev(f"보완 {i}", k, {**c, **b}, cur) for k, b in left.items()}; k = max(v, key=v.get); n = len(v)
            for o in out[-n:]: o["판정"] = "되돌림" if v[o["바꾼것"]] < cur + .05 else "후보"
            if v[k] < cur + .05: break
            for o in out[-n:]:
                if o["바꾼것"] == k: o["판정"] = "채택"
            b = left.pop(k); c = {**c, **b}; cur = v[k]; left = {a: q for a, q in left.items() if not set(q) & set(b)}
            if i == 1: break
    O = pd.DataFrame(out); O.to_csv(RES / "2_rounds.csv", index=False, encoding="utf-8-sig"); json.dump(dict(cfg=c, trials=len(SR), sr=[s for s in SR if s > -5]), open(RES / "cfg.json", "w", encoding="utf-8"), ensure_ascii=False); print(O.drop(columns=["한국종목", "미국종목"]).round(3).to_string()); print(w(c), len(SR))


def final(nm):
    J = json.load(open(RES / "cfg.json", encoding="utf-8")); c = J["cfg"]; m = load(nm); X = refs(m); S = pd.read_pickle(W / f"S_{nm}.pkl"); s = get(S, c); out = []; P = lambda W_, c=c, **k: port(m, W_, c["freq"], step=c.get("step", 1), **k)
    base = c["sig"].lstrip("⊖"); A0 = weights(m, X, s, c) > 0; u0 = pool(m, X, c); q_ = np.isin(m["D"], m[c["freq"]])
    # 견줄 기존 순위: 고른 종목의 평균 순위가 같은 거름망 전체 평균에서 가장 멀리 떨어진 것(한국·미국 합쳐 하나로)
    def dev(m, X, A0, u0, q_): v = (A0.any(1) & q_)[:, None]; return {k: float(np.nanmean(X[k][A0 & v]) - np.nanmean(X[k][u0 & v])) for k in REFN if k != "size" and k not in getattr(sig, "SELF", ())}
    q = dev(m, X, A0, u0, q_); o_ = [k for k in MK if k != nm][0]; m2 = load(o_); X2 = refs(m2); s2 = get(pd.read_pickle(W / f"S_{o_}.pkl"), c); q2 = dev(m2, X2, weights(m2, X2, s2, c) > 0, pool(m2, X2, c), np.isin(m2["D"], m2[c["freq"]])); q = {k: (q[k] + q2[k]) / 2 for k in q}; del m2, X2, s2
    ref = max(q, key=lambda k: abs(q[k])); rs = X[ref] if q[ref] > 0 else 1 - X[ref]
    def trio(c, s=s, **k):
        """최종 / 신호 뺀 대조(같은 거름망 전 종목) / 같은 수를 기존 순위로"""
        a = weights(m, X, s, c); u = pool(m, X, c); n = (a > 0).sum(1); r_ = np.zeros(u.shape, bool)
        for i in np.flatnonzero(n): o = np.argsort(-np.where(u[i], np.nan_to_num(rs[i], nan=-1), -9), kind="stable")[:n[i]]; r_[i, o] = True
        return [P(x, c, **k) for x in (a, weights(m, X, s, c, sel=u), weights(m, X, s, c, sel=r_))], a, u
    (f, g, h), A, u = trio(c); B = port(m, (lambda v: v / np.maximum(v.sum(1, keepdims=True), 1))(pool(m, X, {}).astype(float)), "M"); b0 = dict(BASE, sig=PRIM)
    def add(n, p, *cs):
        for k, sgm in SEG.items():
            o = dict(시장=nm, 설정=n, 구간=k, **stat(m, p, B, sgm))
            for l, q_ in zip(("신호뺀대조", "기존순위"), cs): x = (monthly(p["r"]) - monthly(q_["r"])).loc[sgm[0]:sgm[1]].dropna(); v = nw(x.values); o[l + "대비"] = x.mean() * 12; o[l + "t"] = v.tvalues[0]
            out.append(o)
    add("최종", f, g, h); add("신호 뺀 대조", g); add("기존 순위로 같은 수", h); add("기본", P(weights(m, X, get(S, b0), b0), b0)); add("유니버스 동일가중", B)
    fr = "M" if c["freq"] == "W" else "W"; V = {"비용 2배": (c, dict(cost=m["cost"] * 2)), {"M": "매달 교체", "W": "매주 교체"}[fr]: ({**c, "freq": fr}, {}), "국면 " + ("없음" if c.get("reg") else "100일선"): ({**c, "reg": None if c.get("reg") else 100}, {}), "변동성 거름 " + ("뺌" if c.get("novol") else "넣음"): ({**c, "novol": None if c.get("novol") else 1}, {})}
    if s.dtype != bool: V.update({"상위 10%": ({**c, "q": .1}, {}), "상위 30%": ({**c, "q": .3}, {})})
    for p in [None] + list(PAR):
        if p != c.get("par") and base + ("|" + p if p else "") in S and not np.array_equal(S[base + ("|" + p if p else "")], S[base + ("|" + c["par"] if c.get("par") else "")], equal_nan=s.dtype != bool): V["주변값 " + (p or "처음 값")] = ({**c, "par": p}, {})
    for k, (d, kw) in V.items(): t = trio(d, get(S, d), **kw)[0]; add("강건: " + k, *t)
    lag = np.zeros_like(A); q_ = m[c["freq"]]; lag[[m["pos"][i] for i in q_[1:]]] = A[[m["pos"][i] for i in q_[:-1]]]; add("강건: 신호 한 주기 늦춤", P(lag), g, h)
    sm = {}; idx = f["r"].index; rf = m["rf"].reindex(idx); y = lambda r: (1 + r).groupby(r.index.year).prod() - 1
    for k, sgm in SEG.items():
        sm["깎은샤프_" + k] = deflated_sharpe((f["r"] - rf).loc[sgm[0]:sgm[1]], J["sr"], J["trials"])[::-1]; sm["대조대비깎은_" + k] = deflated_sharpe((f["r"] - g["r"]).loc[sgm[0]:sgm[1]], J["sr"], J["trials"])[::-1]
        M_ = {a: (monthly(b["r"].reindex(idx)) - monthly(rf)).loc[sgm[0]:sgm[1]] for a, b in dict(f=f, g=g, h=h, i=dict(r=m["bench"])).items()}; v = nw(M_["f"].values, np.column_stack([M_["i"], M_["g"], M_["h"]])); sm["스패닝_" + k] = [v.params[0] * 12, v.tvalues[0], v.rsquared]
    x = (monthly(f["r"]) - monthly(g["r"])).sort_values(); sm["상위5%달뺀_대조대비"] = x.iloc[:-max(1, int(len(x) * .05))].mean() * 12; sm["ref"] = REFN[ref] + ("" if q[ref] > 0 else "(낮은 쪽)"); sm["ref_corr"] = q[ref]; sm["mean_rank"] = {REFN[k]: float(np.nanmean(X[k][A > 0])) for k in REFN}
    v = f["r"].sort_values(); sm["하위5"] = {str(k.date()): round(a * 100, 1) for k, a in v.head().items()}; sm["상위5"] = {str(k.date()): round(a * 100, 1) for k, a in v.tail()[::-1].items()}; sm["변동성배수"] = v.std() / m["bench"].reindex(idx).std()
    e = m["bench"].reindex(idx); sm["국면위_대조대비"], sm["국면아래_대조대비"] = [float((f["r"] - g["r"])[z].mean() * 252) for z in (lambda k: (k, ~k))(((1 + m["bench"]).cumprod() > (1 + m["bench"]).cumprod().rolling(200).mean()).shift(1, fill_value=False).reindex(idx))]
    Y = pd.DataFrame({"최종": y(f["r"]), "신호 뺀 대조": y(g["r"]), "기존 순위": y(h["r"]), "동일가중": y(B["r"].reindex(idx)), "지수": y(e)}); Y.to_csv(RES / f"3_yearly_{nm}.csv", encoding="utf-8-sig")
    # 무작위: 같은 거름망에서 같은 수를 뽑아 60번(회전율이 달라 비용 0끼리 비교)
    n = (A > 0).sum(1); R0 = []; f0 = P(A, cost=0.)
    for sd in range(60):
        r_ = np.random.default_rng(sd).random(u.shape); r_[~u] = 9; k = np.zeros(u.shape, bool); o = np.argsort(r_[m["D"].searchsorted(q_)], axis=1)
        for j, i in enumerate(m["D"].searchsorted(q_)): k[i, o[j, :n[i]]] = True
        p = P(weights(m, X, s, c, sel=k & u), cost=0.); R0.append({a: K.perf(p["r"].loc[t[0]:t[1]], m["rf"])["샤프"] for a, t in SEG.items()})
    R0 = pd.DataFrame(R0); R0.to_csv(RES / f"3_random_{nm}.csv", index=False)
    for a, t in SEG.items(): v = K.perf(f0["r"].loc[t[0]:t[1]], m["rf"])["샤프"]; sm["무작위_" + a] = [v, R0[a].mean(), float((R0[a] < v).mean() * 100)]
    O = pd.DataFrame(out); O.to_csv(RES / f"3_final_{nm}.csv", index=False, encoding="utf-8-sig"); json.dump(sm, open(RES / f"3_summary_{nm}.json", "w", encoding="utf-8"), ensure_ascii=False, default=float, indent=1)
    pd.to_pickle({k: p["r"] for k, p in dict(최종=f, 대조=g, 기존=h, 동일가중=B, 지수=dict(r=e)).items()}, W / f"final_{nm}.pkl")
    print("=====", nm, "견준 기존 순위:", sm["ref"]); G = O[~O["설정"].str.startswith("강건")]; print(G[["설정", "구간", "연수익", "샤프", "낙폭", "회전율", "종목수", "알파t", "구간초과", "구간초과t", "신호뺀대조대비", "신호뺀대조t", "기존순위대비", "기존순위t", "이긴해"]].round(3).to_string())
    G = O[O["설정"].str.startswith("강건")]; print(G.pivot(index="설정", columns="구간", values="샤프").round(2).join(G[G["구간"] == "전체"].set_index("설정")[["연수익", "신호뺀대조t", "기존순위t"]].round(3)).join(G[G["구간"] == "검증"].set_index("설정")["신호뺀대조t"].round(2).rename("검증 대조t")).to_string())
    print(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, (list, tuple)) else (round(v, 3) if isinstance(v, float) else ({a: round(b, 2) for a, b in v.items()} if isinstance(v, dict) else v))) for k, v in sm.items()}, ensure_ascii=False, default=float)); print((Y * 100).round(1).to_string())


if STEP == "tests": tests(sys.argv[3])
elif STEP == "rounds": rounds()
elif STEP == "final": final(sys.argv[3])
