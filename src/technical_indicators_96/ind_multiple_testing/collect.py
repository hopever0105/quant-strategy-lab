# -*- coding: utf-8 -*-
"""1단계: 폴더마다 보완 과정의 모든 시도를 다시 돌려 월 수익(전략·신호 뺀 대조)을 모은다. python collect.py <몇 번째 묶음> <묶음 수>. 기존 폴더는 읽기만."""
import sys, re; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "sig_lab")); from lab import *; import importlib.util as iu
def folders():
    o = {}
    for x in (STRAT.parent / "작업목록.md").read_text(encoding="utf-8").splitlines():
        a = re.match(r"\| (X-(\d+)) \| (.*?) \|", x); f = re.search(r"strategies/(\w+)", x.split("|")[-2]) if a else None
        if a and f and 14 <= int(a[2]) <= 109: o[a[1]] = (f[1], a[3])
    return o
def run(X_, f, D):
    F = STRAT / f; sp = iu.spec_from_file_location("s_" + f, F / "sig.py"); sig = iu.module_from_spec(sp); sp.loader.exec_module(sig); FREQ, PRIM, PAR = sig.FREQ, sig.PRIMARY, getattr(sig, "PARAMS", {}); BASE = dict(freq=FREQ, **getattr(sig, "BASE", {}))
    Q = {n: pd.read_pickle(F / f"work/S_{n}.pkl") for n in MK}; seg = SEG["학습"]; rows, R, G = [], {n: [] for n in MK}, {n: [] for n in MK}
    def get(S, c): k = c["sig"]; neg = k.startswith("⊖"); k = k.lstrip("⊖"); x = S[k + ("|" + c["par"] if c.get("par") else "")]; return 1 - x if neg else x
    def ev(n, nm, c, cur):
        v = {}
        for k, (m, X, cc) in D.items():
            p = port(m, weights(m, X, get(Q[k], c), c), c["freq"], step=c.get("step", 1)); v[k] = stat(m, p, None, seg)["샤프"]; key = json.dumps({a: b for a, b in c.items() if a not in ("sig", "par", "q", "buf") and b}, sort_keys=True)
            if key not in cc: u = pool(m, X, c); cc[key] = monthly(port(m, weights(m, X, None, c, sel=u), c["freq"], step=c.get("step", 1))["r"])
            R[k].append(monthly(p["r"])); G[k].append(cc[key])
        a = np.nan_to_num((v["KR"] + v["US"]) / 2, nan=-9.); rows.append(dict(id=X_, 폴더=f, 회차=n, 바꾼것=nm, cfg=json.dumps(c, ensure_ascii=False), 한국=v["KR"], 미국=v["US"], 평균=a)); return a
    S = Q["KR"]; names = [k for k in S if "|" not in k]; c = dict(BASE, sig=PRIM); cur = ev("기본", PRIM, c, None); R1 = {}
    for k in names:
        for z in ([k] if S[k].dtype == bool else [k, "⊖" + k]):
            if z != PRIM: R1[("반대로: " + k) if z != k else k] = dict(sig=z)
    oth = "W" if FREQ == "M" else "M"; R2 = {**{"주변값 " + p: dict(par=p) for p in PAR}, {"M": "매달 교체", "W": "매주 교체"}[oth]: dict(freq=oth), "상위 10%": dict(q=.1), "상위 30%": dict(q=.3), "버퍼(상위 40% 안이면 유지)": dict(buf=2)}
    R3 = {"60일 변동성 상위 20% 제외": dict(novol=1), "회전율 상위 20% 제외": dict(noliq=1), "200일선 위 종목만": dict(up=1), "지수 100일선 아래면 현금": dict(reg=100), "변동성 역수 비중": dict(iv=1)}
    for i, ro in enumerate((R1, R2, R3), 1):
        left = dict(ro)
        while left:
            b0 = c["sig"].lstrip("⊖")
            if i == 2 and S[b0].dtype == bool: left = {a: b for a, b in left.items() if not {"q", "buf"} & set(b)}
            left = {a: b for a, b in left.items() if not ("par" in b and (b0 + "|" + b["par"] not in S or np.array_equal(S[b0], S[b0 + "|" + b["par"]], equal_nan=S[b0].dtype != bool)))}
            if not left: break
            v = {k: ev(f"보완 {i}", k, {**c, **b}, cur) for k, b in left.items()}; k = max(v, key=v.get)
            if v[k] < cur + .05: break
            b = left.pop(k); c = {**c, **b}; cur = v[k]; left = {a: q for a, q in left.items() if not set(q) & set(b)}
            if i == 1: break
    T = pd.DataFrame(rows); J = json.load(open(F / "results/cfg.json", encoding="utf-8")); o = pd.read_csv(F / "results/2_rounds.csv"); same = len(T) == J["trials"] == len(o); T["저장값"] = o["평균"].values if same else np.nan; T["최종판"] = [json.loads(z) == J["cfg"] for z in T["cfg"]]
    pd.to_pickle(dict(T=T, R={n: pd.DataFrame(R[n]).T.astype("float32") for n in MK}, G={n: pd.DataFrame(G[n]).T.astype("float32") for n in MK}), H / f"work/t_{X_}.pkl"); print(X_, f, len(T), "저장", J["trials"], "최대 차이", float((T["평균"] - T["저장값"]).abs().max()) if same else "수 다름", "최종판", int(T["최종판"].sum()), flush=True)
if __name__ == "__main__":
    i, n = int(sys.argv[1]), int(sys.argv[2]); L = [(k, f) for j, (k, (f, _)) in enumerate(folders().items()) if j % n == i and not (H / f"work/t_{k}.pkl").exists()]
    if L:
        D = {k: (lambda m: (m, refs(m), {}))(load(k)) for k in MK}
        for k, f in L:
            t = time.time()
            try: run(k, f, D)
            except Exception as e: print(k, f, "오류", repr(e), flush=True)
