from base import *; from base import _P; R = []; X = {}
def run(ks, nm, get=P): w = weights(comp(ks, get)); o, x = ev(w, nm); c2, y = ev(w, nm, cost=2.); o["2배"], o["2배2015~"], o["학습2배IR"] = c2["전체"], c2["2015~"], c2["학습IR"]; R.append(o); X[nm] = x; return o
base = run(["37", "51", "57"], "기본판 37·51·57"); A6 = list(PT); one = {k: run([k], f"{k}만") for k in A6}
run(A6, "② 6개 전부 평균"); pick = sorted(A6, key=lambda k: -one[k]["학습2배IR"])[:3]; print("2014년까지 비용2배 정보비율", {k: round(one[k]["학습2배IR"], 2) for k in A6}, "고른 것", pick); run(pick, "③ 2014년까지로 고른 " + "·".join(sorted(pick)))
for k in ("37", "51", "57"): run([q for q in ("37", "51", "57") if q != k], f"④ {k} 뺌")
# 적기만: 장부 9개, 저장 파일 전부
s = pd.read_pickle(ST / "enhanced_index/work/S_KR.pkl"); mp = s["me"].to_period("M")
def g9(k):
    if k in PT: return P(k)
    if k not in _P: v = s["S"][k]; _P[k] = {m: pd.Series(v[i], s["col"]).dropna() for i, m in enumerate(mp)}
    return _P[k]
print("S 키", [k for k in s["S"]]); K9 = A6 + [k for k in ("27", "28", "29") if k in s["S"]]; run(K9, f"적기 {len(K9)}개 평균", g9)
import re; F = [f for d in ("ml_tree_rank", "ml_knn_svm", "ml_cv_label", "linreg_vs_lgbm", "mlp_xs", "cond_autoencoder") for f in sorted((ST / d / "work").glob("*KR*.pkl")) if re.match(r"p\d?(pred|red)?\d?_KR", f.name) and not re.search("placebo|lag|shuf", f.name)]; bad = []; ok = []
def gf(k):
    if k not in _P: _P[k] = last_pred([Path(k)])
    return _P[k]
for f in F:
    try: q = gf(str(f)); n = sum(m in q for m in (d.to_period("M") for d in me)); (ok if n > 200 else bad).append(str(f))
    except Exception as e: bad.append(str(f) + repr(e)[:60])
print("저장 파일", len(F), "쓴 것", len(ok), "못 쓴 것", [Path(b).name[:80] for b in bad]); run(ok, f"적기 저장 파일 {len(ok)}개 평균", gf)
T_ = show(R, "2_models.csv"); print(T_[["판", "2배", "2배2015~", "학습2배IR"]].round(2).to_string(index=False)); pd.to_pickle(X, W / "c2.pkl")
AA = [ev(weights(comp([k], gf)), Path(k).name)[0] for k in ok]; AA = pd.DataFrame(AA); AA.to_csv(HERE / "results/2b_each_file.csv", index=False, encoding="utf-8-sig"); print("파일 하나씩: 전체 초과 분위", AA["전체"].quantile([0, .25, .5, .75, 1]).round(2).tolist(), "2015~", AA["2015~"].quantile([0, .25, .5, .75, 1]).round(2).tolist(), "플러스 비율", (AA["전체"] > 0).mean().round(2), (AA["2015~"] > 0).mean().round(2))
