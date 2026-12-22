# -*- coding: utf-8 -*-
"""
CNN 예측 하나(설정 x 시드)를 매년 재학습으로 계산해 work/cnn_<설정>_s<시드>.pkl 로 저장 (있으면 건너뜀)
저장 내용: dict(prob=전체 CNN 예측 Series, prob_keep=가리기로 고른 5자산 CNN 예측, keep=해마다 고른 자산,
              thr={분위: {연도: 학습 구간 예측의 분위값}}, thr_keep=같음, log=재학습 기록)
설정: base(SPY −3%/5일, 2012~) / s2010(2010~) / m5h10(SPY −5%/10일) / eem(EEM −3%/5일) / iev(IEV −3%/5일)
예: python cnn_worker.py base 42
"""
import os
import sys
import pickle

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import hm_lib as H

CFG = {
    "base": dict(target="SPY", horizon=5, drop=-0.03, start=2012),
    "s2010": dict(target="SPY", horizon=5, drop=-0.03, start=2010),
    "m5h10": dict(target="SPY", horizon=10, drop=-0.05, start=2012),
    "eem": dict(target="EEM", horizon=5, drop=-0.03, start=2012),
    "iev": dict(target="IEV", horizon=5, drop=-0.03, start=2012),
}
QS = (0.7, 0.8, 0.9)


def main(name, seed, keep_n=5):
    out = os.path.join(H.WORK, f"cnn_{name}_s{seed}.pkl")
    if os.path.exists(out):
        print("있음", out)
        return
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from sklearn.metrics import roc_auc_score
    c = CFG[name]
    D = H.build(H.load_px(), c["target"], c["horizon"], c["drop"])
    X, y, has_y, dates = D["X"], D["y"], D["has_y"], D["dates"]
    prob = pd.Series(np.nan, index=dates)
    prob_k = pd.Series(np.nan, index=dates)
    thr = {q: {} for q in QS}
    thr_k = {q: {} for q in QS}
    keep_log, log = {}, []
    for yr in range(c["start"], dates.max().year + 1):
        tr_pos, te_pos = H.train_positions(dates, has_y, yr, c["horizon"])
        if tr_pos is None or len(tr_pos) < 500 or y[tr_pos].sum() < 20:
            continue
        x_tr, y_tr, x_te = X[tr_pos], y[tr_pos], X[te_pos]
        f = H.fit_cnn(x_tr, y_tr, seed)
        prob.iloc[te_pos] = f(x_te)
        p_tr = f(x_tr)
        for q in QS:
            thr[q][yr] = float(np.quantile(p_tr, q))
        # 가리기 진단: 학습 구간 마지막 15%에서만 (원본과 같음)
        va = np.arange(int(len(x_tr) * 0.85), len(x_tr))
        if len(np.unique(y_tr[va])) > 1:
            base_auc = roc_auc_score(y_tr[va], f(x_tr[va]))
            drops = {}
            for j, n in enumerate(H.ASSETS):
                xo = x_tr[va].copy()
                xo[:, :, j, 0] = 0.0
                drops[n] = base_auc - roc_auc_score(y_tr[va], f(xo))
            keep = sorted(drops, key=lambda n: -drops[n])[:keep_n]
        else:
            keep = H.ASSETS[:keep_n]
        kj = [H.ASSETS.index(n) for n in keep]
        fk = H.fit_cnn(x_tr[:, :, kj, :], y_tr, seed)
        prob_k.iloc[te_pos] = fk(x_te[:, :, kj, :])
        pk_tr = fk(x_tr[:, :, kj, :])
        for q in QS:
            thr_k[q][yr] = float(np.quantile(pk_tr, q))
        keep_log[yr] = keep
        log.append({"연도": yr, "학습표본": len(tr_pos), "학습 급락 비율": float(y_tr.mean()), "예측일수": len(te_pos)})
        print(name, seed, yr, keep, flush=True)
    with open(out, "wb") as fh:
        pickle.dump(dict(prob=prob, prob_keep=prob_k, keep=keep_log, thr=thr, thr_keep=thr_k, log=log, cfg=c), fh)
    print("저장", out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
