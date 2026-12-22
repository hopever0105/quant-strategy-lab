# -*- coding: utf-8 -*-
"""
워크포워드 예측 한 개(모델 x 시드)를 계산해 work/wf_<모델>_s<시드>.pkl 로 저장 (이미 있으면 건너뜀)
여러 개를 동시에 돌려 시간을 줄이려고 따로 둠. 예: python wf_worker.py base 42
모델: base(기본 특성, 초과수익 정답) / rank(기본 특성, 순위 정답) / macro(거시+자산 구분) / nomom(ret12·ret12_rank 뺀 기본) / small(은닉 8 하나)
"""
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ma_lib as L


def main(model, seed, start_year=2005):
    out = os.path.join(L.WORK, f"wf_{model}_s{seed}.pkl")
    if os.path.exists(out):
        print("있음", out)
        return
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    sector = model.startswith("sec_")
    if sector:                      # 표본 밖 자산군(섹터 ETF 9개): sec_base / sec_rank
        model_core = model[4:]
        px = L.load_px_sector()
    else:
        model_core = model
        px = L.load_px()
    d1 = model_core.endswith("_d1")          # 정답을 '다음 날 체결' 수익률로 학습 (예: base_d1)
    if d1:
        model_core = model_core[:-3]
    panel, xmac, xid = L.build_panel(px, L.fwd_returns(px, 1 if d1 else 0))
    model_name = model
    model = model_core
    if model == "base":
        cols, tgt = L.XBASE, "target"
    elif model == "rank":
        cols, tgt = L.XBASE, "target_rank"
    elif model == "macro":
        cols, tgt = L.XBASE + xmac + xid, "target"
    elif model == "nomom":
        cols, tgt = [c for c in L.XBASE if not c.startswith("ret12")], "target"
    else:
        raise ValueError(model)
    log = []
    res = L.walk_forward(panel, cols, tgt, [seed], start_year=start_year, kind="mlp", log=log)
    res.to_pickle(out)
    model = model_name
    print("저장", out, len(res))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
