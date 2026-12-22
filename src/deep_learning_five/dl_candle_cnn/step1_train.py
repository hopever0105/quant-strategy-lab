# -*- coding: utf-8 -*-
"""1단계(기본) 학습: python step1_train.py KR|US
블록 walk-forward(2005·08·11·14·17·20·23 시작, 3년 블록, 확장 창, embargo 5거래일), 학습 표본 최대 15만(무작위, 시드 고정),
시간순 마지막 15% 조기 종료 검증, 최대 3에폭, 학습률 1e-4, 합성곱 32·64·128, 시드 0. 목표 y = 다음 5일 수익 > 그날 중앙값
출력: work/pred_base_<시장>.pkl
"""
import sys
import time

import cc_lib as C

sys.stdout.reconfigure(encoding="utf-8")
name = sys.argv[1]
t0 = time.time()
mk = C.market(name)
meta, X = C.samples(mk)
pr = C.run_wf(X, meta, mk["C"].index, f"base_{name}", seeds=(0,), epochs=3, max_train=150_000)
C.p(f"{name} 끝: 예측 {len(pr):,}, {time.time() - t0:.0f}초")
