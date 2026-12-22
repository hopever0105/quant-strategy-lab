# -*- coding: utf-8 -*-
"""평가 공용 실행기: python eval_cli.py <결과 접두사> <예측 태그들(쉼표)> [시장들(KR,US)] [비용배수들(1,2)]
특수 태그: lowvol = 20일 저변동(변동성 낮은 순, 1-8 meta 의 vol20), cc21 = 1-8 그림 CNN 21일 모델(dl_candle_cnn/work/pred_r1_y21)
설정(모두 월 마지막 표본일, 다음 날 종가 진입, 다음 21일 수익 기준):
  상위10+버퍼 = 예측 상위 10% 동일가중, 상위 30% 안이면 계속 보유 / 하위10 제외 = 예측 하위 10% 뺀 나머지 동일가중
모든 태그는 2005-01 이후(walk-forward 예측이 있는 기간)로 맞춤.
출력: results/<접두사>_전략.csv·_분위.csv·_연도별.csv·_데이터검사_포트.csv
"""
import sys

import numpy as np
import pandas as pd

import ls_lib as I

sys.stdout.reconfigure(encoding="utf-8")
prefix = sys.argv[1]
tags = sys.argv[2].split(",")
names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["KR", "US"]
cms = tuple(float(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (1.0,)
C, EC = I.C, I.EC
START = pd.Timestamp("2005-01-01")


def load_pred(tag, name):
    if tag == "lowvol":
        m = pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")
        pr = m[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
        pr["p"] = -m["vol20"]
    elif tag == "cc21":
        pr = pd.read_pickle(C.WORK / f"pred_r1_y21_{name}.pkl")
    else:
        fn = I.WORK / f"pred_{tag}_{name}.pkl"
        if not fn.exists():
            fn = I.IG_WORK / f"pred_{tag}_{name}.pkl"     # 이 폴더에 없으면 1-9(dl_indicator_grid) 예측(logit225·lgbm·brain 등)
        if not fn.exists():
            return None
        pr = pd.read_pickle(fn)
    pr = pr[(pr["d"] >= START) & pr["p"].notna()].reset_index(drop=True)
    return pr


items = []
for name in names:
    EC.mk_of(name)
    for tag in tags:
        pr = load_pred(tag, name)
        if pr is None:
            I.p(f"  (없음) {tag} {name}")
            continue
        items += [(f"{tag} 상위10+버퍼", name, pr, {"q": 0.1, "buffer": 0.3, "freq": "M", "target": "ret21"}),
                  (f"{tag} 하위10 제외", name, pr, {"q": 0.9, "freq": "M", "target": "ret21"})]
df = EC.run(prefix, items, cost_mults=cms, log=I.p)
