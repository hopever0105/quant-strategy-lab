# -*- coding: utf-8 -*-
"""v2 보고서용 차트: step3_rev3.py 의 charts() 를 그대로 쓰되 제목·범례에서 내부 코드 이름(N1~N3)과 고안자 이름을 빼고
v2_ 파일로 저장한다. 저장된 결과(results/3_yearly.csv·2_ret*.pkl·2_rev2_factor.csv)만 읽고 다시 계산하지 않는다. 원본 그림은 그대로."""
import importlib.util as iu
import inspect
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sp = iu.spec_from_file_location("bu_step3", HERE / "step3_rev3.py")
S = iu.module_from_spec(sp)
sp.loader.exec_module(S)

NAMES = {"N1": "중심선 리테스트", "N2": "쌍바닥 W", "N3": "컬러 밴드"}


def nice(s):
    s = str(s)
    for k, v in NAMES.items():
        s = s.replace(k, v)
    return s


src = inspect.getsource(S.charts)
src = src.replace("def charts(Y):", "def charts_v2(Y):")
src = src.replace('label=f"{tag} (', 'label=f"{nice(tag)} (')
src = src.replace("존 볼린저 업그레이드 매매법", "밴드 업그레이드 매매법")
src = src.replace('label=lab.replace("US ", "미국 ")', 'label=nice(lab).replace("US ", "미국 ")')
src = src.replace("{r['설정']} (알파", "{nice(r['설정'])} (알파")
for a, b in (('"3_equity_{m}.png"', '"v2_equity_{m}.png"'), ('"3_yearly_final.png"', '"v2_yearly_final.png"'), ('"3_factor.png"', '"v2_factor.png"')):
    src = src.replace(a, b)
S.__dict__["nice"] = nice
exec(src, S.__dict__)

if __name__ == "__main__":
    Y = pd.read_csv(S.B.RES / "3_yearly.csv", index_col=0)
    S.charts_v2(Y)
    print("차트 저장:", sorted(p.name for p in S.B.CH.glob("v2_*.png")))
