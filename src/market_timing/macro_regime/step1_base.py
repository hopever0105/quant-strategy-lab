# -*- coding: utf-8 -*-
"""기본: 레짐별 팩터 성과(학습 구간), 기본 매매 3종(CLI·금리차·둘 다) 학습 샤프. 검증 구간은 안 봄."""
from mr_lib import *
touch("1단계 데이터·기본"); rows=[];T=[]
for mk in("US","KR"):
    d=load(mk); a,b,_,_=SPLIT[mk]
    if mk=="US": print("미국 팩터 1963~2013 연 %",(d.loc["1963":"2013",["MKT","V","M"]].mean()*1200).round(2).to_dict())
    else: print("한국 다리 연 %",(d.loc[:b,["U","V","VL","M","ML","MKT"]].mean()*1200).round(2).to_dict(),"월 회전비용",d[["cV","cM","cU"]].mean().round(5).to_dict())
    fx=run(mk,d,fixed=.5); tr=(a,b); rows.append(dict(시장=mk,설정="반반 고정",**perf(fx,tr)))
    for w,n in((1.,"가치만"),(0.,"모멘텀만")): rows.append(dict(시장=mk,설정=n,**perf(run(mk,d,fixed=w),tr,fx)))
    for s in("cli","curve","both"):
        o=run(mk,d,src=s); o.to_pickle(W/f"base_{mk}_{s}.pkl"); rows.append(dict(시장=mk,설정="레짐 "+s,**perf(o,tr,fx)))
R=pd.DataFrame(rows); R.to_csv(RES/"1_base_train.csv",index=False,encoding="utf-8-sig"); print(R.round(3).to_string())
