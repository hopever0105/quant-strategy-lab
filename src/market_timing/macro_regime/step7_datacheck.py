# -*- coding: utf-8 -*-
from mr_lib import *
import json
for mk,cs in(("US",["MKT","HML","MOM"]),("KR",["MKT","U","V","M"])):
    d=load(mk).loc[SPLIT[mk][0]:SPLIT[mk][3]]
    for c in cs: s=d[c].dropna().astype(float); f=lambda q:", ".join(f"{i} {v:+.1%}" for i,v in q.items()); print(mk,c,len(s),"결측",int(d[c].isna().sum()),"변동성/지수",round(s.std()/d.MKT.std(),2),"| 상위",f(s.nlargest(5)),"| 하위",f(s.nsmallest(5)))
D=load("KR"); print("한국 월 비용 평균 가치/모멘텀 %",(D[["cV","cM"]].mean()*100).round(3).to_dict(),"연 한쪽 회전율",(D[["cV","cM"]].mean()/.0025*12).round(2).to_dict())
o=run("KR",D,src="cli"); x=o[o.dw>.9].iloc[0]; print("비용 점검 1,000만 원 전액 교체(팔고 삼)",round((x.gross-x.net)*1e7),"원 = 1,000만 x 0.25% x 2")
a=D.loc["2006-05":"2026-10"]; print("한국 유니버스 동일가중 연",round((1+a.U).prod()**(12/len(a))-1,4),"코스피",round((1+a.MKT).prod()**(12/len(a))-1,4),"상관",round(a.U.corr(a.MKT),3))
X=vint("US"); t=pd.Period("2010-06","M"); print("미래정보 점검: 2010-06 판단에 쓴 판의 마지막 달",X[X.columns[X.columns<=t][-1]].dropna().index[-1],"| 2010-07 이후 판을 지워도 같은 국면:", end=" ")
import mr_lib as Z; h=cli_hist("US",t,6,"dir"); Z._V["USA"]=X.loc[:,X.columns<=t]; print(h.equals(cli_hist("US",t,6,"dir")))
print(json.load(open(RES/"final_cfg.json",encoding="utf-8")))
