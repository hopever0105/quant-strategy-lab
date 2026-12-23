# -*- coding: utf-8 -*-
"""보완 3회. 점수 = 학습 구간 샤프(미국·한국 평균). +0.05 이상일 때만 채택. 검증 구간은 계산해도 출력·저장하지 않음."""
from mr_lib import *
import json
touch("2단계 보완 1~3"); D={m:load(m) for m in("US","KR")}; log=[]; n=0; cache={}
def sc(cfg,mk):
    key=(mk,json.dumps(cfg,sort_keys=True))
    if key not in cache:
        c=dict(cfg); mix=c.pop("mix",False); o=run(mk,D[mk],**c)
        if mix: o=run(mk,D[mk],**{**c,"src":"curve"},avg=o)
        cache[key]=perf(o,SPLIT[mk][:2])
    return cache[key]
def ev(cfg): return np.mean([sc(cfg,m)["샤프"] for m in D])
cur=dict(src="cli"); base=ev(cur)
log.append(dict(회차="기본",바꾼것="CLI 4국면·1개월 방향·전액 이동",미국=sc(cur,"US")["샤프"],한국=sc(cur,"KR")["샤프"],평균=base,개선=np.nan,판정="기준"))
ROUNDS={"보완1 신호 잡음":[("금리차 레짐으로",dict(src="curve")),("CLI x 금리차 합친 레짐",dict(src="both")),("CLI 방향 3개월 변화",dict(k=3)),("CLI 방향 6개월 변화",dict(k=6)),("과거 표본 최소 60개월",dict(minobs=60))],
"보완2 판단 방식":[("CLI 방향만 2국면",dict(mode="dir")),("CLI 수준만 2국면",dict(mode="lev")),("평균 대신 샤프로 비교",dict(score="sharpe")),("차이가 1표준오차 넘을 때만 이동",dict(thr=1.0)),("금리차 6개월 기울기 레짐",dict(src="curve",cmode="slope"))],
"보완3 위험·비중":[("절반만 이동(75:25)",dict(tilt=.5)),("최근 20년만 학습",dict(window=240)),("팩터 변동성 맞춤",dict(vol=True)),("CLI 비중과 금리차 비중 평균",dict(mix=True)),("금리차 중앙값 기준 평평/가파름",dict(src="curve",cmode="med"))]}
for rn,cs in ROUNDS.items():
    b0=ev(cur); good=[]
    for nm,ch in cs:
        c={**cur,**ch}; s=ev(c); n+=1; ok=s-b0>=.05; good+= [(s,nm,ch)] if ok else []
        log.append(dict(회차=rn,바꾼것=nm,미국=sc(c,"US")["샤프"],한국=sc(c,"KR")["샤프"],평균=s,개선=s-b0,판정="채택 후보" if ok else "되돌림"))
    # 후보를 점수 순으로 하나씩 겹치며 +0.05 이상 추가 개선일 때만 유지
    best=b0
    for s,nm,ch in sorted(good,key=lambda x:-x[0]):
        c={**cur,**ch}; s2=ev(c); n+=0 if s2==s else 1
        if s2-best>=.05: cur,best=c,s2; log.append(dict(회차=rn,바꾼것="→ 유지: "+nm,미국=sc(c,"US")["샤프"],한국=sc(c,"KR")["샤프"],평균=s2,개선=s2-b0,판정="채택"))
# 시도 수의 +3 = 기본 3종, +2 = 변동성 맞춤 결함판(차입 이자·비용 누락)에서 본 설정 2개
L=pd.DataFrame(log); L.to_csv(RES/"2_rounds.csv",index=False,encoding="utf-8-sig"); print(L.round(3).to_string())
tried=n+3+2; json.dump(dict(cfg=cur,시도=tried,학습={m:sc(cur,m)["샤프"] for m in D}),open(RES/"final_cfg.json","w",encoding="utf-8"),ensure_ascii=False,indent=1); print("최종",cur,"시도",tried)
sr={m:[v["샤프"] for (k,_),v in cache.items() if k==m] for m in D}; pd.to_pickle(sr,W/"trial_sr.pkl")
