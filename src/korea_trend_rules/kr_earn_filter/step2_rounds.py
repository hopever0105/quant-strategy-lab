"""인자 T|R. 기본 + 보완 3회, 학습 구간 샤프로만 결정"""
from pools import *
P=sys.argv[1]; seg=("2003-05-01" if P=="T" else "2005-02-01",SPLIT[0]); out=[]; SR=[]; B=ew()
def ev(n,nm,c,cur,ref=False):
    p=run(P,c); s=stat(mk,p,B,seg); out.append(dict(회차=n,바꾼것=nm,개선=0 if cur is None else s["샤프"]-cur,판정="참고" if ref else "",**s)); SR.append(s["샤프"]); return s["샤프"]
F0={k:dict(f=k) for k in FLM if k!="A"}
RO=[F0,{"손절 8%":dict(stop=.08),"변동성 상위 20% 제외":dict(novol=1),"회전율 상위 20% 제외":dict(noturn=1),"한 종목 최대 5%":dict(cap=20),"분기 교체":dict(step=3)},
    {"12-1 모멘텀 상위 절반":dict(mom=1),"52주 고점의 85% 이상":dict(hi=1),"변동성 역수 비중":dict(iv=1),**({"지수 200일선 아래면 현금":dict(reg=True),"통과 종목 안 트리 상위 30%":dict(within=.3)} if P=="R" else {"국면 없음":dict(reg=False)})}]
cfg=dict(f="A"); cur=ev("기본","이익 거름망 A 추가",cfg,None); out[-1]["판정"]="기준"; ev("참고","거름망 없음(처음 판)",dict(cap=1),cur,True); ev("참고","거름망만(가격 조건 없음)",cur=cur,c=dict(f="A"),ref=True) if False else None
for i,ro in enumerate(RO,1):
    left=dict(ro)
    while left:
        v={k:ev(f"보완 {i}",k,{**cfg,**c},cur) for k,c in left.items()}; k=max(v,key=v.get); m=len(v)
        for o in out[-m:]: o["판정"]="되돌림" if v[o["바꾼것"]]<cur+.05 else "후보"
        if v[k]<cur+.05: break
        [o.update(판정="채택") for o in out[-m:] if o["바꾼것"]==k]; cfg={**cfg,**left.pop(k)}; cur=v[k]
        if i==1: break
O=pd.DataFrame(out); O.to_csv(RES/f"2_rounds_{P}.csv",index=False,encoding="utf-8-sig"); json.dump(dict(cfg=cfg,trials=len(SR),sr=SR),open(RES/f"cfg_{P}.json","w",encoding="utf-8"),ensure_ascii=False)
print(O[["회차","바꾼것","샤프","개선","판정","연수익","낙폭","회전율","종목수","알파t","구간초과","구간초과t"]].round(3).to_string()); print(cfg,len(SR))
