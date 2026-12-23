from pf import *
from concurrent.futures import ThreadPoolExecutor
init(); out=[]; SR=[]; seg=SEG["학습"]; B={n:ew(n) for n in D}
def ev(n,nm,c,cur,ref=False):
    s={m:stat(D[m][0],run(m,c),B[m],seg) for m in D}; a=(s["KR"]["샤프"]+s["US"]["샤프"])/2; SR.append(a)
    out.append(dict(회차=n,바꾼것=nm,한국=s["KR"]["샤프"],미국=s["US"]["샤프"],평균=a,개선=0 if cur is None else a-cur,판정="참고" if ref else "",한국연=s["KR"]["연수익"],미국연=s["US"]["연수익"],한국초과t=s["KR"]["구간초과t"],미국초과t=s["US"]["구간초과t"],한국회전=s["KR"]["회전율"],한국종목=s["KR"]["종목수"],미국종목=s["US"]["종목수"])); return a
RO=[{"같은 수를 12-1로":dict(sel="mom"),"같은 수를 52주 고점으로":dict(sel="hi"),"같은 수를 12-1+고점 순위로":dict(sel="both"),"같은 수를 세 신호 합으로":dict(sel="all3"),"템플릿 중 12-1 상위 절반":dict(f_mom=.5),"템플릿 중 고점 상위 절반":dict(f_hi=.5)},
    {"변동성 상위 20% 제외":dict(novol=1),"1개월 급등 상위 10% 제외":dict(nospike=1),"변동성 역수 비중":dict(iv=1),"지수 100일선 국면":dict(reg=100),"분기 교체":dict(step=3)},
    {"고점 75% 조건 빼기":dict(drop=6),"150>200일선 조건 빼기":dict(drop=2),"상승일 비율 상위 절반":dict(smooth=1),"템플릿 중 12-1 상위 30%":dict(f_mom=.7),"2개월 교체":dict(step=2)}]
cfg={}; cur=ev("기본","템플릿 + 지수 200일선",cfg,None); out[-1]["판정"]="기준"; ev("참고","국면 없음",dict(reg=0),cur,True)
for i,ro in enumerate(RO,1):
    left=dict(ro)
    while left:
        v={k:ev(f"보완 {i}",k,{**cfg,**c},cur) for k,c in left.items()}; k=max(v,key=v.get); m=len(v)
        for o in out[-m:]: o["판정"]="되돌림" if v[o["바꾼것"]]<cur+.05 else "후보"
        if v[k]<cur+.05: break
        [o.update(판정="채택") for o in out[-m:] if o["바꾼것"]==k]; cfg={**cfg,**left.pop(k)}; cur=v[k]; left={a:b for a,b in left.items() if not set(b)&set(cfg)}
        if i==1: break
O=pd.DataFrame(out); O.to_csv(RES/"2_rounds.csv",index=False,encoding="utf-8-sig"); json.dump(dict(cfg=cfg,trials=len(SR),sr=SR),open(RES/"cfg.json","w",encoding="utf-8"),ensure_ascii=False); print(O.round(3).to_string()); print(cfg,len(SR))
