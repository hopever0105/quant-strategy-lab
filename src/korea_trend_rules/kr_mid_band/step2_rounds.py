"""포트폴리오 기본 + 보완 3회. 학습 구간(2001~2014) 샤프로만 결정, 검증은 보지 않음"""
from mb_lib import *
import json
mk=market("KR"); C=mk["C"].ffill(); idx=C.index; cols=C.columns; RK=mk["RK"].values; A,B="2001-01-01",SPLIT[0]
ST=pd.read_pickle(W/"state_KR.pkl"); ST={k:np.unpackbits(v,axis=1,count=len(cols)).astype(bool) for k,v in ST.items()}
r=C.pct_change(fill_method=None); vol=r.rolling(60,min_periods=40).std()
U5=(mk["RK"]<=500); pr=lambda x:x.where(U5).rank(axis=1,pct=True).values
mc=pd.read_pickle(STRAT/"dual_momentum/work/mcap_kr.pkl").reindex(columns=cols).reindex(idx,method="ffill",limit=25)
F=dict(vol=pr(vol),turn=pr(mk["amt"].rolling(20,min_periods=10).mean()/mc),mom=pr(C.shift(21)/C.shift(252)-1),r20=pr(C/C.shift(20)-1),adv=mk["amt"].rolling(60,min_periods=40).mean().values,iv=(1/vol.clip(lower=.005)).fillna(0).values)
ix=(1+mk["bench"]).cumprod(); G={n:(ix>ix.rolling(n,min_periods=n).mean()).values for n in(100,200)}
NEW=["55일 신고가","52주 신고가","추세 템플릿"]
def weights(cfg):
    lo,hi=cfg.get("band",(201,500)); m=(RK>=lo)&(RK<=hi)
    if cfg.get("adv"): m&=F["adv"]>=cfg["adv"]
    if cfg.get("novol"): m&=F["vol"]<=.8
    if cfg.get("noturn"): m&=F["turn"]<=.8
    if cfg.get("mom"): m&=F["mom"]>=.5
    if cfg.get("nospike"): m&=F["r20"]<=.9
    ks=cfg.get("rules") or list(ST); w=np.zeros(RK.shape,np.float32); cnt=np.zeros(RK.shape,np.int8)
    for k in ks:
        s=ST[k]&m; n=s.sum(1,keepdims=True); w+=np.where(s,1/np.maximum(n,1),0); cnt+=s
    if cfg.get("agree"): w=np.where(cnt>=cfg["agree"],1.,0.)
    if cfg.get("iv"): w=w*F["iv"]
    return w
def run(cfg,cost=None,off=0):
    w=weights(cfg); return port(mk,w>0,step=cfg.get("step",1),cost=cost,regime=G[cfg["reg"]] if cfg.get("reg") else None,off=off,wmat=w.astype(float))
def base(cfg): lo,hi=cfg.get("band",(201,500)); return port(mk,(RK>=lo)&(RK<=hi))
RO=[{"지수 200일선 아래면 현금":dict(reg=200),"규칙 4개 이상 켜진 종목만":dict(agree=4),"201~300위만":dict(band=(201,300)),"301~500위만":dict(band=(301,500)),"거래대금 5억 원 이상":dict(adv=5e8)},
    {"변동성 상위 20% 제외":dict(novol=1),"회전율 상위 20% 제외":dict(noturn=1),"분기 교체":dict(step=3),"신고가형 규칙 3개만":dict(rules=NEW),"지수 100일선 아래면 현금":dict(reg=100)},
    {"변동성 역수 비중":dict(iv=1),"12-1 모멘텀 상위 절반":dict(mom=1),"최근 20일 급등 상위 10% 제외":dict(nospike=1),"규칙 6개 이상 켜진 종목만":dict(agree=6),"2개월 교체":dict(step=2)}]
if __name__=="__main__":
    out=[]; SR={}
    def ev(n,nm,cfg,cur):
        s=stat(mk,run(cfg),base(cfg),(A,B)); SR[f"{n}|{nm}|{len(SR)}"]=s["샤프"]; out.append(dict(회차=n,바꾼것=nm,개선=s["샤프"]-cur if cur is not None else 0,판정="",**s)); return s["샤프"]
    cfg={}; cur=ev("기본","규칙 8개 묶음 201~500위",cfg,None); out[-1]["판정"]="기준"
    for k in ST: ev("기본(참고)",f"규칙 하나: {k}",dict(rules=[k]),cur); out[-1]["판정"]="참고"
    for i,ro in enumerate(RO,1):
        left=dict(ro)
        while left:
            v={k:ev(f"보완 {i}",k,{**cfg,**c},cur) for k,c in left.items()}; k=max(v,key=v.get); m=len(v)
            for o in out[-m:]: o["판정"]="되돌림"
            if v[k]<cur+.05: break
            for o in out[-m:]:
                if o["바꾼것"]==k: o["판정"]="채택"
                elif v[o["바꾼것"]]>=cur+.05: o["판정"]="후보"
            cfg={**cfg,**left.pop(k)}; cur=v[k]
            left={a:b for a,b in left.items() if not set(b)&set(cfg)}
    O=pd.DataFrame(out); O.to_csv(RES/"2_rounds_train.csv",index=False,encoding="utf-8-sig"); json.dump(dict(cfg=cfg,trials=len(SR),sr=list(SR.values())),open(RES/"final_cfg.json","w",encoding="utf-8"),ensure_ascii=False)
    print(O[["회차","바꾼것","샤프","개선","판정","연수익","낙폭","회전율","종목수","알파t","구간초과","구간초과t"]].round(3).to_string()); print(cfg,len(SR))
