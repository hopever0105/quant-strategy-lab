"""미국 대조: 같은 신고가형 3규칙·지수 200일선·변동성 거름·변동성 역수·급등 제외(회전율은 시총 자료가 없어 뺌), 거래대금 순위 구간별. 설정은 한국에서 정한 그대로"""
from mb_lib import *
mk=market("US"); C=mk["C"].ffill(); idx,cols=C.index,C.columns; RA=mk["RA"].values
ST={k:np.unpackbits(v,axis=1,count=len(cols)).astype(bool) for k,v in pd.read_pickle(W/"state_US.pkl").items() if k in("55일 신고가","52주 신고가","추세 템플릿")}
vol=C.pct_change(fill_method=None).rolling(60,min_periods=40).std(); r20=C/C.shift(20)-1; iv=(1/vol.clip(lower=.005)).fillna(0).values; ix=(1+mk["bench"]).cumprod(); G=(ix>ix.rolling(200).mean()).values; out=[]
for b in((1,300),(301,1000),(1001,2000)):
    m=(RA>=b[0])&(RA<=b[1]); M=pd.DataFrame(m,index=idx,columns=cols); p=lambda x:x.where(M).rank(axis=1,pct=True).values; ok=m&(p(vol)<=.8)&(p(r20)<=.9); w=np.zeros(m.shape)
    for s in ST.values(): z=s&ok; w+=z/np.maximum(z.sum(1,keepdims=True),1)
    f=port(mk,w>0,regime=G,wmat=w*iv); q=port(mk,ok,regime=G,wmat=ok*iv); e=port(mk,m)
    for nm,x in(("최종",f),("규칙 뺀 대조",q),("구간 동일가중",e)):
        for g,s in dict(학습=("2001-01-01",SPLIT[0]),검증=(SPLIT[1],"2026-12-31"),전체=("2001-01-01","2026-12-31")).items():
            o=dict(구간위=f"{b[0]}~{b[1]}",설정=nm,구간=g,**stat(mk,x,e,s)); z=nw((monthly(x["r"])-monthly(q["r"])).loc[s[0]:s[1]].values) if nm=="최종" else None
            if z: o.update(대조초과=z.params[0]*12,대조초과t=z.tvalues[0])
            out.append(o)
O=pd.DataFrame(out); O.to_csv(RES/"6_us.csv",index=False,encoding="utf-8-sig"); print(O[["구간위","설정","구간","연수익","샤프","낙폭","종목수","알파t","구간초과","구간초과t","대조초과","대조초과t","이긴해"]].round(3).to_string())
