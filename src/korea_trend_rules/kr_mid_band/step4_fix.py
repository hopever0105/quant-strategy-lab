"""보충: ① 501~1000위 거름망 순위를 그 구간 안에서 다시 ② 옛 정의(시총 500위 안에서 거래대금 순위)로 이전 결과 재현 ③ 거래 단위 이익과 포트폴리오 차이(분포)"""
import step2_rounds as Q
from step3_final import *
if __name__=="__main__":
    out=[]
    for b in((201,500),(501,1000),(501,750),(751,1000)):
        m=(mk["RK"]>=b[0])&(mk["RK"]<=b[1]); p=lambda x:x.where(m).rank(axis=1,pct=True).values
        F.update(vol=p(vol),turn=p(mk["amt"].rolling(20,min_periods=10).mean()/mc),r20=p(C/C.shift(20)-1)); c={**cfg,"band":b}
        f=run(c); q=pw(allw(c),c); e=base(c)
        for nm,x in(("최종",f),("규칙 뺀 대조",q),("구간 동일가중",e)):
            for g,s in SEG.items():
                o=dict(구간위=f"{b[0]}~{b[1]}",설정=nm,구간=g,**stat(mk,x,e,s)); z=nw((monthly(x["r"])-monthly(q["r"])).loc[s[0]:s[1]].values) if nm=="최종" else None
                if z: o.update(대조초과=z.params[0]*12,대조초과t=z.tvalues[0])
                out.append(o)
    O=pd.DataFrame(out); O.to_csv(RES/"4_band_refilter.csv",index=False,encoding="utf-8-sig"); print(O[["구간위","설정","구간","연수익","샤프","낙폭","종목수","구간초과","구간초과t","대조초과","대조초과t"]].round(3).to_string())
    Cf=C.values; VB=np.zeros(Cf.shape,np.int8); R5=mk["RA"].where(mk["RK"]<=500).rank(axis=1).values; ev=[]
    for k in ST:
        tr=pd.read_pickle(W/f"tr_KR_{k.replace('/','_')}.pkl")
        for x in event(mk,tr,R5.astype(float),[(1,200),(201,500)],Cf,VB,500): ev.append(dict(규칙=k,**x))
        r_=mk["RK"].values[tr.t-1,tr.n]; a=tr[(r_>=201)&(r_<=500)]; print(k,"201~500 거래",len(a),"평균",round(a.ret.mean()*100,2),"중앙",round(a.ret.median()*100,2),"승률",round((a.ret>0).mean(),2),"상위5% 빼면",round(a.ret[a.ret<a.ret.quantile(.95)].mean()*100,2))
    E=pd.DataFrame(ev); E.to_csv(RES/"4_event_old_def.csv",index=False,encoding="utf-8-sig"); print(E[["규칙","구간","거래","전체대비","전체_거래t","전체_날짜평균","전체_날짜t","구간_날짜평균","구간_날짜t"]].round(4).to_string())
