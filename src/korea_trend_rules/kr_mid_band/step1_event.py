"""거래 단위: 규칙 8개 × 순위 구간 × (시총 순위 / 거래대금 순위). 인자 KR|US"""
from mb_lib import *
nm=sys.argv[1]; mk=market(nm); t0=time.time(); Cf=mk["C"].ffill(); v=Cf.pct_change(fill_method=None).rolling(60,min_periods=40).std().where(mk["U"])
VB=np.nan_to_num(np.ceil(v.rank(axis=1,pct=True).values*5),nan=0).astype(np.int8); Cf=Cf.values
BD=[(1,200),(201,500),(501,1000),(1,100),(101,200),(201,300),(301,400),(401,500),(501,750),(751,1000)] if nm=="KR" else [(1,300),(301,1000),(1001,2000)]
out=[]; ST={}
for k,(a,b,h) in rules(mk).items():
    tr=trades(mk,a,b,h); ST[k]=np.packbits(state(mk,tr),axis=1); tr.to_pickle(W/f"tr_{nm}_{k.replace('/','_')}.pkl")
    for g,rk in (("시총",mk["RK"]),("거래대금",mk["RA"])):
        if nm=="US" and g=="시총": continue
        for q in event(mk,tr,rk.values.astype(float),BD,Cf,VB,500 if nm=="KR" else 1000): out.append(dict(규칙=k,순위기준=g,**q))
    print(k,len(tr),round(time.time()-t0),flush=True)
pd.to_pickle(ST,W/f"state_{nm}.pkl"); pd.DataFrame(out).to_csv(RES/f"1_event_{nm}.csv",index=False,encoding="utf-8-sig")
