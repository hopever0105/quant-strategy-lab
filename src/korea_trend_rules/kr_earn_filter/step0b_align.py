from lib import *
mk=market("KR"); E=earn(mk["C"].columns); U=mk["RK"]<=500; A=pd.read_pickle(STRAT/"oneil_canslim/work/kr_a.pkl").pivot(index="fy",columns="code",values="ni")*1e8
for y in range(2014,2027):
    u=U.loc[f"{y}-04"].iloc[-1]; e=E.loc[y][u]; e=e[e>0]; print(y,{f"사업연도 {k}":round((e/A.loc[k].reindex(e.index)).between(.85,1.15).mean(),3) for k in (y-1,y-2,y-3) if k in A.index})
print("삼성전자(조)",(E["005930"]/1e12).round(2).to_dict()); print("DART",(A["005930"]/1e12).round(2).to_dict())
for c,n in (("005380","현대차"),("005490","포스코"),("017670","SKT"),("000660","하이닉스")): print(n,(E[c]/1e12).round(2).to_dict())
print("연도 사이 값이 그대로인 비율",{y:round(((E.loc[y]/E.loc[y-1]).where(E.loc[y]>0).between(.98,1.02).sum()/(E.loc[y]>0).sum()),3) for y in range(2001,2027)})
