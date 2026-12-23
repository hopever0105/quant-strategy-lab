from lib import *
mk=market("KR"); E=earn(mk["C"].columns); F=flags(E); U=mk["RK"]<=500; me=month_ends(mk["C"].index)
e=krx_e().loc[2014].reindex(E.columns); q=(e/E.loc[2013]).where((e>0)&(E.loc[2013]>0)).dropna(); print('사업연도 2013 KRX÷DART 중앙',round(q.median(),3),'±15% 안',round(q.between(.85,1.15).mean(),3),len(q))
AF=pd.read_pickle(STRAT/"oneil_canslim/work/fund_한국_a4.pkl"); o=((AF["a_up"]==1)&(AF["a_cagr"]>=.25)); 
c={k:[] for k in F}; ov=[]
for d in me:
    y=d.year if d.month>=4 else d.year-1
    if y<2003: continue
    u=U.loc[d]
    for k in F: c[k].append((d.year,int((F[k].loc[y]&u).sum())))
    if d in o.index and d>=pd.Timestamp("2017-04-28"): a=F["A"].loc[y]&u; b=o.loc[d].reindex(u.index).fillna(False).astype(bool)&u; ov.append((int(a.sum()),int(b.sum()),int((a&b).sum())))
print(pd.DataFrame({k:pd.DataFrame(v).groupby(0)[1].mean().round(0) for k,v in c.items()}).T.astype(int).to_string()); print("이전 DART 거름망과 겹침(월평균 이번/이전/겹침)",np.mean(ov,axis=0).round(1))
