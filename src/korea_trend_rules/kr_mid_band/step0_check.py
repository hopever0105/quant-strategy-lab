from mb_lib import *
for nm in ("KR","US"):
    t0=time.time(); mk=market(nm); C=mk["C"]; r=C.ffill().pct_change(fill_method=None)
    print("=====",nm,C.shape,C.index[0].date(),C.index[-1].date(),"보정",mk["n_breaks"],"월평균 종목",mk["U"].sum(axis=1).loc["2001":].resample("YE").mean().round().astype(int).to_dict().values())
    lim=mk["lim"].values[:,None]; b=(r.abs()>lim+.005)&mk["U"].shift(1,fill_value=False); print("제한폭 초과(유니버스 안)",int(b.values.sum()),"전체",int((r.abs()>lim+.005).values.sum()))
    ew=r.where(mk["U"].shift(1,fill_value=False)).mean(axis=1).loc["2001":]; bb=mk["bench"].loc["2001":]
    print("동일가중 연",round(K.perf(ew)["CAGR"],4),"지수",round(K.perf(bb)["CAGR"],4),"변동성배수",round(ew.std()/bb.std(),3),"상관",round(ew.corr(bb),3)); s=ew.sort_values()
    print("하위5",{str(k.date()):round(v,4) for k,v in s.head(5).items()},"상위5",{str(k.date()):round(v,4) for k,v in s.tail(5)[::-1].items()})
    # 엔진 점검: 지수 한 종목만 보유
    m2=dict(mk); B=(1+mk["bench"]).cumprod(); m2["C"]=pd.concat([B.rename(str(i)) for i in range(5)],axis=1); sel=np.ones(m2["C"].shape,bool); p=port(m2,sel,cost=0.)["r"].iloc[1:]
    d=mk["bench"].reindex(p.index); print("엔진 지수 보유 연",round(K.perf(p)["CAGR"]*100,4),"직접",round(K.perf(d)["CAGR"]*100,4)); p2=port(m2,sel,cost=mk["cost"]); print("비용 점검 첫 매수 1,000만원 비용",round(1e7*mk["cost"]),"초",round(time.time()-t0))
    if nm=="KR":
        import bb_lib as BB; o=BB.market("KR"); a=o["U"]; q=(mk["RK"]<=500).shift(1,fill_value=False).reindex(index=a.index,columns=a.columns,fill_value=False); print("이전 상위500 유니버스와 불일치 칸",int((a!=q).values.sum()),"/",int(a.values.sum()))
