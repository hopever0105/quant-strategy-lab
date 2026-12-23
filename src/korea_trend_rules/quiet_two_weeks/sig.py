"""S-013 2주 내내 조용함: 20일 변동성의 15일 평균(마지막 날만이 아니라)"""
from lab import *
FREQ="M"; PRIMARY="2주 내내 조용함 + 범위 위쪽"
def scores(m,n=20,k=15):
    C=m["C"]; v=m["R"].rolling(n,min_periods=n).std(); st=(C-ll(m["L"],14))/(hh(m["H"],14)-ll(m["L"],14)); q=v.rolling(k,min_periods=k).mean(); s=st.rolling(10,min_periods=8).mean()
    return {PRIMARY:xr(m,-q)+.5*xr(m,s),"2주 내내 조용함만":-q,"마지막 날 20일 변동성만":-v,"조용함의 지속(15일 중 변동성 하위 30%였던 날)":(v.where(m["U"]).rank(axis=1,pct=True)<=.3).rolling(k,min_periods=k).mean()-v*1e-3,"조용해진 정도(2주 평균 − 60일 변동성)":-(q/m["R"].rolling(60,min_periods=60).std())}
def events(m,n=20,k=15):
    C=m["C"]; v=m["R"].rolling(n,min_periods=n).std(); z=(v.where(m["U"]).rank(axis=1,pct=True)<=.2).rolling(k,min_periods=k).min()==1; e=z&(C>hh(C,20).shift(1))&(C>sma(C,200))
    return {"2주 조용 뒤 20일 신고가 돌파":(e,C<sma(C,50),0)}
PARAMS={"10일 변동성·10일":dict(n=10,k=10),"20일 변동성·40일":dict(n=20,k=40),"60일 변동성·15일":dict(n=60,k=15),"60일 변동성·60일":dict(n=60,k=60)}
