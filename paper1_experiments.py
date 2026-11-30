import sys,json,itertools,numpy as np,pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
d=pd.read_excel(sys.argv[1],sheet_name='Dataset'); d.columns=d.columns.str.strip()
y=d['RELEASE (OUTFLOW)'].values
SC={1:['INFLOW','EVAPORATION'],2:['INFLOW','RESERVOIR LEVEL','EVAPORATION'],3:['INFLOW','RESERVOIR LEVEL','EVAPORATION','RESERVOIR STORAGE']}
def rf(a,b,c,s):
    m=RandomForestRegressor(n_estimators=100,max_depth=10,max_features='sqrt',random_state=s).fit(a,b)
    return m.predict(c),m.feature_importances_
def ann(a,b,c,s):
    sx=StandardScaler().fit(a); mu,sd=b.mean(),b.std()
    m=MLPRegressor(hidden_layer_sizes=(64,32),activation='relu',solver='adam',learning_rate_init=0.01,max_iter=2000,early_stopping=True,validation_fraction=0.2,n_iter_no_change=50,random_state=s).fit(sx.transform(a),(b-mu)/sd)
    return m.predict(sx.transform(c))*sd+mu,None
def poly(u,v): return np.c_[np.ones_like(u),u,v,u*u,v*v,u*v]
def gmdh(a,b,c,s,layers=4,keep=6):
    sx=StandardScaler().fit(a); A=sx.transform(a); C=sx.transform(c)
    mu,sd=b.mean(),b.std(); t=(b-mu)/sd
    tr,va=train_test_split(np.arange(len(t)),test_size=0.25,random_state=s)
    best=(np.inf,None)
    for L in range(layers):
        cand=[]
        for i,j in itertools.combinations(range(A.shape[1]),2):
            w=np.linalg.lstsq(poly(A[tr,i],A[tr,j]),t[tr],rcond=None)[0]
            pa=poly(A[:,i],A[:,j])@w; pc=np.clip(poly(C[:,i],C[:,j])@w,-5,10)
            cand.append((np.mean((pa[va]-t[va])**2),pa,pc))
        cand.sort(key=lambda z:z[0])
        if cand[0][0]>=best[0]: break
        best=(cand[0][0],cand[0][2])
        top=cand[:keep]
        # carry the original inputs forward alongside the best neurons
        A=np.c_[np.column_stack([z[1] for z in top]),sx.transform(a)]
        C=np.c_[np.column_stack([z[2] for z in top]),sx.transform(c)]
    return best[1]*sd+mu,None
out={};imp={}
for sc,cols in SC.items():
    X=d[cols].values
    for name,f in [('RF',rf),('ANN',ann),('GMDH',gmdh)]:
        R=[];I=[]
        for s in range(100):
            a,c,b,t=train_test_split(X,y,test_size=0.3,random_state=s)
            p,fi=f(a,b,c,s)
            R.append((r2_score(t,p),mean_squared_error(t,p),mean_squared_error(t,p)**.5,mean_absolute_error(t,p)))
            if fi is not None: I.append(fi)
        R=np.array(R)
        out[f'{name}{sc}']=dict(mean=R.mean(0).tolist(),sd=R.std(0,ddof=1).tolist(),median_r2=float(np.median(R[:,0])))
        if I: imp[sc]=dict(zip(cols,np.mean(I,0).tolist()))
        # chronological check: first 70 % train, last 30 % test
        k=int(len(y)*.7); p,_=f(X[:k],y[:k],X[k:],0)
        out[f'{name}{sc}']['chrono']=(r2_score(y[k:],p),mean_squared_error(y[k:],p))
        m=out[f'{name}{sc}']; print(name,sc,'R2 %.4f±%.4f MSE %.0f±%.0f RMSE %.0f MAE %.0f'%(m['mean'][0],m['sd'][0],m['mean'][1],m['sd'][1],*m['mean'][2:]),'median',round(m['median_r2'],4),'chrono R2 %.3f'%m['chrono'][0],flush=True)
print(imp)
json.dump(dict(out=out,imp=imp),open(sys.argv[2],'w'))
st=d[['INFLOW','RESERVOIR LEVEL','RESERVOIR STORAGE','EVAPORATION','RELEASE (OUTFLOW)']].agg(['min','max','mean','count']).T; print(st)
d['y']=d['Year'].ffill(); d['m']=np.arange(len(d))%12
print(d.groupby('m')[['INFLOW','RESERVOIR STORAGE','EVAPORATION','RESERVOIR LEVEL','RELEASE (OUTFLOW)']].mean().round(1).to_string())
