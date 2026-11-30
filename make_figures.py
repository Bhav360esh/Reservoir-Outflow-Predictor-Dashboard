import pandas as pd,numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=pd.read_excel('dataset.xlsx',sheet_name='Dataset');d.columns=d.columns.str.strip()
d['y']=d['Year'].ffill().astype(int);d['m']=np.arange(len(d))%12+1
V=[('inflow','INFLOW','Inflow (MCM)'),('storage','RESERVOIR STORAGE','Reservoir storage (BCM)'),('evaporation','EVAPORATION','Evaporation (MCM)'),('level','RESERVOIR LEVEL','Reservoir level (m)')]
cols=[v[1] for v in V]+['RELEASE (OUTFLOW)']
for key,c,lab in V:
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.5),layout='constrained')
    for a,t,(name,g) in zip(ax,'abc',[('All months',d),('Yearly average',d.groupby('y')[cols].mean()),('Monthly average',d.groupby('m')[cols].mean())]):
        x,y=g[c],g['RELEASE (OUTFLOW)']
        a.scatter(x,y,s=9 if name=='All months' else 18,color='#2a6fbb',alpha=0.8,linewidths=0)
        a.set_title(f'({t}) {name}, r = {np.corrcoef(x,y)[0,1]:.2f}',fontsize=8)
        a.set_xlabel(lab,fontsize=7.5);a.tick_params(labelsize=7);a.grid(alpha=0.25)
        if name=='Monthly average':
            for m,xx,yy in zip(g.index,x,y):a.annotate('JFMAMJJASOND'[m-1],(xx,yy),fontsize=6,xytext=(2,2),textcoords='offset points')
    ax[0].set_ylabel('Release (outflow), MCM',fontsize=7.5)
    fig.savefig(f'figures/corr_{key}.pdf');print(key,[round(float(np.corrcoef(d[c],d['RELEASE (OUTFLOW)'])[0,1]),2)])
