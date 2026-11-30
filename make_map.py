# Location sketch plotted from approximate coordinates (own work; no boundaries or rivers).
import numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=[('Nangal Dam',31.39,76.37,'^',(-6,4),'right'),('Bilaspur',31.34,76.76,'o',(5,-3),'left'),('Shimla',31.10,77.17,'o',(5,-3),'left'),('Rupnagar',30.97,76.53,'o',(-6,-3),'right'),('Chandigarh',30.73,76.78,'o',(5,-3),'left'),('Delhi',28.61,77.21,'o',(-6,-3),'right')]
fig,ax=plt.subplots(figsize=(3.4,3.6),layout='constrained')
for n,la,lo,m,off,ha in P:
    ax.plot(lo,la,m,color='#333',ms=4)
    ax.annotate(n,(lo,la),xytext=off,textcoords='offset points',fontsize=7,ha=ha)
ax.plot(76.43,31.41,'*',color='#c0392b',ms=12)
ax.annotate('Bhakra Dam\n31.41° N, 76.43° E',(76.43,31.41),xytext=(12,16),textcoords='offset points',fontsize=7.5,fontweight='bold',arrowprops=dict(arrowstyle='-',lw=0.6))
ax.set_xlim(75.2,78);ax.set_ylim(28.3,32.1);ax.set_aspect(1/np.cos(np.radians(30.2)))
ax.set_xlabel('Longitude (° E)',fontsize=8);ax.set_ylabel('Latitude (° N)',fontsize=8);ax.tick_params(labelsize=7);ax.grid(alpha=0.25)
fig.savefig('figures/location.pdf')
