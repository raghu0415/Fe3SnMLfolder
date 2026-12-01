from common import *
from scipy.stats import spearmanr
yb=0.5*S_R+0.25*S_E+0.25*S_X
rows=[]
for a in range(1,8):
  for b in range(1,10-a):
    for c in range(1,10-a-b):
      d=10-a-b-c
      if d<1: continue
      w=(a/10,b/10,c/10,d/10); y=0.5*rheed(w).values+0.25*S_E+0.25*S_X
      m=[]
      for sd in [0,1,42]:
        mu,ei,imp=landscape(y,sd); j=np.unravel_index(mu.argmax(),mu.shape); m.append((FR[j],P[j],imp[1]>=imp.max()))
      m=np.array(m,dtype=float)
      rows.append(dict(side=w[0],width=w[1],center=w[2],var=w[3],rho=spearmanr(y,yb)[0],best=df.File[np.argmax(y)][:4],
        mu_fr=m[:,0].mean(),mu_P=m[:,1].mean(),powertop=m[:,2].mean()))
R=pd.DataFrame(rows); R.to_csv("sweep_eq2.csv",index=False)
print(len(R)); print("rho min %.2f median %.2f"%(R.rho.min(),R.rho.median()))
print("mu P %.2f-%.2f flux %.2f-%.2f"%(R.mu_P.min(),R.mu_P.max(),R.mu_fr.min(),R.mu_fr.max()))
print("in box: %.2f"%((R.mu_P.between(3.3,3.9)&R.mu_fr.between(0.65,0.95)).mean()))
print(R.best.value_counts().to_dict(), "power top", R.powertop.mean())
