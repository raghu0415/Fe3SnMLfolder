from common import *
import warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from sklearn.model_selection import LeaveOneOut
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
Xs=(X-X.mean(0))/(X.std(0)+1e-8)
SEEDS=[0,1,2,3,42]
def loo(model_fn,y):
    pr=np.zeros_like(y)
    for tr,te in LeaveOneOut().split(Xs):
        pr[te]=model_fn().fit(Xs[tr],y[tr]).predict(Xs[te])
    return np.abs(pr-y).mean()
yb=0.5*S_R+0.25*S_E+0.25*S_X
mub,eib,_=landscape(yb,42)
plat_b=mub>=np.quantile(mub,0.9)
rows=[]
step=0.05
for a in np.arange(0,1+1e-9,step):
  for b in np.arange(0,1-a+1e-9,step):
    c=1-a-b; y=a*S_R+b*S_E+c*S_X
    rec=dict(wR=round(a,2),wE=round(b,2),wX=round(c,2),rho=spearmanr(y,yb)[0],best=df.File[np.argmax(y)][:4])
    mus,eis,imps,jac=[],[],[],[]
    for sd in SEEDS:
        mu,ei,imp=landscape(y,sd)
        i=np.unravel_index(ei.argmax(),ei.shape); j=np.unravel_index(mu.argmax(),mu.shape)
        mus.append((FR[j],P[j])); eis.append((FR[i],P[i])); imps.append(imp)
        pl=mu>=np.quantile(mu,0.9); jac.append((pl&plat_b).sum()/(pl|plat_b).sum())
    mus=np.array(mus); eis=np.array(eis); imps=np.array(imps)
    rec.update(mu_fr=mus[:,0].mean(),mu_P=mus[:,1].mean(),mu_P_sd=mus[:,1].std(),mu_fr_sd=mus[:,0].std(),
               ei_fr=eis[:,0].mean(),ei_P=eis[:,1].mean(),jacc=np.mean(jac),
               imp_fr=imps[:,0].mean(),imp_P=imps[:,1].mean(),imp_sub=imps[:,2].mean())
    rows.append(rec)
R=pd.DataFrame(rows)
# RF vs GPR on a coarser 0.1 grid (GPR is slow-ish)
mae=[]
for _,r in R.iterrows():
    if round(r.wR*10,6)%1==0 and round(r.wE*10,6)%1==0:
        y=r.wR*S_R+r.wE*S_E+r.wX*S_X
        mae.append(dict(wR=r.wR,wE=r.wE,wX=r.wX,
          rf=loo(lambda:RandomForestRegressor(n_estimators=100,max_depth=3,random_state=42),y),
          gpr=loo(lambda:GaussianProcessRegressor(kernel=Matern(nu=2.5)+WhiteKernel(noise_level=1),normalize_y=True,random_state=42),y)))
M=pd.DataFrame(mae)
R.to_csv("sweep_eq1.csv",index=False); M.to_csv("rf_vs_gpr.csv",index=False)
print(len(R),"weightings")
