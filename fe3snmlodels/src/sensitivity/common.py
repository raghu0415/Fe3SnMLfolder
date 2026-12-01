import numpy as np, pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import norm
from scipy.ndimage import gaussian_filter
from pathlib import Path
D=str(Path(__file__).resolve().parents[2]/"data"/"processed")+"/"
df=pd.read_csv(D+"active_learning_data.csv")  # eds already imputed
FEAT=["flux_ratio","filamentpower","Sub_RHEED_Master"]
cols=["cfwhm","lfwhm","rfwhm","mean_width","curve_variance","subcfwhm","sublfwhm","subrfwhm","submean_width","subcurve_variance"]
s=pd.DataFrame(MinMaxScaler().fit_transform(df[cols]),columns=cols)
side=(s.lfwhm+s.rfwhm)/2
def rheed(w=(0.4,0.2,0.2,0.2)):
    return (1-(side*w[0]+s.mean_width*w[1]+s.cfwhm*w[2]+s.curve_variance*w[3]))*100
S_R=rheed().values
S_E=(np.exp(-((df.eds-3.0)**2)/(2*0.5**2))*100).values
S_X=(np.exp(-(df.xrd**2)/(2*1.5**2))*100).values
X=df[FEAT].values
FR_MIN,FR_MAX=0.42,1.34; P_MIN,P_MAX=3.06,4.75
fr=np.linspace(FR_MIN,FR_MAX,120); p=np.linspace(P_MIN,P_MAX,120)
FR,P=np.meshgrid(fr,p)
G=np.c_[FR.ravel(),P.ravel(),np.full(FR.size,df.Sub_RHEED_Master.max())]
def landscape(y,seed=42):
    rf=RandomForestRegressor(n_estimators=100,max_depth=3,random_state=seed).fit(X,y)
    tp=np.array([t.predict(G) for t in rf.estimators_])
    mu=tp.mean(0); sg=tp.std(0); imp=mu-y.max()
    with np.errstate(divide="ignore",invalid="ignore"):
        Z=imp/sg; ei=imp*norm.cdf(Z)+sg*norm.pdf(Z)
    ei[sg==0]=0
    ei=gaussian_filter(ei.reshape(FR.shape),sigma=6*120/300)
    return mu.reshape(FR.shape),ei,rf.feature_importances_
