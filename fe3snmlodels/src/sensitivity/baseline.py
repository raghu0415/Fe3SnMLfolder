from common import *
from sklearn.model_selection import LeaveOneOut
y=0.5*S_R+0.25*S_E+0.25*S_X
print("max |recomputed - csv|:",np.abs(y-df.Score_Holistic).max())
# LOOCV as in activeloopei4 (scaled X)
Xs=(X-X.mean(0))/(X.std(0)+1e-8); pr=np.zeros_like(y)
for tr,te in LeaveOneOut().split(Xs):
    pr[te]=RandomForestRegressor(n_estimators=100,max_depth=3,random_state=42).fit(Xs[tr],y[tr]).predict(Xs[te])
print("LOOCV MAE:",np.abs(pr-y).mean())
print("abs err runs 18-21:",np.abs(pr-y)[-4:].round(1))
mu,ei,imp=landscape(y)
i=np.unravel_index(ei.argmax(),ei.shape); j=np.unravel_index(mu.argmax(),mu.shape)
print("EI target: flux %.2f power %.2f"%(FR[i],P[i]))
print("mu max: flux %.2f power %.2f"%(FR[j],P[j]))
rfs=RandomForestRegressor(n_estimators=100,max_depth=3,random_state=42).fit(Xs,y)
print("importance flux,power,sub:",rfs.feature_importances_.round(2))
print(pd.DataFrame({"file":df.File.str[:4],"R":S_R.round(0),"E":S_E.round(0),"X":S_X.round(0),"tot":y.round(1),"fr":df.flux_ratio.round(2),"P":df.filamentpower.round(2)}).sort_values("tot",ascending=False).to_string())
print("corr R,E,X:\n",np.corrcoef([S_R,S_E,S_X]).round(2))
