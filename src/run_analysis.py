"""Independent synthetic churn experiment; run from any directory."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, accuracy_score, recall_score, precision_score, ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.inspection import permutation_importance
ROOT=Path(__file__).resolve().parents[1]
def generate(n=6000):
    r=np.random.default_rng(42)
    d=pd.DataFrame({'tenure_months':r.integers(1,73,n),'monthly_fee':r.uniform(25,125,n).round(2),'outages_90d':r.poisson(2,n),'support_calls_90d':r.poisson(2,n),'late_payments_90d':r.binomial(3,.18,n),'annual_contract':r.binomial(1,.45,n),'usage_gb':r.gamma(3,25,n).round(1)})
    z=-2.1-.025*d.tenure_months+.018*(d.monthly_fee-65)+.32*d.outages_90d+.23*d.support_calls_90d+.45*d.late_payments_90d-.95*d.annual_contract+.65*((d.outages_90d>=4)&(d.support_calls_90d>=3))
    d['churn']=r.binomial(1,1/(1+np.exp(-z)))
    return d

def run():
    d=generate(); d.to_csv(ROOT/'data/customers.csv',index=False)
    X=d.drop(columns='churn'); y=d.churn
    a,t,b,u=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    a,v,b,w=train_test_split(a,b,test_size=.25,stratify=b,random_state=42)
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    specs={'baseline':(DummyClassifier(strategy='prior'),{}),'logistic':(make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),{'logisticregression__C':[.1,1,10]}),'forest':(RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1),{'max_depth':[4,8,None]}),'boosting':(HistGradientBoostingClassifier(random_state=42),{'max_leaf_nodes':[7,15,31]})}
    rows=[]; models={}
    for name,(model,grid) in specs.items():
        g=GridSearchCV(model,grid,scoring='average_precision',cv=cv,n_jobs=1).fit(a,b); models[name]=g.best_estimator_; rows.append({'model':name,'cv_ap':g.best_score_,'parameters':str(g.best_params_)})
    scores=pd.DataFrame(rows).sort_values('cv_ap',ascending=False); scores.to_csv(ROOT/'reports/model_cv_metrics.csv',index=False)
    name=scores.iloc[0].model; model=models[name]; pv=model.predict_proba(v)[:,1]; pt=model.predict_proba(t)[:,1]
    # Assumed offer cost $12, retained contribution $180, 25% intervention success among would-be churners.
    def value(y,p,threshold):
        selected=p>=threshold; return float((45*y.to_numpy()[selected]-12).sum())
    thresholds=np.r_[np.linspace(0,1,101),1.01]; vals=[value(w,pv,k) for k in thresholds]; threshold=float(thresholds[np.argmax(vals)])
    pred=pt>=threshold
    metrics={'model':name,'roc_auc':roc_auc_score(u,pt),'average_precision':average_precision_score(u,pt),'accuracy':accuracy_score(u,pred),'recall':recall_score(u,pred,zero_division=0),'precision':precision_score(u,pred,zero_division=0),'threshold':threshold,'holdout_value':value(u,pt,threshold),'contact_all_value':value(u,pt,0),'contact_none_value':0,'contacts':int(pred.sum())}
    pd.DataFrame([metrics]).to_csv(ROOT/'reports/holdout_metrics.csv',index=False)
    risk=pd.DataFrame({'risk':pd.cut(pt,[-.001,.2,.5,1],labels=['low','medium','high']),'actual':u.to_numpy(),'probability':pt}); risk.groupby('risk',observed=False).agg(customers=('actual','size'),observed_churn=('actual','mean'),mean_score=('probability','mean')).to_csv(ROOT/'reports/risk_segments.csv')
    imp=permutation_importance(model,t,u,scoring='average_precision',n_repeats=5,random_state=42); importance=pd.Series(imp.importances_mean,index=X.columns).sort_values(); importance.to_csv(ROOT/'reports/feature_importance.csv',header=['mean_ap_drop'])
    eda=a.assign(churn=b); tab=pd.crosstab(eda.annual_contract,eda.churn); chi,p,_,_=chi2_contingency(tab); pd.DataFrame([{'test':'contract vs churn (training only)','chi_square':chi,'p_value':p}]).to_csv(ROOT/'reports/hypothesis_test.csv',index=False)
    def save(name): plt.tight_layout(); plt.savefig(ROOT/'figures'/f'{name}.png',dpi=150); plt.close()
    eda.groupby('annual_contract').churn.mean().rename(index={0:'Flexible',1:'Annual'}).plot.bar(rot=0,title='Training churn by contract'); plt.ylabel('Churn proportion'); save('contract')
    scores.set_index('model').cv_ap.plot.bar(rot=0,title='Cross-validation average precision'); save('models')
    RocCurveDisplay.from_predictions(u,pt); save('roc_curve')
    ConfusionMatrixDisplay.from_predictions(u,pred); save('confusion_matrix')
    importance.plot.barh(title='Holdout permutation importance'); plt.xlabel('Mean average precision decrease'); save('importance')
    plt.plot(thresholds,vals); plt.axvline(threshold,linestyle='--'); plt.xlabel('Threshold'); plt.ylabel('Scenario net value ($)'); plt.title('Validation policy selection'); save('threshold')
    print(metrics); return metrics
if __name__=='__main__': run()
