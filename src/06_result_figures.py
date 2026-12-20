"""ROC and calibration figures (Figures 4 and 5). Version 2 adds the two-model ensemble (XGBoost + LLM) and TIFF output."""
import numpy as np, pandas as pd, glob, re, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score as A
from sklearn.linear_model import LogisticRegression as LR
from sklearn.calibration import calibration_curve
from paths import COHORT, PRED, FIGURES
c=pd.read_csv(COHORT).set_index('PatientID'); b=pd.read_csv(PRED/'baselines.csv').set_index('PatientID')
D=c[['died','fold']].join(b['XGB tuned (nested)'].rename('xgb'))
for f in glob.glob(str(PRED/'ft_*_fold*.csv')):
    run=re.sub(r'(sbu_)?ft_','',f.split('/')[-1]).rsplit('_fold',1)[0]
    s=pd.read_csv(f).set_index('PatientID').score.rename(run); D[run]=D.get(run,pd.Series(index=D.index,dtype=float)).fillna(s)
y=D.died.values; F=D.fold.values
lg=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
S={'XGB':lg(D.xgb.values),'LLM':D.LLM_record.values,'VR':D.VLM_record.values,'VX':D.VLM_xray.values,'VRX':D.VLM_record_xray.values}
def stack(ks):
    X=np.column_stack([S[k] for k in ks]); o=np.zeros(len(y))
    for f in sorted(set(F)): o[F==f]=LR(max_iter=1000).fit(X[F!=f],y[F!=f]).predict_proba(X[F==f])[:,1]
    return o
cal={k:stack([k]) for k in S}; ens=stack(['XGB','LLM','VR','VX']); two=stack(['XGB','LLM'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(figsize=(4.6,4.4),dpi=220)
for k,lab,col,ls in [('XGB','XGBoost (record)','#1f3864','-'),('LLM','Fine-tuned LLM (record)','#c55a11','-'),('VR','Fine-tuned VLM (record)','#548235','--'),('VRX','Fine-tuned VLM (record + X-ray)','#7030a0',':'),('VX','Fine-tuned VLM (X-ray only)','#7f7f7f','-.')]:
    fp,tp,_=roc_curve(y,S[k]); ax.plot(fp,tp,ls,color=col,lw=1.4,label=f'{lab}, AUC {A(y,S[k]):.3f}')
fp,tp,_=roc_curve(y,two); ax.plot(fp,tp,'-.',color='#bf9000',lw=1.6,label=f'Stacked XGBoost + LLM, AUC {A(y,two):.3f}')
fp,tp,_=roc_curve(y,ens); ax.plot(fp,tp,'-',color='#c00000',lw=2,label=f'Stacked four-model ensemble, AUC {A(y,ens):.3f}')
ax.plot([0,1],[0,1],color='#bfbfbf',lw=.8); ax.set_xlabel('1 − Specificity'); ax.set_ylabel('Sensitivity'); ax.legend(fontsize=6.6,loc='lower right',frameon=False)
ax.set_xlim(0,1); ax.set_ylim(0,1); fig.tight_layout(); fig.savefig(FIGURES/'fig_roc.png'); fig.savefig(FIGURES/"fig_roc.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
fig,ax=plt.subplots(figsize=(4.6,4.4),dpi=220)
for p,lab,col,mk in [(cal['XGB'],'XGBoost (recalibrated)','#1f3864','o'),(cal['LLM'],'Fine-tuned LLM (recalibrated)','#c55a11','s'),(two,'Stacked XGBoost + LLM','#bf9000','D'),(ens,'Four-model ensemble','#c00000','^')]:
    t,pr=calibration_curve(y,p,n_bins=8,strategy='quantile'); ax.plot(pr,t,marker=mk,ms=4,color=col,lw=1.3,label=lab)
ax.plot([0,1],[0,1],color='#bfbfbf',lw=.8); ax.set_xlabel('Predicted risk of in-hospital death'); ax.set_ylabel('Observed proportion'); ax.legend(fontsize=7,frameon=False); ax.set_xlim(0,1); ax.set_ylim(0,1)
fig.tight_layout(); fig.savefig(FIGURES/'fig_cal.png'); fig.savefig(FIGURES/"fig_cal.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"}); print('ok', A(y,ens))
