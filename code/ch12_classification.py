#!/usr/bin/env python3
"""Original classification figures and numerical evidence; NumPy/Matplotlib only."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
from matplotlib.colors import ListedColormap
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'book/figures/ch12';OUT.mkdir(parents=True,exist_ok=True)
RESULT=ROOT/'build/results';RESULT.mkdir(parents=True,exist_ok=True)
SEED=20261202;rng=np.random.default_rng(SEED)
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
blue='#176390';orange='#cc651b';green='#26874b'
def close(a,b,atol=1e-9):np.testing.assert_allclose(a,b,atol=atol,rtol=1e-8)
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),bbox_inches='tight');plt.close(fig)
def sigmoid(z):
 z=np.asarray(z,dtype=float);out=np.empty_like(z);pos=z>=0;out[pos]=1/(1+np.exp(-z[pos]));ez=np.exp(z[~pos]);out[~pos]=ez/(1+ez);return out
def bce(z,y):
 z=np.asarray(z,dtype=float);return np.maximum(z,0)-np.asarray(y)*z+np.log1p(np.exp(-np.abs(z)))
def softmax(z):
 z=np.asarray(z,dtype=float);shift=z-np.max(z,axis=-1,keepdims=True);e=np.exp(shift);return e/e.sum(axis=-1,keepdims=True)
def categorical_loss(z,y):
 """Observed class y is a zero-based integer index (textbook class k maps to k-1)."""
 z=np.asarray(z,dtype=float)
 if z.ndim!=1 or z.size==0 or not np.isfinite(z).all():raise ValueError('Use a finite nonempty logit vector')
 if not isinstance(y,(int,np.integer)) or isinstance(y,(bool,np.bool_)) or not 0<=y<len(z):raise ValueError('Class index must be an integer from 0 to K-1')
 m=z.max();return (m-z[y])+np.log(np.exp(z-m).sum())
def probability_vector(p):
 p=np.asarray(p,dtype=float)
 if p.ndim!=1 or p.size==0 or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1,atol=1e-12,rtol=0):
  raise ValueError('Use a finite nonnegative probability vector summing to one')
 return p
def entropy(p):
 p=probability_vector(p);a=p>0;return float(-np.sum(p[a]*np.log(p[a])))
def kl(p,q):
 p=probability_vector(p);q=probability_vector(q)
 if p.shape!=q.shape:raise ValueError('Probability vectors must have matching shapes')
 a=p>0
 if np.any(q[a]==0):return float('inf')
 return float(np.sum(p[a]*np.log(p[a]/q[a])))
def objective(theta,A,y,lam=0):
 p=sigmoid(A@theta);mask=np.ones(len(theta));mask[0]=0
 return float(bce(A@theta,y).mean()+lam/2*np.sum(theta[1:]**2)),A.T@(p-y)/len(y)+lam*mask*theta

def fit(A,y,lam=0,tol=1e-9,max_iter=20000):
 theta=np.zeros(A.shape[1]);smooth=np.linalg.norm(A,2)**2/(4*len(y))+lam;eta=1/smooth
 for iteration in range(max_iter+1):
  loss,g=objective(theta,A,y,lam);gn=float(np.linalg.norm(g))
  if gn<=tol:break
  if iteration==max_iter:raise RuntimeError('Gradient tolerance not reached')
  theta-=eta*g
 return theta,{'updates':iteration,'gradient_norm':gn,'tolerance':tol,'termination':'gradient tolerance','step_size':eta,'objective':loss}

def confusion(y,score,threshold=.5):
 pred=score>=threshold;y=np.asarray(y).astype(bool)
 return {'TP':int(np.sum(pred&y)),'FN':int(np.sum(~pred&y)),'FP':int(np.sum(pred&~y)),'TN':int(np.sum(~pred&~y))}
def roc(y,scores):
 order=np.argsort(-scores,kind='stable');ys=y[order];ss=scores[order];last=np.r_[np.flatnonzero(np.diff(ss)!=0),len(ss)-1]
 tp=np.r_[0,np.cumsum(ys)[last]];fp=np.r_[0,np.cumsum(1-ys)[last]]
 return fp/(len(y)-y.sum()),tp/y.sum(),tp,fp

def auc(y,scores):
 # Undefined for a single class; callers can record None as JSON null.
 y,scores=np.asarray(y),np.asarray(scores,dtype=float)
 if y.ndim!=1 or y.size==0 or scores.shape!=y.shape or not np.isin(y,[0,1]).all() or not np.isfinite(scores).all():
  raise ValueError('Use matching finite scores and binary label vectors')
 if np.all(y==0) or np.all(y==1):return None
 # Rank definition with average ranks for ties, rather than independent-pair uncertainty.
 order=np.argsort(scores,kind='stable');s=scores[order];ranks=np.empty(len(s));i=0
 while i<len(s):
  j=i+1
  while j<len(s) and s[j]==s[i]:j+=1
  ranks[order[i:j]]=(i+1+j)/2;i=j
 npos=int(y.sum());nneg=len(y)-npos
 return float((ranks[y==1].sum()-npos*(npos+1)/2)/(npos*nneg))
def scores_summary(y,z):
 p=sigmoid(z);return {'log_loss':float(bce(z,y).mean()),'binary_Brier':float(np.mean((p-y)**2)),'ROC_AUC':auc(y,z),'ROC_AUC_status':'defined' if np.any(y==0) and np.any(y==1) else 'undefined: test sample contains only one class','confusion_at_half':confusion(y,p)}

# Exact small-data and analytic derivative checks.
t=np.array([-2.,-1,1,2]);A=np.c_[np.ones(4),t];y=np.array([0.,1,0,1]);zero=np.zeros(2)
loss,g=objective(zero,A,y);H=A.T@A/16;close(g,[0,-.25]);close(H,[[.25,0],[0,.625]]);newton=-np.linalg.solve(H,g);close(newton,[0,.4]);small,small_diag=fit(A,y)
close(sigmoid(A@small).mean(),y.mean(),atol=1e-8)
probe=np.array([.3,-.7]);step=1e-5;eye=np.eye(2);fd=np.array([(objective(probe+step*v,A,y)[0]-objective(probe-step*v,A,y)[0])/(2*step) for v in eye]);close(fd,objective(probe,A,y)[1],atol=1e-8)
p=sigmoid(A@probe);analytic=A.T@(p[:,None]*(1-p[:,None])*A)/4;numeric=np.column_stack([(objective(probe+step*v,A,y)[1]-objective(probe-step*v,A,y)[1])/(2*step) for v in eye]);close(analytic,numeric,atol=1e-8)
extreme=np.array([-1000.,1000.]);close(bce(extreme,[0,1]),[0,0]);close(bce(extreme,[1,0]),[1000,1000]);assert np.all(np.isfinite(sigmoid(extreme)))
z=np.array([np.log(2),0,-np.log(2)]);p=softmax(z);close(p,[4/7,2/7,1/7]);close(softmax(z+1000),p);target=np.array([0.,1,0]);J=np.diag(p)-np.outer(p,p);close(J@np.ones(3),0);assert np.linalg.eigvalsh(J).min()>-1e-12
fd=np.array([(categorical_loss(z+step*v,1)-categorical_loss(z-step*v,1))/(2*step) for v in np.eye(3)]);close(fd,p-target,atol=1e-8)
Z=rng.normal(size=(7,3));AA=rng.normal(size=(7,2));W=rng.normal(size=(2,3));yy=np.arange(7)%3;YY=np.eye(3)[yy];grad=AA.T@(softmax(AA@W)-YY)/7;v=rng.normal(size=W.shape)
def batchloss(W):return np.mean([categorical_loss(row,c) for row,c in zip(AA@W,yy)])
close((batchloss(W+step*v)-batchloss(W-step*v))/(2*step),np.sum(grad*v),atol=1e-8)
p08=np.array([.8,.2]);q06=np.array([.6,.4]);H08=entropy(p08);CE=float(-p08@np.log(q06));close(CE-H08,kl(p08,q06));assert kl([1,0],[0,1])==float('inf');close(kl([1,0],[1,0]),0)
for _ in range(200):
 pp=rng.dirichlet(np.ones(5));qq=rng.dirichlet(np.ones(5));assert kl(pp,qq)>=-1e-12;assert 0<=entropy(pp)<=np.log(5)+1e-12
joint=np.array([[.45,.05],[.05,.45]]);mi=kl(joint.ravel(),np.full(4,.25));close(mi,np.log(2)-entropy([.1,.9]))
close(4*.2/(4*.2+.8),.5);close((4/9)/(1+4/9),4/13)
ys=np.array([1,0,1,0,1,0,0,1]);ss=np.array([.9,.8,.7,.6,.4,.3,.2,.1]);close(auc(ys,ss),9/16);pair=np.mean([(a>b)+.5*(a==b) for a in ss[ys==1] for b in ss[ys==0]]);close(auc(ys,ss),pair);close(auc(np.array([1,0]),np.array([.5,.5])),.5)
fpr_small,tpr_small,_,_=roc(ys,ss);close(np.sum(np.diff(fpr_small)*(tpr_small[1:]+tpr_small[:-1])/2),pair)
close(np.diag(p)-np.outer(p,p),np.array([[12,-8,-4],[-8,10,-2],[-4,-2,6]])/49)
close(categorical_loss([1001,1000,999],1),1+np.log(1+np.exp(-1)+np.exp(-2)))
close(entropy([.5,.25,.25]),1.5*np.log(2))
# Fitted binary experiment: independent observations with fixed sample roles.
def sample(n):
 X=rng.normal(size=(n,2));Az=np.c_[np.ones(n),X];truth=Az@np.array([-.8,1.4,-.9]);Y=rng.binomial(1,sigmoid(truth));return X,Y,truth
Xtr,ytr,_=sample(600);Xva,yva,_=sample(400);Xca,yca,_=sample(400);Xte,yte,ztrue=sample(3000)
mean=Xtr.mean(axis=0);scale=Xtr.std(axis=0);assert np.all(scale>0)
def design(X):return np.c_[np.ones(len(X)),(X-mean)/scale]
Atr,Ava,Aca,Ate=map(design,[Xtr,Xva,Xca,Xte]);grid=[0,.001,.01,.1];candidates=[];models=[]
for lam in grid:
 th,diag=fit(Atr,ytr,lam);val=float(bce(Ava@th,yva).mean());models.append(th);candidates.append({'lambda':lam,'validation_log_loss':val,'solver':diag})
best=int(np.argmin([c['validation_log_loss'] for c in candidates]));theta=models[best]
# Coefficients remain frozen; no refit or test-based choices.
zcal=2.5*(Aca@theta);ztest=2.5*(Ate@theta);temps=np.unique(np.r_[np.geomspace(.25,4,401),1.]);calloss=np.array([bce(zcal/T,yca).mean() for T in temps]);T=float(temps[np.argmin(calloss)]);before=scores_summary(yte,ztest);after=scores_summary(yte,ztest/T);close(before['ROC_AUC'],after['ROC_AUC']);assert before['confusion_at_half']==after['confusion_at_half']
# A decision rule fixed by costs, not selected using test outcomes.
cost_comparison={'threshold':.2,'false_positive_cost':1,'false_negative_cost':4}
for name,logits in [('before',ztest),('after',ztest/T)]:
 counts=confusion(yte,sigmoid(logits),threshold=.2)
 cost_comparison[name]={'confusion':counts,'mean_cost':(counts['FP']+4*counts['FN'])/len(yte)}
cost_comparison['changed_decisions']=int(np.sum((sigmoid(ztest)>=.2)!=(sigmoid(ztest/T)>=.2)))
# The imposed distortion is experimental, not an assumed property of all fitted classifiers.

# Six original figures.
zz=np.linspace(-6,6,401);fig,axes=plt.subplots(1,2,figsize=(7.6,3.25));axes[0].plot(zz,sigmoid(zz),color=blue);axes[0].axhline(.5,color='gray',ls=':',lw=.8);axes[0].set(xlabel='Logit z',ylabel='Predicted positive probability',title='Logistic sigmoid',ylim=(-.03,1.03))
for label,col in [(1,blue),(0,orange)]:axes[1].plot(zz,bce(zz,label),label=f'Observed label y = {label}',color=col)
axes[1].set(xlabel='Logit z',ylabel='Log loss (nats)',title='Binary log loss');axes[1].legend(fontsize=8);fig.tight_layout();save(fig,'binary')
fig,ax=plt.subplots(figsize=(7.6,4));xx=np.linspace(-3,3,150);gx,gy=np.meshgrid(xx,xx);points=np.c_[gx.ravel(),gy.ravel()];prob=sigmoid(design(points)@theta).reshape(gx.shape);cf=ax.contourf(gx,gy,prob,levels=np.linspace(0,1,11),cmap='Blues',alpha=.65);lines=ax.contour(gx,gy,prob,levels=[.2,.5,.8],colors='black',linewidths=.8);labels=ax.clabel(lines,inline=True,fontsize=9,fmt='p = %.1f');[label.set_bbox(dict(facecolor='white',edgecolor='none',alpha=.85,pad=.8)) for label in labels];ax.scatter(Xtr[ytr==0,0],Xtr[ytr==0,1],marker='o',s=12,facecolors='none',edgecolors=blue,alpha=.6,label='Observed class 0');ax.scatter(Xtr[ytr==1,0],Xtr[ytr==1,1],marker='x',s=12,color=orange,alpha=.65,label='Observed class 1');ax.set(xlim=(-3,3),ylim=(-3,3),xlabel='Original synthetic feature x₁',ylabel='Original synthetic feature x₂',title='Fitted probabilities and observed labels');fig.colorbar(cf,ax=ax,label='Predicted probability');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,fontsize=8.5);fig.tight_layout();save(fig,'boundary')
fig,axes=plt.subplots(1,2,figsize=(7.6,3.5));g=np.linspace(-2,2,151);gx,gy=np.meshgrid(g,g);regions=np.argmax(np.stack([gx,gy,-gx-gy],axis=-1),axis=-1);axes[0].contourf(gx,gy,regions,levels=[-.5,.5,1.5,2.5],cmap=ListedColormap(['#b8d4e4','#efc1a4','#bfddbc']));axes[0].contour(gx,gy,regions,levels=[.5,1.5],colors='white',linewidths=.4);axes[0].text(1.25,0,'Class 1',ha='center');axes[0].text(-.2,1.2,'Class 2');axes[0].text(-1.5,-1.4,'Class 3');axes[0].axhline(.4,color='black',ls='--',lw=.8);axes[0].set(xlabel='x₁',ylabel='x₂',title='Scores: x₁, x₂, −x₁−x₂');sliceP=softmax(np.c_[g,np.full_like(g,.4),-g-.4]);
for k,col in enumerate([blue,orange,green]):axes[1].plot(g,sliceP[:,k],color=col,label=f'Class {k+1}')
axes[1].set(xlabel='x₁ along x₂ = 0.4',ylabel='Predicted probability',ylim=(0,1));axes[1].legend(fontsize=8);fig.tight_layout();save(fig,'multiclass')
fig,axes=plt.subplots(1,2,figsize=(7.6,3.25));pp=np.linspace(.0001,.9999,500);hh=-pp*np.log(pp)-(1-pp)*np.log1p(-pp);axes[0].plot(pp,hh,color=blue);axes[0].set(xlabel='Bernoulli probability p',ylabel='Entropy (nats)',title='Uncertainty in a label');qq=np.linspace(.01,.99,300);ce=-.8*np.log(qq)-.2*np.log1p(-qq);axes[1].plot(qq,ce,color=blue,label='Expected log loss');axes[1].axhline(H08,color=orange,ls='--',label='True entropy');axes[1].axvline(.8,color='gray',ls=':',lw=.8);axes[1].set(xlabel='Reported probability q',ylabel='Nats',title='True probability p = 0.8',ylim=(0,2.1));axes[1].legend(fontsize=8);fig.tight_layout();save(fig,'information')
fpr,tpr,tp,fp=roc(yte,ztest);close(np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2),auc(yte,ztest));prec=np.divide(tp,tp+fp,out=np.ones_like(tp,dtype=float),where=tp+fp>0);fig,axes=plt.subplots(1,3,figsize=(7.6,3));axes[0].plot(fpr,tpr,color=blue);axes[0].plot([0,1],[0,1],':',color='gray');axes[0].set(xlabel='False-positive rate',ylabel='True-positive rate',title='Test ROC',xlim=(0,1),ylim=(0,1));axes[1].step(tpr,prec,where='post',color=blue);axes[1].axhline(yte.mean(),color='gray',ls=':');axes[1].set(xlabel='Recall',ylabel='Precision',title='Test precision–recall',xlim=(0,1),ylim=(0,1));preval=np.linspace(.001,.5,300);axes[2].plot(preval,.8*preval/(.8*preval+.1*(1-preval)),color=orange);axes[2].scatter([.01,.1],[8/107,8/17],color=orange,s=15);axes[2].set(xlabel='Positive prevalence',ylabel='Precision',title='Fixed TPR .8, FPR .1',ylim=(0,1));fig.tight_layout();save(fig,'metrics')
# Reliability bins have counts; intervals are omitted, not presented as exact calibration.
fig,axes=plt.subplots(1,2,figsize=(7.6,3.5));bin_records={};edges=np.linspace(0,1,11)
for ax,name,logits in zip(axes,['Distorted logits','After calibration'],[ztest,ztest/T]):
 probs=sigmoid(logits);idx=np.minimum(np.searchsorted(edges,probs,side='right')-1,9);records=[]
 for b in range(10):
  hit=idx==b
  if hit.any():records.append({'count':int(hit.sum()),'mean_probability':float(probs[hit].mean()),'positive_fraction':float(yte[hit].mean())})
 bx=[r['mean_probability'] for r in records];by=[r['positive_fraction'] for r in records];ax.plot([0,1],[0,1],':',color='gray');ax.plot(bx,by,'o-',color=blue,ms=4)
 for r in records:ax.annotate(str(r['count']),(r['mean_probability'],r['positive_fraction']),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
 ax.set(xlabel='Mean predicted probability',ylabel='Observed positive fraction',title=name,xlim=(-.03,1.03),ylim=(-.03,1.08));bin_records[name]=records
fig.suptitle('Ten equal-width bins; numbers show test counts',fontsize=10.5);fig.tight_layout();save(fig,'calibration')
result={'fixed_cost_comparison':cost_comparison,'seed':SEED,'checks':'passed','small_fit':{'coefficients':small.tolist(),'diagnostics':small_diag,'first_Newton_step':newton.tolist(),'loss_at_zero':loss},'finite_examples':{'running_probability':float(sigmoid(.5)),'running_odds':float(np.exp(.5)),'entropy_p08':H08,'cross_entropy_p08_q06':CE,'KL_p08_q06':kl(p08,q06),'KL_p08_q05':kl(p08,[.5,.5]),'KL_p05_q08':kl([.5,.5],p08),'mutual_information_flip_01':mi,'softmax_probabilities':p.tolist(),'softmax_class2_loss':categorical_loss(z,1),'pairwise_AUC_example':pair,'precision_at_prevalence_01':8/17,'precision_at_prevalence_001':8/107},'experiment':{'sizes':{'train':600,'validation':400,'calibration':400,'test':3000},'generation':'X iid N(0,I2); Y conditional Bernoulli(sigmoid(-.8+1.4*x1-.9*x2))','training_mean':mean.tolist(),'training_scale_ddof0':scale.tolist(),'candidates':candidates,'selected_lambda':grid[best],'coefficient_policy':'frozen training fit after validation selection; no development refit','coefficients':theta.tolist(),'imposed_logit_multiplier':2.5,'temperature_grid':{'lower':.25,'upper':4,'count':len(temps),'includes_one':True},'chosen_temperature':T,'calibration_loss_before':float(bce(zcal,yca).mean()),'calibration_loss_after':float(bce(zcal/T,yca).mean()),'test_before':before,'test_after':after,'test_oracle':scores_summary(yte,ztrue),'test_prevalence':float(yte.mean()),'reliability_bins':bin_records,'uncertainty':'one fixed-seed independent-observation experiment; no universal improvement claim or pairwise iid error bars'}}
# p was overwritten only by the explicit softmax example after binary derivative checks.
(RESULT/'ch12.json').write_text(json.dumps(with_environment(result,__file__),indent=2)+'\n');print(json.dumps(result,indent=2))
