#!/usr/bin/env python3
"""Regression identities, solver diagnostics, and disclosed synthetic experiments."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'book/figures/ch11';OUT.mkdir(parents=True,exist_ok=True)
RESULTS=ROOT/'build/results';RESULTS.mkdir(parents=True,exist_ok=True)
SEED=20261202
rng=np.random.default_rng(SEED)
plt.rcParams.update({'font.size':10.5,'axes.titlesize':10.5,'axes.spines.top':False,'axes.spines.right':False})
def close(a,b,atol=1e-10,rtol=1e-10):np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
def soft(x,lam):return np.sign(x)*np.maximum(np.abs(x)-lam,0)
def meanfn(x):return 1+.5*x+x*x
def design(x,degree):return np.column_stack([x**j for j in range(1,degree+1)])
def fit(Z,y,lam):
 mu=Z.mean(axis=0);sc=np.sqrt(np.mean((Z-mu)**2,axis=0));active=sc>0
 # Drop only columns with zero computed spread; no absolute raw-unit cutoff.
 if np.any(~np.isfinite(sc)):raise ValueError('Feature scales must be finite')
 W=(Z[:,active]-mu[active])/sc[active];yc=y-y.mean();n,d=W.shape
 aug=np.vstack([W,np.sqrt(n*lam)*np.eye(d)]);target=np.r_[yc,np.zeros(d)]
 v=np.linalg.lstsq(aug,target,rcond=None)[0]
 return {'mu':mu,'scale':sc,'active':active,'v':v,'intercept':float(y.mean())}
def predict(model,Z):
 a=model['active'];return model['intercept']+((Z[:,a]-model['mu'][a])/model['scale'][a])@model['v']
def kkt(Z,y,w,lam):
 c=Z.T@(y-Z@w)/len(y);nz=w!=0
 return float(max(np.max(np.abs(c[nz]-lam*np.sign(w[nz])),initial=0),np.max(np.maximum(np.abs(c[~nz])-lam,0),initial=0)))
def lasso_cd(Z,y,lam,tol=1e-10,max_sweeps=10000):
 n,d=Z.shape;w=np.zeros(d);r=y.copy();a=np.sum(Z*Z,axis=0)/n;history=[]
 for sweep in range(1,max_sweeps+1):
  for j in range(d):
   r+=Z[:,j]*w[j];c=Z[:,j]@r/n;w[j]=soft(c,lam)/a[j] if a[j]>0 else 0.;r-=Z[:,j]*w[j]
  obj=float(r@r/(2*n)+lam*np.abs(w).sum());history.append(obj)
  if kkt(Z,y,w,lam)<=tol:break
 else:raise RuntimeError('Lasso did not satisfy the optimality tolerance')
 assert np.all(np.diff(history)<=1e-11)
 return w,{'sweeps':sweep,'kkt_violation':kkt(Z,y,w,lam),'objective':history[-1],'termination':'KKT tolerance','objective_history':history}
# Exact calibration checks.
t=np.arange(-2.,3.);y=np.array([0.,1.,1.,3.,5.]);X=np.c_[np.ones(5),t]
beta=np.linalg.lstsq(X,y,rcond=None)[0];e=y-X@beta;H=X@np.linalg.solve(X.T@X,X.T)
close(beta,[2,1.2]);close(e,[.4,.2,-1,-.2,.6]);close(X.T@e,0);close(e@e,1.6)
close(H@H,H);close(H,H.T);close(np.diag(H),.2+t*t/10);close(np.trace(H),2)
quad=np.linalg.lstsq(np.vander(t,3,increasing=True),y,rcond=None)[0]
quart=np.linalg.solve(np.vander(t,5,increasing=True),y)
close(quad,[10/7,6/5,2/7]);close(quart,[1,11/12,29/24,1/12,-5/24])
close(np.sum((y-np.polynomial.polynomial.polyval(t,quad))**2),16/35)
close(np.polynomial.polynomial.polyval(3,quart),0)
loo=[]
for i in range(5):
 mask=np.arange(5)!=i;b=np.linalg.lstsq(X[mask],y[mask],rcond=None)[0];loo.append(y[i]-X[i]@b)
close(loo,e/(1-np.diag(H)))
grid=np.linspace(-2.5,2.5,400);mu=2+1.2*grid;sem=np.sqrt(.2+grid**2/10);sep=np.sqrt(1+.2+grid**2/10)
fig,ax=plt.subplots(1,2,figsize=(7.6,3.6))
ax[0].fill_between(grid,mu-1.959964*sep,mu+1.959964*sep,color='#d7e5ef',label=r'95\% prediction interval')
ax[0].fill_between(grid,mu-1.959964*sem,mu+1.959964*sem,color='#87b5d3',label=r'95\% mean interval')
ax[0].plot(grid,mu,color='#175f91',label='OLS line');ax[0].scatter(t,y,c='black',zorder=4);ax[0].set(xlabel='Centered input t',ylabel='Response y',title='Known noise σ = 1')
ax[0].legend(fontsize=8.5,loc='upper left');ax[1].axhline(0,color='gray',lw=.8);ax[1].vlines(t,0,e,color='#175f91');ax[1].scatter(t,e,color='#175f91');ax[1].set(xlabel='Centered input t',ylabel='Residual y − fitted y',title='OLS residuals')
fig.tight_layout();save(fig,'calibration')
fig,ax=plt.subplots(1,2,figsize=(7.6,3.5))
for a,lim in zip(ax,[(-2.1,2.1),(-2.5,3.2)]):
 g=np.linspace(*lim,400)
 for co,label in [(beta,'Degree 1'),(quad,'Degree 2'),(quart,'Degree 4')]:a.plot(g,np.polynomial.polynomial.polyval(g,co),label=label)
 a.scatter(t,y,c='black',zorder=5);a.axvspan(2,lim[1],color='gray',alpha=.10) if lim[1]>2 else None;a.set(xlabel='Input t',ylabel='Fitted response',xlim=lim)
ax[0].set_title('Observed input range');ax[1].set_title('Extending beyond the data');ax[0].legend();fig.tight_layout();save(fig,'features')
# Ridge identities and explicit bias/variance.
lam=1.;w=12/(10+5*lam);close(w,.8);close(np.sum((y-(2+w*t))**2),3.2)
close(120/(1000+5),8/67);close(120/(1000+500),.08)
ls=np.logspace(-4,3,300);eig=np.array([4.,.04]);shr=eig[:,None]/(eig[:,None]+ls)
fig,ax=plt.subplots(1,2,figsize=(7.6,3.5))
for j,v in enumerate(eig):ax[0].semilogx(ls,shr[j],label=f'd²/n = {v:g}')
ax[0].set(xlabel='Ridge λ',ylabel='Shrinkage factor',ylim=(-.03,1.03));ax[0].legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,fontsize=8.5)
ls2=np.linspace(0,5,300);var=10/(10+5*ls2)**2
for truth in [.2,1.2]:ax[1].plot(ls2,(5*ls2/(10+5*ls2)*truth)**2+var,label=f'True slope {truth:g}')
ax[1].axhline(.1,color='gray',ls='--',label='OLS slope MSE');ax[1].set(xlabel='Ridge λ',ylabel='Slope estimation MSE',ylim=(0,.85));ax[1].legend();fig.tight_layout();save(fig,'ridge')
# Geometry and solver checks.
close(soft(np.array([2,.5,-.2]),.6),[1.4,0,0])
fig,ax=plt.subplots(1,2,figsize=(7.6,4.0));u=np.linspace(-1.8,2.7,250);v=np.linspace(-1.8,2.,250);A,B=np.meshgrid(u,v);loss=.5*((A-2)**2+(B-.5)**2)
theta=np.linspace(0,2*np.pi,500)
for a,title in zip(ax,['L1 budget: |w₁| + |w₂| ≤ 1.5','L2 budget: √(w₁² + w₂²) ≤ 1.5']):
 a.contour(A,B,loss,levels=sorted([.25,.5,1,2,3]+([.5*(np.sqrt(4.25)-1.5)**2] if 'L2' in title else [])),colors='#a9bac7');a.scatter([2],[.5],marker='x',color='black',label='Unpenalized optimum');a.axhline(0,color='gray',lw=.5);a.axvline(0,color='gray',lw=.5);a.set(xlabel='w₁',ylabel='w₂',title=title,xlim=(-1.8,2.7),ylim=(-1.8,2),aspect='equal')
ax[0].fill([1.5,0,-1.5,0],[0,1.5,0,-1.5],alpha=.15,color='#175f91');ax[0].plot([1.5,0,-1.5,0,1.5],[0,1.5,0,-1.5,0],color='#175f91');ax[0].scatter([1.5],[0],color='#d65c16',zorder=5,label='Constrained solution')
sol=1.5*np.array([2,.5])/np.sqrt(4.25);ax[1].fill(1.5*np.cos(theta),1.5*np.sin(theta),alpha=.15,color='#175f91');ax[1].plot(1.5*np.cos(theta),1.5*np.sin(theta),color='#175f91');ax[1].scatter(*sol,color='#d65c16',zorder=5)
ax[0].legend(loc='upper left',bbox_to_anchor=(0,-.20),ncol=2,fontsize=8.5);fig.tight_layout();save(fig,'lasso')
# Correlated design: validate ridge QR, SVD, gradient descent and lasso KKT.
Z=rng.normal(size=(80,3));Z[:,1]=.85*Z[:,0]+.3*Z[:,1];Z-=Z.mean(axis=0);Z/=np.sqrt(np.mean(Z*Z,axis=0));yc=Z@np.array([1.5,0.,-.5])+.2*rng.normal(size=80);yc-=yc.mean()
la=.1;n=len(yc);aug=np.vstack([Z,np.sqrt(n*la)*np.eye(3)]);target=np.r_[yc,np.zeros(3)];Q,R=np.linalg.qr(aug,mode='reduced');qr=np.linalg.solve(R,Q.T@target)
U,d,Vt=np.linalg.svd(Z,full_matrices=False);svd=Vt.T@((d/(d*d+n*la))*(U.T@yc));close(qr,svd)
eta=1/(d[0]**2/n+la);gd=np.zeros(3)
for iteration in range(1,20001):
 grad=Z.T@(Z@gd-yc)/n+la*gd
 if np.linalg.norm(grad)<=1e-10:break
 gd-=eta*grad
else:raise RuntimeError('Ridge gradient tolerance not reached')
close(qr,gd,atol=1e-9);lw,ld=lasso_cd(Z,yc,.15);close(kkt(Z,yc,lw,.15),0,atol=1e-10)
# Duplicated-column nonuniqueness example and elastic net tie resolution.
z=np.array([-1.,1.]);yd=2*z;Zd=np.c_[z,z]
def obj(v):return np.sum((yd-Zd@v)**2)/4+.5*np.abs(v).sum()
close([obj(np.array([1.5,0.])),obj(np.array([.75,.75])),obj(np.array([0.,1.5]))],[.875]*3)
# Known quadratic mean, residual diagnostic.
xd=np.linspace(-2,2,80);yd=meanfn(xd)+.25*rng.normal(size=80)
fig,ax=plt.subplots(1,2,figsize=(7.6,3.5))
for a,degree in zip(ax,[1,2]):
 D=np.vander(xd,degree+1,increasing=True);b=np.linalg.lstsq(D,yd,rcond=None)[0];res=yd-D@b;a.scatter(xd,res,s=16,alpha=.8);a.axhline(0,color='gray',lw=.8);a.set(xlabel='Input x',ylabel='Residual',title=f'Degree {degree} fit',ylim=(-1.7,3.0))
fig.tight_layout();save(fig,'residuals')
# Complete train/validation/test pipeline. Candidate grid fixed before scoring.
xt=rng.uniform(-2,2,60);yt=meanfn(xt)+.25*rng.normal(size=60)
xv=rng.uniform(-2,2,60);yv=meanfn(xv)+.25*rng.normal(size=60)
xte=rng.uniform(-2,2,300);yte=meanfn(xte)+.25*rng.normal(size=300)
rows=[]
for degree in [1,2,5,9]:
 for penalty in [0.,.0001,.001,.01,.1,1.]:
  m=fit(design(xt,degree),yt,penalty)
  rows.append({'degree':degree,'lambda':penalty,'train_mse':float(np.mean((yt-predict(m,design(xt,degree)))**2)),'validation_mse':float(np.mean((yv-predict(m,design(xv,degree)))**2))})
chosen=min(rows,key=lambda r:r['validation_mse']);deg=chosen['degree'];pen=chosen['lambda'];xdev=np.r_[xt,xv];ydev=np.r_[yt,yv];final=fit(design(xdev,deg),ydev,pen);test_mse=float(np.mean((yte-predict(final,design(xte,deg)))**2));base=float(np.mean((yte-ydev.mean())**2))
# Freeze model/scaler; test values must not affect them.
before={k:np.copy(v) for k,v in final.items()};_ =predict(final,design(xte+100,deg))
for k,v in before.items():close(final[k],v)
# Learning curves: fixed procedures; independent training repetitions; common fresh reference.
sizes=[12,24,48,96,192];reps=120;xr=rng.uniform(-2,2,5000);yr=meanfn(xr)+.25*rng.normal(size=5000);curves={}
for deg,pen in [(1,0.),(5,.01)]:
 trs=[];vals=[];ses=[]
 for size in sizes:
  tv=[];vv=[]
  for _ in range(reps):
   x=rng.uniform(-2,2,size);yy=meanfn(x)+.25*rng.normal(size=size);m=fit(design(x,deg),yy,pen);tv.append(np.mean((yy-predict(m,design(x,deg)))**2));vv.append(np.mean((yr-predict(m,design(xr,deg)))**2))
  trs.append(float(np.mean(tv)));vals.append(float(np.mean(vv)));ses.append(float(np.std(vv,ddof=1)/np.sqrt(reps)))
 curves[str(deg)]={'lambda':pen,'train_mse':trs,'reference_mse':vals,'mc_standard_error_conditional_on_reference':ses}
fig,ax=plt.subplots(1,2,figsize=(7.6,3.5))
for a,deg in zip(ax,[1,5]):
 c=curves[str(deg)];a.plot(sizes,c['train_mse'],'o-',label='Training MSE');a.errorbar(sizes,c['reference_mse'],yerr=np.array(c['mc_standard_error_conditional_on_reference'])*2,fmt='o-',label='Reference MSE ± 2 MC SE',capsize=3);a.set(xlabel='Training observations',ylabel='Mean squared error',title=f'Degree {deg}, λ = {c["lambda"]:g}',xscale='log');a.set_xticks(sizes,[str(s) for s in sizes]);a.legend(fontsize=8.5)
fig.tight_layout();save(fig,'learning')
# Exercise checks independent of figures.
close(np.sum((np.array([0.,1.])-2)**2),5);close(1-5/.5,-9)
close(soft(2.4,1)/2,.7);close(soft(2.4,2.4)/2,0)
close(1.959964*np.sqrt(.3),1.0735165,atol=1e-6)
# Exercise numbers cross-checked against independently constructed matrices.
close(y-np.polynomial.polynomial.polyval(t,quad),np.array([-6,17,-15,3,1])/35)
close(np.mean(np.array(loo)**2),3901/3920)
close(3.2+np.array([-1,1])*1.959964*np.sqrt(5.2),[-1.2694,7.6694],atol=5e-5)
G=np.array([[1.,.5],[.5,1.]]);c=np.array([1.,.4]);close(c-G@np.array([.8,0]),[.2,0]);close(c-G@np.array([.6,.2]),[.3,-.1])
close(soft(np.array([-1.2,.3,2]),.5),[-.7,0,1.5])
close(1.6+10*(.7-1.2)**2,4.1)
# Conditional quadratic identities checked by deterministic matrix algebra.
Omega=np.diag([1,2,3,4,5]);A=np.linalg.solve(X.T@X,X.T);close(A@X,np.eye(2));C=A@Omega@A.T;close(C,C.T)
result={'seed':SEED,'checks':'passed','calibration':{'beta':beta.tolist(),'residuals':e.tolist(),'SSE':float(e@e),'unbiased_variance':float(e@e/3),'leverage':np.diag(H).tolist(),'quadratic_coefficients':quad.tolist(),'quartic_coefficients':quart.tolist(),'LOOCV_MSE':float(np.mean(np.array(loo)**2))},'ridge':{'lambda':la,'QR_coefficients':qr.tolist(),'SVD_max_error':float(np.max(np.abs(qr-svd))),'GD_max_error':float(np.max(np.abs(qr-gd))),'GD_iterations':iteration-1,'GD_gradient_norm':float(np.linalg.norm(grad)),'termination':'gradient tolerance','slope_MSE_at_lambda_one':{'truth_0.2':.04/9+2/45,'truth_1.2':.16+2/45}},'lasso':{'lambda':.15,'coefficients':lw.tolist(),**ld},'pipeline':{'train_n':60,'validation_n':60,'test_n':300,'candidate_grid':rows,'chosen_on_validation':chosen,'refit_n':120,'final_model':{key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in final.items()},'excluded_feature_indices':np.flatnonzero(~final['active']).tolist(),'feature_exclusion_rule':'zero computed empirical standard deviation only','final_test_mse':test_mse,'training_mean_baseline_test_mse':base,'test_access':'scores computed only after candidate chosen and refitted'},'learning_curves':{'sizes':sizes,'repetitions':reps,'reference_n':5000,'noise_variance':.0625,'curves':curves,'errorbars':'two Monte Carlo SE across training repetitions conditional on the common finite reference; not total uncertainty'}}
(RESULTS/'ch11.json').write_text(json.dumps(with_environment(result,__file__),indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['checks','calibration','ridge']},indent=2));print('Lasso:',ld['sweeps'],'sweeps, KKT',ld['kkt_violation']);print('Selected:',chosen,'test MSE:',test_mse,'baseline:',base)
