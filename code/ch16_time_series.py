#!/usr/bin/env python3
"""Finite Markov identities, temporal moments, and chronological forecasting experiments."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
from itertools import product
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
from matplotlib.patches import Circle,FancyArrowPatch,Patch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'book/figures/ch16';OUT.mkdir(parents=True,exist_ok=True);RESULTS=ROOT/'build/results';RESULTS.mkdir(parents=True,exist_ok=True)
SEED=20261202;rng=np.random.default_rng(SEED)
plt.rcParams.update({'font.size':10.5,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False})
def close(a,b,atol=1e-10,rtol=1e-10):np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
def ar_path(n,phi=.8,mu=10.,sigma=.6):
 x=np.empty(n);x[0]=rng.normal(mu,sigma/np.sqrt(1-phi*phi))
 for t in range(1,n):x[t]=mu+phi*(x[t-1]-mu)+rng.normal(0,sigma)
 return x
def acf(x,lags):
 z=x-x.mean();den=z@z
 if den==0:raise ValueError('Constant path has undefined sample ACF')
 return np.array([z[h:]@z[:len(z)-h]/den for h in range(lags+1)])
def meanvar(n,phi,var=1.):
 h=np.arange(1,n);return var/n*(1+2*np.sum((1-h/n)*phi**h))
def fit_ar(x,p):
 # x contains only observations available for fitting; newest target is x[-1].
 x=np.asarray(x,dtype=float)
 if not isinstance(p,(int,np.integer)) or isinstance(p,(bool,np.bool_)) or p<1:
  raise ValueError('AR order must be a positive integer')
 if x.ndim!=1 or not np.isfinite(x).all() or len(x)-p<p+1:
  raise ValueError('Use a finite path with at least as many lagged rows as coefficients')
 D=np.column_stack([np.ones(len(x)-p)]+[x[p-j:len(x)-j] for j in range(1,p+1)])
 target=x[p:];coef,_,rank,singular_values=np.linalg.lstsq(D,target,rcond=None)
 if rank<D.shape[1]:raise ValueError(f'Lagged design rank {rank} is below {D.shape[1]}; coefficients are not identifiable')
 e=target-D@coef;sse=float(e@e)
 return {'order':p,'coef':coef,'variance_MLE':sse/len(e) if sse>0 else None,
         'variance_status':'positive residual SSE' if sse>0 else 'no positive-variance MLE: zero SSE',
         'design_rank':int(rank),'singular_values':singular_values,'targets':len(e),'fit_last_index':len(x)-1,'residuals':e}
def forecast(m,history,h):
 if not isinstance(h,(int,np.integer)) or isinstance(h,(bool,np.bool_)) or h<1:
  raise ValueError('Forecast horizon must be a positive integer')
 history=np.asarray(history,dtype=float)
 if history.ndim!=1 or len(history)<m['order'] or not np.isfinite(history).all():
  raise ValueError('Supply a finite history with enough lags')
 values=list(history);p=m['order'];b=m['coef']
 for _ in range(h):values.append(float(b[0]+b[1:]@np.array([values[-j] for j in range(1,p+1)])))
 return np.array(values[-h:])
# Matrix identities and exact finite calculations.
P=np.array([[.8,.2],[.4,.6]]);pi=np.array([2/3,1/3]);close(P.sum(axis=1),1);close(pi@P,pi);close(P@P,[[.72,.28],[.56,.44]])
for t in range(21):
 for q0 in [0.,.3,1.]:close((np.array([1-q0,q0])@np.linalg.matrix_power(P,t))[1],1/3+(q0-1/3)*.4**t)
close(pi[1]*P[1,1],.2)
flip=np.array([[0.,1.],[1.,0.]]);close(np.array([.5,.5])@flip,[.5,.5]);close(flip@flip,np.eye(2))
Q=np.array([[.5,.25],[0,.5]]);hitting=np.linalg.solve(np.eye(2)-Q,np.ones(2));close(hitting,[3,2])
close(np.linalg.solve(np.eye(2)-Q,np.eye(2)),[[2,1],[0,2]])
# Dependent white noise: enumerate A and two independent signs.
white=np.array([[a*s,a*t] for a,s,t in product([1,2],[-1,1],[-1,1])],float);close(white.mean(axis=0),0);close(white.T@white/8,2.5*np.eye(2));close(np.abs(white[:,0]),np.abs(white[:,1]))
close(acf(np.array([1.,2.,1.,2.]),3),[1,-.75,.5,-.25])
# Common clock, contrasting paths; different vertical scales explicitly disclosed.
fig,axes=plt.subplots(1,3,figsize=(7.6,3.4));N=100
for k in range(3):
 wn=rng.normal(size=N);ar=ar_path(N,mu=0);rw=np.r_[0,np.cumsum(rng.normal(0,.6,N-1))]
 for ax,x in zip(axes,[wn,ar,rw]):ax.plot(np.arange(N),x,lw=.9,alpha=.8)
for ax,title in zip(axes,['Independent noise','Stationary AR(1)','Random walk']):ax.set(title=title,xlabel='Time index');ax.axhline(0,color='gray',lw=.5)
axes[0].set_ylabel('Value');fig.tight_layout();save(fig,'processes')
# Markov diagram and exact marginal convergence.
fig,axes=plt.subplots(1,2,figsize=(7.6,3.5));ax=axes[0]
for x,name in [(0,'Dry'),(2,'Wet')]:
 ax.add_patch(Circle((x,0),.35,facecolor='#e5eef5',edgecolor='#175f91',lw=1.5));ax.text(x,0,name,ha='center',va='center')
 ax.add_patch(FancyArrowPatch((x-.22,.28),(x+.22,.28),arrowstyle='-|>',mutation_scale=12,connectionstyle='arc3,rad=-1.7',color='#175f91'))
 ax.text(x,.88,'0.8' if x==0 else '0.6',ha='center')
ax.add_patch(FancyArrowPatch((.35,.15),(1.65,.15),arrowstyle='-|>',mutation_scale=12,connectionstyle='arc3,rad=-.35',color='#175f91'));ax.text(1,.52,'0.2',ha='center')
ax.add_patch(FancyArrowPatch((1.65,-.15),(.35,-.15),arrowstyle='-|>',mutation_scale=12,connectionstyle='arc3,rad=-.35',color='#175f91'));ax.text(1,-.62,'0.4',ha='center')
ax.set(xlim=(-.7,2.7),ylim=(-.8,1.2),aspect='equal',title='One-step probabilities');ax.axis('off')
t=np.arange(16)
for q,label in [(0,'Start dry'),(1,'Start wet')]:axes[1].plot(t,1/3+(q-1/3)*.4**t,'o-',ms=3,label=label)
axes[1].axhline(1/3,color='gray',ls='--',label='Stationary wet probability');axes[1].set(xlabel='Transitions',ylabel='Probability of wet state',ylim=(-.02,1.02));axes[1].legend(fontsize=8,loc='upper right');fig.tight_layout();save(fig,'markov')
# Sample ACFs versus known theoretical curves.
fig,axes=plt.subplots(1,2,figsize=(7.6,3.4));lags=np.arange(21);acf_records={}
for ax,phi in zip(axes,[.8,-.8]):
 x=ar_path(2000,phi=phi,mu=0);estimate=acf(x,20);acf_records[str(phi)]=estimate.tolist();ax.vlines(lags,0,estimate,color='#175f91',lw=1.5,label='Sample ACF');ax.scatter(lags,estimate,s=12,color='#175f91');ax.plot(lags,phi**lags,'o--',color='#cf641b',ms=3,label='Model ACF');ax.axhline(0,color='gray',lw=.6);ax.set(xlabel='Lag h',ylabel='Correlation',title=f'AR coefficient φ = {phi:g}',ylim=(-1.05,1.05));ax.legend(fontsize=8,loc='upper right')
fig.tight_layout();save(fig,'acf')
# Exact averaging variance curves and direct covariance-matrix verification.
ns=np.arange(1,501);fig,ax=plt.subplots(figsize=(7.2,3.5))
for phi in [.8,0.,-.8]:
 values=np.array([meanvar(int(n),phi) for n in ns]);ax.loglog(ns,values,label=rf'$\rho(h) = ({phi:g})^h$' if phi else 'Independent benchmark')
 n=20;C=phi**np.abs(np.arange(n)[:,None]-np.arange(n)[None,:]);close(C.sum()/n**2,meanvar(n,phi));assert np.linalg.eigvalsh(C).min()>0
ax.set(xlabel='Consecutive observations n',ylabel='Variance of the sample mean');ax.legend(fontsize=9);fig.tight_layout();save(fig,'averaging')
# Stationary Gaussian ensemble checks: average variation across independent paths.
reps=30000;n=100;sim=np.empty((reps,n));sim[:,0]=rng.normal(size=reps)
for t in range(1,n):sim[:,t]=.8*sim[:,t-1]+rng.normal(0,.6,reps)
emp=float(np.var(sim.mean(axis=1),ddof=0));exact=meanvar(n,.8);assert abs(emp-exact)<.004
assert abs(np.var(sim[:,-1])-1)<.04
# Markov empirical frequencies from independent paths after finite burn-in.
states=np.zeros(60000,dtype=int)
for _ in range(30):states=(rng.random(len(states))<np.where(states==0,.2,.6)).astype(int)
wet=float(states.mean());assert abs(wet-1/3)<.01
# One long stationary path illustrates temporal frequencies separately from the ensemble.
chain=np.empty(120001,dtype=int);chain[0]=int(rng.random()<1/3)
for t in range(1,len(chain)):chain[t]=int(rng.random() < P[chain[t-1],1])
counts=np.zeros((2,2),dtype=int)
np.add.at(counts,(chain[:-1],chain[1:]),1)
P_est=counts/counts.sum(axis=1,keepdims=True)
assert np.max(np.abs(P_est-P))<.015
assert abs(chain.mean()-1/3)<.015
# Waiting times, independent machines initialized in A.
states=np.zeros(30000,dtype=int);times=np.zeros(len(states),int)
for step in range(1,201):
 active=states<2
 if not np.any(active):break
 times[active]+=1;u=rng.random(active.sum());s=states[active];new=np.where(s==0,np.where(u<.5,0,np.where(u<.75,1,2)),np.where(u<.5,1,2));states[active]=new
assert np.all(states==2);assert abs(times.mean()-3)<.06
# Known-parameter forecast checks, covariance, and conditional coverage.
hs=np.arange(1,21);mu=10.;x0=12.;phi=.8;sig=.6;means=mu+phi**hs*(x0-mu);vars=sig**2*(1-phi**(2*hs))/(1-phi**2)
close(means[:2],[11.6,11.28]);close(vars[:2],[.36,.5904]);close(means[4],10.65536);close(vars[4],.8926258176)
T=np.zeros((20,20))
for i in range(20):
 for j in range(i+1):T[i,j]=phi**(i-j)
C=sig**2*T@T.T
for i in range(20):
 for j in range(20):close(C[i,j],phi**abs(i-j)*vars[min(i,j)])
future=rng.normal(0,sig,size=(40000,20))@T.T+means
coverage=np.mean(np.abs(future-means)<=1.959964*np.sqrt(vars),axis=0);assert np.max(np.abs(coverage-.95))<.008
rw_future=x0+np.cumsum(rng.normal(0,sig,size=(8,20)),axis=1)
fig,axes=plt.subplots(1,2,figsize=(7.6,3.5))
for ax,pred,v,paths,title in [(axes[0],means,vars,future[:8],'AR(1): mean reversion'),(axes[1],np.full(20,x0),sig**2*hs,rw_future,'Random walk')]:
 g=np.arange(21);m=np.r_[x0,pred];sd=np.sqrt(np.r_[0,v]);ax.fill_between(g,m-1.959964*sd,m+1.959964*sd,color='#dce9f2',label=r'95\% pointwise interval')
 for path in paths:ax.plot(g,np.r_[x0,path],color='#739ab3',lw=.65,alpha=.55)
 ax.plot(g,m,color='#175f91',lw=2,label='Conditional mean');ax.scatter([0],[x0],color='black',s=20,zorder=5);ax.set(xlabel='Forecast horizon',ylabel='Future value',title=title)
axes[0].legend(fontsize=8,loc='upper left',bbox_to_anchor=(0,-.20),ncol=2);fig.tight_layout();save(fig,'forecast')
# Honest chronological candidate selection, followed by one refit.
series=ar_path(600);train_end=299;val_end=449;rows=[]
for p in [1,2,5]:
 m=fit_ar(series[:train_end+1],p);assert m['fit_last_index']==train_end
 pred=np.array([forecast(m,series[:t],1)[0] for t in range(300,450)])
 rows.append({'order':p,'validation_MSE':float(np.mean((series[300:450]-pred)**2)),'fit_last_index':train_end,'latest_feature_rule':'target index minus one'})
selected=min(rows,key=lambda r:r['validation_MSE'])['order'];model=fit_ar(series[:450],selected);testpred=np.array([forecast(model,series[:t],1)[0] for t in range(450,600)])
testmse=float(np.mean((series[450:]-testpred)**2));naive=float(np.mean((series[450:]-series[449:599])**2));meanbase=float(np.mean((series[450:]-series[:450].mean())**2))
horizon={}
for h in [1,5,10]:
 origins=range(449,600-h);pred=np.array([forecast(model,series[:t+1],h)[-1] for t in origins]);truth=np.array([series[t+h] for t in origins]);last=np.array([series[t] for t in origins]);horizon[str(h)]={'origins':len(pred),'MSE':float(np.mean((truth-pred)**2)),'last_observation_MSE':float(np.mean((truth-last)**2))}
close(horizon['1']['MSE'],testmse)
# Altering future values cannot affect a fixed-origin forecast.
origin=449;before=forecast(model,series[:origin+1],10);altered=series.copy();altered[origin+1:]+=1000;close(before,forecast(model,altered[:origin+1],10))
# Also check that the available-time one-step forecast uses the newly observed lag.
if selected==1:close(forecast(model,series[:451],1)[0],model['coef'][0]+model['coef'][1]*series[450])
# Temporal schematic, using inclusive integer observations and explicit targets.
fig,ax=plt.subplots(figsize=(7.4,3.8));blue='#9dbdd2';orange='#e9a46b'
for j,origin in enumerate([299,349,399,449]):
 y=3-j;ax.broken_barh([(-.5,origin+1)],(y-.22,.44),facecolors=blue);ax.broken_barh([(origin+.5,10)],(y-.22,.44),facecolors=orange);ax.plot([origin+.5,origin+.5],[y-.31,y+.31],color='black',lw=1);ax.text(origin+17,y,f'Targets {origin+1} to {origin+10}',va='center',fontsize=8.5)
ax.set(xlim=(-5,600),ylim=(-.5,3.7),yticks=[3,2,1,0],yticklabels=['Origin 299','Origin 349','Origin 399','Origin 449'],xlabel='Time index',title='Expanding-window fits and ten-step forecast targets')
ax.legend(handles=[Patch(color=blue,label='Available fitting observations'),Patch(color=orange,label='Future targets')],loc='upper left',bbox_to_anchor=(0,-.22),ncol=2,fontsize=8.5);fig.tight_layout();save(fig,'evaluation')
# Additional exercise identities.
close(.8**10,.1073741824);close(.98**10,.8170728068875467);close(.04+.36,.4)
p3=np.array([0.,1.,1.,2.]);m3=fit_ar(p3,1);close(m3['coef'],[1,.5]);close(forecast(m3,p3,2),[2,2])
close(meanvar(4,.5),33/64)
g=np.linalg.solve(np.eye(2)-Q,2*hitting-1);close(g,[13,6]);close(g-hitting**2,[4,2])
close(.25+.75*.6**4,.3472)
close(np.linalg.eigvals(np.array([[.8,.8],[1.,0.]])),[.4+np.sqrt(.96),.4-np.sqrt(.96)])
close(means[2],11.024);close(vars[2],.737856);close(C[0,2],.2304)
# Exact moving-average/difference covariance via coefficient overlaps.
close(np.array([.5,.5])@np.array([.5,.5]),.5);close(.5*.5,.25);close(-1*1,-1)
result={'seed':SEED,'checks':'passed','markov':{'P':P.tolist(),'P2':(P@P).tolist(),'stationary':pi.tolist(),'wet_frequency_60000_paths_after_30':wet,'single_path_observations':len(chain),'single_path_wet_frequency':float(chain.mean()),'transition_counts':counts.tolist(),'estimated_transition_matrix':P_est.tolist(),'hitting_time_exact':hitting.tolist(),'hitting_time_simulated_A':float(times.mean()),'hitting_repetitions':len(times)},'stationary_averaging':{'n':100,'variance_exact':exact,'effective_independent_count_for_mean':1/exact,'variance_simulated':emp,'independent_paths':reps,'negative_phi_variance_exact':meanvar(100,-.8)},'sample_acf':{'convention':'common n divisor and full-path mean','path_n':2000,'estimates':acf_records},'known_forecast':{'origin_value':x0,'mu':mu,'phi':phi,'innovation_sd':sig,'horizons':hs.tolist(),'means':means.tolist(),'variances':vars.tolist(),'empirical_means':future.mean(axis=0).tolist(),'empirical_variances':future.var(axis=0).tolist(),'conditional_coverage':coverage.tolist(),'repetitions':40000,'coverage_tolerance':.008},'chronological_evaluation':{'series_n':600,'train_indices':[0,299],'validation_targets':[300,449],'test_targets':[450,599],'candidates':rows,'chosen_order':selected,'design_rank':model['design_rank'],'design_singular_values':model['singular_values'].tolist(),'variance_status':model['variance_status'],'final_coefficients':model['coef'].tolist(),'conditional_variance_MLE':model['variance_MLE'],'test_MSE':testmse,'last_observation_MSE':naive,'development_mean_MSE':meanbase,'horizon_scores':horizon,'test_update_rule':'coefficients fixed after refit through 449; each origin may use observed lags through that origin','uncertainty':'finite one-path scores; no iid error-bar claim'}}
(RESULTS/'ch16.json').write_text(json.dumps(with_environment(result,__file__),indent=2)+'\n');print(json.dumps({k:result[k] for k in ['checks','markov','stationary_averaging','chronological_evaluation']},indent=2))
