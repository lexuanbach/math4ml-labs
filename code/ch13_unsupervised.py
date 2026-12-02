#!/usr/bin/env python3
"""Original PCA, k-means, and one-dimensional mixture examples and figures."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'book/figures/ch13';OUT.mkdir(parents=True,exist_ok=True)
RESULT=ROOT/'build/results';RESULT.mkdir(parents=True,exist_ok=True)
SEED=20261202
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
blue='#176390';orange='#cc651b';green='#26874b'
def close(a,b,atol=1e-9):np.testing.assert_allclose(a,b,atol=atol,rtol=1e-8)
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),bbox_inches='tight');plt.close(fig)
def pca(X):
 mean=X.mean(axis=0);A=X-mean
 U,s,Vt=np.linalg.svd(A,full_matrices=False)
 return mean,s,Vt

def kmeans(X,initial,max_iter=100):
 """Batch updates; ties keep the current label; empty centers stay in place."""
 X=np.asarray(X,float);centers=np.array(initial,float);labels=None;history=[];states=[]
 for iteration in range(max_iter):
  d=((X[:,None,:]-centers[None,:,:])**2).sum(axis=2)
  new=d.argmin(axis=1)
  if labels is not None:
   ties=d[np.arange(len(X)),labels]==d.min(axis=1);new[ties]=labels[ties]
  history.append(float(d[np.arange(len(X)),new].sum()))
  states.append((centers.copy(),new.copy()))
  updated=centers.copy()
  for j in range(len(centers)):
   if np.any(new==j):updated[j]=X[new==j].mean(axis=0)
  objective=float(((X-updated[new])**2).sum());history.append(objective)
  if labels is not None and np.array_equal(new,labels):
   centers=updated;labels=new;break
  centers=updated;labels=new
 else:raise RuntimeError('k-means did not stop')
 assert np.all(np.diff(history)<=1e-9)
 final_distances=((X[:,None,:]-centers[None,:,:])**2).sum(axis=2)
 close(final_distances[np.arange(len(X)),labels],final_distances.min(axis=1))
 return centers,labels,np.array(history),states

def estep(x,weights,means,variances):
 x=np.asarray(x,float)
 logjoint=np.log(weights)[None,:]-.5*(np.log(2*np.pi*variances)[None,:]+(x[:,None]-means[None,:])**2/variances[None,:])
 top=logjoint.max(axis=1,keepdims=True);shift=np.exp(logjoint-top);den=shift.sum(axis=1,keepdims=True)
 return shift/den,float(np.sum(top[:,0]+np.log(den[:,0])))
def mstep(x,r,floor):
 counts=r.sum(axis=0)
 if np.any(counts<=1e-12):raise ArithmeticError('Numerically empty mixture component')
 weights=counts/len(x);means=(r.T@x)/counts
 variances=np.maximum((r*(x[:,None]-means[None,:])**2).sum(axis=0)/counts,floor)
 return weights,means,variances

def em(x,K,rng,floor=.05,tol=1e-8,max_iter=5000):
 x=np.asarray(x,dtype=float)
 if x.ndim!=1 or len(x)==0 or not np.isfinite(x).all():raise ValueError('Use finite nonempty one-dimensional observations')
 if not isinstance(K,(int,np.integer)) or isinstance(K,(bool,np.bool_)) or not 1<=K<=len(x):raise ValueError('K must be an integer from 1 to the sample size')
 if not np.isfinite(floor) or floor<=0:raise ValueError('Variance floor must be finite and positive')
 weights=np.full(K,1/K);means=rng.choice(x,K,replace=False);variances=np.full(K,max(floor,float(np.var(x))))
 r,ll=estep(x,weights,means,variances);history=[ll]
 for it in range(1,max_iter+1):
  weights,means,variances=mstep(x,r,floor);r,ll=estep(x,weights,means,variances)
  assert ll>=history[-1]-1e-8
  change=(ll-history[-1])/len(x);history.append(ll)
  if change<=tol:break
 else:raise RuntimeError('EM did not meet stopping tolerance')
 return (weights,means,variances),{'iterations':it,'average_log_likelihood_gain':change,'average_log_likelihood':ll/len(x),'min_variance':float(variances.min()),'history':history}

def main():
 rng=np.random.default_rng(SEED);res={'seed':SEED,'generator_seeds':{'main':SEED,'pca':SEED+13,'mixture':SEED+130}}
 mean=np.array([10.,20.]);A=np.array([[3,1],[1,3],[-1,-3],[-3,-1]],float);X=A+mean
 C=A.T@A/4;v=np.array([1,1])/np.sqrt(2);u=np.array([1,-1])/np.sqrt(2)
 scores=A@v;recon=scores[:,None]*v;err=np.sum((A-recon)**2)
 close(C,[[5,3],[3,5]]);close(C@v,8*v);close(C@u,2*u);close(err,8)
 close(scores,[2*np.sqrt(2),2*np.sqrt(2),-2*np.sqrt(2),-2*np.sqrt(2)])
 close(np.cov(A,rowvar=False),4*C/3)
 angles=np.linspace(0,np.pi,500);V=np.stack([np.cos(angles),np.sin(angles)],axis=1);variance=np.einsum('ij,jk,ik->i',V,C,V)
 close(variance,5+3*np.sin(2*angles))
 Cs=np.diag([1,10])@C@np.diag([1,10]);val,vec=np.linalg.eigh(Cs);vs=vec[:,-1]
 if vs[1]<0:vs=-vs
 res['pca_hand']={'covariance_n':C.tolist(),'eigenvalues':[8,2],'rank_one_sse':err,'scores':scores.tolist(),'scaled_covariance':Cs.tolist(),'scaled_eigenvalues':val[::-1].tolist(),'scaled_top_direction':vs.tolist(),'scaled_explained_fraction':float(val[-1]/val.sum())}
 fig,ax=plt.subplots(1,2,figsize=(9,3.5))
 ax[0].scatter(A[:,0],A[:,1],color=blue,s=45)
 for j,a in enumerate(A):ax[0].annotate(str(j+1),a,xytext=(5,4),textcoords='offset points')
 for direction,colour,label,length in [(v,orange,'first direction',3.6),(u,green,'second direction',2)]:
  ax[0].plot([-length*direction[0],length*direction[0]],[-length*direction[1],length*direction[1]],c=colour,label=label)
 ax[0].axhline(0,color='0.8',lw=.7);ax[0].axvline(0,color='0.8',lw=.7);ax[0].set(xlabel='centered feature 1',ylabel='centered feature 2',aspect='equal',title='Two perpendicular directions');ax[0].legend(fontsize=8,loc='lower right')
 ax[1].plot(angles*180/np.pi,variance,color=blue);ax[1].scatter([45,135],[8,2],c=[orange,green]);ax[1].set(xlabel='direction angle (degrees)',ylabel='variance (divisor n)',xticks=[0,45,90,135,180],title='A direction is constrained to unit length')
 fig.tight_layout();save(fig,'axes')
 fig,ax=plt.subplots(1,2,figsize=(9,3.4))
 for a,data,title in [(ax[0],A,'Original units'),(ax[1],A*np.array([1,10]),'Second feature multiplied by 10')]:
  cc=data.T@data/len(data);vv,ee=np.linalg.eigh(cc);d=ee[:,-1]*np.sqrt(vv[-1])*1.25
  a.scatter(data[:,0],data[:,1],c=blue,s=45);a.plot([-d[0],d[0]],[-d[1],d[1]],c=orange,label='first principal direction');a.set(xlabel='feature 1',ylabel='feature 2',aspect='equal',title=title)
  limit=4 if a is ax[0] else 35;a.set(xlim=(-limit,limit),ylim=(-limit,limit));a.set_xticks([-3,0,3] if a is ax[0] else [-30,0,30])
 fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',frameon=False,fontsize=8)
 fig.tight_layout(rect=(0,.08,1,1));save(fig,'scaling')
 fig,ax=plt.subplots(1,2,figsize=(9,3.5))
 ax[0].plot([-3.4,3.4],[-3.4,3.4],c=orange,lw=1);ax[0].scatter(A[:,0],A[:,1],c=blue,label='observations');ax[0].scatter(recon[:,0],recon[:,1],marker='s',c=orange,label='reconstructions')
 for a,b in zip(A,recon):ax[0].plot([a[0],b[0]],[a[1],b[1]],c='0.45',ls='--')
 ax[0].set(xlabel='centered feature 1',ylabel='centered feature 2',aspect='equal',title='Perpendicular reconstruction errors');ax[0].legend(fontsize=8,loc='upper left')
 ax[1].bar([0,1,2],[10,2,0],color=[blue,orange,green]);ax[1].set(xlabel='retained dimensions',ylabel='average squared reconstruction error',xticks=[0,1,2],title='Discarded variance equals average error')
 fig.tight_layout();save(fig,'reconstruction')
 rect=np.array([[-3,-1],[-3,1],[3,-1],[3,1]],float)
 good=kmeans(rect,rect[[0,2]]);bad=kmeans(rect,rect[[0,1]])
 close(good[2][-1],4);close(bad[2][-1],36)
 line=np.array([0,2,3,9,10.])[:,None];lin=kmeans(line,[[0],[3]])
 close(lin[0].ravel(),[5/3,9.5]);close(lin[2][-1],31/6)
 # A valid retained tie can select a different center from the first argmin.
 tied=kmeans(np.array([-3,-3,-3,-2,0.])[:,None],[[-3],[-2]])
 close(tied[0].ravel(),[-3,-1]);close(tied[1],[0,0,0,1,1]);close(tied[2][-1],2)
 starts=[]
 for _ in range(100):
  fit=kmeans(rect,rect[rng.choice(4,2,replace=False)]);starts.append(float(fit[2][-1]))
 res['kmeans']={'line_centers':lin[0].ravel().tolist(),'line_half_step_objectives':lin[2].tolist(),'rectangle_good_sse':float(good[2][-1]),'rectangle_bad_sse':float(bad[2][-1]),'restart_sse_counts':{str(value):starts.count(value) for value in sorted(set(starts))}}
 fig,ax=plt.subplots(1,2,figsize=(9,3.4))
 for a,fit,title in [(ax[0],good,'Left / right: total squared error 4'),(ax[1],bad,'Bottom / top: total squared error 36')]:
  centers,labels=fit[:2];a.scatter(rect[:,0],rect[:,1],c=np.array([blue,orange])[labels],s=65)
  a.scatter(centers[:,0],centers[:,1],marker='X',c=[blue,orange],s=140,edgecolors='black')
  for point,j in zip(rect,labels):a.plot([point[0],centers[j,0]],[point[1],centers[j,1]],c='0.6',ls='--')
  a.set(xlim=(-4,4),ylim=(-2.5,2.5),aspect='equal',xlabel='feature 1',ylabel='feature 2',title=title)
 fig.tight_layout();save(fig,'kmeans')
 x=np.array([-2,-1,1,2.]);weights=np.array([.5,.5]);means=np.array([-1.,1.]);variances=np.ones(2)
 r,ll=estep(x,weights,means,variances);updated=mstep(x,r,0);_,llnew=estep(x,*updated)
 magnitude=np.tanh(2)+.5*np.tanh(1);close(updated[1],[-magnitude,magnitude]);close(updated[2],2.5-magnitude**2);assert llnew>ll
 zero=np.zeros(2);rs,ls=estep(x,weights,zero,np.full(2,2.5));sym=mstep(x,rs,.05);close(sym[1],zero);close(sym[2],[2.5,2.5]);close(rs,.5*np.ones((4,2)))
 res['em_hand']={'responsibilities':r.tolist(),'updated_weights':updated[0].tolist(),'updated_means':updated[1].tolist(),'updated_variances':updated[2].tolist(),'old_log_likelihood':ll,'new_log_likelihood':llnew,'symmetric_log_likelihood':ls}
 grid=np.linspace(-4,4,500)
 fig,ax=plt.subplots(1,2,figsize=(9,3.5))
 for pars,lspec,label in [((weights,means,variances),'--','before one EM step'),(updated,'-','after one EM step')]:
  ww,mm,vv=pars;dens=np.sum(ww[None,:]*np.exp(-.5*(grid[:,None]-mm)**2/vv)/np.sqrt(2*np.pi*vv),axis=1);ax[0].plot(grid,dens,ls=lspec,label=label)
 ax[0].scatter(x,np.zeros(4),c='black',marker='|',s=100);ax[0].set(xlabel='observation x',ylabel='mixture density',title='Both component means move outward');ax[0].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.22))
 rr,_=estep(grid,weights,means,variances);ax[1].plot(grid,rr[:,0],c=blue,label='left-component responsibility');ax[1].scatter(x,r[:,0],c=orange,zorder=3);ax[1].axvline(0,c='0.65',ls=':');ax[1].set(xlabel='observation x',ylabel='posterior probability',ylim=(-.03,1.03),title='Responsibilities before the update');ax[1].legend(fontsize=8)
 fig.tight_layout();save(fig,'mixture')
 # PCA: independent noisy measurements of a rank-two signal; no held-out fitting.
 prng=np.random.default_rng(SEED+13);basis=np.linalg.qr(prng.normal(size=(6,6)))[0][:,:2];offset=np.array([10,-3,5,0,2,-1.])
 def sample(n):
  z=prng.normal(size=(n,2))*np.array([3,2]);clean=z@basis.T+offset;return clean+.25*prng.normal(size=(n,6)),clean
 train,_=sample(400);test,clean=sample(200);mu,s,Vt=pca(train);eigen=s*s/len(train);explained=np.cumsum(eigen)/eigen.sum();chosen=int(np.searchsorted(explained,.9)+1)
 recerrors=[];cleanerrors=[];trainerrors=[]
 for k in range(7):
  V=Vt[:k].T;pred=(test-mu)@V@V.T+mu;trainpred=(train-mu)@V@V.T+mu
  recerrors.append(float(np.mean(np.sum((test-pred)**2,axis=1))));cleanerrors.append(float(np.mean(np.sum((clean-pred)**2,axis=1))));trainerrors.append(float(np.mean(np.sum((train-trainpred)**2,axis=1))))
  close(trainerrors[-1],np.sum(eigen[k:]))
 assert np.all(np.diff(recerrors)<=1e-10)
 res['pca_lab']={'train_n':400,'test_n':200,'features':6,'eigenvalues_divisor_n':eigen.tolist(),'cumulative_explained_variance':explained.tolist(),'training_selected_k_90percent':chosen,'test_observed_reconstruction_mse_per_row':recerrors,'test_oracle_signal_mse_per_row':cleanerrors,'training_reconstruction_mse_per_row':trainerrors}
 fig,ax=plt.subplots(1,2,figsize=(9,3.5))
 ax[0].bar(np.arange(1,7),eigen,color=blue);ax[0].set(xlabel='component index',ylabel='training variance (divisor n)',xticks=range(1,7),title='Six sensors, two signal directions')
 ax[1].plot(range(7),recerrors,'o-',c=blue,label='error against noisy observations');ax[1].plot(range(7),cleanerrors,'s--',c=orange,label='error against known simulated signal');ax[1].set(xlabel='retained dimensions',ylabel='average squared error per row',xticks=range(7),title='Reconstruction and denoising differ');ax[1].set_yscale('symlog',linthresh=.1);ax[1].set_ylim(0,max(recerrors)*1.5);ax[1].legend(fontsize=8)
 fig.tight_layout();save(fig,'lab')
 # Model order is selected using validation likelihood, not the generating labels.
 grng=np.random.default_rng(SEED+130)
 def mixture_sample(n):
  component=grng.choice(2,n,p=[.45,.55]);return grng.normal(np.array([-2,1.5])[component],np.array([.6,1.0])[component])
 tr=mixture_sample(300);va=mixture_sample(200);te=mixture_sample(1000);candidates=[];models=[]
 for K in [1,2,3]:
  fits=[em(tr,K,grng) for _ in range(10)];pars,record=max(fits,key=lambda f:f[1]['average_log_likelihood']);models.append(pars)
  candidates.append({'K':K,'validation_nll':-estep(va,*pars)[1]/len(va),'training_average_log_likelihood':record['average_log_likelihood'],'iterations':record['iterations'],'final_gain':record['average_log_likelihood_gain'],'all_restart_stopping_records':[{'iterations':f[1]['iterations'],'final_average_gain':f[1]['average_log_likelihood_gain'],'status':'likelihood-gain tolerance'} for f in fits],'all_restart_iterations':[f[1]['iterations'] for f in fits],'all_restart_training_average_log_likelihoods':[f[1]['average_log_likelihood'] for f in fits],'parameters':{'weights':pars[0].tolist(),'means':pars[1].tolist(),'variances':pars[2].tolist()}})
 best=int(np.argmin([c['validation_nll'] for c in candidates]));testnll=-estep(te,*models[best])[1]/len(te)
 res['mixture_lab']={'train_n':300,'validation_n':200,'test_n':1000,'variance_lower_bound':.05,'restarts':10,'stopping_average_log_likelihood_gain':1e-8,'max_iterations':5000,'candidates':candidates,'selected_K':candidates[best]['K'],'test_nll':testnll,'refit':False}
 # Independent identities: variance trace, projection optimality, and EM lower bound.
 for _ in range(40):
  B=rng.normal(size=(12,5));B-=B.mean(0);_,sv,Vt0=np.linalg.svd(B,full_matrices=False)
  Q=np.linalg.qr(rng.normal(size=(5,2)))[0];best=B@Vt0[:2].T@Vt0[:2]
  close(np.sum((B-best)**2),np.sum(sv[2:]**2));assert np.sum((B-B@Q@Q.T)**2)>=np.sum((B-best)**2)-1e-9
  close(np.sum(B**2),np.sum((B@Q)**2)+np.sum((B-B@Q@Q.T)**2))
 # Jensen/KL identity for one observation and an arbitrary positive responsibility vector.
 w,m,var=updated;posterior,_=estep(x,w,m,var);q=np.array([.3,.7]);i=0
 joint=w*np.exp(-.5*(x[i]-m)**2/var)/np.sqrt(2*np.pi*var)
 lower=np.sum(q*(np.log(joint)-np.log(q)));gap=np.sum(q*np.log(q/posterior[i]));close(np.log(joint.sum()),lower+gap)
 res['checks']='All numerical identity, monotonicity, finite-iteration stopping, and independent split checks passed.'
 (RESULT/'ch13.json').write_text(json.dumps(with_environment(res,__file__),indent=2)+'\n');print(json.dumps(res,indent=2))
if __name__=='__main__':main()
