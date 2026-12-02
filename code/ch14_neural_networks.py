#!/usr/bin/env python3
"""A checked dense-network backward pass and a reproducible binary capstone."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
from matplotlib.patches import FancyBboxPatch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'book/figures/ch14';OUT.mkdir(parents=True,exist_ok=True)
RESULT=ROOT/'build/results';RESULT.mkdir(parents=True,exist_ok=True)
SEED=20261202
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
blue='#176390';orange='#cc651b';green='#26874b'
def close(a,b,atol=1e-9):np.testing.assert_allclose(a,b,atol=atol,rtol=1e-8)
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),bbox_inches='tight');plt.close(fig)
def sigmoid(z):
 z=np.asarray(z,float);out=np.empty_like(z);pos=z>=0;out[pos]=1/(1+np.exp(-z[pos]));e=np.exp(z[~pos]);out[~pos]=e/(1+e);return out
def bce(z,y):return np.maximum(z,0)-y*z+np.log1p(np.exp(-np.abs(z)))
def scores(par,X,activation='tanh'):
 if activation not in ('tanh','relu'):raise ValueError('Supported activations are tanh and relu')
 u=X@par['W'].T+par['b'];h=np.tanh(u) if activation=='tanh' else np.maximum(u,0)
 return h@par['v']+par['c'],u,h

def loss_grad(par,X,y,lam=0,activation='tanh'):
 z,u,h=scores(par,X,activation)
 y=np.asarray(y,dtype=float)
 if y.shape!=z.shape or y.ndim!=1 or len(y)==0 or not np.isin(y,[0,1]).all():raise ValueError('Use one binary label per row as a one-dimensional array')
 delta=(sigmoid(z)-y)/len(X)
 deriv=1-h*h if activation=='tanh' else (u>0).astype(float)
 hidden=(delta[:,None]*par['v'][None,:])*deriv
 gradients={'W':hidden.T@X+lam*par['W'],'b':hidden.sum(axis=0),'v':h.T@delta+lam*par['v'],'c':np.sum(delta)}
 penalty=lam/2*(np.sum(par['W']**2)+np.sum(par['v']**2))
 return float(np.mean(bce(z,y))+penalty),gradients

def clone(par):return {k:np.array(v,copy=True) for k,v in par.items()}
def norm(g):return float(np.sqrt(sum(np.sum(v*v) for v in g.values())))
def initialize(width,rng):
 # Glorot variances for tanh; biases zero but independently sampled weights.
 return {'W':rng.normal(0,np.sqrt(2/(2+width)),size=(width,2)), 'b':np.zeros(width), 'v':rng.normal(0,np.sqrt(2/(width+1)),size=width),'c':np.array(0.)}
def fit_network(X,y,V,yv,width,lam,seed,updates=1200,eta=.2,frozen=False,initial=None):
 par=initialize(width,np.random.default_rng(seed)) if initial is None else clone(initial)
 initial=clone(par);best=None;bestval=np.inf;history=[]
 for t in range(updates+1):
  loss,g=loss_grad(par,X,y,lam)
  if t%20==0 or t==updates:
   tr=float(np.mean(bce(scores(par,X)[0],y)));val=float(np.mean(bce(scores(par,V)[0],yv)))
   history.append({'update':t,'train_nll':tr,'validation_nll':val,'penalized_train_loss':loss,'full_gradient_norm':norm(g),'trainable_gradient_norm':norm({k:val for k,val in g.items() if not(frozen and k in ['W','b'])})})
   if val<bestval:bestval=val;best=clone(par);bestepoch=t
  if t==updates:break
  for key in par:
   if not (frozen and key in ['W','b']):par[key]-=eta*g[key]
 return best,{'width':width,'lambda':lam,'seed':seed,'learning_rate':eta,'updates_run':updates,'checkpoint_interval':20,'selected_update':bestepoch,'validation_nll':bestval,'history':history,'frozen_hidden':frozen},initial

def fit_logistic(A,y,lam,tol=1e-9,max_iter=30000):
 theta=np.zeros(A.shape[1]);mask=np.ones_like(theta);mask[0]=0
 eta=1/(np.linalg.norm(A,2)**2/(4*len(A))+lam)
 for t in range(max_iter+1):
  z=A@theta;g=A.T@(sigmoid(z)-y)/len(A)+lam*theta*mask
  if np.linalg.norm(g)<=tol:break
  if t==max_iter:raise RuntimeError('Logistic fit did not converge to declared gradient tolerance')
  theta-=eta*g
 return theta,{'updates':t,'gradient_norm':float(np.linalg.norm(g)),'tolerance':tol,'step_size':float(eta)}
def metrics(z,y):
 z,y=np.asarray(z,dtype=float),np.asarray(y,dtype=float)
 if z.ndim!=1 or y.shape!=z.shape or z.size==0:raise ValueError('Use matching nonempty one-dimensional scores and labels')
 if not np.isfinite(z).all() or not np.isfinite(y).all() or not np.isin(y,[0,1]).all():raise ValueError('Scores must be finite and labels binary')
 p=sigmoid(z);pred=p>=.5;return {'nll':float(np.mean(bce(z,y))),'brier':float(np.mean((p-y)**2)),'accuracy':float(np.mean(pred==y)),'TP':int(np.sum(pred&(y==1))),'FN':int(np.sum(~pred&(y==1))),'FP':int(np.sum(pred&(y==0))),'TN':int(np.sum(~pred&(y==0)))}
def check_gradient(par,X,y,lam,activation='tanh'):
 _,g=loss_grad(par,X,y,lam,activation);errors=[];eps=1e-5
 for key in par:
  for index in np.ndindex(np.shape(par[key])):
   plus=clone(par);minus=clone(par);plus[key][index]+=eps;minus[key][index]-=eps
   fd=(loss_grad(plus,X,y,lam,activation)[0]-loss_grad(minus,X,y,lam,activation)[0])/(2*eps)
   errors.append(abs(fd-g[key][index]))
 maximum=max(errors);assert maximum<2e-8
 return maximum

def box(ax,x,y,text,width=1.5,height=.7,color='#e7f0f6'):
 ax.add_patch(FancyBboxPatch((x-width/2,y-height/2),width,height,boxstyle='round,pad=.03',facecolor=color,edgecolor=blue));ax.text(x,y,text,ha='center',va='center',fontsize=10)
def arrow(ax,start,end,label=None,color='0.3'):
 ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','lw':1.4,'color':color})
 if label:ax.text((start[0]+end[0])/2,(start[1]+end[1])/2+.1,label,ha='center',fontsize=9,color=color)

def main():
 rng=np.random.default_rng(SEED);res={'seed':SEED,'generator_seeds':{'hand_checks':SEED,'initialization':SEED+14,'capstone':SEED+140,'network_runs':[SEED+141,SEED+142,SEED+143]}}
 # Worked ReLU example: all preactivations are strictly positive.
 hand={'W':np.array([[1.,-1],[.5,.5]]),'b':np.array([2.,-.5]),'v':np.array([2.,-1]),'c':np.array(-1.)}
 xx=np.array([[1.,2.]]);yy=np.array([1.]);z,u,h=scores(hand,xx,'relu');loss,g=loss_grad(hand,xx,yy,0,'relu')
 close(u,[[1,1]]);close(z,[0]);close(g['W'],[[-1,-2],[.5,1]]);close(g['b'],[-1,.5]);close(g['v'],[-.5,-.5]);close(g['c'],-.5)
 dx=hand['W'].T@(g['b']);close(dx,[-.75,1.25]);updated={k:hand[k]-.1*g[k] for k in hand};znew,unew,_=scores(updated,xx,'relu');close(unew,[[1.6,.7]]);close(znew,[1.665])
 handcheck=check_gradient(hand,xx,yy,0,'relu')
 res['hand']={'preactivations':u.tolist(),'score':float(z[0]),'loss':loss,'gradients':{k:np.asarray(v).tolist() for k,v in g.items()},'input_gradient':dx.tolist(),'gradient_norm_squared':norm(g)**2,'after_step_score':float(znew[0]),'after_step_loss':float(bce(znew,yy)[0]),'coordinate_gradient_max_abs_error':handcheck}
 par=initialize(3,rng);A=rng.normal(size=(5,2));labels=np.array([0,1,1,0,1.]);checks=[check_gradient(par,A,labels,lam) for lam in [0,.03]]
 # Batch gradients must equal the average single-row data gradients plus one penalty.
 _,batch=loss_grad(par,A,labels,.03);per=[loss_grad(par,A[i:i+1],labels[i:i+1],0)[1] for i in range(5)]
 for key in par:
  avg=sum(p[key] for p in per)/5;expected=avg+.03*par[key] if key in ['W','v'] else avg;close(batch[key],expected)
 res['gradient_checks']={'tanh_coordinate_max_abs_errors':checks,'penalties':[0,.03],'batch_vs_single_row_average':'passed','finite_difference_step':1e-5}
 # Permutation invariance of hidden units and positive ReLU scaling symmetry.
 perm=np.array([2,0,1]);changed={'W':par['W'][perm],'b':par['b'][perm],'v':par['v'][perm],'c':par['c']};close(scores(par,A)[0],scores(changed,A)[0])
 scaled=clone(hand);scaled['W'][0]*=3;scaled['b'][0]*=3;scaled['v'][0]/=3;close(scores(hand,A,'relu')[0],scores(scaled,A,'relu')[0])
 # A two-input ReLU XOR construction on binary inputs.
 corners=np.array([[0,0],[0,1],[1,0],[1,1.]])
 xor=np.maximum(corners.sum(1),0)-2*np.maximum(corners.sum(1)-1,0);close(xor,[0,1,1,0])
 # Figure 1: shapes in a dense binary network; rows in the batch convention.
 fig,ax=plt.subplots(figsize=(9,3.6));ax.set(xlim=(-.5,9.5),ylim=(-.7,2.7));ax.axis('off')
 for x,text in [(0.6,'Input\n$x\\in\\mathbb{R}^d$'),(3.1,'Affine hidden layer\n$u=Wx+b$'),(5.9,'Activation\n$h=\\phi(u)$'),(8.5,'Output score\n$z=v^T h+c$')]:box(ax,x,1.6,text,1.8,.8)
 for x1,x2 in [(1.55,2.15),(4.05,4.95),(6.85,7.55)]:arrow(ax,(x1,1.6),(x2,1.6))
 ax.text(.6,.4,'$X$: $n\\times d$',ha='center');ax.text(3.1,.4,'$W$: $m\\times d$\n$U=XW^T+\\mathbf{1}b^T$',ha='center');ax.text(5.9,.4,'$H$: $n\\times m$',ha='center');ax.text(8.5,.4,'$z$: $n\\times 1$\n$p=\\sigma(z)$',ha='center')
 ax.text(4.5,-.4,'Learned weights and biases: $dm+m+m+1=m(d+2)+1$',ha='center',color=blue)
 fig.tight_layout();save(fig,'layers')
 # Figure 2: scalar values and backward sensitivities in the hand example.
 fig,ax=plt.subplots(figsize=(9,3.6));ax.set(xlim=(-.7,10.1),ylim=(-.7,2.9));ax.axis('off')
 vals=[(.3,'$x=(1,2)$','$\\nabla_x\\ell=(-3/4,5/4)$'),(2.5,'$u=(1,1)$','$\\nabla_u\\ell=(-1,1/2)$'),(4.8,'$h=(1,1)$','$\\nabla_h\\ell=(-1,1/2)$'),(7.0,'$z=0$','$\\partial\\ell/\\partial z=-1/2$'),(9.0,'$\\ell=\\log 2$','$y=1$')]
 for xpos,val,grad in vals:
  box(ax,xpos,1.8,val,1.7,.6);ax.text(xpos,.45,grad,ha='center',fontsize=9,color=orange)
 for x1,x2 in zip([.3,2.5,4.8,7.0],[2.5,4.8,7.0,9.0]):
  arrow(ax,(x1+.88,1.8),(x2-.88,1.8));arrow(ax,(x2-.45,.95),(x1+.45,.95),color=orange)
 ax.text(4.5,2.65,'Forward values above. Loss sensitivities flow backward below',ha='center');ax.text(4.5,-.4,'Parameter gradients: $\\nabla_W\\ell=\\delta x^T$, $\\nabla_b\\ell=\\delta$, $\\nabla_v\\ell=(p-y)h$',ha='center')
 fig.tight_layout();save(fig,'backward')
 grid=np.linspace(-6,6,500);sig=sigmoid(grid);tanh=np.tanh(grid)
 fig,ax=plt.subplots(1,2,figsize=(9,3.4))
 for values,deriv,label,col in [(sig,sig*(1-sig),'sigmoid',blue),(tanh,1-tanh*tanh,'tanh',orange),(np.maximum(grid,0),(grid>0).astype(float),'ReLU',green)]:
  ax[0].plot(grid,values,label=label,c=col)
  if label=='ReLU':
   # Separate branches: no line segment or derivative value at the corner.
   ax[1].plot([-6,0],[0,0],label=label,c=col)
   ax[1].plot([0,6],[1,1],c=col)
   ax[1].scatter([0,0],[0,1],facecolors='white',edgecolors=col,zorder=5,s=25)
  else:ax[1].plot(grid,deriv,label=label,c=col)
 ax[0].set(xlabel='preactivation',ylabel='activation value',title='Nonlinear feature maps');ax[1].set(xlabel='preactivation',ylabel='derivative away from ReLU zero',title='Local sensitivity can vanish');ax[0].legend();ax[1].legend()
 fig.tight_layout();save(fig,'activations')
 irng=np.random.default_rng(SEED+14);base=irng.normal(size=(2000,64));init_curves={}
 for factor in [.2,2.,8.]:
  h0=base.copy();moments=[float(np.mean(h0*h0))]
  for layer in range(8):
   w=irng.normal(0,np.sqrt(factor/64),size=(64,64));h0=np.maximum(h0@w.T,0);moments.append(float(np.mean(h0*h0)))
  init_curves[str(factor)]=moments
 res['initialization']={'width':64,'input_rows':2000,'layers':8,'weight_variance_factors_over_fan_in':list(init_curves),'empirical_second_moments':init_curves,'sigmoid_chain_derivative_depth_10':.25**10}
 fig,ax=plt.subplots(1,2,figsize=(9,3.5))
 for factor,values in init_curves.items():ax[0].semilogy(range(9),values,'o-',label=f'weight variance {factor}/64')
 ax[0].set(xlabel='layer (zero is input)',ylabel='empirical mean squared activation',title='ReLU second moments in one random draw');ax[0].legend(fontsize=8)
 depth=np.arange(1,13);ax[1].semilogy(depth,.25**depth,'o-',c=blue,label='centered sigmoid chain at zero');ax[1].semilogy(depth,2.**depth,'s--',c=orange,label='scalar linear chain, weight two');ax[1].set(xlabel='number of scalar layers',ylabel='absolute input derivative',title='Products can shrink or grow');ax[1].legend(fontsize=8)
 fig.tight_layout();save(fig,'initialization')
 # Fixed independent splits; the known generator is used only for a final oracle comparison.
 drng=np.random.default_rng(SEED+140)
 def sample(n):
  x=drng.uniform(-2,2,size=(n,2));p=sigmoid(2.5*x[:,0]*x[:,1]);return x,drng.binomial(1,p).astype(float)
 X,y=sample(800);V,yv=sample(400);T,yt=sample(2000)
 mean=X.mean(0);scale=X.std(0,ddof=0);Xs=(X-mean)/scale;Vs=(V-mean)/scale;Ts=(T-mean)/scale
 logistic=[];logistic_models=[]
 for interaction in [False,True]:
  def features(a):return np.c_[a,a[:,0]*a[:,1]] if interaction else a
  F=features(X);mu=F.mean(0);sd=F.std(0);AT=np.c_[np.ones(len(X)),(F-mu)/sd];AV=np.c_[np.ones(len(V)),(features(V)-mu)/sd]
  candidates=[];parameters=[]
  for lam in [0,.001,.01,.1]:
   theta,info=fit_logistic(AT,y,lam);val=float(np.mean(bce(AV@theta,yv)));parameters.append(theta);candidates.append({'lambda':lam,'validation_nll':val,**info})
  best=int(np.argmin([x['validation_nll'] for x in candidates]));theta=parameters[best]
  testscore=np.c_[np.ones(len(T)),(features(T)-mu)/sd]@theta
  record={'model':'interaction logistic' if interaction else 'raw logistic','parameter_count':len(theta),'selected_lambda':candidates[best]['lambda'],'candidates':candidates,'test':metrics(testscore,yt),'theta':theta.tolist(),'feature_mean':mu.tolist(),'feature_scale':sd.tolist()}
  logistic.append(record);logistic_models.append((theta,mu,sd,interaction))
 net_records=[];net_models=[];initials=[]
 for width in [8,16]:
  for lam in [0,.001]:
   for seed in [SEED+141,SEED+142,SEED+143]:
    fitted,record,initial=fit_network(Xs,y,Vs,yv,width,lam,seed);net_records.append(record);net_models.append(fitted);initials.append(initial)
 best=int(np.argmin([r['validation_nll'] for r in net_records]));selected=net_records[best];network=net_models[best]
 frozen,frozen_record,_=fit_network(Xs,y,Vs,yv,selected['width'],selected['lambda'],selected['seed'],frozen=True,initial=initials[best])
 frozen_record['test']=metrics(scores(frozen,Ts)[0],yt)
 frozen_record['selected_parameters']={k:np.asarray(v).tolist() for k,v in frozen.items()}
 ptrain=float(y.mean());constant_score=np.log(ptrain/(1-ptrain));constant=metrics(np.full(len(T),constant_score),yt)
 oracle=metrics(2.5*T[:,0]*T[:,1],yt)
 # At all-zero tanh initialization, only the output bias can move.
 zeros={k:np.zeros_like(v) for k,v in network.items()}
 for _ in range(100):
  _,zg=loss_grad(zeros,Xs,y,selected['lambda'])
  for key in ['W','b','v']:close(zg[key],np.zeros_like(zg[key]))
  zeros['c']-=.2*zg['c']
 res['capstone']={'train_n':800,'validation_n':400,'test_n':2000,'generator':'X uniform on [-2,2]^2; Y conditional Bernoulli(sigmoid(2.5*x1*x2))','train_prevalence':ptrain,'test_prevalence':float(yt.mean()),'raw_training_mean':mean.tolist(),'raw_training_scale':scale.tolist(),'logistic':logistic,'network_candidates':net_records,'selected_network_index':best,'selected_network':{k:v for k,v in selected.items() if k!='history'},'network_test':metrics(scores(network,Ts)[0],yt),'frozen_hidden_ablation':frozen_record,'constant_test':constant,'oracle_test':oracle,'all_zero_initialization':'W, b, v remain zero; only output bias updates','selected_network_parameters':{k:np.asarray(v).tolist() for k,v in network.items()},'refit':False}
 # Paired test-loss diagnostic, conditional on the already frozen fitted models.
 theta,mu,sd,_=logistic_models[1];engineered_test=np.c_[np.ones(len(T)),(np.c_[T,T[:,0]*T[:,1]]-mu)/sd]@theta
 differences=bce(scores(network,Ts)[0],yt)-bce(engineered_test,yt)
 res['capstone']['paired_network_minus_interaction_log_loss']={'mean':float(differences.mean()),'sample_sd':float(differences.std(ddof=1)),'standard_error':float(differences.std(ddof=1)/np.sqrt(len(T))),'interpretation':'Conditional on fixed fitted models and iid test observations; excludes training and selection variability.'}
 # Decision probability surfaces share fixed coordinates and color scale.
 axis=np.linspace(-2,2,180);gx,gy=np.meshgrid(axis,axis);points=np.c_[gx.ravel(),gy.ravel()];surfaces=[]
 for theta,mu,sd,interaction in logistic_models:
  F=np.c_[points,points[:,0]*points[:,1]] if interaction else points
  surfaces.append(sigmoid(np.c_[np.ones(len(points)),(F-mu)/sd]@theta).reshape(gx.shape))
 surfaces+=[sigmoid(scores(network,(points-mean)/scale)[0]).reshape(gx.shape),sigmoid(2.5*gx*gy)]
 fig,axes=plt.subplots(2,2,figsize=(8.5,7),constrained_layout=True)
 for a,surface,title in zip(axes.ravel(),surfaces,['Raw logistic regression','Logistic regression + interaction','Selected tanh network','Known generating probability']):
  im=a.pcolormesh(gx,gy,surface,vmin=0,vmax=1,cmap='RdBu_r',shading='auto',rasterized=True);a.contour(gx,gy,surface,levels=[.5],colors='black',linewidths=1)
  a.set(xlabel='$x_1$',ylabel='$x_2$',title=title,aspect='equal')
 fig.colorbar(im,ax=axes.ravel().tolist(),label='probability of class one',shrink=.8);save(fig,'boundaries')
 hist=selected['history'];fig,ax=plt.subplots(1,2,figsize=(9,3.6))
 ax[0].plot([h['update'] for h in hist],[h['train_nll'] for h in hist],c=blue,label='training data loss');ax[0].plot([h['update'] for h in hist],[h['validation_nll'] for h in hist],c=orange,label='validation data loss');ax[0].axvline(selected['selected_update'],c='0.4',ls=':',label='selected checkpoint');ax[0].set(xlabel='gradient updates',ylabel='average negative log likelihood',title='One run, one declared checkpoint rule');ax[0].legend(fontsize=8)
 for i,rec in enumerate(net_records):
  group=(0 if rec['width']==8 else 2)+(rec['lambda']>0);offset=(i%3-1)*.12;ax[1].scatter(group+offset,rec['validation_nll'],c=blue if i!=best else orange,s=45)
 ax[1].set(xticks=range(4),xticklabels=['8, 0','8, .001','16, 0','16, .001'],xlabel='hidden width, weight penalty',ylabel='best validation loss per run',title='All twelve declared initializations')
 fig.tight_layout();save(fig,'learning')
 res['checks']='All gradient, batch reduction, symmetry, and hand-calculation checks passed; all logistic fits met their tolerance. Neural runs use a fixed update budget and validation checkpoints, not a convergence claim.'
 (RESULT/'ch14.json').write_text(json.dumps(with_environment(res,__file__),indent=2)+'\n')
 summary={k:res[k] for k in ['hand','gradient_checks']};summary['models']=[{'model':a['model'],'lambda':a['selected_lambda'],'test':a['test']} for a in logistic];summary['selected_network']=res['capstone']['selected_network'];summary['network_test']=res['capstone']['network_test'];summary['frozen_test']=frozen_record['test'];summary['oracle']=oracle;summary['constant']=constant
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
