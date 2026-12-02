#!/usr/bin/env python3
"""Deterministic optimization checks and seeded finite-data experiments."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
from time import perf_counter
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'book/figures/ch07';OUT.mkdir(parents=True,exist_ok=True)
RESULTS=ROOT/'build/results';RESULTS.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def close(a,b,atol=1e-10,rtol=1e-9):np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
star=np.array([2.,-1.]);start=np.array([-2.,2.]);H=np.diag([1.,16.])
def f(w):e=w-star;return float(.5*e@H@e)
def grad(w):return H@(w-star)
def trajectory(eta,steps=80):
    w=start.copy();path=[w.copy()]
    for _ in range(steps):w=w-eta*grad(w);path.append(w.copy())
    path=np.array(path);factors=np.array([1-eta,1-16*eta])
    close(path-star,(start-star)*factors[None,:]**np.arange(steps+1)[:,None],atol=1e-7)
    return path
close(f(start),80);close(grad(start),[-4,48])
close(start-.1*grad(start),[-1.6,-2.8]);close(f(start-.1*grad(start)),32.4)
close(start-grad(start)/16,[-1.75,-1]);close(f(start-grad(start)/16),7.03125)
paths={str(eta):trajectory(eta) for eta in [.05,.1,.125,.14,1/16,2/17]}
close(start+np.linalg.solve(H,-grad(start)),star)
P=np.diag([1.,1/16]);close(start-P@grad(start),star)
eta=2/17;gaps=np.array([f(w) for w in paths[str(eta)]])
close(gaps[1:]/gaps[:-1],(15/17)**2,atol=2e-7)
# Validate the convex objective-gap bound at the safe fixed step.
safe=paths[str(1/16)];bound=16*np.linalg.norm(start-star)**2/(2*np.arange(1,len(safe)))
assert np.all(np.array([f(w) for w in safe[1:]])<=bound+1e-12)
# The sufficient-decrease calculation also holds directly on these trajectories.
for w in safe[:-1]:assert f(w-grad(w)/16)<=f(w)-np.linalg.norm(grad(w))**2/32+1e-12

fig,axes=plt.subplots(1,2,figsize=(8,3.3))
t=np.linspace(-1.6,1.6,250)
axes[0].plot(t,t*t,color='#277da8',label='t squared')
axes[0].plot([-1,1],[1,1],'--',color='#b34b16',label='Chord')
axes[1].plot(t,.25*t**4-.5*t*t,color='#277da8',label='Double well')
axes[1].plot([-1,1],[-.25,-.25],'--',color='#b34b16',label='Chord')
for ax,title in zip(axes,['Convex','Nonconvex']):ax.set(xlabel='t',ylabel='Objective',title=title);ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.tight_layout();save(fig,'convexity')

fig,ax=plt.subplots(figsize=(6.5,3.8))
for eta,style in [(.05,'-'),(.1,'-'),(.125,'--'),(.14,':')]:
    path=paths[str(eta)];vals=[f(w) for w in path]
    ax.semilogy(range(len(vals)),vals,style,label=f'Step {eta:g}')
ax.set(xlabel='Update count',ylabel='Objective gap (optimum is zero)');ax.grid(alpha=.2);ax.legend(fontsize=9)
save(fig,'steps')

fig,axes=plt.subplots(1,2,figsize=(8,3.5))
x=np.linspace(-2.5,2.8,200);y=np.linspace(-3.3,2.4,200);U,V=np.meshgrid(x,y);Z=.5*((U-2)**2+16*(V+1)**2)
for ax in axes:
    cs=ax.contour(U,V,Z,levels=[.5,2,8,20,40,80],colors='#aaa',linewidths=.7)
    ax.plot(*star,'k*',markersize=9);ax.set(xlabel='w1',ylabel='w2',xlim=(-2.5,2.8),ylim=(-3.3,2.4),aspect='equal')
axes[0].plot(paths[str(.1)][:25,0],paths[str(.1)][:25,1],'-o',markersize=2,color='#277da8');axes[0].set_title('Scalar step 0.1')
axes[1].plot([start[0],star[0]],[start[1],star[1]],'-o',markersize=4,color='#b34b16');axes[1].set_title('Exact diagonal scaling')
fig.tight_layout();save(fig,'conditioning')

# Armijo search records trials, accepted steps, and a specific stopping reason.
w=start.copy();back=[];c=1e-4;rho=.5
reason='iteration budget'
for k in range(300):
    g=grad(w);old=f(w)
    if np.linalg.norm(g)<1e-8:reason='full-gradient tolerance';break
    step=1.;trials=0
    for trials in range(60):
        candidate=w-step*g;new=f(candidate)
        if np.isfinite(new) and new<=old-c*step*(g@g):break
        step*=rho
    else:
        failure={'checks':'failed','backtracking':{'termination_reason':'line-search trial budget exhausted',
                 'rejected_trials':60,'last_valid_weights':w.tolist(),'last_valid_loss':old,
                 'gradient_norm':float(np.linalg.norm(g)),'trace':back}}
        (RESULTS/'ch07.json').write_text(json.dumps(with_environment(failure,__file__),indent=2)+'\n')
        raise RuntimeError('Backtracking trial budget exhausted; structured failure saved')
    assert new<=old-c*step*(g@g)+1e-12
    back.append({'iteration':k,'step':step,'rejected_trials':trials,'loss_before':old,'loss_after':new,'gradient_norm':float(np.linalg.norm(g))})
    w=candidate
assert f(w)<1e-10
back_final_weights=w.copy()
# Exact scalar backtracking exercise.
trials=[1.,.5,.25,.125];accepted=[4*(1-8*t)**2<=4-.1*t*64 for t in trials]
assert accepted==[False,False,False,True]
close(.05*(1-10*.05/2)*9,.3375);close(.1*(1-10*.1/2)*9,.45)
close(8*3**2/(2*3600),.01)
close(2/(50+2),1/26);close((25-1)/(25+1),12/13)
close(.02**2/(2*.5),.0004)
for penalty,expected in [(0.,4.),(1.,2.),(3.,1.)]:
    solution=4/(1+penalty);close(solution,expected);close((solution-4)+penalty*solution,0)

# Fixed finite dataset. Runtime includes equally scheduled full diagnostics.
n=120;t=np.linspace(-2,2,n);X=np.column_stack([np.ones(n),t]);targets=1.5-.7*t+.3*np.sin(3*t)
wstar=np.linalg.lstsq(X,targets,rcond=None)[0]
def data_loss(w):r=X@w-targets;return float(.5*(r@r)/n)
def data_grad(w):return X.T@(X@w-targets)/n
opt=data_loss(wstar);close(data_grad(wstar),0)
budget=12000;batch_results={}
for name,size in [('full',n),('batch8',8),('single',1)]:
    rng=np.random.default_rng(20261202);w=np.zeros(2);records=[];processed=0;updates=0
    def record():return {'observations_processed':processed,'updates':updates,'loss':data_loss(w),'gradient_norm':float(np.linalg.norm(data_grad(w))),'parameter_distance':float(np.linalg.norm(w-wstar))}
    tic=perf_counter();records.append(record())
    while processed<budget:
        if name=='full':g=data_grad(w)
        else:
            idx=rng.integers(0,n,size=size);xb=X[idx];g=xb.T@(xb@w-targets[idx])/size
        w=w-.1*g;processed+=size;updates+=1
        if processed%n==0:records.append(record())
    elapsed=perf_counter()-tic
    assert np.isfinite(w).all();assert records[-1]['loss']<records[0]['loss']
    batch_results[name]={'batch_size':size,'step':.1,'seed':None if name=='full' else 20261202,'sampling':'all observations' if name=='full' else 'uniform integer sampling with replacement','updates':updates,'observations_processed':processed,'diagnostic_loss_observation_evaluations':len(records)*n,'diagnostic_gradient_observation_evaluations':len(records)*n,'runtime_seconds_including_diagnostics':elapsed,'termination_reason':'fixed observation-gradient budget','final_weights':w.tolist(),'trace':records}
fig,ax=plt.subplots(figsize=(6.6,3.7))
for name,label in [('full','Full gradient'),('batch8','Batch size 8'),('single','Batch size 1')]:
    rec=batch_results[name]['trace'];xx=[r['observations_processed'] for r in rec];yy=[max(r['loss']-opt,1e-16) for r in rec]
    ax.semilogy(xx,yy,label=label)
ax.set(xlabel='Observation gradients evaluated for updates',ylabel='Full-objective gap');ax.grid(alpha=.2);ax.legend(fontsize=9)
save(fig,'batches')

# Alternating observations approach a two-cycle, not zero.
eta=.2;w=0.;cycle=[]
for k in range(400):
    target=1. if k%2==0 else -1.;w=(1-eta)*w+eta*target;cycle.append(w)
close(cycle[-2:], [1/9,-1/9]);close(.5*cycle[-1]**2,1/162)
grads=np.array([-2.,0.,3.,7.]);batch_avgs=[(grads[i]+grads[j])/2 for i in range(4) for j in range(i+1,4)]
close(batch_avgs,[-1,.5,2.5,1.5,3.5,5]);close(np.mean(batch_avgs),np.mean(grads))

def project_ball(z,radius=1.):
    length=np.linalg.norm(z);return z.copy() if length<=radius else radius*z/length
z=np.array([3.,1.]);p=project_ball(z);close(p,z/np.sqrt(10));close(project_ball(p-(p-z)),p)
close(np.clip([-2.,.5,3.],0,1),[0,.5,1])
# Projection optimality and projected-descent inequality on fixed points.
for angle in np.linspace(0,2*np.pi,21):
    candidate=np.array([np.cos(angle),np.sin(angle)])
    assert (z-p)@(candidate-p)<=1e-12
for initial in [np.array([0.,0.]),np.array([-.5,.3]),p]:
    for step in [.1,.5,1.,1.5]:
        g=initial-z;new=project_ball(initial-step*g);d=new-initial
        old=.5*np.linalg.norm(initial-z)**2;value=.5*np.linalg.norm(new-z)**2
        assert value<=old-(1/step-.5)*(d@d)+1e-12
fig,ax=plt.subplots(figsize=(5.9,4.2))
u=np.linspace(-1.5,3.5,240);v=np.linspace(-1.5,2.1,220);U,V=np.meshgrid(u,v)
ax.contour(U,V,.5*((U-3)**2+(V-1)**2),levels=[.2,.8,.5*(np.sqrt(10)-1)**2,4,7],colors='#aaa',linewidths=.8)
theta=np.linspace(0,2*np.pi,300);ax.fill(np.cos(theta),np.sin(theta),color='#cfe6f2',alpha=.65);ax.plot(np.cos(theta),np.sin(theta),color='#277da8')
ax.plot([0,z[0]],[0,z[1]],'--',color='#777');ax.plot(*z,'x',color='#b34b16',markersize=8);ax.plot(*p,'ko',markersize=5)
ax.annotate('Unconstrained optimum',xy=z,xytext=(1.3,1.75),arrowprops={'arrowstyle':'->'},fontsize=9)
ax.annotate('Constrained optimum',xy=p,xytext=(-1.3,-1.25),arrowprops={'arrowstyle':'->'},fontsize=9)
ax.set(xlabel='w1',ylabel='w2',xlim=(-1.5,3.5),ylim=(-1.5,2.1),aspect='equal');save(fig,'constraint')

record={'checks':'passed','quadratic_start_loss':f(start),'quadratic_step_records':{key:{'path':value.tolist(),'losses':[f(w) for w in value]} for key,value in paths.items()},'backtracking':{'trace':back,'termination_reason':reason,'final_weights':back_final_weights.tolist(),'final_loss':f(back_final_weights),'terminal_gradient_norm':float(np.linalg.norm(grad(back_final_weights))),'gradient_tolerance':1e-8,'accepted_updates':len(back)},'finite_dataset':{'n':n,'features':'intercept and t=linspace(-2,2,120)','targets':'1.5 - 0.7*t + 0.3*sin(3*t)','optimum_weights':wstar.tolist(),'optimum_loss':opt,'runs':batch_results},'alternating_cycle_last_two':cycle[-2:],'batch_pair_averages':batch_avgs,'disk_projection':p.tolist(),'plotting':'Finite-data gap plot floors values below 1e-16 only for display; raw losses retained. Other loss curves are strictly positive.','timing':'Descriptive local wall time including fixed checkpoint diagnostics; no general performance claim.'}
(RESULTS/'ch07.json').write_text(json.dumps(with_environment(record,__file__),indent=2)+'\n')
print(json.dumps({'checks':'passed','backtracking_termination':reason,'backtracking_updates':len(back),'batch_final_losses':{key:run['trace'][-1]['loss'] for key,run in batch_results.items()},'optimum_loss':opt,'cycle_last_two':cycle[-2:]},indent=2))
