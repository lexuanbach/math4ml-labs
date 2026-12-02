#!/usr/bin/env python3
"""Original scalar calculus examples, exact identities, and floating-point diagnostics."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
ROOT=Path(__file__).resolve().parents[1]; FIG=ROOT/'book/figures/ch05'; OUT=ROOT/'build/results'
FIG.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def close(a,b,atol=1e-11):np.testing.assert_allclose(a,b,rtol=1e-10,atol=atol)
def save(fig,name):
    fig.tight_layout();fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight',metadata={'CreationDate':None})
    fig.savefig(FIG/f'{name}.png',bbox_inches='tight',dpi=170);plt.close(fig)
def loss(w):return 2.5*w*w-7*w+5
def gradient(w):return 5*w-7
for w in [-2.,0.,1.,1.4,3.]:
    h=1e-5;close((loss(w+h)-loss(w-h))/(2*h),gradient(w),atol=2e-9)
close(loss(1.4),.1)
close((2*1.1-3)**2,.64)
close(gradient(1),-2.)
trajectories={}
for eta in [.1,.3,.5]:
    ws=[0.]
    for _ in range(12):ws.append(ws[-1]-eta*gradient(ws[-1]))
    exact=1.4-1.4*(1-5*eta)**np.arange(13)
    close(ws,exact);trajectories[str(eta)]=ws
close(trajectories['0.1'][1:4],[.7,1.05,1.225]);close(trajectories['0.3'][1:4],[2.1,1.05,1.575])
fig,axes=plt.subplots(1,3,figsize=(8,2.9))
for ax,eta in zip(axes,[.1,.3,.5]):
    ax.plot(range(13),trajectories[str(eta)],'o-',ms=3,color='#176b8a')
    ax.axhline(1.4,ls='--',color='.4',label='Optimum')
    ax.set_title(f'Step size {eta}');ax.set_xlabel('Update count');ax.set_xticks([0,4,8,12])
    ax.set_ylabel('Weight w')
save(fig,'updates')

fig,ax=plt.subplots(figsize=(5.8,3.6))
xx=np.linspace(1.3,3.1,300);ax.plot(xx,xx**2,'k',lw=1.5,label='x squared')
ax.plot(xx,4+4*(xx-2),'--',color='#176b8a',label='Tangent: slope 4')
for h,color in [(1.,'#b24d21'),(.3,'#207555'),(-.3,'#87519c')]:
    slope=4+h;ax.plot(xx,4+slope*(xx-2),':',color=color,label=f'Secant h = {h:g}')
    ax.plot(2+h,(2+h)**2,'o',color=color,ms=4)
ax.plot(2,4,'ko',ms=5);ax.set(xlabel='x',ylabel='Function value',ylim=(1,10));ax.legend(fontsize=8,frameon=False)
save(fig,'secants')

quadrature=[]
for n in [4,8,16,32,64,128,256]:
    x=np.linspace(0,1,n+1);right=float(np.sum(x[1:]**2)/n)
    trap=float((.5*x[0]**2+np.sum(x[1:-1]**2)+.5*x[-1]**2)/n)
    close(right-1/3,1/(2*n)+1/(6*n*n));close(trap-1/3,1/(6*n*n))
    quadrature.append({'subintervals':n,'right_sum':right,'trapezoidal_sum':trap,
                       'right_error':right-1/3,'trapezoidal_error':trap-1/3})
fig,axes=plt.subplots(1,3,figsize=(8,2.8),sharex=True,sharey=True)
for ax,n in zip(axes,[4,8,16]):
    edges=np.linspace(0,1,n+1);ax.bar(edges[:-1],edges[1:]**2,width=1/n,align='edge',color='#bdd8e7',edgecolor='#176b8a',linewidth=.5)
    curve=np.linspace(0,1,300);ax.plot(curve,curve**2,'k',lw=1.4)
    ax.set_title(f'{n} right-endpoint rectangles',fontsize=9);ax.set_xlabel('x')
axes[0].set_ylabel('x squared');save(fig,'riemann')

# Taylor bounds with exact derivatives and specified intervals.
taylor=[]
for h in [.1,.2,1.]:
    linear=1+h;quad=1+h+h*h/2;truth=math.exp(h)
    bound2=math.exp(h)*h*h/2;bound3=math.exp(h)*h**3/6
    assert abs(truth-linear)<=bound2+1e-15 and abs(truth-quad)<=bound3+1e-15
    taylor.append({'h':h,'exact':truth,'linear':linear,'quadratic':quad,
                   'linear_bound':bound2,'linear_error':abs(truth-linear),'quadratic_error':abs(truth-quad),'quadratic_bound':bound3})
fig,axes=plt.subplots(1,2,figsize=(7.3,3.1))
for ax,limits,title in zip(axes,[(-.25,.25),(-1.5,1.5)],['Near the center','Farther from the center']):
    x=np.linspace(*limits,400);ax.plot(x,np.exp(x),'k',label='exp(x)')
    ax.plot(x,1+x,'--',color='#b24d21',label='1 + x')
    ax.plot(x,1+x+x*x/2,':',color='#176b8a',lw=2,label='1 + x + x squared / 2')
    ax.plot(0,1,'ko',ms=3);ax.set_title(title);ax.set_xlabel('x');ax.set_ylabel('Value');ax.legend(fontsize=7.5,frameon=False)
save(fig,'taylor')

# A range, not one tiny h, is the diagnostic. Exact zero errors are omitted only from the log plot.
hs=np.logspace(-1,-16,80);a=1.;truth=math.exp(a)
forward=np.array([(math.exp(a+h)-math.exp(a))/h for h in hs])
central=np.array([(math.exp(a+h)-math.exp(a-h))/(2*h) for h in hs])
ferr=np.abs(forward-truth);cerr=np.abs(central-truth)
assert np.min(ferr)<1e-6 and np.min(cerr)<1e-8
# On moderate steps, verify the exact-arithmetic truncation bounds up to an allowance for rounding.
for h in [.1,.03,.01]:
    ferr0=abs((math.exp(a+h)-math.exp(a))/h-truth)
    cerr0=abs((math.exp(a+h)-math.exp(a-h))/(2*h)-truth)
    assert ferr0<=math.exp(a+h)*h/2+1e-12
    assert cerr0<=math.exp(a+h)*h*h/6+1e-12
fig,ax=plt.subplots(figsize=(6.2,3.7))
ax.loglog(hs,np.where(ferr>0,ferr,np.nan),'o-',ms=2.8,color='#b24d21',label='Forward difference')
ax.loglog(hs,np.where(cerr>0,cerr,np.nan),'s--',ms=2.8,color='#176b8a',label='Centered difference')
ax.invert_xaxis();ax.set(xlabel='Step magnitude h (smaller to the right)',ylabel='Absolute derivative error')
ax.legend(frameon=False);ax.grid(alpha=.2);save(fig,'finite-differences')

# Selected exercise and worked-example arithmetic, independent of printed answers.
x=np.array([1.,2.,3.]);y=np.array([2.,2.,4.]);w=(x@y)/(x@x)
close(w,9/7);close(np.mean((w*x-y)**2),2/7)
close((3/8)*(2**3)/3,1.);close((3/8)*(2**4)/4,1.5)
close((4**2+3*4),28.);close(2**3-2**2+2,6.)
for h in [.1,-.1]:
    m2=1/min(1,1+h)**2;error=abs(math.log1p(h)-h)
    assert error<=m2*h*h/2
for aa in [-2.,0.,.5,2.]:
    for h in [.1,-.1,.01]:
        close(((aa+h)**3-aa**3)/h,3*aa*aa+3*aa*h+h*h)
        close(((aa+h)**3-(aa-h)**3)/(2*h),3*aa*aa+h*h)
        close((abs(h)-abs(-h))/(2*h),0.)
record={'chapter_id':'ch05','printed_chapter':6,'checks':'passed','numpy_version':np.__version__,
        'trajectory_loss':'two-observation mean squared loss L_avg(w)=2.5*w^2-7*w+5; derivative 5*w-7',
        'exponential_implementation':'math.exp for difference calculations; numpy.exp for plotted curves',
        'trajectories':trajectories,'quadrature':quadrature,'taylor':taylor,
        'finite_differences':{'point':a,'function':'exp(x)','true_derivative':truth,'steps':hs.tolist(),
          'forward_errors':ferr.tolist(),'centered_errors':cerr.tolist(),
          'best_forward_step':float(hs[np.argmin(ferr)]),'best_centered_step':float(hs[np.argmin(cerr)]),
          'zero_error_entries_not_drawn_on_log_axis':int(np.sum(ferr==0)+np.sum(cerr==0))},
        'scope':'Finite numerical checks support the examples; limit and theorem arguments are in the manuscript.'}
(OUT/'ch05.json').write_text(json.dumps(with_environment(record,__file__),indent=2)+'\n')
print(json.dumps({'checks':'passed','best_forward_step':record['finite_differences']['best_forward_step'],
                  'best_centered_step':record['finite_differences']['best_centered_step'],'taylor':taylor},indent=2))
