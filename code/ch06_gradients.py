#!/usr/bin/env python3
"""Original multivariable-calculus examples and explicit backward-pass checks."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'book/figures/ch06'
RESULTS = ROOT / 'build/results'
OUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

def close(a, b, atol=1e-10, rtol=1e-9):
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)

def save(fig, name):
    fig.savefig(OUT / (name+'.pdf'), bbox_inches='tight')
    fig.savefig(OUT / (name+'.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)

def fd_jacobian(fun, x, h=1e-5):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() or not np.isfinite(h) or h <= 0:
        raise ValueError('Use a nonempty finite input vector and positive finite step.')
    initial = np.asarray(fun(x), dtype=float)
    if initial.ndim > 1 or initial.size == 0 or not np.isfinite(initial).all():
        raise ValueError('The function must return a finite scalar or one-dimensional vector.')
    def evaluate(point):
        value = np.asarray(fun(point), dtype=float)
        if value.shape != initial.shape or not np.isfinite(value).all():
            raise ValueError('Function output shape must remain fixed and values finite.')
        return np.atleast_1d(value)
    return np.column_stack([(evaluate(x+h*e)-evaluate(x-h*e))/(2*h)
                            for e in np.eye(x.size)])

def fd_grad(fun, x, h=1e-5):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError('Use a nonempty finite one-dimensional input vector.')
    if not np.isfinite(h) or h <= 0:
        raise ValueError('The difference step must be finite and positive.')
    def scalar_fun(point):
        value = np.asarray(fun(point))
        if value.ndim != 0 or not np.isfinite(value):
            raise ValueError('fd_grad requires a finite scalar output; use fd_jacobian for a vector.')
        return float(value)
    return fd_jacobian(scalar_fun, x, h).ravel()

def bowl(x): return x[0]**2 + 2*x[1]**2
center = np.array([1., 1.]); grad = np.array([2., 4.])
close(bowl(center), 3)
disp = np.array([.1, -.1])
close(grad @ disp, -.2)
close(bowl(center+disp)-bowl(center), -.17)
for d in [disp, np.array([.2, .4]), np.array([-1., .3])]:
    close(bowl(center+d)-bowl(center)-grad@d, d[0]**2+2*d[1]**2)
    assert abs(bowl(center+d)-bowl(center)-grad@d) <= 2*(d@d)+1e-12
close(grad @ np.array([.6, .8]), 4.4)
close(grad @ (np.array([2., -1.])/np.sqrt(5)), 0)

fig = plt.figure(figsize=(8, 3.6))
ax = fig.add_subplot(121, projection='3d')
u = np.linspace(.55, 1.45, 25); v = np.linspace(.55, 1.45, 25)
U,V=np.meshgrid(u,v)
ax.plot_surface(U,V,U**2+2*V**2, color='#277da8', alpha=.65, linewidth=0)
ax.plot_wireframe(U,V,3+2*(U-1)+4*(V-1), color='#b34b16', rstride=4,cstride=4,linewidth=.7)
ax.scatter([1],[1],[3],color='black',s=22)
ax.set(xlabel='u',ylabel='v',title='Surface and tangent plane')
ax.view_init(elev=25,azim=-55)
ax2=fig.add_subplot(122)
t=np.linspace(-.5,.5,150);direction=np.array([1.,-1.])/np.sqrt(2)
exact=np.array([bowl(center+t0*direction) for t0 in t]);linear=3+t*(grad@direction)
ax2.plot(t,exact,label='Bowl along line',color='#277da8')
ax2.plot(t,linear,'--',label='Tangent prediction',color='#b34b16')
ax2.set(xlabel='Signed displacement t',ylabel='Value',title='Direction (1, -1) / sqrt(2)')
ax2.legend(fontsize=8);ax2.grid(alpha=.2);fig.subplots_adjust(wspace=.42)
save(fig,'tangent')

fig,ax=plt.subplots(figsize=(5.8,4.5))
grid=np.linspace(-2.2,2.2,250);U,V=np.meshgrid(grid,grid)
cs=ax.contour(U,V,U**2+2*V**2,levels=[1,2,3,5,8,12],colors='#277da8')
ax.clabel(cs,inline=True,fontsize=8)
pts=np.array([[1,1],[-1,1],[1,-1],[-1,-1],[1.5,0],[0,1.5],[-1.5,0],[0,-1.5]])
arrows=np.column_stack([2*pts[:,0],4*pts[:,1]])*.13
ax.quiver(pts[:,0],pts[:,1],arrows[:,0],arrows[:,1],angles='xy',scale_units='xy',scale=1,color='#b34b16',width=.006)
ax.scatter([1],[1],color='black',s=20)
ax.set(xlabel='u',ylabel='v',xlim=(-2.3,2.3),ylim=(-2.3,2.3),aspect='equal')
ax.grid(alpha=.15);save(fig,'contours')

def F(x):
    u,v=x; return np.array([u*u+v,u*v,np.sin(v)])
def JF(x):
    u,v=x; return np.array([[2*u,1],[v,u],[0,np.cos(v)]])
def composition(x): return .5*(F(x)@F(x))
for x in [np.array([1.,2.]),np.array([-.3,.7]),np.array([0.,-1.])]:
    close(JF(x),fd_jacobian(F,x),atol=2e-9)
    close(JF(x).T@F(x),fd_grad(composition,x),atol=2e-8)
close(JF([1.,2.]).T@F([1.,2.]),[10,5+np.sin(2)*np.cos(2)])

X=np.array([[1.,0.],[1.,1.],[1.,2.]])
y=np.array([1.,2.,2.]); w=np.array([1.,1.]); n=len(y)
def loss(w):
    r=X@w-y;return (r@r)/(2*n)
def loss_grad(w): return X.T@(X@w-y)/n
H=X.T@X/n
close(loss(w),1/6);close(loss_grad(w),[1/3,2/3]);close(H,[[1,1],[1,5/3]])
close(fd_grad(loss,w),loss_grad(w),atol=2e-9)
v=np.array([1.,-1.]);close(H@v,[0,-2/3]);close(H@v,X.T@(X@v)/n)
close(H@v,(loss_grad(w+1e-5*v)-loss_grad(w-1e-5*v))/(2e-5),atol=2e-9)
assert np.linalg.eigvalsh(H).min()>0
Xdef=np.column_stack([np.ones(3),2*np.ones(3)])
null=np.array([2.,-1.]);close(Xdef@null,0);close((Xdef.T@Xdef/3)@null,0)
for d in [np.array([.1,-.2]),np.array([-2.,1.])]:
    close(loss(w+d)-loss(w),loss_grad(w)@d+np.linalg.norm(X@d)**2/(2*n))

A=np.array([[1.,3.],[0.,2.]])
x=np.array([.5,-.3]);close(fd_grad(lambda z:z@A@z,x),(A+A.T)@x)
W=np.array([[1.,2.,-1.],[0.,1.,2.]])
x3=np.array([1.,2.,-1.]);q=np.array([3.,-2.])
close(np.outer(q,x3),[[3,6,-3],[-2,-4,2]])
close(fd_grad(lambda flat:q@(flat.reshape(2,3)@x3),W.ravel()).reshape(2,3),np.outer(q,x3))
close(fd_grad(lambda z:q@(W@z),x3),W.T@q)
def sigmoid(z): return 1/(1+np.exp(-z))
b=np.array([.1,-.2]);act=sigmoid(W@x3+b);D=np.diag(act*(1-act))
close(fd_jacobian(lambda z:sigmoid(W@z+b),x3),D@W,atol=2e-9)

fig,axes=plt.subplots(1,3,figsize=(8,3.3),subplot_kw={'projection':'3d'})
grid=np.linspace(-1.1,1.1,45);U,V=np.meshgrid(grid,grid)
for ax,Z,title in zip(axes,[U**2+V**2,-U**2-V**2,U**2-V**2],['Minimum','Maximum','Saddle']):
    ax.plot_surface(U,V,Z,cmap='coolwarm',vmin=-2.5,vmax=2.5,linewidth=0,alpha=.9)
    ax.scatter([0],[0],[0],color='black',s=20)
    ax.set(xlabel='u',ylabel='v',zlim=(-2.5,2.5),title=title)
    ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1]);ax.set_zticks([]);ax.tick_params(labelsize=8)
    ax.view_init(elev=25,azim=-55)
fig.subplots_adjust(wspace=.1);save(fig,'curvature')

# Explicit forward evaluation and reverse accumulation; two paths meet at a.
def graph(x, backward=False):
    a,b,c=x;u=a*b;v=u+c;q=v*v;s=np.sin(a);L=q+s
    if not backward:return float(L)
    bar_q=1.;bar_s=1.;bar_v=bar_q*2*v;bar_u=bar_v;bar_c=bar_v
    bar_a=0.;bar_b=0.
    bar_a+=bar_u*b;bar_b+=bar_u*a
    bar_a+=bar_s*np.cos(a)
    return np.array([bar_a,bar_b,bar_c])
def graph_direct(x):
    a,b,c=x;v=a*b+c;return np.array([2*v*b+np.cos(a),2*v*a,2*v])
points=[np.array([1.,2.,-1.]),np.array([.3,-.2,.7]),np.array([-1.2,.4,2.])]
for p in points:
    close(graph(p,True),graph_direct(p));close(fd_grad(graph,p),graph(p,True),atol=2e-9)
p=points[0];true=graph(p,True);close(true,[4+np.cos(1),2,2])
direction=np.array([1.,-1.,2.]);close(true@direction,6+np.cos(1))
close((graph(p+1e-5*direction)-graph(p-1e-5*direction))/(2e-5),true@direction,atol=2e-8)

fig,ax=plt.subplots(figsize=(8,3.4));ax.set(xlim=(-.5,7.1),ylim=(-.3,2.6));ax.axis('off')
pos={'a':(0,2),'b':(0,1),'c':(2,0),'u':(2,1.6),'v':(3.5,1.2),'q':(5,1.2),'s':(3.5,2.2),'L':(6.5,1.7)}
labels={'a':'a','b':'b','c':'c','u':'u = ab','v':'v = u + c','q':'q = v²','s':'s = sin(a)','L':'L = q + s'}
for src,dst in [('a','u'),('b','u'),('c','v'),('u','v'),('v','q'),('a','s'),('q','L'),('s','L')]:
    x0,y0=pos[src];x1,y1=pos[dst]
    dx,dy=x1-x0,y1-y0
    def edge_fraction(name):
        halfwidth=(.65 if name in ['a','b','c'] else 1.05)/2+.04
        return min(halfwidth/abs(dx) if dx else float('inf'), .23/abs(dy) if dy else float('inf'))
    t0=edge_fraction(src);t1=edge_fraction(dst)
    arrow=FancyArrowPatch((x0+t0*dx,y0+t0*dy),(x1-t1*dx,y1-t1*dy),arrowstyle='-|>',mutation_scale=12,lw=1.3,color='#555',connectionstyle='arc3,rad=0',shrinkA=2,shrinkB=2)
    ax.add_patch(arrow)
for name,(xx,yy) in pos.items():
    width=.65 if name in ['a','b','c'] else 1.05
    box=FancyBboxPatch((xx-width/2,yy-.19),width,.38,boxstyle='round,pad=.04',facecolor='#e6f0f5',edgecolor='#277da8',zorder=3)
    ax.add_patch(box);ax.text(xx,yy,labels[name],ha='center',va='center',fontsize=10,zorder=4)
save(fig,'graph')

steps=np.logspace(-1,-15,65);correct=[];incorrect=[];raw=[]
wrong=true.copy();wrong[0]-=np.cos(p[0])
for h in steps:
    estimated=fd_grad(graph,p,h)
    denom=max(1.,np.linalg.norm(true),np.linalg.norm(estimated))
    good=np.linalg.norm(estimated-true)/denom;bad=np.linalg.norm(estimated-wrong)/max(1.,np.linalg.norm(wrong),np.linalg.norm(estimated))
    correct.append(float(good));incorrect.append(float(bad));raw.append(estimated.tolist())
assert min(correct)<1e-8
assert min(incorrect)>.05
fig,ax=plt.subplots(figsize=(6,3.8))
ax.loglog(steps,np.maximum(correct,1e-18),'-o',markersize=2,label='Correct gradient',color='#277da8')
ax.loglog(steps,incorrect,'--',label='Missing sine path',color='#b34b16')
ax.invert_xaxis();ax.set(xlabel='Step h (smaller to the right)',ylabel='Scaled gradient discrepancy')
ax.grid(alpha=.2,which='both');ax.legend(fontsize=9);save(fig,'checks')

# Exercises: curvature, scaling, and continuity/directional counterexample.
Q=np.array([[2.,1.],[1.,6.]])
close(np.linalg.eigvalsh(Q),[4-np.sqrt(5),4+np.sqrt(5)])
close(np.diag([10.,1.]).T@np.array([2.,2.]),[20,2])
close(.5*6*.02**2,.0012)
def counter(x):
    u,v=x;return u**3/(u*u+v*v) if u*u+v*v else 0.
for d in [np.array([1.,0.]),np.array([0.,1.]),np.array([1.,1.]),np.array([.6,.8])]:
    for t in [.1,-.01,1e-4]: close(counter(t*d)/t,d[0]**3/(d@d))
record={'checks':'passed','bowl_center':float(bowl(center)),'jacobian_at_1_2':JF([1,2]).tolist(),
        'batch_loss':float(loss(w)),'batch_gradient':loss_grad(w).tolist(),'batch_hessian':H.tolist(),
        'graph_point':points[0].tolist(),'graph_function':'(a*b+c)^2+sin(a)','deliberately_incorrect_gradient':(true-np.array([np.cos(1),0,0])).tolist(),
        'scaled_error_denominator':'max(1, norm(analytic), norm(finite_difference))','input_convention':'one-dimensional arrays represent mathematical columns',
        'plotting_floor':1e-18,'raw_errors_retained':True,'graph_gradient':true.tolist(),'graph_directional_derivative':float(true@direction),
        'steps':steps.tolist(),'correct_scaled_errors':correct,'incorrect_scaled_errors':incorrect,
        'finite_difference_gradients':raw,'best_correct_error':min(correct),'minimum_incorrect_error':min(incorrect),
        'quadratic_hessian_eigenvalues':np.linalg.eigvalsh(Q).tolist(),
        'notes':'Deterministic dimensionless examples; numerical checks supplement manuscript proofs. Missing-path gradient is deliberately incorrect.'}
(RESULTS/'ch06.json').write_text(json.dumps(with_environment(record,__file__),indent=2)+'\n')
print(json.dumps({k:record[k] for k in ['checks','bowl_center','batch_gradient','graph_gradient','best_correct_error','minimum_incorrect_error']},indent=2))
