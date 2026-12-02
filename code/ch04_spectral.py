#!/usr/bin/env python3
"""Original examples and figure generation for printed Chapter 5 (stable ch04)."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'book/figures/ch04'; OUT=ROOT/'build/results'
FIG.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def close(a,b,atol=1e-11):
    np.testing.assert_allclose(a,b,atol=atol,rtol=1e-10)

def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight',metadata={'CreationDate':None})
    fig.savefig(FIG/f'{name}.png',bbox_inches='tight',dpi=170)
    plt.close(fig)

def rotation(angle):
    t=np.deg2rad(angle)
    return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])

def main():
    # Eigenpairs, powers, and forms.
    A=np.array([[3.,1.],[1.,3.]])
    Q=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    close(A@Q,Q@np.diag([4.,2.]));close(Q.T@Q,np.eye(2))
    T=np.array([[.8,.2],[.2,.8]])
    steps=np.arange(21)
    trajectory=np.array([np.linalg.matrix_power(T,int(k))@np.array([10.,0.]) for k in steps])
    closed=np.column_stack([5+5*.6**steps,5-5*.6**steps])
    close(trajectory,closed)
    E=np.array([[5.,2.],[2.,2.]])
    QE=np.array([[2.,-1.],[1.,2.]])/np.sqrt(5)
    close(E@QE,QE@np.diag([6.,1.]));close(np.linalg.matrix_power(E,3)@[2.,1.],[432.,216.])
    close(np.linalg.eigvalsh([[1.,-1.],[-1.,1.]]),[0.,2.])
    close(np.linalg.eigvalsh([[1.,2.],[2.,1.]]),[-1.,3.])

    fig,ax=plt.subplots(figsize=(5.5,3.3))
    ax.plot(steps,trajectory[:,0],'o-',ms=3,color='#176b8a',label='First sensor')
    ax.plot(steps,trajectory[:,1],'s--',ms=3,color='#b24d21',label='Second sensor')
    ax.axhline(5,color='.3',ls=':',label='Preserved mean')
    ax.set(xlabel='Number of averaging steps',ylabel='Reading',xticks=range(0,21,4))
    ax.legend(frameon=False);save(fig,'averaging')

    fig,axes=plt.subplots(1,3,figsize=(8,2.9),sharex=True,sharey=True)
    xy=np.linspace(-1.5,1.5,301);xx,yy=np.meshgrid(xy,xy)
    forms=[(3*xx**2+2*xx*yy+3*yy**2,[.5,2.,5.],'Positive definite'),
           (xx**2,[.25,1.,2.],'Semidefinite'),
           (2*xx**2+6*xx*yy+2*yy**2,[-4.,-1.,0.,1.,4.],'Indefinite')]
    for ax,(z,levels,title) in zip(axes,forms):
        cs=ax.contour(xx,yy,z,levels=levels,colors=['#176b8a'],linewidths=1)
        positions={'Positive definite':[(.3,.15),(.7,.1),(1.2,.1)],
                   'Semidefinite':[(.5,0.),(1.,.5),(-1.414,-.5)],
                   'Indefinite':[(-.3,1.),(.1,-.9),(.7,-.27),(.6,0.),(1.,.3)]}
        ax.clabel(cs,inline=True,fontsize=8,fmt='%g',manual=positions[title])
        ax.set_aspect('equal');ax.set_title(title,fontsize=10);ax.set_xlabel('x1')
        ax.axhline(0,color='.8',lw=.5);ax.axvline(0,color='.8',lw=.5)
    axes[0].set_ylabel('x2');save(fig,'quadratic-forms')

    # Orthogonal changes and unit-circle image. Mark the same initial point each time.
    U=rotation(30);V=rotation(20);Sigma=np.diag([3.,1.]);M=U@Sigma@V.T
    angles=np.linspace(0,2*np.pi,400);circle=np.vstack([np.cos(angles),np.sin(angles)])
    point=np.array([1.,0.])
    fig,axes=plt.subplots(1,4,figsize=(8.8,2.65))
    for ax,F,title in zip(axes,[np.eye(2),V.T,Sigma@V.T,M],['Input','Input coordinates','Stretch by 3 and 1','Output coordinates']):
        curve=F@circle;p=F@point
        ax.plot(curve[0],curve[1],color='#176b8a');ax.plot(p[0],p[1],'o',color='#b24d21')
        ax.axhline(0,color='.8',lw=.6);ax.axvline(0,color='.8',lw=.6)
        ax.set_aspect('equal');ax.set_xlim(-3.4,3.4);ax.set_ylim(-3.4,3.4)
        ax.set_xticks([-3,0,3]);ax.set_yticks([-3,0,3]);ax.set_title(title,fontsize=8.5)
    close(np.linalg.svd(M,compute_uv=False),[3.,1.]);save(fig,'svd-ellipse')

    # A fully specified synthetic grayscale matrix, never an external image.
    x=np.linspace(-1.,1.,64);y=np.linspace(-1.,1.,48);X,Y=np.meshgrid(x,y)
    image=(.12+.43*np.exp(-((X+.25)**2/.25+(Y-.1)**2/.5))
           +.17*(.5+.5*np.sin(3*np.pi*Y))*(.5+.5*np.cos(2*np.pi*X))
           +.20*np.exp(-(X-.55*Y)**2/.0015))
    assert image.min()>=0 and image.max()<=1
    Ui,s,Vt=np.linalg.svd(image,full_matrices=False)
    close((Ui*s)@Vt,image);close(Ui.T@Ui,np.eye(48));close(Vt@Vt.T,np.eye(48))
    close(np.linalg.norm(image,'fro')**2,s@s);close(np.linalg.norm(image,2),s[0])
    rows=[]
    for k in [0,1,2,5,12,24,48]:
        approx=(Ui[:,:k]*s[:k])@Vt[:k,:]
        residual=image-approx
        fro=float(np.linalg.norm(residual,'fro'));operator=float(np.linalg.norm(residual,2))
        expected_fro=float(np.sqrt(np.sum(s[k:]**2)));expected_op=float(s[k]) if k<len(s) else 0.
        close(fro,expected_fro);close(operator,expected_op)
        rows.append({'retained_components':k,'stored_values':k*(48+64+1),'frobenius_error':fro,'operator_error':operator,
                     'retained_energy':float(np.sum(s[:k]**2)/(s@s)),
                     'expected_frobenius_error':expected_fro,'expected_operator_error':expected_op})
    fig,axes=plt.subplots(1,4,figsize=(8.5,2.55))
    for ax,k in zip(axes,[None,1,5,12]):
        shown=image if k is None else (Ui[:,:k]*s[:k])@Vt[:k,:]
        ax.imshow(shown,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        ax.set_title('Original' if k is None else f'{k} components',fontsize=10);ax.axis('off')
    save(fig,'reconstruction')
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.1))
    axes[0].semilogy(np.arange(1,len(s)+1),s,'o-',color='#176b8a',ms=2.5)
    axes[0].set(xlabel='Singular-value index',ylabel='Singular value')
    all_errors=[np.sqrt(np.sum(s[k:]**2)) for k in range(len(s)+1)]
    axes[1].plot(np.arange(len(s)+1),all_errors,'-',color='#b24d21')
    axes[1].set(xlabel='Retained components k',ylabel='Frobenius error')
    save(fig,'spectrum')

    # Pseudoinverse, shape, threshold, and rank-one exercise checks.
    B=np.array([[0.,3.],[0.,0.],[2.,0.]])
    Bp=np.array([[0.,0.,.5],[1/3,0.,0.]])
    close(np.linalg.pinv(B,rcond=1e-15),Bp);close(Bp@[6.,5.,4.],[2.,2.])
    close(B@Bp@[6.,5.,4.],[6.,0.,4.]);close(Bp@B,np.eye(2))
    C=np.array([[1.,2.],[2.,4.]])
    close(np.linalg.pinv(C,rcond=1e-15),C/25);close(np.linalg.pinv(C,rcond=1e-15)@[1.,0.],[.04,.08])
    clip=np.array([[.25,.5],[.5,1.]])
    assert np.linalg.matrix_rank(clip)==1 and np.linalg.matrix_rank(np.minimum(clip,.6))==2
    sv=np.array([10.,1e-3,1e-8,1e-14])
    assert np.sum(sv>1e-6*sv[0])==2 and np.sum(sv>1e-10*sv[0])==3
    root=np.ones((2,2))/np.sqrt(2);close(root@root,np.ones((2,2)))
    for t in [0.,.3,1.,2.]:
        q=np.array([np.cos(t),np.sin(t)]);close(np.linalg.norm(np.eye(2)-np.outer(q,q),'fro'),1.)
    D=np.diag([1.,1e-4]);truth=np.array([1.,1.]);clean=D@truth;noisy=clean+np.array([0.,1e-3])
    full=np.linalg.solve(D,noisy);truncated=np.array([noisy[0],0.])
    close(full,[1.,11.]);close(np.linalg.norm(full-truth),10.);close(np.linalg.norm(truncated-truth),1.)
    close(np.linalg.cond(D.T@D),np.linalg.cond(D)**2)
    record={'chapter_id':'ch04','printed_chapter':5,'checks':'passed','numpy_version':np.__version__,
            'numerical_rank_policy':{'threshold':float(max(image.shape)*np.finfo(float).eps*s[0]),'count':int(np.sum(s>max(image.shape)*np.finfo(float).eps*s[0])),'rule':'max(shape) * float64 epsilon * largest singular value'},
            'pseudoinverse_rcond':1e-15,'truncation_relative_thresholds':[1e-6,1e-10],
            'image_shape':list(image.shape),'image_generation':'See explicit mesh formula in code/ch04_spectral.py',
            'image_range':[float(image.min()),float(image.max())],'singular_values':s.tolist(),'reconstructions':rows,
            'inverse_example':{'truth':truth.tolist(),'noisy_response':noisy.tolist(),'full':full.tolist(),'truncated':truncated.tolist()},
            'scope':'Numerical checks verify examples; best-approximation and minimum-norm claims are proved in the text.'}
    (OUT/'ch04.json').write_text(json.dumps(with_environment(record,__file__),indent=2)+'\n')
    print(json.dumps({'checks':'passed','image_range':record['image_range'],'reconstructions':rows,'inverse_example':record['inverse_example']},indent=2))

if __name__=='__main__':
    main()
