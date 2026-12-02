#!/usr/bin/env python3
"""Reproduce Chapter 4 (stable source ID ch03): matrices and least squares."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'book/figures/ch03'
OUT = ROOT / 'build/results'
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.bbox': 'tight'})

def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf')
    fig.savefig(FIG / f'{name}.png', dpi=160)
    plt.close(fig)

def qr_fit(X, y):
    Q, R = np.linalg.qr(X, mode='reduced')
    return np.linalg.solve(R, Q.T @ y)

def close(actual, expected, atol=1e-12):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-12)

def main():
    t = np.arange(-2., 3.)
    y = np.array([0., 1., 1., 3., 5.])
    X = np.column_stack([np.ones(5), t])
    theta = qr_fit(X, y)
    r = y - X @ theta
    close(theta, [2., 1.2]); close(X.T @ r, [0., 0.]); close(r @ r, 1.6)
    close(np.mean(r*r), .32)
    no_intercept_r = y - 1.2*t
    close(no_intercept_r.sum(), 10.); close(no_intercept_r @ no_intercept_r, 21.6)
    Q, R = np.linalg.qr(X, mode='reduced')
    close(Q @ R, X); close(Q.T @ Q, np.eye(2))

    # Check hand QR, full affine solution sets, and exercise calculations.
    X3 = np.column_stack([np.ones(3), np.arange(1., 4.)])
    y3 = np.array([1., 2., 2.])
    Q3 = np.column_stack([np.ones(3)/np.sqrt(3), np.array([-1.,0.,1.])/np.sqrt(2)])
    R3 = np.array([[np.sqrt(3), 2*np.sqrt(3)], [0., np.sqrt(2)]])
    close(Q3 @ R3, X3); close(Q3.T @ Q3, np.eye(2))
    close(qr_fit(X3,y3), [2/3, .5])
    close(np.sum((y3-X3@qr_fit(X3,y3))**2), 1/6)
    Xe = np.array([[1.,1.], [0.,1.], [1.,0.]])
    ye = np.array([1.,2.,0.])
    close(qr_fit(Xe,ye), [-1/3,5/3])
    close(np.sum((ye-Xe@qr_fit(Xe,ye))**2), 1/3)
    Ae = np.array([[1.,2.],[-1.,3.],[2.,0.]])
    close(Ae @ [2.,-1.], [0.,-5.,4.])
    close(Ae.T @ Ae, [[6.,-1.],[-1.,13.]])
    An = np.array([[1.,1.,0.],[0.,1.,1.]])
    close(An @ [1.,-1.,1.], [0.,0.])
    for v in [-3., 0., .7, 4.]:
        close(An @ [2-v,v,3-v], [2.,3.])
    for db,dw in [(.1,.2),(-1.,3.),(0.,0.)]:
        close(np.sum((y-X@(theta+[db,dw]))**2),1.6+5*db*db+10*dw*dw)
    # New-column improvement and weighted normal equations, independent numerical check.
    znew = t*t
    zp = znew - Q @ (Q.T @ znew)
    expanded = np.column_stack([X,znew])
    expanded_r = y-expanded@np.linalg.lstsq(expanded,y,rcond=None)[0]
    close(r@r-expanded_r@expanded_r, (r@zp)**2/(zp@zp))
    w = np.array([1.,2.,3.,2.,1.]); DX = np.sqrt(w)[:,None]*X
    wt = np.linalg.lstsq(DX,np.sqrt(w)*y,rcond=None)[0]
    close(X.T@(w*(y-X@wt)), [0.,0.])

    # Composition figure: identical grid transformed in three ways.
    S = np.diag([2.,1.]); H = np.array([[1.,1.],[0.,1.]])
    fig, axes = plt.subplots(1,3,figsize=(8.3,2.8),sharex=True,sharey=True)
    for ax,M,title in zip(axes,[np.eye(2),S@H,H@S],['Input grid','Shear, then stretch: SH','Stretch, then shear: HS']):
        for k in [-1.,0.,1.]:
            for line in [np.array([[k,k],[-1.,1.]]),np.array([[-1.,1.],[k,k]])]:
                out=M@line;ax.plot(out[0],out[1],color='.65',lw=1)
        p=M@np.array([0.,1.]);ax.plot(p[0],p[1],'o',color='#b24d21',ms=6)
        ax.axhline(0,color='.3',lw=.5);ax.axvline(0,color='.3',lw=.5)
        ax.set_aspect('equal');ax.set_xlim(-4.3,4.3);ax.set_ylim(-1.5,1.5)
        ax.set_title(title,fontsize=9);ax.set_xlabel('First coordinate')
    axes[0].set_ylabel('Second coordinate')
    fig.tight_layout();save(fig,'maps')

    fig,ax=plt.subplots(figsize=(5.8,3.6))
    ax.scatter(t,y,color='#222222',label='Measured response',zorder=4)
    grid=np.linspace(-2.3,2.3,100)
    ax.plot(grid,theta[0]+theta[1]*grid,color='#176b8a',label='Fit: 2 + 1.2t')
    ax.vlines(t, X@theta,y,linestyle='--',color='#b24d21',label='Residual')
    ax.set_xlabel('Centered setting t');ax.set_ylabel('Response');ax.legend(frameon=False)
    fig.tight_layout();save(fig,'fit')

    # Near dependence: retain solver failures as outcomes, not silent omissions.
    z=np.linspace(-1.,1.,20);z-=z.mean();z/=np.linalg.norm(z)
    rows=[]
    for eps in [1e-2,1e-4,1e-6,1e-8,1e-10]:
        A=np.column_stack([np.ones(20),np.ones(20)+eps*z])
        base=A@np.array([1.,1.]); altered=base+1e-10*z
        row={'epsilon':eps,'theoretical_coefficient_change':float(np.sqrt(2)*1e-10/eps),
             'condition_number':float(np.linalg.cond(A)),'response_change':float(np.linalg.norm(altered-base))}
        for method in ['qr','lstsq','normal']:
            try:
                diagnostics={}
                if method=='qr': sol=qr_fit(A,altered);base_sol=qr_fit(A,base)
                elif method=='lstsq':
                    sol,_,rank,singular=np.linalg.lstsq(A,altered,rcond=None)
                    base_sol=np.linalg.lstsq(A,base,rcond=None)[0]
                    diagnostics={'reported_rank':int(rank),'singular_values':singular.tolist(),'rcond':'None: NumPy default dimension-scaled precision cutoff'}
                else:
                    sol=np.linalg.solve(A.T@A,A.T@altered);base_sol=np.linalg.solve(A.T@A,A.T@base)
                exact_perturbed=np.array([1-1e-10/eps,1+1e-10/eps])
                row[method]={'coefficients':sol.tolist(),'coefficient_error_from_base':float(np.linalg.norm(sol-[1.,1.])),
                             'prediction_error_from_base':float(np.linalg.norm(A@sol-base)),
                             'residual_norm':float(np.linalg.norm(altered-A@sol)),
                             'baseline_coefficients':base_sol.tolist(),'baseline_numerical_error':float(np.linalg.norm(base_sol-[1,1])),
                             'computed_coefficient_change':float(np.linalg.norm(sol-base_sol)),
                             'computed_prediction_change':float(np.linalg.norm(A@sol-A@base_sol)),
                             'error_from_ideal_perturbed_coefficients':float(np.linalg.norm(sol-exact_perturbed)),**diagnostics}
            except np.linalg.LinAlgError as err:
                row[method]={'failure':str(err)}
        close(row['qr']['prediction_error_from_base'],1e-10,atol=1e-13)
        rows.append(row)
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2))
    epsilons=[row['epsilon'] for row in rows]
    axes[0].loglog(epsilons,[row['theoretical_coefficient_change'] for row in rows],'k--',label='Exact-arithmetic change')
    axes[0].loglog(epsilons,[row['qr']['computed_coefficient_change'] for row in rows],'o',color='#176b8a',label='QR result')
    axes[1].loglog(epsilons,[row['qr']['computed_prediction_change'] for row in rows],'s-',color='#176b8a',label='Prediction change')
    axes[1].loglog(epsilons,[row['response_change'] for row in rows],'k--',label='Response change')
    for ax in axes:
        ax.invert_xaxis();ax.set_xlabel('Column difference scale, epsilon');ax.legend(fontsize=8,frameon=False)
    axes[0].set_ylabel('Norm of coefficient change');axes[1].set_ylabel('Norm of response-space change')
    axes[1].set_ylim(1e-11,1e-9)
    fig.tight_layout();save(fig,'sensitivity')
    record={'chapter_id':'ch03','printed_chapter':4,'checks':'passed',
            'numpy_version':np.__version__,'fit':{'coefficients':theta.tolist(),'residual':r.tolist(),'sse':float(r@r)},
            'sensitivity':rows,'note':'Floating-point results can vary by platform; exact identities are derived in the chapter.'}
    (OUT/'ch03.json').write_text(json.dumps(with_environment(record,__file__),indent=2)+'\n')
    print(json.dumps({'checks':'passed','fit':record['fit'],'normal_equation_outcomes':[row['normal'] for row in rows]},indent=2))

if __name__=='__main__':
    main()
