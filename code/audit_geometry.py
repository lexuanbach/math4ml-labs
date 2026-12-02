#!/usr/bin/env python3
"""Geometric figures and numerical checks added during the chapter-audit revision."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lab_support import configure_plot_fonts, with_environment

ROOT = Path(__file__).resolve().parents[1]
configure_plot_fonts()
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

def save(fig, chapter, name):
    path = ROOT / 'book' / 'figures' / chapter
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / (name + '.pdf'), bbox_inches='tight', metadata={'CreationDate': None})
    fig.savefig(path / (name + '.png'), bbox_inches='tight', dpi=170)
    plt.close(fig)

def main():
    X = np.column_stack([np.ones(3), np.arange(1, 4)])
    y = np.array([1., 2., 2.])
    fitted = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    residual = y - fitted
    np.testing.assert_allclose(fitted, [7/6, 5/3, 13/6])
    np.testing.assert_allclose(X.T @ residual, 0, atol=2e-14)
    # Orthogonal coordinates in response space expose the small normal component.
    q1 = np.ones(3)/np.sqrt(3)
    q2 = np.array([-1., 0., 1.])/np.sqrt(2)
    q3 = np.array([1., -2., 1.])/np.sqrt(6)
    basis = np.column_stack([q1, q2, q3])
    yy, hh = basis.T @ y, basis.T @ fitted
    fig = plt.figure(figsize=(6.6, 4.4))
    ax = fig.add_subplot(111, projection='3d')
    aa, bb = np.meshgrid(np.linspace(0, 3.5, 2), np.linspace(-.3, 1.1, 2))
    ax.plot_surface(aa, bb, np.zeros_like(aa), color='#176b8a', alpha=.16, shade=False)
    ax.plot([0, hh[0]], [0, hh[1]], [0, 0], color='#176b8a', lw=2, label=r'$\widehat{\boldsymbol{y}}$')
    ax.plot([0, yy[0]], [0, yy[1]], [0, yy[2]], color='#333333', lw=2, label=r'$\boldsymbol{y}$')
    ax.plot([hh[0], yy[0]], [hh[1], yy[1]], [0, yy[2]], color='#b24d21', lw=2.5, label=r'$\boldsymbol{r}$')
    ax.scatter([yy[0]], [yy[1]], [yy[2]], color='#333333', s=22)
    ax.text(.5, .65, 0, r'$\operatorname{col}(X)$', color='#176b8a')
    ax.set(xlabel=r'$q_1$', ylabel=r'$q_2$', zlabel='', zlim=(-.6,.25))
    ax.view_init(elev=22, azim=-70)
    ax.set_box_aspect((3.5,2,1.6))
    ax.set_xticks([0,1,2,3]); ax.set_yticks([0,.5,1]); ax.set_zticks([-.5,0])
    ax.set_position([.08,.12,.72,.8])
    ax.text2D(.98,.78,r'$q_3$',transform=ax.transAxes)
    ax.legend(loc='upper left', frameon=False)
    save(fig, 'ch03', 'response-projection')

    A = np.array([[3., 1.], [1., 3.]])
    angles = np.arange(0, 2*np.pi, np.pi/8)
    vectors = np.array([np.cos(angles), np.sin(angles)])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1))
    for ax, values, title in zip(axes, [vectors, A @ vectors], ['Unit input vectors', 'Images under $A$']):
        for i in range(values.shape[1]):
            highlighted = i % 4 == 2
            ax.annotate('', xy=values[:, i], xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.5 if highlighted else .7, color='#b24d21' if highlighted else '#176b8a', alpha=1 if highlighted else .55))
        t = np.linspace(-3.2,3.2,2)
        ax.plot(t,t,':',color='#b24d21',lw=.7)
        ax.plot(t,-t,':',color='#b24d21',lw=.7)
        ax.set(xlim=(-3.3,3.3),ylim=(-3.3,3.3),xlabel='First coordinate',title=title)
        ax.set_aspect('equal')
    axes[0].set_ylabel('Second coordinate')
    fig.tight_layout()
    save(fig, 'ch04', 'eigen-directions')
    np.testing.assert_allclose(A @ np.array([1.,1.]), [4.,4.])
    np.testing.assert_allclose(A @ np.array([1.,-1.]), [2.,-2.])

    # A parse tree drawn with the same LaTeX text and math fonts as the book.
    fig, ax = plt.subplots(figsize=(3.8,1.9))
    pos = {'and':(.5,.9), 'P':(.2,.55), 'not':(.8,.55), 'Q':(.8,.15)}
    for u,v in [('and','P'),('and','not'),('not','Q')]:
        ax.plot([pos[u][0],pos[v][0]],[pos[u][1],pos[v][1]],color='.55',lw=1)
    for key,label in [('and',r'$\land$'),('P','$P$'),('not',r'$\neg$'),('Q','$Q$')]:
        ax.text(*pos[key],label,ha='center',va='center',fontsize=15,bbox=dict(facecolor='white',edgecolor='none',pad=3))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');save(fig,'ch15','parse-tree')

    # Independent checks for newly added worked examples.
    M = np.array([[3.,0.],[4.,5.]])
    U = np.array([[1.,3.],[3.,-1.]])/np.sqrt(10)
    V = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    np.testing.assert_allclose(U @ np.diag([3*np.sqrt(5), np.sqrt(5)]) @ V.T, M, atol=1e-14)
    chol = np.array([[2.,0.],[1.,np.sqrt(2)]])
    np.testing.assert_allclose(chol @ chol.T, [[4,2],[2,3]])
    P = np.array([[.5,.5,0],[.25,.5,.25],[0,.5,.5]])
    np.testing.assert_allclose(np.array([.25,.5,.25]) @ P,[.25,.5,.25])
    np.testing.assert_allclose(np.linalg.det([[1,2,0],[0,3,1],[2,0,4]]),16)
    t = .7; errors = []
    for _ in range(3):
        errors.append(abs(t-math.log(2)));t=t-1+2*math.exp(-t)
    assert errors[2] < 3e-10
    # Compare QR algorithms on the manuscript's nearly dependent design.
    z = np.arange(20,dtype=float);z -= z.mean();z /= np.linalg.norm(z)
    design = np.column_stack([np.ones(20),np.ones(20)+1e-8*z])
    response = design @ np.ones(2)+1e-10*z
    q1 = design[:,0]/np.linalg.norm(design[:,0])
    r12 = q1 @ design[:,1];u2 = design[:,1]-r12*q1;q2=u2/np.linalg.norm(u2)
    Q = np.column_stack([q1,q2]);R = np.array([[np.linalg.norm(design[:,0]),r12],[0,np.linalg.norm(u2)]])
    classical = np.linalg.solve(R,Q.T @ response)
    q,r = np.linalg.qr(design);householder=np.linalg.solve(r,q.T @ response)
    np.testing.assert_allclose(householder,[.99,1.01],atol=2e-6,rtol=0)
    record = with_environment({'checks':'passed','response_projection':fitted.tolist(),'newton_errors':errors,
        'qr_comparison':{'classical_coefficients':classical.tolist(),'householder_coefficients':householder.tolist(),'classical_column_dot_product':float(q1 @ q2)},
        'figures':['ch03/response-projection','ch04/eigen-directions','ch15/parse-tree']},__file__)
    out=ROOT/'build/results/audit_geometry.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(record,indent=2)+'\n')
    print('Geometric figures and added numerical examples verified.')

if __name__ == '__main__':
    main()
