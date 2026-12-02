#!/usr/bin/env python3
"""Reproduce printed Chapter 3 (stable ch02) examples and figures. No network or external dataset."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'book/figures/ch02'
OUT = ROOT / 'build/results'
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})
COLORS = ['#225A9F', '#B34B20', '#18744A']


def project(x, a):
    x = np.asarray(x, dtype=float)
    a = np.asarray(a, dtype=float)
    if x.ndim != 1 or a.ndim != 1 or x.shape != a.shape:
        raise ValueError('Use equal-length one-dimensional vectors.')
    den = np.dot(a, a)
    if den == 0:
        raise ValueError('The direction must be nonzero.')
    c = np.dot(a, x) / den
    return c, c * a, x - c * a


def cosine(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or x.size == 0:
        raise ValueError('Cosine requires nonempty, equal-length one-dimensional vectors.')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Cosine requires finite coordinates.')
    den = np.linalg.norm(x) * np.linalg.norm(y)
    if den == 0:
        raise ValueError('Cosine similarity is undefined for zero vectors.')
    return np.dot(x, y) / den


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(FIG / f'{stem}.pdf', metadata={'CreationDate': None})
    fig.savefig(FIG / f'{stem}.png', dpi=160)
    plt.close(fig)


def arrow(ax, start, end, color, label, offset=(0.07, 0.05)):
    ax.annotate('', xy=end, xytext=start,
                arrowprops={'arrowstyle': '-|>', 'lw': 2, 'color': color})
    ax.text(end[0] + offset[0], end[1] + offset[1], label, color=color)


def numerical_checks():
    q = np.array([10., 1.])
    candidates = np.array([[12., 1.1], [10.5, 2.]])
    scales = np.array([1., .1])
    raw = np.linalg.norm(candidates-q, axis=1)
    scaled = np.linalg.norm((candidates-q)/scales, axis=1)
    conversion = np.array([1., 1000.])
    converted = np.linalg.norm((candidates*conversion-q*conversion) /
                               (scales*conversion), axis=1)
    np.testing.assert_allclose(raw, np.sqrt([4.01, 1.25]))
    np.testing.assert_allclose(scaled, np.sqrt([5, 100.25]))
    np.testing.assert_allclose(converted, scaled)
    assert raw.argmin() == 1 and scaled.argmin() == 0
    x, a = np.array([3., 1.]), np.array([1., 2.])
    c, p, r = project(x, a)
    np.testing.assert_allclose(p, [1, 2])
    np.testing.assert_allclose(r, [2, -1])
    np.testing.assert_allclose(np.dot(a, r), 0, atol=1e-12)
    np.testing.assert_allclose(np.dot(x, x), np.dot(p, p)+np.dot(r, r))
    np.testing.assert_allclose(project(x, 10*a)[1], p)
    coeffs = np.array([0., 1., 2.])
    errors = [np.dot(x-t*a, x-t*a) for t in coeffs]
    np.testing.assert_allclose(errors, [10, 5, 10])
    bad_p = np.dot(a, x)/np.linalg.norm(a)*a
    assert abs(np.dot(a, x-bad_p)) > 1
    rng = np.random.default_rng(20261202)
    for dim in (2, 5, 20):
        for _ in range(100):
            x, y = rng.normal(size=(2, dim))
            nx, ny = np.linalg.norm(x), np.linalg.norm(y)
            assert abs(np.dot(x, y)) <= nx*ny+1e-12
            assert np.linalg.norm(x+y) <= nx+ny+1e-12
            assert max(abs(x)) <= nx+1e-12
            assert nx <= sum(abs(x))+1e-12
            assert sum(abs(x)) <= np.sqrt(dim)*nx+1e-12
            coeff, proj, resid = project(x, y)
            np.testing.assert_allclose(np.dot(y, resid), 0, atol=1e-11)
            for t in (-2., 0., 3.):
                np.testing.assert_allclose(np.dot(x-t*y, x-t*y),
                                          np.dot(resid, resid)+(t-coeff)**2*ny**2,
                                          rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(np.linalg.norm(x/nx-y/ny)**2,
                                       2-2*cosine(x,y), atol=1e-12)
    # Independent numerical checks for the worked exercise solutions.
    np.testing.assert_allclose(project([2, 5], [1, 1])[1], [3.5, 3.5])
    Q = np.column_stack(([1/np.sqrt(2), 1/np.sqrt(2), 0], [0, 0, 1]))
    np.testing.assert_allclose(Q @ (Q.T @ [3, 1, 2]), [2, 2, 2])
    base = np.array([0., 1.]);target = np.array([4., 0.])
    tc, _, _ = project(target-base, [1., 1.])
    np.testing.assert_allclose(tc, 1.5)
    np.testing.assert_allclose(base+np.clip(tc,0,1)*np.ones(2), [1, 2])
    weights = 1/np.array([1., 2.])**2
    x, a = np.array([3.,1.]), np.array([1.,2.])
    weighted_c = np.sum(weights*a*x)/np.sum(weights*a*a)
    np.testing.assert_allclose(weighted_c, 1.75)
    np.testing.assert_allclose(np.sum(weights*a*(x-weighted_c*a)), 0, atol=1e-12)
    np.testing.assert_allclose(np.array([[3], [1]])-np.array([1, 2]), [[2,1],[0,-1]])
    u=np.array([1.,0.]);v=np.array([.5,np.sqrt(3)/2]);w=np.array([-.5,np.sqrt(3)/2])
    assert 1-u@w > (1-u@v)+(1-v@w)
    return {'seed': 20261202, 'raw_distances': raw.tolist(),
            'scaled_distances': scaled.tolist(), 'converted_distances': converted.tolist(),
            'raw_nearest': 'B', 'scaled_nearest': 'A',
            'projection': p.tolist(), 'residual': r.tolist(),
            'coefficient_errors': dict(zip(map(str, coeffs), errors)),
            'random_pairs_checked': 300,'random_pair_dimensions':[2,5,20],'sampling':'independent standard-normal coordinates','inequality_absolute_tolerance':1e-12,'projection_identity_atol':1e-11,'projection_identity_rtol':1e-11, 'checks': 'passed',
            'interpretation': 'Finite numerical checks supplement the printed proofs.'}


def figures():
    fig, ax = plt.subplots(figsize=(5.5, 4.1))
    u = np.array([2.,1.]);v = np.array([-1.,2.])
    arrow(ax, [0,0], u, COLORS[0], 'u = (2, 1)')
    arrow(ax, u, u+v, COLORS[1], '', (0,0))
    arrow(ax, [0,0], u+v, COLORS[2], 'u + v = (1, 3)', (-.6,.15))
    ax.plot([0,-1,1],[0,2,3], '--', color='0.5', lw=1)
    # Label v to the left of its vertex so it clears both dashed lines.
    ax.text(-1.08,2., 'v = (-1, 2)', color='0.3', ha='right', va='center')
    ax.text(1.8,2.05, 'shifted v', color=COLORS[1])
    ax.set(xlim=(-2.,3.),ylim=(-.4,3.7),xlabel='First coordinate',ylabel='Second coordinate')
    ax.set_aspect('equal');ax.grid(alpha=.2);save(fig,'addition')

    fig,axs = plt.subplots(1,2,figsize=(7,3.25))
    vectors = {'q':np.array([1.,1.]),'a':np.array([4.,4.]),'b':np.array([1.,1.5])}
    for ax, normalized in zip(axs,[False,True]):
        for color,(name,z) in zip(COLORS,vectors.items()):
            end=z/np.linalg.norm(z) if normalized else z
            offset=(.04,.04)
            if normalized and name=='q':offset=(-.25,-.14)
            if normalized and name=='a':offset=(.03,-.04)
            arrow(ax,[0,0],end,color,name,offset)
        ax.set_aspect('equal');ax.grid(alpha=.2)
        ax.set_title('Normalized directions' if normalized else 'Original endpoints')
        ax.set(xlim=(-.1,1.1) if normalized else (-.25,4.8),
               ylim=(-.1,1.15) if normalized else (-.25,4.8))
    axs[0].plot([1,1],[1,1.5], 'k:',lw=2)
    save(fig,'angle-distance')

    fig,axs=plt.subplots(1,3,figsize=(7,2.8))
    t=np.linspace(0,2*np.pi,600)
    boundaries=[(np.array([1,0,-1,0,1]),np.array([0,1,0,-1,0])),
                (np.cos(t),np.sin(t)),
                (np.array([-1,1,1,-1,-1]),np.array([-1,-1,1,1,-1]))]
    for ax,(xs,ys),title,color in zip(axs,boundaries,['1-norm','2-norm','Infinity norm'],COLORS):
        ax.fill(xs,ys,color=color,alpha=.12);ax.plot(xs,ys,color=color,lw=2)
        ax.axhline(0,color='0.7',lw=.7);ax.axvline(0,color='0.7',lw=.7)
        ax.set(xlim=(-1.3,1.3),ylim=(-1.3,1.3),xticks=[-1,0,1],yticks=[-1,0,1],title=title)
        ax.set_aspect('equal')
    save(fig,'unit-balls')

    fig,ax=plt.subplots(figsize=(5.5,4.1))
    a=np.array([1.,2.]);x=np.array([3.,1.]);_,p,r=project(x,a)
    tt=np.array([-.2,1.6]);ax.plot(tt,2*tt,'--',color='0.5',label='span of a')
    arrow(ax,[0,0],x,COLORS[0],'x = (3, 1)',(-.7,-.35))
    arrow(ax,[0,0],p,COLORS[2],'p = (1, 2)',(-.9,.15))
    arrow(ax,p,x,COLORS[1],'', (0,0))
    ax.text(2.05,1.7,'r = (2, -1)',color=COLORS[1])
    ua=a/np.linalg.norm(a);ur=r/np.linalg.norm(r);h=.2
    corners=np.array([p+h*ua,p+h*ua+h*ur,p+h*ur]);ax.plot(*corners.T,color='0.2',lw=1)
    ax.set(xlim=(-.35,3.65),ylim=(-.45,3.5),xlabel='First coordinate',ylabel='Second coordinate')
    ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(loc='upper right');save(fig,'projection')


if __name__ == '__main__':
    result=numerical_checks()
    figures()
    (OUT/'ch02.json').write_text(json.dumps(with_environment(result,__file__),indent=2)+'\n')
    print(json.dumps(result,indent=2))
