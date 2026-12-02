#!/usr/bin/env python3
"""Exact finite-model checks, seeded probability simulations, and original figures.

Run from the project root with Python 3, NumPy, and Matplotlib. Simulations
illustrate distributional claims; they are not proofs of the LLN or CLT.
"""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
from itertools import combinations, product
from math import comb, erf, erfc, exp, factorial, sqrt, pi
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'book/figures/ch08'
RESULTS = ROOT / 'build/results'
OUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False})
SEED = 20261202
rng = np.random.default_rng(SEED)

def close(a, b, atol=1e-10, rtol=1e-10):
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)

def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight')
    fig.savefig(OUT / (name + '.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)

def phi(x):
    return np.exp(-np.asarray(x)**2 / 2) / sqrt(2*pi)

def Phi(x):
    return erfc(-x / sqrt(2)) / 2

def normal_interval(lower, upper):
    # Use the survival function in the positive tail to avoid subtracting two ones.
    return (erfc(lower/sqrt(2))-erfc(upper/sqrt(2)))/2 if lower>=0 else Phi(upper)-Phi(lower)

def moments(values, probs):
    values, probs = np.asarray(values, dtype=float), np.asarray(probs, dtype=float)
    if values.ndim != 1 or values.size == 0 or values.shape != probs.shape:
        raise ValueError('Values and probabilities must be matching nonempty vectors.')
    if not np.isfinite(values).all() or not np.isfinite(probs).all():
        raise ValueError('Values and probabilities must be finite.')
    if np.any(probs < 0) or not np.isclose(probs.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError('Probabilities must be nonnegative and sum to one.')
    mean = probs @ values
    var = probs @ (values - mean)**2
    return float(mean), float(var)

def binomial(n, p):
    return np.array([comb(n, k) * p**k * (1-p)**(n-k)
                     for k in range(n+1)])

# Event calculations and Bayes identities.
factory = np.array([[.009, .001], [.0495, .9405]])
close(factory.sum(), 1)
posterior = factory[0, 0] / factory[:, 0].sum()
close(posterior, 2/13)
close(.0081 / (.0081 + .002475), 36/47)
close(.001 / .9415, 2/1883)
close(.9*(1/19) / (.9/19 + .05*(1-1/19)), .5)
close(.009 / (.009 + .99/110), .5)
# Pairwise independent fair bits; joint independence fails.
bits = np.array([(u, v, u ^ v) for u, v in product([0, 1], repeat=2)])
for i, j in combinations(range(3), 2):
    close(np.unique(bits[:, [i, j]], axis=0, return_counts=True)[1], [1,1,1,1])
assert np.mean(np.all(bits == 0, axis=1)) == .25

fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.25), constrained_layout=True)
ax[0].bar(['Defective', 'Good'], [90, 495], color=['#d97732', '#3f7c9e'])
for i, count in enumerate([90, 495]):
    ax[0].text(i, count+12, str(count), ha='center')
ax[0].set(ylabel='Flagged parts', ylim=(0, 565),
          title='Illustrative counts among 10,000 parts')
p = np.linspace(0, .2, 401)
ax[1].plot(p, .9*p/(.9*p+.05*(1-p)), color='#3f7c9e', lw=2)
ax[1].scatter([.01, .1], [2/13, 2/3], color='#d97732', zorder=3)
ax[1].axhline(.5, color='.65', lw=.8, ls='--')
ax[1].set(xlabel='Defect base rate', ylabel='P(defect | flag)',
          ylim=(0, 1), title='Same conditional flag rates')
save(fig, 'base-rates')

# Discrete and continuous distributions; algebraic values and quadrature.
close(moments([-1, 0, 2], [.25, .5, .25]), [.25, 19/16])
x = (np.arange(200000)+.5)/200000
# Midpoint quadrature tolerance includes its deterministic discretization error.
close(np.mean(2*x), 1)
close(np.mean(x*2*x), 2/3, atol=1e-10)
close(np.mean(x*x*2*x), .5, atol=1e-10)
quadrature = {'rule':'midpoint','interval':[0,1],'points':len(x),
 'absolute_errors': {'normalization':float(abs(np.mean(2*x)-1)),
 'first_moment':float(abs(np.mean(x*2*x)-2/3)),
 'second_moment':float(abs(np.mean(x*x*2*x)-.5))},'atol':1e-10,'rtol':1e-10}
close(.7*4/3 - .7**2, 133/300)
fig, ax = plt.subplots(2, 2, figsize=(8.6, 5.5), constrained_layout=True)
ax[0, 0].stem([0, 1, 2], [.25, .5, .25], basefmt=' ')
ax[0, 0].set(xlim=(-.5, 2.5), ylim=(0, .62), title='Head count: PMF', ylabel='Mass')
# Explicit half-open CDF steps, including visible endpoint conventions.
for lo, hi, height in [(-.5, 0, 0), (0, 1, .25), (1, 2, .75), (2, 2.5, 1)]:
    ax[1, 0].plot([lo, hi], [height, height], color='#3f7c9e', lw=2)
for loc, left, right in [(0,0,.25),(1,.25,.75),(2,.75,1)]:
    ax[1, 0].scatter([loc], [left], facecolors='white', edgecolors='#3f7c9e', zorder=4)
    ax[1, 0].scatter([loc], [right], color='#3f7c9e', zorder=4)
ax[1, 0].set(xlim=(-.5,2.5), ylim=(-.05,1.08), xlabel='x', ylabel='F(x)', title='CDF jumps equal point masses')
t = np.linspace(0, 1, 401)
ax[0, 1].plot(t, 2*t, color='#d97732', lw=2)
ax[0, 1].fill_between(t, 0, 2*t, where=(t>=.5)&(t<=.75), color='#d97732', alpha=.3)
ax[0, 1].set(xlim=(0,1), ylim=(0,2.1), ylabel='Density', title='Triangular density; shaded area = 5/16')
ax[1, 1].plot(t, t*t, color='#d97732', lw=2)
ax[1, 1].set(xlabel='x', ylabel='F(x)', title='Continuous CDF', xlim=(0,1), ylim=(0,1.08))
save(fig, 'mass-density')

b = binomial(10, .3)
close(moments(np.arange(11), b), [3, 2.1])
pois_k = np.arange(30)
pois = np.array([exp(-3)*3**int(k)/factorial(int(k)) for k in pois_k])
assert 0 <= 1-pois.sum() < 1e-12
close(pois @ pois_k, 3, atol=1e-10)
close(pois @ (pois_k-3)**2, 3, atol=1e-10)
fig, ax = plt.subplots(2, 2, figsize=(8.6,5.6), constrained_layout=True)
ax[0,0].stem(np.arange(11), b, basefmt=' ')
ax[0,0].set(xlabel='Count k', ylabel='Mass', title='Binomial: n = 10, p = 0.3')
ax[0,1].stem(pois_k[:13], pois[:13], basefmt=' ')
ax[0,1].set(xlabel='Count k', ylabel='Mass', title='Poisson: mean 3 (tail beyond 12 omitted)')
t = np.linspace(0,5,401)
ax[1,0].plot(t,np.exp(-t),label='Rate 1',color='#3f7c9e')
ax[1,0].plot(t,2*np.exp(-2*t),label='Rate 2',color='#d97732')
ax[1,0].set(xlabel='Waiting time t',ylabel='Density',title='Exponential');ax[1,0].legend(frameon=False)
t = np.linspace(-5,5,401)
ax[1,1].plot(t,phi(t),label='Mean 0, variance 1',color='#3f7c9e')
ax[1,1].plot(t,phi((t-1)/2)/2,label='Mean 1, variance 4',color='#d97732')
ax[1,1].set(xlabel='Measurement x',ylabel='Density',title='Gaussian');ax[1,1].legend(frameon=False,fontsize=8)
save(fig,'distributions')

# Joint table, nonlinear dependence, and total variance.
joint = np.array([[.4,.1],[.2,.3]])
close(joint.sum(),1)
ex,ey = joint[1,:].sum(),joint[:,1].sum()
cov_xy = joint[1,1]-ex*ey
close([ex,ey,cov_xy],[.5,.4,.1])
close(moments([0,1,2],[.4,.3,.3]),[.9,.69])
x_disc=np.array([-1.,0,1]);y_disc=x_disc*x_disc
close(np.mean(x_disc*y_disc)-np.mean(x_disc)*np.mean(y_disc),0)
within = .25*1+.75*9
between = .25*(0-3)**2+.75*(4-3)**2
close([within,between,within+between],[7,3,10])
fig,ax=plt.subplots(1,2,figsize=(8.6,3.3),constrained_layout=True)
ax[0].scatter(x_disc,y_disc,s=120,color='#3f7c9e')
for xx,yy in zip(x_disc,y_disc):ax[0].annotate('mass 1/3',(xx,yy),xytext=(0,12),textcoords='offset points',ha='center')
ax[0].set(xlim=(-1.5,1.5),ylim=(-.3,1.5),xticks=[-1,0,1],yticks=[0,1],xlabel='X',ylabel='Y = X²',title='Dependent with covariance zero')
t=np.linspace(-2,10,601)
ax[1].plot(t,.5*phi(t-2),label='Line 1 contribution',color='#3f7c9e')
ax[1].plot(t,.5*phi(t-6),label='Line 2 contribution',color='#d97732')
ax[1].plot(t,.5*phi(t-2)+.5*phi(t-6),label='Mixture',color='.25',lw=2)
ax[1].axvline(4,color='.65',ls='--',lw=1)
ax[1].set(xlabel='Measurement',ylabel='Density',title='Within variance 1; total variance 5')
ax[1].legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.2),ncol=1)
save(fig,'dependence')

# Exact Gaussian geometry; sample discrepancies are reported separately.
mu=np.array([1.,-1.]);A=np.array([[2.,0],[1.,1.]])
Sigma=A@A.T
close(Sigma,[[4,2],[2,2]])
eig,Q=np.linalg.eigh(Sigma)
close(eig,[3-sqrt(5),3+sqrt(5)])
W=(Q*(1/np.sqrt(eig)))@Q.T
close(W@Sigma@W.T,np.eye(2))
point=np.array([3.,0.]);z_point=np.linalg.solve(A,point-mu)
close(z_point,[1,0]);close((point-mu)@np.linalg.solve(Sigma,point-mu),1)
close(np.array([2,-1])@Sigma@np.array([2,-1]),10)
z=rng.normal(size=(1500,2));samples=z@A.T+mu
white=np.linalg.solve(A,(samples-mu).T).T
close(white,z)
fig,ax=plt.subplots(1,3,figsize=(9,3.3),constrained_layout=True)
theta=np.linspace(0,2*pi,301);circle=np.array([np.cos(theta),np.sin(theta)])
for panel,cloud,title in zip(ax,[z,samples,white],['Independent standard coordinates','Correlated Gaussian coordinates','After triangular whitening']):
    panel.scatter(cloud[:,0],cloud[:,1],s=3,alpha=.2,color='#3f7c9e')
    panel.set_title(title,fontsize=9);panel.set_aspect('equal',adjustable='box')
for r in [1,2]:
    ax[0].plot(*(r*circle),color='#d97732',lw=1)
    ax[1].plot(*(mu[:,None]+A@(r*circle)),color='#d97732',lw=1)
    ax[2].plot(*(r*circle),color='#d97732',lw=1)
for panel in ax:panel.set(xlabel='First coordinate',ylabel='Second coordinate')
save(fig,'gaussian')
# Gaussian residual identity and variance, checked algebraically.
a=Sigma[1,0]/Sigma[0,0]
residual=np.array([-a,1.])
close(residual@Sigma@np.array([1.,0]),0)
close(residual@Sigma@residual,1)

# LLN/CLT simulation: independent repetitions, common reproducible seed.
repetitions=40000
sizes=[1,5,30]
mean_samples={n:rng.exponential(scale=1,size=(repetitions,n)).mean(axis=1) for n in sizes}
summary={}
for n,vals in mean_samples.items():
    summary[str(n)]={'mean':float(vals.mean()),'variance':float(vals.var()),
                     'theoretical_mean':1.,'theoretical_variance':1/n}
    # Broad Monte Carlo sanity checks, not theorem verification.
    assert abs(vals.mean()-1)<6/sqrt(n*repetitions)
    assert abs(vals.var()-1/n)<.08/n
running=rng.exponential(scale=1,size=5000)
running=np.cumsum(running)/np.arange(1,len(running)+1)
fig,ax=plt.subplots(2,2,figsize=(8.6,5.8),constrained_layout=True)
ax[0,0].plot(np.arange(1,5001),running,lw=1,color='#3f7c9e')
ax[0,0].axhline(1,color='#d97732',ls='--',label='True mean')
ax[0,0].set(xscale='log',xlabel='Number of observations',ylabel='Running average',title='One exponential sample path')
ax[0,0].legend(frameon=False,fontsize=8)
xx=np.linspace(-4,5,401)
for panel,n in zip([ax[0,1],ax[1,0],ax[1,1]],sizes):
    vals=sqrt(n)*(mean_samples[n]-1)
    panel.hist(vals,bins=90,density=True,color='#3f7c9e',alpha=.65)
    panel.plot(xx,phi(xx),color='#d97732',lw=1.7,label='Standard Gaussian')
    panel.set(xlim=(-4,5),xlabel='Standardized average',ylabel='Density',title=f'{repetitions:,} repeated samples; n = {n}')
    panel.legend(frameon=False,fontsize=8)
save(fig,'averages')
def binomial_interval_comparison(n, p, lower, upper):
    if not isinstance(n, (int, np.integer)) or n < 1 or not 0 < p < 1:
        raise ValueError('Normal comparison requires positive integer n and 0 < p < 1.')
    if any(not isinstance(k, (int, np.integer)) for k in (lower, upper)) or not 0 <= lower <= upper <= n:
        raise ValueError('Use integer bounds with 0 <= lower <= upper <= n.')
    mean, sd = n*p, sqrt(n*p*(1-p))
    bounds = [(lower-.5-mean)/sd, (upper+.5-mean)/sd]
    raw_bounds = [(lower-mean)/sd, (upper-mean)/sd]
    return {'n':n, 'p':p, 'lower':lower, 'upper':upper,
            'exact':float(binomial(n,p)[lower:upper+1].sum()),
            'normal_continuity_corrected':normal_interval(*bounds),
            'normal_uncorrected':normal_interval(*raw_bounds),
            'standardized_corrected_bounds':bounds, 'standardized_raw_bounds':raw_bounds}
binomial_comparison=binomial_interval_comparison(100,.5,40,60)
exact_binomial=binomial_comparison['exact']
normal_corrected=binomial_comparison['normal_continuity_corrected']
normal_uncorrected=binomial_comparison['normal_uncorrected']
assert abs(exact_binomial-normal_corrected)<abs(exact_binomial-normal_uncorrected)

# Enumerate finite gradients instead of estimating their moments by simulation.
g=np.array([-2.,0,3,7]);gmean=float(g.mean());gvar=float(g.var())
with_replacement=np.array([(g[i]+g[j])/2 for i,j in product(range(4),repeat=2)])
without=np.array([(g[i]+g[j])/2 for i,j in combinations(range(4),2)])
close([gmean,gvar],[2,11.5])
close([with_replacement.mean(),with_replacement.var()],[2,23/4])
close([without.mean(),without.var()],[2,23/6])
# Vector finite-population covariance formula for all batch sizes.
G=np.array([[-2.,1],[0.,-1],[3.,2],[7.,0]])
centered=G-G.mean(axis=0);cov_g=centered.T@centered/4
for m in range(1,5):
    batches=np.array([G[list(ids)].mean(axis=0) for ids in combinations(range(4),m)])
    c=batches-batches.mean(axis=0)
    close(batches.mean(axis=0),G.mean(axis=0))
    close(c.T@c/len(c),(4-m)/(m*3)*cov_g)
# Unequal-probability estimator and optimal linear combination.
close(moments([1/(2*.25),3/(2*.75)],[.25,.75]),[2,0])
close(moments([1,3],[.25,.75]),[2.5,.75])
optimal=np.array([6/7,1/7]);Sigma_measure=np.array([[4.,3],[3,9]])
close(optimal@Sigma_measure@optimal,27/7)
fig,ax=plt.subplots(1,2,figsize=(8.6,3.4),constrained_layout=True)
for vals,label,color,offset in [(with_replacement,'With replacement','#3f7c9e',-.05),
                                (without,'Without replacement','#d97732',.05)]:
    v,c=np.unique(vals,return_counts=True)
    ax[0].vlines(v+offset,0,c/len(vals),color=color,lw=2)
    ax[0].scatter(v+offset,c/len(vals),s=23,color=color,label=label)
ax[0].set(xlabel='Size-two batch mean',ylabel='Probability mass',title='Finite gradients: −2, 0, 3, 7')
ax[0].legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.2),ncol=1)
n=np.arange(1,101)
ax[1].plot(n,5/n,label='Independent errors: 5/n',color='#3f7c9e')
ax[1].plot(n,1+4/n,label='Shared offset: 1 + 4/n',color='#d97732')
ax[1].axhline(1,color='.65',ls='--',lw=.8)
ax[1].set(xlabel='Number of measurements',ylabel='Variance of the average',title='Same marginal variance, different dependence')
ax[1].legend(frameon=False,fontsize=8)
save(fig,'batch-variance')

record={'quadrature':quadrature,'random_stream_policy':'One shared generator; earlier draws affect later simulations.', 'seed':SEED,'status':'passed','factory_joint_probabilities':factory.tolist(),
        'defect_given_flag':posterior,'defect_given_two_conditionally_independent_flags':36/47,
        'gaussian_mean':mu.tolist(),'gaussian_covariance':Sigma.tolist(),
        'gaussian_sample_mean':samples.mean(axis=0).tolist(),
        'gaussian_sample_covariance_n_divisor':((samples-samples.mean(axis=0)).T@(samples-samples.mean(axis=0))/len(samples)).tolist(),
        'repeated_exponential_samples':repetitions,'sample_mean_simulation':summary,
        'binomial_100_half_interval_40_60':binomial_comparison,
        'batch_means_with_replacement':with_replacement.tolist(),
        'batch_means_without_replacement':without.tolist(),
        'batch_variances':{'with_replacement':float(with_replacement.var()),'without_replacement':float(without.var())},
        'exercise_numerical_checks':{'binomial_20_002_zero':.98**20,'binomial_20_002_one':20*.02*.98**19,
                                    'optimal_linear_average_variance':27/7,'clt_exponential_interval':Phi(2)-Phi(-2)},
        'limitations':'Exact enumerations verify finite examples; numerical quadrature has stated tolerance; seeded Monte Carlo checks illustrate rather than prove distributional theorems.'}
(RESULTS/'ch08.json').write_text(json.dumps(with_environment(record,__file__),indent=2)+'\n')
print(json.dumps(record,indent=2))
