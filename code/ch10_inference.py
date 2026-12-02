#!/usr/bin/env python3
"""Finite-sample inference checks, exact coverage, and seeded evaluation experiments."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
from itertools import product
from math import comb, exp, log, sqrt, pi, lgamma, ceil
from statistics import NormalDist
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'book/figures/ch10';OUT.mkdir(parents=True,exist_ok=True)
RESULTS=ROOT/'build/results';RESULTS.mkdir(parents=True,exist_ok=True)
SEED=20261202
rng=np.random.default_rng(SEED)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def close(a,b,atol=1e-10,rtol=1e-10):np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
def binom(n,p):return np.array([comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1)])
def beta_pdf(x,a,b):
    x=np.asarray(x)
    return np.exp((a-1)*np.log(x)+(b-1)*np.log1p(-x)+lgamma(a+b)-lgamma(a)-lgamma(b))
def beta_cdf_integer(x,a,b):
    # This helper implements only positive integer beta shapes.
    if any(not isinstance(t, (int, np.integer)) or isinstance(t, (bool, np.bool_)) or t < 1 for t in (a,b)):
        raise ValueError('Beta shapes must be positive integers for this CDF implementation.')
    if not np.isscalar(x) or not np.isfinite(x) or not 0 <= x <= 1:
        raise ValueError('CDF input must be a finite scalar in [0, 1].')
    n=a+b-1
    return sum(comb(n,j)*x**j*(1-x)**(n-j) for j in range(a,n+1))
def beta_quantile(q,a,b):
    """Quantile for positive integer beta shapes only; q must be in [0,1]."""
    beta_cdf_integer(0.,a,b)  # Validate the specialized shape contract.
    if not np.isscalar(q) or not np.isfinite(q) or not 0 <= q <= 1:
        raise ValueError('Quantile probability must lie in [0, 1].')
    if q == 0 or q == 1:return float(q)
    lo,hi=0.,1.
    for _ in range(70):
        mid=(lo+hi)/2
        if beta_cdf_integer(mid,a,b)<q:lo=mid
        else:hi=mid
    return (lo+hi)/2
z=NormalDist().inv_cdf(.975)
def wald(k,n,critical=z):
    phat=np.asarray(k)/n;h=critical*np.sqrt(phat*(1-phat)/n)
    return phat-h,phat+h
def wilson(k,n,critical=z):
    phat=np.asarray(k)/n;den=1+critical**2/n
    center=(phat+critical**2/(2*n))/den
    half=critical/den*np.sqrt(phat*(1-phat)/n+critical**2/(4*n*n))
    # Enforce the exact algebraic support against tiny endpoint roundoff.
    lower=np.where(np.asarray(k)==0,0.,np.maximum(0.,center-half))
    upper=np.where(np.asarray(k)==n,1.,np.minimum(1.,center+half))
    return lower,upper

# Exact estimator risks by binomial enumeration.
ps=np.linspace(0,1,401);n=4;k=np.arange(n+1)
risk_raw=[];risk_adjusted=[]
for p in ps:
    probs=binom(n,p);close(probs.sum(),1)
    raw=float(probs@((k/n-p)**2));adjusted=float(probs@(((k+1)/(n+2)-p)**2))
    close(raw,p*(1-p)/n)
    close(adjusted,(n*p*(1-p)+(1-2*p)**2)/(n+2)**2)
    risk_raw.append(raw);risk_adjusted.append(adjusted)
close(risk_adjusted,np.full(len(ps),1/36))
fig,ax=plt.subplots(figsize=(6.6,3.2),constrained_layout=True)
ax.plot(ps,risk_raw,label='Sample fraction K/4',color='#3f7c9e')
ax.plot(ps,risk_adjusted,label='Adjusted estimate (K + 1)/6',color='#d97732')
for p in [(3-sqrt(5))/6,(3+sqrt(5))/6]:ax.axvline(p,color='.7',ls='--',lw=.8)
ax.set(xlabel='True success probability p',ylabel='Mean squared error',title='Exact risk under four independent Bernoulli trials')
ax.legend(frameon=False,fontsize=9);save(fig,'risk')

# Likelihood maximizers and numerical values.
pgrid=np.linspace(.001,.999,999)
ratio=.7**7*.3**3/.5**10
close(ratio,2.2769316864)
measurements=np.arange(8.,13.);mean=measurements.mean();Q=np.sum((measurements-mean)**2)
close([mean,Q,Q/5,Q/4],[10,10,2,2.5])
close(np.dot([0,4],[1,1/4])/(1+1/4),.8)
fig,ax=plt.subplots(1,2,figsize=(8.6,3.3),constrained_layout=True)
for n,color in [(10,'#3f7c9e'),(100,'#d97732')]:
    k=int(.7*n);ll=k*np.log(pgrid)+(n-k)*np.log1p(-pgrid)
    optimum=k*log(.7)+(n-k)*log(.3)
    ax[0].plot(pgrid,np.exp(ll-optimum),color=color,label=f'{k} successes / {n}')
    ax[1].plot(pgrid,ll-optimum,color=color,label=f'n = {n}')
ax[0].set(xlabel='Parameter p',ylabel='Likelihood / maximum',title='Relative likelihood shape')
ax[1].set(xlabel='Parameter p',ylabel='Log likelihood minus maximum',ylim=(-35,1),title='Log scale exposes separation')
for a in ax:a.legend(frameon=False,fontsize=8)
save(fig,'likelihood')

# Beta posterior normalization/moments, using midpoint integration and exact identities.
x=(np.arange(100000)+.5)/100000
for a,b in [(2,2),(9,5),(1,1),(8,4),(6,5)]:
    dens=beta_pdf(x,a,b)
    close(dens.mean(),1,atol=1e-9)
    close(np.mean(x*dens),a/(a+b),atol=1e-9)
    close(np.mean(x*x*dens),a*(a+1)/((a+b)*(a+b+1)),atol=1e-9)
    for point in [.1,.4,.7,.9]:
        # Independent deterministic quadrature check of the binomial-sum CDF.
        local=(np.arange(20000)+.5)*point/20000
        close(point*beta_pdf(local,a,b).mean(),beta_cdf_integer(point,a,b),atol=3e-9)
credible=[beta_quantile(.025,9,5),beta_quantile(.975,9,5)]
close(beta_cdf_integer(credible[1],9,5)-beta_cdf_integer(credible[0],9,5),.95)
close(3/7-(9/14)**2,3/196)
close(2*(9/14)*(5/14)+2*(3/196),24/49)
fig,ax=plt.subplots(1,2,figsize=(8.6,3.4),constrained_layout=True)
for a,b,color in [(1,1,'#3f7c9e'),(2,2,'#d97732')]:
    ax[0].plot(pgrid,beta_pdf(pgrid,a,b),color=color,label=f'Prior Beta({a}, {b})')
    ax[1].plot(pgrid,beta_pdf(pgrid,a+7,b+3),color=color,label=f'Posterior Beta({a+7}, {b+3})')
ax[1].fill_between(pgrid,0,beta_pdf(pgrid,9,5),where=(pgrid>=credible[0])&(pgrid<=credible[1]),color='#d97732',alpha=.13)
ax[1].axvline(.7,color='.5',ls='--',lw=.8,label='MLE = 0.7')
ax[0].set(title='Before the ten observations',xlabel='Success probability p',ylabel='Prior density',ylim=(0,2))
ax[1].set(title='After seven successes',xlabel='Success probability p',ylabel='Posterior density')
for a in ax:a.legend(frameon=False,fontsize=8)
save(fig,'posterior')

# Gaussian posterior, predictive intervals, and exact reference quantiles.
v=1/(1+4/4);m=v*(0+4*3/4)
close([m,v],[1.5,.5])
parameter_interval=[m-z*sqrt(v),m+z*sqrt(v)]
predictive_interval=[m-z*sqrt(4+v),m+z*sqrt(4+v)]
t4=2.7764451052
s=t4/sqrt(t4*t4+4)
close(.5+.75*s-.25*s**3,.975,atol=2e-12)
known_interval=[10-z*2/5,10+z*2/5]
t_interval=[10-t4/sqrt(2),10+t4/sqrt(2)]
close(sum(binom(10,.5)[[0,1,2,3,7,8,9,10]]),.34375)

# Exact binomial interval coverage; sampling assumptions are explicit.
coverage={}
for method in ['Wald','Wilson']:
    fn=wald if method=='Wald' else wilson
    lower,upper=fn(np.arange(11),10)
    vals=[]
    for p in np.linspace(.001,.999,500):
        vals.append(float(binom(10,p)@((lower<=p)&(p<=upper))))
    coverage[method]=vals
    if method=='Wilson':
        assert np.min(lower)>-1e-14 and np.max(upper)<1+1e-14
lo,hi=wald(np.arange(3),2,1.96)
close(binom(2,.5)@((lo<=.5)&(.5<=hi)),.5)
coverage_selected={}
for p in [0.,.01,.05,.1,.5,.9,.95,.99,1.]:
    coverage_selected[str(p)]={}
    for name,fn in [('Wald',wald),('Wilson',wilson)]:
        lo,hi=fn(np.arange(11),10)
        coverage_selected[str(p)][name]=float(binom(10,p)@((lo<=p)&(p<=hi)))

for endpoint in ['0.0','1.0']:
    close(list(coverage_selected[endpoint].values()),[1,1])

# Simulated coverage with all observations generated, not just interval endpoints.
repetitions=30000
normal_samples=rng.normal(10,2,size=(repetitions,25));means=normal_samples.mean(axis=1)
known_covered=np.abs(means-10)<=z*2/5
known_coverage=float(known_covered.mean())
assert abs(known_coverage-.95)<6*sqrt(.95*.05/repetitions)
small=rng.normal(10,2,size=(repetitions,5));smallmean=small.mean(axis=1)
smallse=small.std(axis=1,ddof=1)/sqrt(5)
t_coverage=float(np.mean(np.abs(smallmean-10)<=t4*smallse))
plug_z_coverage=float(np.mean(np.abs(smallmean-10)<=z*smallse))
assert abs(t_coverage-.95)<6*sqrt(.95*.05/repetitions)
fig,ax=plt.subplots(1,2,figsize=(8.6,3.8),constrained_layout=True)
for i,center in enumerate(means[:60]):
    color='#3f7c9e' if abs(center-10)<=z*2/5 else '#d97732'
    ax[0].plot([center-z*2/5,center+z*2/5],[i,i],color=color,lw=1)
ax[0].axvline(10,color='.25',lw=1)
ax[0].set(xlabel='Interval for the mean',ylabel='Repeated sample',title='60 Gaussian intervals\nTrue mean 10')
for name,color in [('Wald','#d97732'),('Wilson','#3f7c9e')]:
    ax[1].plot(np.linspace(.001,.999,500),coverage[name],color=color,label=name,lw=1)
ax[1].axhline(.95,color='.3',ls='--',lw=1,label='Nominal 0.95')
ax[1].set(xlabel='True success probability p',ylabel='Exact coverage probability',ylim=(0,1.04),title='Binomial intervals: n = 10')
ax[1].legend(frameon=False,fontsize=8,loc='lower center');save(fig,'coverage')

# Exhaustive ordinary bootstrap for two small lists.
boot=np.array([np.mean(row) for row in product(measurements,repeat=5)])
close([boot.mean(),boot.var()],[10,.4])
boot3=np.array([np.mean(row) for row in product([0,1,2],repeat=3)])
close([boot3.mean(),boot3.var()],[1,2/9])
B=5000
boot_mc=rng.choice(measurements,size=(B,5),replace=True).mean(axis=1)
bootstrap_quantiles=np.quantile(boot,[.025,.975],method='linear').tolist()
fig,ax=plt.subplots(1,2,figsize=(8.6,3.3),constrained_layout=True)
ax[0].stem(measurements,np.full(5,.2),basefmt=' ')
ax[0].set(xlabel='Observed value',ylabel='Empirical probability mass',ylim=(0,.25),title='Resampling distribution for one draw')
unique,counts=np.unique(boot,return_counts=True)
ax[1].stem(unique,counts/len(boot),basefmt=' ')
ax[1].set(xlabel='Bootstrap sample mean',ylabel='Probability mass',title='All 3,125 ordered resamples of size five')
save(fig,'bootstrap')

# Equal-performance candidates: exact distribution of the maximum and simulation.
M_values=[1,2,5,10,25,50,100];n_select=20;R=20000
selection_counts=rng.binomial(n_select,.5,size=(R,max(M_values)))
fresh_counts=rng.binomial(200,.5,size=(R,len(M_values)))
single_probs=binom(n_select,.5);single_cdf=np.cumsum(single_probs)
selection={};exact_selected=[];observed_selected=[];fresh=[]
for j,M in enumerate(M_values):
    max_pmf=np.diff(np.r_[0,single_cdf**M])
    expected=float(max_pmf@np.arange(n_select+1)/n_select)
    selected=selection_counts[:,:M].max(axis=1)/n_select
    new=fresh_counts[:,j]/200
    assert abs(selected.mean()-expected)<.005
    assert abs(new.mean()-.5)<.003
    exact_selected.append(expected);observed_selected.append(float(selected.mean()));fresh.append(float(new.mean()))
    selection[str(M)]={'exact_expected_selected_accuracy':expected,'simulated_selected_accuracy':float(selected.mean()),'simulated_fresh_accuracy':float(new.mean()),'selection_sample_size':n_select,'fresh_sample_size':200}
close(np.diff(np.r_[0,np.cumsum(binom(2,.5))**2])@np.arange(3)/2,11/16)
fig,ax=plt.subplots(figsize=(6.8,3.4),constrained_layout=True)
ax.plot(M_values,exact_selected,color='#d97732',label='Expected best selection score')
ax.scatter(M_values,observed_selected,color='#d97732',s=24,label='Simulated selection score')
ax.plot(M_values,fresh,'o-',color='#3f7c9e',label='Fresh evaluation of selected model')
ax.axhline(.5,color='.5',ls='--',lw=1)
ax.set(xscale='log',xlabel='Number of equal-performance candidates',ylabel='Accuracy',ylim=(.45,.85),title='All candidates have true accuracy 0.5')
ax.legend(frameon=False,fontsize=8,loc='upper left');save(fig,'selection')

record={'numerical_conventions':{'beta_rule':'midpoint','beta_moment_points':100000,'beta_cdf_points':20000,'beta_cdf_points_tested':[.1,.4,.7,.9],'beta_shapes_tested':[[2,2],[9,5],[1,1],[8,4],[6,5]],'beta_bisection_iterations':70,'bootstrap_quantile_method':'linear'},'status':'passed','seed':SEED,'likelihood_ratio_7_of_10':ratio,
        'likelihood_ratio_70_of_100':ratio**10,'beta_9_5_equal_tailed_95':credible,
        'beta_9_5_posterior_mean':9/14,'beta_9_5_posterior_mode':2/3,
        'gaussian_parameter_interval':parameter_interval,'gaussian_predictive_interval':predictive_interval,
        'known_sigma_interval':known_interval,'unknown_sigma_t_interval':t_interval,
        'wald_7_10':list(map(float,wald(7,10))),'wilson_7_10':list(map(float,wilson(7,10))),
        'wilson_0_10':list(map(float,wilson(0,10))),
        'exact_binomial_interval_coverage_n10':coverage_selected,
        'coverage_repetitions':repetitions,'simulated_known_sigma_coverage':known_coverage,
        'simulated_t4_coverage':t_coverage,'simulated_plug_in_z_coverage_n5':plug_z_coverage,
        'bootstrap_five_exact_variance':float(boot.var()),'bootstrap_five_exact_percentiles':bootstrap_quantiles,
        'bootstrap_monte_carlo_repetitions':B,'bootstrap_mc_standard_error':float(boot_mc.std(ddof=1)),
        'selection_repetitions':R,'selection_results':selection,
        'finite_family_deviation_bound':sqrt(log(4000)/2000),'required_bound_sample_size':ceil(log(4000)/.0008),
        'known_sigma_required_sample_size':ceil((z*2/.2)**2),
        'limitations':'Exact enumeration establishes only stated finite examples; quadrature has finite-grid tolerance; seeded Monte Carlo illustrates sampling behavior and is not proof of universal coverage or generalization.'}
(RESULTS/'ch10.json').write_text(json.dumps(with_environment(record,__file__),indent=2)+'\n')
print(json.dumps(record,indent=2))
