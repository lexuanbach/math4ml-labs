#!/usr/bin/env python3
"""Synthetic Chapter 1 examples, finite grid search, and original figure."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
import json
import itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
configure_plot_fonts()
ROOT=Path(__file__).resolve().parents[1]
x=np.array([10.,15.,20.,25.]);y=np.array([20.,28.,41.,49.])

def mse(pred,target):
    pred=np.asarray(pred);target=np.asarray(target)
    if pred.shape!=target.shape or pred.ndim!=1 or len(target)==0:
        raise ValueError('Expected equal-length nonempty one-dimensional arrays.')
    return float(np.mean((pred-target)**2))


def run():
    losses={str((a,b)):mse(a*x+b,y) for a,b in [(2,0),(1.6,8),(2,-.5)]}
    np.testing.assert_allclose(list(losses.values()),[1.5,8.5,1.25])
    grid=[(a,b,mse(a*x+b,y)) for a,b in itertools.product([0,1,2,3],[-1,-.5,0,.5,1])]
    best=min(grid,key=lambda z:z[2]);assert best==(2,-.5,1.25)
    F=9*x/5+32;converted=10*(F-32)/9-.5
    np.testing.assert_allclose(converted,2*x-.5)
    holdout=float((2*30-.5-57)**2);assert holdout==6.25
    polynomial=.001*np.prod(30-x);assert polynomial==15
    assert mse([10,0],[0,10])==100
    const_losses={str(c):mse(np.full_like(y,c),y) for c in [20,30,40,50]}
    np.testing.assert_allclose(list(const_losses.values()),[336.5,146.5,156.5,366.5])
    result={'inputs':x.tolist(),'targets':y.tolist(),'model_mse':losses,'best_grid_point':best,
            'grid_size':len(grid),'holdout_squared_error':holdout,
            'unit_conversion':{'fahrenheit_inputs':F.tolist(),'correct_predictions':converted.tolist(),'incorrect_predictions_without_conversion':(2*F-.5).tolist()},
            'constant_candidate_mse':const_losses,'checks':'passed',
            'scope':'Best point is certified only among the twenty grid candidates.'}
    out=ROOT/'build/results';out.mkdir(parents=True,exist_ok=True);(out/'ch01.json').write_text(json.dumps(with_environment(result,__file__),indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(6.2,3.9));xx=np.linspace(8,27,200)
    ax.plot(xx,2*xx-.5,color='#225A9F',label='Prediction: 2x - 0.5')
    ax.scatter(x,y,color='black',zorder=3,label='Observed rentals')
    for xi,yi,pi in zip(x,y,2*x-.5):ax.plot([xi,xi],[yi,pi],color='#B34B20',lw=2)
    ax.set(xlabel='Temperature (degrees Celsius)',ylabel='Rentals',xlim=(8,27),ylim=(14,57))
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.2);ax.legend(loc='upper left')
    fig.tight_layout();dest=ROOT/'book/figures/ch01';dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/'rental-fit.pdf',metadata={'CreationDate':None});fig.savefig(dest/'rental-fit.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2))
if __name__=='__main__':run()
