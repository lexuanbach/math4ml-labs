#!/usr/bin/env python3
"""Exhaustive checks for the finite logic examples in stable chapter ch15."""
from pathlib import Path
from lab_support import with_environment, configure_plot_fonts
from itertools import product
import json
ROOT=Path(__file__).resolve().parents[1]


def implies(p,q):
    return (not p) or q


DEFAULT_RELATION={(1,'a'),(2,'b')}
EXAMPLES=[1,2]
PARAMETERS=['a','b']

def relation_properties(relation, examples=EXAMPLES, parameters=PARAMETERS):
    return (all(any((i,w) in relation for w in parameters) for i in examples),
            any(all((i,w) in relation for i in examples) for w in parameters))

def checks(relation=None):
    table=[]
    for p,q in product([False,True],repeat=2):
        assert (not(p and q)) == ((not p) or (not q))
        assert (not(p or q)) == ((not p) and (not q))
        assert implies(p,q) == implies(not q,not p)
        assert implies(p,q) == ((not p) or q)
        table.append({'P':p,'Q':q,'implication':implies(p,q),
                      'converse':implies(q,p),'equivalence':p==q})
    converse_counterexamples=[row for row in table if row['implication']!=row['converse']]
    assert converse_counterexamples
    assert relation_properties({(1,'a'),(2,'b')}) == (True,False)
    relation=DEFAULT_RELATION if relation is None else set(relation)
    every_has_some,one_for_all=relation_properties(relation)
    assert all([]) and not any([])
    samples=[-1.,0.,1.]
    def classifier(x):return int(x>=0)
    def target_one(x):return classifier(x)
    def target_two(x):return 0 if x==.5 else classifier(x)
    assert all(classifier(x)==target_one(x)==target_two(x) for x in samples)
    assert classifier(.5)!=target_two(.5)
    # Enumerate a genuinely finite domain and all truth values of two predicates.
    for pv in product([False,True],repeat=2):
        for qv in product([False,True],repeat=2):
            assert any(p or q for p,q in zip(pv,qv)) == (any(pv) or any(qv))
    assert all(p or q for p,q in [(True,False),(False,True)])
    assert not(all([True,False]) or all([False,True]))
    for n in range(1,101):
        assert sum(range(1,n+1))==n*(n+1)//2
        assert sum(range(1,2*n,2))==n*n
    result={'truth_assignments':table,'converse_counterexamples':converse_counterexamples,
            'every_example_has_a_parameter':every_has_some,'one_parameter_fits_all':one_for_all,
            'relation':sorted([list(pair) for pair in relation]),
            'test_inputs':samples,'observed_accuracy_both_targets':sum(classifier(x)==target_one(x)==target_two(x) for x in samples)/len(samples),
            'unobserved_counterexample':.5,'checks':'passed',
            'scope':'Propositional checks are exhaustive. Integer examples supplement proofs; classifier tests do not exhaust real inputs.'}
    out=ROOT/'build/results';out.mkdir(parents=True,exist_ok=True)
    (out/'ch15.json').write_text(json.dumps(with_environment(result,__file__),indent=2)+'\n')
    return result


def figure(relation=None):
    relation=DEFAULT_RELATION if relation is None else set(relation)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    configure_plot_fonts()
    from matplotlib.patches import Rectangle
    fig,ax=plt.subplots(figsize=(5.5,3.3))
    for i in range(2):
        for j in range(2):
            good=(EXAMPLES[i],PARAMETERS[j]) in relation
            ax.add_patch(Rectangle((j,1-i),1,1,facecolor='#DCE8F3' if good else 'white',edgecolor='0.3'))
            ax.text(j+.5,1-i+.5,'correct' if good else 'incorrect',ha='center',va='center',fontsize=12)
    ax.set(xlim=(0,2),ylim=(0,2),xticks=[.5,1.5],xticklabels=['Parameter a','Parameter b'],
           yticks=[.5,1.5],yticklabels=['Example 2','Example 1'])
    ax.tick_params(length=0);ax.set_aspect('equal')
    rowwise,shared=relation_properties(relation)
    ax.set_title(f'Witness in every row: {rowwise}; shared witness: {shared}',fontsize=10,pad=15)
    fig.tight_layout();dest=ROOT/'book/figures/ch15';dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/'witnesses.pdf',metadata={'CreationDate':None});fig.savefig(dest/'witnesses.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    result=checks()
    try:figure()
    except ImportError:print('Matplotlib unavailable: numerical checks saved; install it to regenerate the figure.')
    print(json.dumps(result,indent=2))
