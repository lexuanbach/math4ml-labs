#!/usr/bin/env python3
"""Run revised labs in a temporary tree and verify the regression cases."""
from pathlib import Path
import contextlib,io,json,runpy,shutil,sys,tempfile,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'build/validation';OUT.mkdir(parents=True,exist_ok=True)
checks=[]
def check(name,condition):
 if not bool(condition):raise AssertionError(name)
 checks.append({'check':name,'status':'passed'})
def rejects(name,fn):
 try:fn()
 except (ValueError,ArithmeticError):check(name,True)
 else:raise AssertionError(name+' was accepted')
results=[]
with tempfile.TemporaryDirectory(prefix='math4ml-revised-labs-') as temp:
 tr=Path(temp);shutil.copytree(ROOT/'code',tr/'code',ignore=shutil.ignore_patterns('__pycache__'))
 sys.path.insert(0,str(tr/'code'));modules={}
 for p in sorted((tr/'code').glob('ch*.py')):
  log=io.StringIO()
  try:
   with contextlib.redirect_stdout(log):modules[p.stem]=runpy.run_path(str(p),run_name='__main__')
   j=tr/'build/results'/f'{p.stem[:4]}.json';record=json.loads(j.read_text())
   (OUT/'lab-results').mkdir(exist_ok=True);shutil.copy2(j,OUT/'lab-results'/j.name)
   results.append({'script':p.name,'status':'passed','record':f'lab-results/{j.name}'})
   print('PASS',p.name,flush=True)
  except Exception:
   (OUT/(p.stem+'-failure.log')).write_text(log.getvalue()+'\n'+traceback.format_exc());raise
 m=modules['ch02_geometry'];rejects('cosine rejects matrix',lambda:m['cosine'](np.eye(2),np.eye(2)))
 m=modules['ch06_gradients'];rejects('scalar gradient rejects vector output',lambda:m['fd_grad'](lambda x:np.array([x[0],x[1]]),[1,2]));check('scalar gradient valid values',np.allclose(m['fd_grad'](lambda x:x@x,[1,2]),[2,4]))
 m=modules['ch08_probability'];rejects('moments reject negative masses',lambda:m['moments']([0,1],[2,-1]));b=m['binomial_interval_comparison'](100,.1,40,60);check('binomial bounds follow changed model',np.allclose(b['standardized_corrected_bounds'],[29.5/3,50.5/3]));check('normal tail avoids cancellation',0<b['normal_continuity_corrected']<1e-20)
 m=modules['ch10_inference'];check('Wilson exact boundary inclusion for n=1..100',all(m['wilson'](0,n)[0]==0 and m['wilson'](n,n)[1]==1 for n in range(1,101)));rejects('beta invalid probability',lambda:m['beta_quantile'](1.1,9,5));rejects('beta noninteger shapes',lambda:m['beta_quantile'](.5,1.2,3));check('beta endpoint quantiles',m['beta_quantile'](0,9,5)==0 and m['beta_quantile'](1,9,5)==1)
 m=modules['ch11_regression'];x=np.arange(-2.,3.)[:,None];y=x[:,0];a=m['fit'](x,y,0);b=m['fit'](x*1e-13,y,0);check('regression survives safe unit change',np.allclose(m['predict'](a,x),m['predict'](b,x*1e-13)));check('KKT nonzero branch retained',m['kkt'](np.array([[-1.],[1.]]),np.zeros(2),np.array([1e-14]),1)>.99)
 m=modules['ch12_classification'];rejects('entropy rejects invalid masses',lambda:m['entropy']([2,-1]));rejects('KL rejects invalid masses',lambda:m['kl']([1,0],[2,0]));rejects('class index rejects fraction',lambda:m['categorical_loss']([0,1,2],1.9));check('single-class AUC explicit undefined',m['auc'](np.ones(3),np.arange(3)) is None);check('KL support mismatch retained',np.isinf(m['kl']([1,0],[0,1])))
 m=modules['ch13_unsupervised']
 for label,x in [('small spread',np.array([-.01,0,.01])),('constant',np.ones(3))]:
  pars,info=m['em'](x,1,np.random.default_rng(1));check('EM valid floor: '+label,np.isfinite(info['average_log_likelihood']) and min(pars[2])>=.05 and np.all(np.diff(info['history'])>=-1e-8))
 m=modules['ch14_neural_networks'];rejects('metrics reject column-label broadcasting',lambda:m['metrics'](np.array([-2,2]),np.array([[0],[1]])));check('metrics correct paired accuracy',m['metrics'](np.array([-2,2]),np.array([0,1]))['accuracy']==1);pars=m['initialize'](2,np.random.default_rng(1));rejects('activation spelling validated',lambda:m['scores'](pars,np.zeros((1,2)),'tahn'))
 m=modules['ch15_logic'];check('editable relation accepts common witness',m['relation_properties']({(1,'a'),(2,'a')})==(True,True));check('editable relation empty semantics',m['relation_properties'](set(),[],['a'])==(True,True))
 m=modules['ch16_time_series'];rejects('AR rank deficiency is explicit',lambda:m['fit_ar'](np.full(10,10.),1));model=m['fit_ar'](np.array([0.,1.,1.,2.]),1);rejects('forecast rejects horizon zero',lambda:m['forecast'](model,[0,1,1,2],0));check('positive-horizon forecast unchanged',np.allclose(m['forecast'](model,[0,1,1,2],2),[2,2]))
 # Figures are staged until the revised manuscript is ready for a release rebuild.
 stage=OUT/'generated-figures';shutil.copytree(tr/'book/figures',stage,dirs_exist_ok=True)
report={'status':'passed','full_labs':results,'regression_checks':checks,'scope':'All revised chapter scripts plus targeted regression cases; not a mathematical proof or layout audit.'}
(OUT/'lab-validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(f'PASS: {len(results)} full labs; {len(checks)} regression checks.',flush=True)
