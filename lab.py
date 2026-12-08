"""Bounded local scientific computations. No LLM or arbitrary code execution."""
import json
import numpy as np
from scipy import stats, integrate, optimize

EXAMPLES={
 'statistics':['Statistical tests','Welch two-sample t-test','{"a":[1,2,3,4,5],"b":[3,4,5,6,7]}'],
 'correlation':['Correlation analysis','Pearson and Spearman correlation','{"x":[1,2,3,4,5],"y":[2,4,5,8,9]}'],
 'bootstrap':['Uncertainty / Bootstrap','Bootstrap confidence interval for mean','{"x":[1,2,3,4,5,6,7,8]}'],
 'montecarlo':['Monte Carlo Lab','Estimate probability under a normal model','{"mean":0,"sd":1,"threshold":1}'],
 'ode':['Differential Equation Lab','Numerical damped harmonic oscillator','{"damping":0.2,"frequency":2,"time":10}'],
 'classification':['Classification Lab','Held-out logistic regression','{"x":[[0],[1],[2],[3],[4],[5],[6],[7],[8],[9],[10],[11]],"y":[0,0,0,0,0,0,1,1,1,1,1,1]}'],
 'clustering':['Clustering Lab','K-means clustering','{"x":[[0,0],[0,1],[1,0],[8,8],[8,9],[9,8]],"k":2}'],
 'neural':['Neural Network Lab','Small local MLP regression','{"x":[[0],[1],[2],[3],[4],[5],[6],[7],[8],[9],[10],[11]],"y":[0,1,4,9,16,25,36,49,64,81,100,121]}'],
 'causal':['Causal Adjustment Lab','OLS adjustment; assumes no unmeasured confounding','{"treatment":[0,1,0,1,0,1,0,1],"outcome":[1,3,2,4,3,5,4,6],"confounders":[[1],[1],[2],[2],[3],[3],[4],[4]]}'],
 'network':['Graph Analytics','Analyze supplied directed edges','{"edges":[["AI","ML"],["ML","DL"],["AI","Logic"]]}'],
 'regression':['Function Discovery','Compare linear, polynomial, exponential and logarithmic candidates','{"x":[1,2,3,4,5,6,7,8,9,10,11,12],"y":[1,4,9,16,25,36,49,64,81,100,121,144]}'],
 'numerical':['Numerical Optimization','Bounded minimization of a quadratic','{"a":2,"b":-8,"c":3,"lower":-10,"upper":10}'],
 'anova':['ANOVA Lab','One-way ANOVA','{"groups":[[1,2,3],[3,4,5],[5,6,7]]}'],
 'pca':['Dimensionality Reduction','Principal component analysis','{"x":[[1,2],[2,4],[3,5],[4,8],[5,9]]}'],
}
def arr(v,dim=1):
 a=np.asarray(v,dtype=float)
 if a.ndim!=dim or not 2<=len(a)<=500 or a.size>10000 or not np.isfinite(a).all() or np.max(np.abs(a))>1e9: raise ValueError('Use bounded finite numeric arrays, 2–500 rows.')
 return a

def series(x,y): return [{'x':float(a),'y':float(b)} for a,b in zip(x,y) if np.isfinite(a) and np.isfinite(b)]
def run(mode,query):
 d=json.loads(query); rng=np.random.default_rng(42); s=[]; graph=[]
 if mode=='statistics':
  a,b=arr(d['a']),arr(d['b']); t,p=stats.ttest_ind(a,b,equal_var=False); out=f'Welch t={t:.6g}; p={p:.6g}. Assumes independent observations.'
 elif mode=='correlation':
  x,y=arr(d['x']),arr(d['y']); out=f'Pearson r={stats.pearsonr(x,y).statistic:.6g}; Spearman rho={stats.spearmanr(x,y).statistic:.6g}. Correlation is not causation.'; s=series(x,y)
 elif mode=='bootstrap':
  x=arr(d['x']); means=rng.choice(x,(2000,len(x)),replace=True).mean(axis=1); lo,hi=np.quantile(means,[.025,.975]); out=f'Mean={x.mean():.6g}; 95% percentile bootstrap interval [{lo:.6g}, {hi:.6g}]. Assumes representative IID observations.'
 elif mode=='montecarlo':
  m,sd,t=map(float,(d['mean'],d['sd'],d['threshold'])); assert np.isfinite([m,sd,t]).all() and 0<sd<=1e9; x=rng.normal(m,sd,10000); p=np.mean(x>t); out=f'P(X > threshold) ≈ {p:.6g}; Monte Carlo standard error {np.sqrt(p*(1-p)/len(x)):.6g}. Model-based estimate.'
 elif mode=='ode':
  c,w,t=map(float,(d['damping'],d['frequency'],d['time'])); assert 0<=c<=20 and 0<w<=20 and 0<t<=100; sol=integrate.solve_ivp(lambda t,z:[z[1],-c*z[1]-w*w*z[0]],(0,t),[1,0],t_eval=np.linspace(0,t,201),rtol=1e-7,atol=1e-9); out=f'Damped oscillator: {sol.message}'; s=series(sol.t,sol.y[0])
 elif mode in ('classification','neural'):
  from sklearn.model_selection import train_test_split
  from sklearn.pipeline import make_pipeline
  from sklearn.preprocessing import StandardScaler
  from sklearn.linear_model import LogisticRegression
  from sklearn.neural_network import MLPRegressor
  from sklearn.compose import TransformedTargetRegressor
  from sklearn.exceptions import ConvergenceWarning
  import warnings
  from sklearn.metrics import accuracy_score,mean_squared_error
  x,y=arr(d['x'],2),arr(d['y']); assert len(x)>=12 and len(x)==len(y); a,b,c,e=train_test_split(x,y,test_size=.33,random_state=42,stratify=y if mode=='classification' else None); model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500) if mode=='classification' else TransformedTargetRegressor(regressor=MLPRegressor(hidden_layer_sizes=(32,16),solver="lbfgs",max_iter=1500,random_state=42),transformer=StandardScaler()));
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter("always",ConvergenceWarning); model.fit(a,c)
  p=model.predict(b); out=('Held-out accuracy: '+str(accuracy_score(e,p)) if mode=='classification' else 'Held-out MSE: '+str(mean_squared_error(e,p)))+'; small sample results are unstable.';
  if mode=='neural': out+=' Convergence warning: '+('yes' if any(issubclass(w.category,ConvergenceWarning) for w in caught) else 'none reported')+'.'
  s=series(range(len(p)),p)
 elif mode=='clustering':
  from sklearn.cluster import KMeans
  x=arr(d['x'],2); k=int(d['k']); assert 2<=k<=min(10,len(x)); m=KMeans(n_clusters=k,n_init=10,random_state=42).fit(x); out=f'Labels: {m.labels_.tolist()}\nInertia: {m.inertia_:.6g}'
 elif mode=='causal':
  import statsmodels.api as sm
  t,y,c=arr(d['treatment']),arr(d['outcome']),arr(d['confounders'],2); X=sm.add_constant(np.column_stack([t,c]),has_constant='add'); assert len(y)>X.shape[1] and np.linalg.matrix_rank(X)==X.shape[1]; m=sm.OLS(y,X).fit(); out=f'Adjusted treatment coefficient: {m.params[1]:.6g}. Causal interpretation requires correct adjustment set, positivity and no unmeasured confounding; not established by this calculation.'
 elif mode=='network':
  import networkx as nx
  edges=d['edges']; assert 1<=len(edges)<=100 and all(len(e)==2 and all(isinstance(v,str) and len(v)<=100 for v in e) for e in edges); g=nx.DiGraph(edges); out=f'Nodes: {len(g)}; edges: {g.number_of_edges()}; DAG: {nx.is_directed_acyclic_graph(g)}\nPageRank: {nx.pagerank(g)}'; graph=[dict(source=a,target=b,relation='supplied edge') for a,b in list(g.edges)[:30]]
 elif mode=='regression':
  x,y=arr(d['x']),arr(d['y']); assert len(x)>=12 and len(x)==len(y); idx=rng.permutation(len(x)); a,b=idx[:int(.7*len(x))],idx[int(.7*len(x)):]; candidates=[]
  for name,f in [('linear',lambda x:np.column_stack([np.ones(len(x)),x])),('quadratic',lambda x:np.column_stack([np.ones(len(x)),x,x*x])),('logarithmic',lambda x:np.column_stack([np.ones(len(x)),np.log(x)])),('cubic',lambda x:np.column_stack([np.ones(len(x)),x,x*x,x*x*x]))]:
   with np.errstate(all='ignore'): z=f(x)
   if not np.isfinite(z).all(): continue
   coef=np.linalg.lstsq(z[a],y[a],rcond=None)[0]; pred=z@coef; mse=np.mean((pred[b]-y[b])**2); candidates.append((mse,name,coef,pred))
  # Fit a variable exponential rate on training data only.
  if np.all(y[a]>0) or np.all(y[a]<0):
   sign=float(np.sign(y[a][0])); center=float(np.mean(x[a])); scale=float(np.std(x[a]))
   if scale>0:
    z=(x-center)/scale; slope,intercept=np.polyfit(z[a],np.log(np.abs(y[a])),1)
    with np.errstate(over='ignore',invalid='ignore'):
     pred=sign*np.exp(intercept+slope*z)
     mse=float(np.mean((pred[b]-y[b])**2))
    if np.isfinite(pred).all() and np.isfinite(mse):
     candidates.append((mse,'exponential (sign * exp(intercept + rate * (x-center)/scale))',np.array([sign,intercept,slope,center,scale]),pred))
  mse,name,coef,pred=min(candidates,key=lambda v:v[0]); out=f'Best candidate: {name}; validation MSE {mse:.6g}; coefficients {coef.tolist()}. Fixed function library, not unrestricted symbolic regression.'; order=np.argsort(x); s=series(x[order],pred[order])
 elif mode=='numerical':
  a,b,c,l,u=map(float,(d['a'],d['b'],d['c'],d['lower'],d['upper'])); assert np.isfinite([a,b,c,l,u]).all() and l<u and a>0; f=lambda x:a*x*x+b*x+c; r=optimize.minimize_scalar(f,bounds=(l,u),method='bounded'); out=f'Minimum x={r.x:.6g}; objective={r.fun:.6g}'; x=np.linspace(l,u,101); s=series(x,f(x))
 elif mode=='anova':
  groups=[arr(v) for v in d['groups']]; assert 2<=len(groups)<=10; f,p=stats.f_oneway(*groups); out=f'F={f:.6g}; p={p:.6g}. Assumes independent observations and equal variances.'
 elif mode=='pca':
  from sklearn.decomposition import PCA
  x=arr(d['x'],2); m=PCA(n_components=min(2,*x.shape)).fit(x); out=f'Explained variance ratios: {m.explained_variance_ratio_.tolist()}'
 else: raise ValueError('Unknown lab mode')
 return out,s,graph
