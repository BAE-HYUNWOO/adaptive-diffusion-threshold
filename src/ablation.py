import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore',category=ConvergenceWarning)
warnings.filterwarnings('ignore',category=FutureWarning,module=r'sklearn\..*')
import json,time,zipfile,traceback,hashlib
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from scipy.optimize import minimize
from scipy.special import expit
import joblib
R=Path(__file__).resolve().parents[1]; D=R/'results/generation/full'; O=R/'results/ablation'; O.mkdir(parents=True,exist_ok=True)
TS=[.6,.7,.8,.9]; LAMS=[0,.1,.3,.6,1.]
def save(n,x): (O/n).write_text(json.dumps(x,indent=2))
def binary(x,y,q,kind):
 if len(np.unique(y))==1:return np.full(len(q),y[0])
 w=np.where(y==1, min(8,(len(y)-y.sum())/max(1,y.sum())),1.) if kind!='plain' else np.ones(len(y)); w=np.maximum(w,.25)
 if kind=='focal':
  a=np.column_stack([x,np.ones(len(x))]); b=np.column_stack([q,np.ones(len(q))]); sign=2*y-1
  def fun(v):
   p=expit(sign*(a@v)); loss=-w*(1-p)**2*np.log(np.maximum(p,1e-12)); return loss.mean()+.05*np.sum(v[:-1]**2)
  v=minimize(fun,np.zeros(a.shape[1]),method='L-BFGS-B',options={'maxiter':100}).x; return expit(b@v)
 if kind=='xgb':
  from xgboost import XGBClassifier
  m=XGBClassifier(n_estimators=40,max_depth=2,n_jobs=2,random_state=42)
 elif kind=='lgb':
  from lightgbm import LGBMClassifier
  m=LGBMClassifier(n_estimators=40,num_leaves=7,n_jobs=2,verbosity=-1,random_state=42)
 elif kind=='cat':
  from catboost import CatBoostClassifier
  m=CatBoostClassifier(iterations=40,depth=3,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False)
 elif kind=='hist':m=HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=7,random_state=42)
 else:m=LogisticRegression(C=.1,max_iter=300)
 m.fit(x,y,sample_weight=w); p=m.predict_proba(q)[:,1]; return p

def predict(x,y,c,q,version,kind):
 scale=c[:,3].mean(); cost=Ridge(alpha=100).fit(x,c).predict(q)/scale; delta=cost-cost[:,[0]]
 if version in ['V5','V6']:
  repair=(1-y[:,[0]])*y[:,1:]; harm=y[:,[0]]*(1-y[:,1:]); cols=[]
  for t in [repair,harm]:cols.append(np.column_stack([binary(x,t[:,k],q,kind) for k in range(3)]))
  gain=np.column_stack([np.zeros(len(q)),cols[0]-cols[1]])
 elif version=='V7':
  gain=np.zeros((len(q),4))
  for i in range(4):
   for j in range(i+1,4):
    mask=y[:,i]!=y[:,j]
    if mask.any():p=binary(x[mask],y[mask,j],q,'plain'); p=(2*p-1)*mask.mean()
    else:p=np.zeros(len(q))
    gain[:,j]+=p; gain[:,i]-=p
  gain/=4
 else:
  target=y-y[:,[0]]; target=np.where(target<0,2*target,target); gain=Ridge(alpha=100).fit(x,target).predict(q)
 return gain,delta

def main():
 sp=R/'data/samples.json'; s=json.loads(sp.read_text()); assert hashlib.sha256(sp.read_bytes()).hexdigest()==json.loads((D/'Manifest.json').read_text())['sample_sha256']
 def load(p):
  rows=[json.loads(l) for l in p.read_text().splitlines()]; d={(r['id'],r['threshold']):r for r in rows}; assert len(rows)==len(d)==2400; return d
 g=load(D/'Generations.jsonl'); j=load(R/'results/evaluation/Judgments.jsonl'); assert set(g)==set(j)=={(r['id'],t) for r in s for t in TS}
 X=np.stack([np.load(D/'features'/f"{r['id']}.npy",allow_pickle=False) for r in s]).astype('float32'); assert X.shape==(600,26,2,3072) and np.isfinite(X).all()
 Y=np.array([[int(j[r['id'],t]['correct']) for t in TS] for r in s]); C=np.array([[g[r['id'],t]['flops_batch_share']/1e12 for t in TS] for r in s]); assert np.isfinite(C).all() and (C>0).all()
 tr,va,te=[np.array([i for i,r in enumerate(s) if r['split']==v]) for v in ['train','validation','test']]; assert list(map(len,[tr,va,te]))==[360,120,120]
 def met(i,a):return dict(accuracy=float(Y[i,a].mean()),tflops=float(C[i,a].mean()),saving=float(1-C[i,a].sum()/C[i,3].sum()),repair=int(((Y[i,0]==0)&(Y[i,a]==1)).sum()),harm=int(((Y[i,0]==1)&(Y[i,a]==0)).sum()),n=len(i))
 def rank(m,base):return (m['accuracy']>=base,-m['tflops'] if m['accuracy']>=base else m['accuracy'],m['accuracy'],-m['tflops'])
 def rep(a,b,l,p,d):
  sc=StandardScaler().fit(X[a,l,p]); x=sc.transform(X[a,l,p]); q=sc.transform(X[b,l,p]); pc=PCA(n_components=d,random_state=42,svd_solver='randomized').fit(x); return pc.transform(x),pc.transform(q)
 kinds=['weighted','hist']; missing=[]
 for k,mod in [('xgb','xgboost'),('lgb','lightgbm'),('cat','catboost')]:
  try:__import__(mod); kinds.append(k)
  except ImportError:missing.append(mod)
 save('OptionalMissing.json',missing)
 configs=[(v,k,l,p,d) for v,ks in [('V5',kinds),('V6',['focal']),('V7',['ranking']),('V8',['ridge'])] for k in ks for l in [5,15,25] for p in [0,1] for d in [16,32]]
 folds=list(KFold(5,shuffle=True,random_state=42).split(tr)); logs=[]; best={}; start=time.monotonic()
 for n,cfg in enumerate(configs):
  v,k,l,p,d=cfg; gain=np.zeros((len(tr),4)); delta=gain.copy()
  for a,b in folds:
   x,q=rep(tr[a],tr[b],l,p,d); gain[b],delta[b]=predict(x,Y[tr[a]],C[tr[a]],q,v,k)
  for lam in LAMS:
   m=met(tr,(gain-lam*delta).argmax(1)); r=rank(m,Y[tr,3].mean()); logs.append(dict(config=cfg,penalty=lam,**m))
   if v not in best or r>best[v][0]:best[v]=(r,cfg,lam)
  print(f'[CV] {n+1}/{len(configs)} {cfg} elapsed={(time.monotonic()-start)/60:.1f}m',flush=True)
 save('CV_Search.json',logs)
 # Freeze representation/head using OOF; validation selects only penalty.
 selected={}; valpred={}; testpred={}
 for v,(_,cfg,_) in best.items():
  _,k,l,p,d=cfg; x,q=rep(tr,np.r_[va,te],l,p,d); gain,delta=predict(x,Y[tr],C[tr],q,v,k); valpred[v]=(gain[:len(va)],delta[:len(va)]); testpred[v]=(gain[len(va):],delta[len(va):]); selected[v]={'config':cfg}
 # Equal-weight ensemble of four gain estimates, scaled by training-independent fixed rule.
 for pred in [valpred,testpred]:pred['V9']=(np.mean([p[0] for p in pred.values()],axis=0),np.mean([p[1] for p in pred.values()],axis=0))
 selected['V9']={'config':'equal-weight V5-V8'}
 for v,(gain,delta) in valpred.items():
  lam=max(LAMS,key=lambda a:rank(met(va,(gain-a*delta).argmax(1)),Y[va,3].mean())); selected[v].update(penalty=lam,validation=met(va,(gain-lam*delta).argmax(1)))
 save('Selected.json',selected)
 methods={f'Fixed_{t}':np.full(len(te),k) for k,t in enumerate(TS)}; oracle=np.argmin(np.where(Y[te]>0,C[te],np.inf),axis=1); bad=Y[te].sum(1)==0; oracle[bad]=C[te][bad].argmin(1); methods['Oracle']=oracle
 for v,(gain,delta) in testpred.items():methods[v]=(gain-selected[v]['penalty']*delta).argmax(1)
 results=[]
 for b in ['overall','gsm8k','svamp','fresh_test','seen_test']:
  mask=np.array([b=='overall' or s[i]['benchmark']==b or (b=='fresh_test' and not s[i]['previously_evaluated']) or (b=='seen_test' and s[i]['previously_evaluated']) for i in te]);
  for v,a in methods.items():results.append(dict(benchmark=b,method=v,**met(te[mask],a[mask])))
 save('Test_Metrics.json',results); save('Test_Choices.json',[dict(id=s[i]['id'],choices={k:TS[a[n]] for k,a in methods.items()}) for n,i in enumerate(te)]); print(json.dumps([r for r in results if r['benchmark']=='overall'],indent=2))
if __name__=='__main__':
 try:
  (O/'Error.txt').unlink(missing_ok=True)
  with threadpool_limits(limits=2):main()
 except Exception:
  (O/'Error.txt').write_text(traceback.format_exc());raise
 finally:
  a=R.parent/'06_robust_Audit.zip'
  with zipfile.ZipFile(a,'w',zipfile.ZIP_DEFLATED) as z:
   for p in O.iterdir():
    if p.is_file():z.write(p,p.name)
   z.write(__file__,'Source/05_joint_robust.py')
  print('AUDIT:',a,flush=True)
