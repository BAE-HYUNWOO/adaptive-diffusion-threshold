import json, time, zipfile, traceback, hashlib
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge, ElasticNet
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
import joblib
R=Path(__file__).resolve().parents[1]; D=R/'results/generation/full'; O=R/'results/predictors'; O.mkdir(parents=True,exist_ok=True)
TS=[.6,.7,.8,.9]
def save(n,x): (O/n).write_text(json.dumps(x,indent=2))
def factories():
 f={'logistic':lambda:LogisticRegression(C=.1,max_iter=500),'ridge':lambda:Ridge(alpha=100),'elastic':lambda:ElasticNet(alpha=.02,l1_ratio=.5,max_iter=2000),'svm_linear':lambda:SVC(kernel='linear',C=.1,probability=True,random_state=42),'svm_rbf':lambda:SVC(C=1,probability=True,random_state=42),'rf':lambda:RandomForestClassifier(n_estimators=100,max_depth=4,n_jobs=2,random_state=42),'histgb':lambda:HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=7,random_state=42)}
 for shape in [(16,),(32,),(64,),(128,),(64,32)]: f['mlp'+str(shape)]=lambda shape=shape:MLPClassifier(hidden_layer_sizes=shape,alpha=5,max_iter=150,random_state=42)
 missing=[]
 for name in ['xgboost','lightgbm','catboost']:
  try:
   if name=='xgboost':
    from xgboost import XGBClassifier
    f[name]=lambda:XGBClassifier(n_estimators=60,max_depth=2,n_jobs=2,random_state=42)
   elif name=='lightgbm':
    from lightgbm import LGBMClassifier
    f[name]=lambda:LGBMClassifier(n_estimators=60,num_leaves=7,n_jobs=2,verbosity=-1,random_state=42)
   else:
    from catboost import CatBoostClassifier
    f[name]=lambda:CatBoostClassifier(iterations=60,depth=3,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False)
  except ImportError: missing.append(name)
 save('OptionalMissing.json',missing); return f

def fit_predict(factory,x,y,q):
 if np.unique(y).size==1:return np.full(len(q),y[0]),None
 m=factory(); m.fit(x,y)
 if hasattr(m,'predict_proba'): p=m.predict_proba(q)[:,list(m.classes_).index(1)]
 else:p=m.predict(q)
 return np.clip(p,0,1),m

def main():
 sp=R/'data/samples.json'; s=json.loads(sp.read_text()); assert hashlib.sha256(sp.read_bytes()).hexdigest()==json.loads((D/'Manifest.json').read_text())['sample_sha256']
 def load(p):
  rows=[json.loads(l) for l in p.read_text().splitlines()]; d={(r['id'],r['threshold']):r for r in rows}; assert len(rows)==len(d)==2400; return d
 g=load(D/'Generations.jsonl'); j=load(R/'results/evaluation/Judgments.jsonl'); assert set(g)==set(j)=={(r['id'],t) for r in s for t in TS}
 X=np.stack([np.load(D/'features'/f"{r['id']}.npy",allow_pickle=False) for r in s]).astype('float32'); assert X.shape==(600,26,2,3072) and np.isfinite(X).all()
 Y=np.array([[int(j[r['id'],t]['correct']) for t in TS] for r in s]); C=np.array([[g[r['id'],t]['flops_batch_share']/1e12 for t in TS] for r in s]); assert np.isfinite(C).all() and (C>0).all()
 tr,va,te=[np.array([i for i,r in enumerate(s) if r['split']==v]) for v in ['train','validation','test']]; assert list(map(len,[tr,va,te]))==[360,120,120]
 oracle=np.argmin(np.where(Y>0,C,np.inf),axis=1); bad=Y.sum(1)==0; oracle[bad]=C[bad].argmin(1)
 def met(i,a):return dict(accuracy=float(Y[i,a].mean()),tflops=float(C[i,a].mean()),saving=float(1-C[i,a].sum()/C[i,3].sum()),n=len(i))
 base=Y[va,3].mean(); logs=[]; best={}; fs=factories(); start=time.monotonic(); count=0
 # Predeclared layer subset to limit selection multiplicity. Test is not scored until all selections are frozen.
 layers=[0,5,10,15,20,25]; dims=[16,32,64,3072]; total=len(layers)*2*len(dims)*len(fs)
 for l in layers:
  for p in range(2):
   sc=StandardScaler().fit(X[tr,l,p]); z=sc.transform(X[:,l,p])
   for dim in dims:
    pc=PCA(n_components=dim,random_state=42,svd_solver='randomized').fit(z[tr]) if dim!=3072 else None; x=pc.transform(z) if pc else z
    # cost predictor trained once per representation
    cost=Ridge(alpha=100).fit(x[tr],C[tr]); cv=np.maximum(cost.predict(x[va]),0)/C[tr,3].mean()
    for name,f in fs.items():
     count+=1
     if dim==3072 and name not in ['logistic','ridge','elastic','svm_linear']:continue
     targets={'V1':Y,'V2':np.eye(4,dtype=int)[oracle],'V3':np.column_stack([1-Y[:,0],Y[:,1:],]),'V4':np.column_stack([(1-Y[:,0,None])*Y[:,1:],Y[:,0,None]*(1-Y[:,1:])])}
     for v,t in targets.items():
      pairs=[fit_predict(f,x[tr],t[tr,k],x[va]) for k in range(t.shape[1])]; pred=np.column_stack([a for a,b in pairs]); models=[b for a,b in pairs]; constants=t[tr].mean(0)
      def scores(pr,c,lam):
       if v=='V1':return pr-lam*c
       if v=='V2':return pr-lam*c
       if v=='V3':return np.column_stack([np.zeros(len(pr)),pr[:,0,None]*pr[:,1:] - lam*(c[:,1:]-c[:,0,None])])
       return np.column_stack([np.zeros(len(pr)),pr[:,:3]-pr[:,3:]-lam*(c[:,1:]-c[:,0,None])])
      for lam in [0,.1,.3,.6,1.0]:
       a=scores(pred,cv,lam).argmax(1); m=met(va,a); cfg=dict(version=v,layer=l,pooling=p,dimension=dim,head=name,penalty=lam,**m); logs.append(cfg); rank=(m['accuracy']>=base,-m['tflops'] if m['accuracy']>=base else m['accuracy'],m['accuracy'],-m['tflops'])
       if v not in best or rank>best[v][0]:best[v]=(rank,cfg,sc,pc,cost,models,constants)
     print(f'[TRAIN] {count}/{total} layer={l} pool={p} dim={dim} head={name} elapsed={(time.monotonic()-start)/60:.1f}m',flush=True)
 save('Validation_Search.json',logs); save('Selected.json',{v:b[1] for v,b in best.items()}); methods={f'Fixed_{t}':np.full(len(te),k) for k,t in enumerate(TS)}; fixed=min(range(4),key=lambda k:(Y[va,k].mean()<base,C[va,k].mean() if Y[va,k].mean()>=base else -Y[va,k].mean())); methods['ValidationFixed']=np.full(len(te),fixed); methods['Oracle']=oracle[te]
 for v,(_,cfg,sc,pc,cost,models,constants) in best.items():
  x=sc.transform(X[te,cfg['layer'],cfg['pooling']]); x=pc.transform(x) if pc else x; c=np.maximum(cost.predict(x),0)/C[tr,3].mean(); cols=[]
  for m,k in zip(models,constants):
   cols.append(np.full(len(te),k) if m is None else np.clip(m.predict_proba(x)[:,list(m.classes_).index(1)] if hasattr(m,'predict_proba') else m.predict(x),0,1))
  pr=np.column_stack(cols); lam=cfg['penalty']; score=pr-lam*c if v in ['V1','V2'] else np.column_stack([np.zeros(len(te)),(pr[:,0,None]*pr[:,1:] if v=='V3' else pr[:,:3]-pr[:,3:])-lam*(c[:,1:]-c[:,0,None])]); methods[v]=score.argmax(1); joblib.dump((cfg,sc,pc,cost,models,constants),O/f'{v}.joblib')
 results=[]
 for b in ['overall','gsm8k','svamp','fresh_test','seen_test']:
  mask=np.array([b=='overall' or s[i]['benchmark']==b or (b=='fresh_test' and not s[i]['previously_evaluated']) or (b=='seen_test' and s[i]['previously_evaluated']) for i in te]);
  for name,a in methods.items():
   i=te[mask]; q=a[mask]; m=met(i,q); results.append(dict(benchmark=b,method=name,repair=int(((Y[i,0]==0)&(Y[i,q]==1)).sum()),harm=int(((Y[i,0]==1)&(Y[i,q]==0)).sum()),**m))
 save('Test_Metrics.json',results); save('Test_Choices.json',[dict(id=s[i]['id'],choices={k:TS[a[n]] for k,a in methods.items()}) for n,i in enumerate(te)]); print(json.dumps(results,indent=2))
if __name__=='__main__':
 try:
  (O/'Error.txt').unlink(missing_ok=True)
  with threadpool_limits(limits=2):main()
 except Exception:
  (O/'Error.txt').write_text(traceback.format_exc()); raise
 finally:
  a=R.parent/'06_heads_Audit.zip'
  with zipfile.ZipFile(a,'w',zipfile.ZIP_DEFLATED) as z:
   for p in O.iterdir():
    if p.is_file():z.write(p,p.name)
   z.write(__file__,'Source/04_joint_heads.py')
  print('AUDIT:',a,flush=True)
