import os,warnings,json,time,zipfile,traceback,hashlib,fcntl,sklearn,scipy
os.environ['OMP_NUM_THREADS']='2'
warnings.filterwarnings('ignore',message='Stochastic Optimizer.*')
warnings.filterwarnings('ignore',message='lbfgs failed to converge.*')
warnings.filterwarnings('ignore',category=FutureWarning,module='sklearn.*')
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import joblib
R=Path(__file__).resolve().parents[1]; D=R/'results/generation/full'; O=R/'results/search_rerun'; O.mkdir(parents=True,exist_ok=True)
TS=[.6,.7,.8,.9]
def default(v):
 if isinstance(v,np.generic): return v.item()
 if isinstance(v,np.ndarray): return v.tolist()
 raise TypeError(type(v).__name__)
def atomic(path,writer):
 tmp=path.with_name(path.name+'.tmp')
 with tmp.open('wb') as f:
  writer(f); f.flush(); os.fsync(f.fileno())
 os.replace(tmp,path)
 fd=os.open(path.parent,os.O_DIRECTORY)
 try: os.fsync(fd)
 finally: os.close(fd)
def save(n,x): atomic(O/n,lambda f:f.write(json.dumps(x,indent=2,default=default,allow_nan=False).encode()))
def cached(kind,key,fn):
 folder=O/'checkpoints'/kind; folder.mkdir(parents=True,exist_ok=True)
 key=json.dumps(key,default=default,sort_keys=True)
 path=folder/(hashlib.sha256(key.encode()).hexdigest()+'.joblib')
 if path.exists():
  obj=joblib.load(path); assert obj['key']==key; return obj['value']
 value=fn(); atomic(path,lambda f:joblib.dump(dict(key=key,value=value),f)); return value

def main():
 sp=R/'data/samples.json'; s=json.loads(sp.read_text()); assert hashlib.sha256(sp.read_bytes()).hexdigest()==json.loads((D/'Manifest.json').read_text())['sample_sha256']
 def load(p):
  rows=[json.loads(l) for l in p.read_text().splitlines()]; d={(r['id'],r['threshold']):r for r in rows}; assert len(rows)==len(d)==2400; return d
 g=load(D/'Generations.jsonl'); j=load(R/'results/evaluation/Judgments.jsonl'); assert set(g)==set(j)=={(r['id'],t) for r in s for t in TS}
 X=np.stack([np.load(D/'features'/f"{r['id']}.npy",allow_pickle=False) for r in s]).astype('float32'); assert X.shape==(600,26,2,3072) and np.isfinite(X).all()
 Y=np.array([[int(j[r['id'],t]['correct']) for t in TS] for r in s]); C=np.array([[g[r['id'],t]['flops_batch_share']/1e12 for t in TS] for r in s]); assert np.isin(Y,[0,1]).all() and np.isfinite(C).all() and (C>0).all()
 tr,va,te=[np.array([i for i,r in enumerate(s) if r['split']==v]) for v in ['train','validation','test']]; assert list(map(len,[tr,va,te]))==[360,120,120]
 bench=np.array([r['benchmark'] for r in s]); rng=np.random.default_rng(42); orders=[rng.permutation(tr[bench[tr]==b]) for b in sorted(set(bench))]; assert len(orders)==2 and all(len(a)==180 for a in orders)
 fingerprint=dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),samples=hashlib.sha256(sp.read_bytes()).hexdigest(),features=hashlib.sha256(X.tobytes()).hexdigest(),labels=hashlib.sha256(Y.tobytes()+C.tobytes()).hexdigest(),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__)
 if (O/'Run_Identity.json').exists(): assert json.loads((O/'Run_Identity.json').read_text())==fingerprint,'Checkpoint identity mismatch; preserve directory and investigate'
 else: save('Run_Identity.json',fingerprint)
 assert json.loads(json.dumps([np.bool_(True),np.int64(1),np.float32(.5)],default=default))==[True,1,.5]
 def met(i,a):return dict(accuracy=float(Y[i,a].mean()),tflops=float(C[i,a].mean()),saving=float(1-C[i,a].sum()/C[i,3].sum()),repair=int(((Y[i,0]==0)&(Y[i,a]==1)).sum()),harm=int(((Y[i,0]==1)&(Y[i,a]==0)).sum()),n=len(i))
 def rep(l,p):return X[:,l,p] if p<2 else X[:,l].reshape(len(X),-1)
 def fit(cfg,t,q):
  l,p,d,h,alpha=cfg; raw=rep(l,p); sc=StandardScaler().fit(raw[t]); z=sc.transform(raw[t]); pc=PCA(n_components=min(d,len(t)-1,raw.shape[1]),random_state=42,svd_solver='randomized').fit(z); x=pc.transform(z); u=pc.transform(sc.transform(raw[q])); cost=Ridge(alpha=100).fit(x,C[t]); norm=C[t,3].mean(); c=np.maximum(cost.predict(u),0)/norm
  def clf(mask,y):
   if not len(y) or np.unique(y).size<2:return np.full(len(q),y.mean() if len(y) else 0.),None,float(y.mean() if len(y) else 0.)
   m=LogisticRegression(C=1/alpha,max_iter=300) if h=='linear' else MLPClassifier(hidden_layer_sizes=h,alpha=alpha,max_iter=200,random_state=42)
   m.fit(x[mask],y); return m.predict_proba(u)[:,list(m.classes_).index(1)],m,0.
  allmask=np.ones(len(t),bool); fail=Y[t,0]==0; ok=~fail
  targets=[(allmask,Y[t,k]) for k in range(4)]+[(allmask,fail.astype(int))]+[(fail,Y[t[fail],k]) for k in range(1,4)]+[(ok,1-Y[t[ok],k]) for k in range(1,4)]
  out=[clf(m,y) for m,y in targets]
  oracle=np.argmin(np.where(Y[t]>0,C[t],np.inf),axis=1); bad=Y[t].sum(1)==0; oracle[bad]=C[t][bad].argmin(1)
  if np.unique(oracle).size==1:
   om=None; op=np.zeros((len(q),4)); op[:,oracle[0]]=1
  else:
   om=LogisticRegression(C=1/alpha,max_iter=300) if h=='linear' else MLPClassifier(hidden_layer_sizes=h,alpha=alpha,max_iter=200,random_state=42)
   om.fit(x,oracle); op=np.zeros((len(q),4)); op[:,om.classes_.astype(int)]=om.predict_proba(u)
  pr=np.column_stack([*[a[0] for a in out],op]); return pr,c,(cfg,sc,pc,cost,norm,[(a[1],a[2]) for a in out],om,int(oracle[0]) if om is None else None)
 def scores(v,p,c,lam):
  if v=='V1':return p[:,:4]-lam*c
  if v=='V2':return p[:,11:15]-lam*c
  gain=p[:,4,None]*p[:,5:8]-(1-p[:,4,None])*p[:,8:11]
  return np.column_stack([np.zeros(len(p)),gain-lam*(c[:,1:]-c[:,0,None])])
 def rank(m,base):return (m['accuracy']>=base,-m['tflops'] if m['accuracy']>=base else m['accuracy'],m['accuracy'],-m['tflops'])
 # Screen representations with fixed linear head using train-only 3-fold OOF; refine top representations.
 folds=list(StratifiedKFold(3,shuffle=True,random_state=42).split(tr,bench[tr])); logs=[]; start=time.monotonic()
 def cv(cfg):
  p=np.empty((len(tr),15)); c=np.empty((len(tr),4))
  for a,b in folds:
   p[b],c[b]=cached("cv_fold",[cfg,b.tolist()],lambda:fit(cfg,tr[a],tr[b])[:2])
  return p,c
 def evaluate(cfg):
  def compute():
   p,c=cv(cfg); out={}
   for v in ['V1','V2','V3']:
    ms=[(rank(met(tr,scores(v,p,c,k).argmax(1)),Y[tr,3].mean()),k) for k in np.linspace(0,1,21)]; out[v]=max(ms)[0]
   return out
  out=cached("cv_rank",cfg,compute)
  logs.append(dict(config=cfg,rank=out)); save('CV_Search.json',logs); return out
 screen=[]
 for l in range(26):
  for p in range(3):
   cfg=(l,p,32,'linear',5.); screen.append((cfg,evaluate(cfg)))
  print(f'[SCREEN] {l+1}/26 elapsed={(time.monotonic()-start)/60:.1f}m',flush=True)
 reps=set(tuple(a[0][:2]) for v in ['V1','V2','V3'] for a in sorted(screen,key=lambda a:a[1][v],reverse=True)[:3]); candidates=[]; total=len(reps)*5*14; done=0
 save("Screen_Selected.json",sorted(reps)); print("[REFINE TOTAL]",total,flush=True)
 for l,p in sorted(reps):
  for d in [8,16,32,64,128]:
   for h in ['linear',(16,),(32,),(64,),(128,),(64,32),(128,64)]:
    for alpha in [1.,5.]:
     cfg=(l,p,d,h,alpha); candidates.append((cfg,evaluate(cfg))); done+=1; print(f"[CONFIG] {done}/{total}",flush=True)
   print(f'[REFINE] {l}/{p}/{d} elapsed={(time.monotonic()-start)/60:.1f}m',flush=True)
 save('CV_Search.json',logs); selected={}; models={}; curve=[]; choices={}; frontier=[]
 for v in ['V1','V2','V3']:
  top=[a[0] for a in sorted(candidates,key=lambda a:a[1][v],reverse=True)[:5]]
  for n in [120,240,360]:
   t=np.concatenate([a[:n//2] for a in orders]); preds=[cached("final_fit",[cfg,n],lambda:fit(cfg,t,np.r_[va,te])) for cfg in top]; best=None
   for k in [1,3,5]:
    p=np.mean([a[0] for a in preds[:k]],0); c=np.mean([a[1] for a in preds[:k]],0)
    for lam in np.linspace(0,1,21):
     a=scores(v,p,c,lam).argmax(1); m=met(va,a[:len(va)]); r=rank(m,Y[va,3].mean()); frontier.append(dict(version=v,train=n,ensemble=k,penalty=float(lam),**m))
     if best is None or r>best[0]:best=(r,k,float(lam),a,m)
   _,k,lam,a,m=best; name=f'{v}_N{n}'; selected[name]=dict(configs=top[:k],penalty=lam,validation=m); models[name]=[x[2] for x in preds[:k]]; choices[name]=a[len(va):]; save("Selected.json",selected); save("Validation_Frontier.json",frontier); save("Partial_Choices.json",choices); print("[FINAL]",name,flush=True)
 save('Learning_Curve_Protocol.json',{'note':'Representation and head screening uses full 360 train; smaller subsets are fixed-configuration diagnostics, not independent end-to-end learning curves.'}); save('Selected.json',selected); save('Validation_Frontier.json',frontier); atomic(O/'Models.joblib',lambda f:joblib.dump(models,f))
 choices.update({f'Fixed_{t}':np.full(len(te),k) for k,t in enumerate(TS)}); oracle=np.argmin(np.where(Y>0,C,np.inf),axis=1); bad=Y.sum(1)==0; oracle[bad]=C[bad].argmin(1); choices['Oracle']=oracle[te]
 for b in ['overall','gsm8k','svamp','fresh_test','seen_test']:
  mask=np.array([b=='overall' or s[i]['benchmark']==b or (b=='fresh_test' and not s[i]['previously_evaluated']) or (b=='seen_test' and s[i]['previously_evaluated']) for i in te]);
  for name,a in choices.items():curve.append(dict(benchmark=b,method=name,**met(te[mask],a[mask])))
 save('Test_Metrics.json',curve); save('Test_Choices.json',[dict(id=s[i]['id'],choices={k:TS[a[n]] for k,a in choices.items()}) for n,i in enumerate(te)]); print(json.dumps([a for a in curve if a['benchmark']=='overall'],indent=2,default=default)); save('Complete.json',{'complete':True,'configurations':len(logs),'methods':len(choices)})
if __name__=='__main__':
 lock=(O/'run.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  (O/'Error.txt').unlink(missing_ok=True)
  with threadpool_limits(limits=2):main()
 except BaseException:
  (O/'Error.txt').write_text(traceback.format_exc()); raise
 finally:
  a=R.parent/'07_Focus123_Resume_Audit.zip'; tmp=a.with_suffix('.zip.tmp')
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
   for p in O.iterdir():
    if p.is_file() and not p.name.endswith('.tmp') and p.name!='run.lock':z.write(p,p.name)
   z.write(__file__,'Source/07_focus.py')
  os.replace(tmp,a); print('AUDIT:',a,flush=True)
