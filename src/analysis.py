#!/usr/bin/env python3
"""Final lightweight post-hoc statistics, plus optional frozen-config CPU seed refits.
No model generation, LLM/API judge, checkpoint modification, or GPU use.
"""
import argparse, csv, hashlib, json, math, os, time, zipfile
from collections import Counter
from pathlib import Path
os.environ.setdefault("LOKY_MAX_CPU_COUNT","2")
import numpy as np

TS=(.6,.7,.8,.9)
BENCH=("gsm8k","svamp")
METRICS=("accuracy_pct","tflops","forward_calls","denoise_steps","native_style_nfe","output_tokens")
SEEDS=(42,123,2024,2025,2026)
STAGE="predictors"
METHODS=("V1","V2","V3")
BASELINES=tuple(f"Fixed_{t}" for t in TS)

def read(p): return json.loads(p.read_text(encoding="utf-8"))
def read_lines(p): return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def save(p,obj):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    os.replace(tmp,p)
def csv_save(p,rows):
    require(bool(rows),"Empty table: "+p.name)
    tmp=p.with_suffix(p.suffix+".tmp")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp,p)
def indexed(rows):
    d={(r["id"],float(r["threshold"])):r for r in rows}
    require(len(d)==len(rows),"Duplicate id/threshold")
    return d
def mean(x): return float(np.mean(x))
def ci(x):
    q=np.quantile(x,[.025,.975])
    return float(q[0]),float(q[1])
def summary(x):
    lo,hi=ci(x)
    return dict(mean=mean(x),sd=float(np.std(x,ddof=1)),q025=lo,q975=hi)
def numeric(x): return float(x)

def load_data(base):
    root=base; d=root/"results/generation/full"
    paths={"samples":root/"data/samples.json","generation":d/"Generations.jsonl",
           "judgments":root/"results/evaluation/Judgments.jsonl","choices":root/"results"/STAGE/"Test_Choices.json",
           "metrics":root/"results"/STAGE/"Test_Metrics.json","selected":root/"results"/STAGE/"Selected.json",
           "manifest":d/"Manifest.json","parity":d/"Parity.json"}
    for p in paths.values(): require(p.is_file(),f"Missing {p}")
    s=read(paths["samples"])
    expected=Counter({(b,k):n for b in BENCH for k,n in (("train",180),("validation",60),("test",60))})
    require(Counter((r["benchmark"],r["split"]) for r in s)==expected,"Unexpected splits")
    ids=[x["id"] for x in s]; require(len(set(ids))==600,"Duplicate samples")
    require(read(paths["manifest"])["sample_sha256"]==sha(paths["samples"]),"Sample hash mismatch")
    g=indexed(read_lines(paths["generation"])); j=indexed(read_lines(paths["judgments"]))
    keys={(i,t) for i in ids for t in TS}
    require(set(g)==set(j)==keys,"Generation/judgment coverage mismatch")
    require(all(type(x["correct"]) is bool for x in j.values()),"Non-boolean judgment")
    require(all(x["batch_size"]==1 for x in g.values()),"Not BS1")
    parity=read(paths["parity"])
    parity_ok=bool(parity) and all(x["match"] and x["native_nfe"]==x["custom_nfe"] for x in parity)
    require(parity_ok,"Native/custom parity failed or absent")
    Y=np.array([[int(j[i,t]["correct"]) for t in TS] for i in ids],dtype=np.int64)
    def matrix(fn): return np.asarray([[fn(g[i,t]) for t in TS] for i in ids],dtype=float)
    data={"accuracy_pct":Y*100.,"tflops":matrix(lambda r:r["flops_batch_share"]/1e12),
          "forward_calls":matrix(lambda r:r["forward_calls_batch_share"]),
          "denoise_steps":matrix(lambda r:r["denoise_steps"]),
          "native_style_nfe":matrix(lambda r:r["denoise_steps"]+(len(r["ids"])+31)//32),
          "output_tokens":matrix(lambda r:len(r["ids"]))}
    require(all(np.isfinite(v).all() and (v>=0).all() for v in data.values()),"Invalid metrics")
    require((data["tflops"]>0).all() and (data["forward_calls"]>0).all() and (data["native_style_nfe"]>0).all(),"Invalid costs")
    tr,va,te=[np.array([i for i,r in enumerate(s) if r["split"]==k]) for k in ("train","validation","test")]
    choices=read(paths["choices"]); ch={r["id"]:r["choices"] for r in choices}
    require(len(choices)==len(ch)==120 and set(ch)=={ids[i] for i in te},"Choice coverage mismatch")
    names=tuple(ch[ids[te[0]]])
    require(set(METHODS+BASELINES).issubset(names),"Methods missing")
    require(all(set(x)==set(names) for x in ch.values()),"Inconsistent methods")
    a={m:np.array([TS.index(float(ch[ids[i]][m])) for i in te]) for m in names}
    for t,m in enumerate(BASELINES): require(np.all(a[m]==t),"Fixed policy mismatch")
    actual={(r["benchmark"],r["method"]):r for r in read(paths["metrics"])}
    for m,z in a.items():
        r=actual["overall",m]
        require(math.isclose(mean(Y[te,z]),r["accuracy"],abs_tol=1e-9) and math.isclose(mean(data["tflops"][te,z]),r["tflops"],abs_tol=1e-9),"Stored metric mismatch "+m)
    return s,ids,Y,data,tr,va,te,a,paths,d,parity_ok

def bootstrap(s,te,a,data,B,rng):
    # Draw same questions for both methods within each benchmark, preserving 60/60.
    strata=[np.array([k for k,i in enumerate(te) if s[i]["benchmark"]==b]) for b in BENCH]
    draws=np.concatenate([rng.choice(z,size=(B,len(z)),replace=True) for z in strata],axis=1)
    pos=np.arange(len(te)); out=[]
    pairs=[(m,b) for m in METHODS for b in BASELINES]
    for m,b in pairs:
        for metric in METRICS:
            x=data[metric][te,a[m]]; y=data[metric][te,a[b]]
            delta=x-y
            lo,hi=ci(delta[draws].mean(axis=1))
            out.append(dict(method=m,baseline=b,metric=metric,estimate=mean(delta),ci_low=lo,ci_high=hi,unit="pp" if metric=="accuracy_pct" else "absolute",resamples=B,n=len(pos)))
            if metric in ("tflops","forward_calls","native_style_nfe"):
                saving=(1-x[draws].sum(axis=1)/y[draws].sum(axis=1))*100
                lo,hi=ci(saving)
                out.append(dict(method=m,baseline=b,metric=metric+"_saving_pct",estimate=float((1-x.sum()/y.sum())*100),ci_low=lo,ci_high=hi,unit="percent",resamples=B,n=len(pos)))
    return out

def mcnemar(te,Y,a):
    out=[]
    for m in METHODS:
        for b in BASELINES:
            x=Y[te,a[m]]; y=Y[te,a[b]]
            repair=int(np.sum((x==1)&(y==0))); harm=int(np.sum((x==0)&(y==1))); n=repair+harm
            p=min(1.,2*sum(math.comb(n,k) for k in range(min(repair,harm)+1))/2**n) if n else 1.
            out.append(dict(method=m,baseline=b,n=len(te),repair=repair,harm=harm,net=repair-harm,delta_pp=100*(repair-harm)/len(te),p_exact_two_sided=p))
    running=0.; total=len(out)
    for rank,k in enumerate(sorted(range(total),key=lambda k:out[k]["p_exact_two_sided"])):
        running=max(running,min(1.,(total-rank)*out[k]["p_exact_two_sided"]))
        out[k]["p_holm_12"]=running
    return out

def random_control(s,te,a,data,B,rng):
    # Global and bench-stratified permutations, preserving exact threshold histogram.
    groups=[np.array([k for k,i in enumerate(te) if s[i]["benchmark"]==b]) for b in BENCH]
    out=[]; raw=[]
    for m in METHODS:
        for scheme,strata in (("benchmark_stratified",groups),("global",[np.arange(len(te))])):
            draws=np.empty((B,len(te)),dtype=np.int8)
            for z in strata:
                draws[:,z]=np.array([rng.permutation(a[m][z]) for _ in range(B)])
            assert np.all(np.sort(draws,axis=1)==np.sort(a[m]))
            vals={metric:data[metric][te[None,:],draws].mean(axis=1) for metric in METRICS}
            for metric,v in vals.items():
                obs=mean(data[metric][te,a[m]])
                # Accuracy higher is better, all cost/length metrics lower is better.
                extreme=v>=obs-1e-10 if metric=="accuracy_pct" else v<=obs+1e-10
                out.append(dict(method=m,scheme=scheme,metric=metric,observed=obs,observed_minus_random_mean=obs-mean(v),p_one_sided=(1+int(extreme.sum()))/(B+1),permutations=B,**summary(v)))
            acc=vals["accuracy_pct"]; c=vals["tflops"]; obsacc=mean(data["accuracy_pct"][te,a[m]]); obsc=mean(data["tflops"][te,a[m]])
            # descriptive dominance frequency, NOT a combined p-value
            covers=(acc>=obsacc-1e-10)&(c<=obsc+1e-10)
            for k in range(B): raw.append(dict(method=m,scheme=scheme,replicate=k,accuracy_pct=float(acc[k]),tflops=float(c[k]),forward_calls=float(vals["forward_calls"][k]),native_style_nfe=float(vals["native_style_nfe"][k]),dominates_or_ties_observed=int(covers[k])))
            out.append(dict(method=m,scheme=scheme,metric="joint_accuracy_cost_dominance_frequency",observed=float(covers.mean()),permutations=B))
    return out,raw

def sensitivity(s,Y,data):
    patterns=[]; transitions=[]; group_summary=[]
    for split in ("train","validation","test","all"):
        for b in ("overall",*BENCH):
            ix=np.array([i for i,r in enumerate(s) if (split=="all" or r["split"]==split) and (b=="overall" or r["benchmark"]==b)])
            yy=Y[ix]; n=len(ix); c=Counter("".join(map(str,row)) for row in yy)
            for k in range(16):
                pat=f"{k:04b}"
                patterns.append(dict(split=split,benchmark=b,pattern=pat,n=n,count=c[pat],pct=100*c[pat]/n))
            sums=yy.sum(1); high=np.all(np.diff(yy,axis=1)>=0,axis=1); low=np.all(np.diff(yy,axis=1)<=0,axis=1)
            group_summary.append(dict(split=split,benchmark=b,n=n,all_correct=int(sum(sums==4)),all_wrong=int(sum(sums==0)),monotone_non_decreasing_variable=int(sum(high&(sums>0)&(sums<4))),monotone_non_increasing_variable=int(sum(low&(sums>0)&(sums<4))),non_monotonic=int(sum(~high&~low)),variable=int(sum((sums>0)&(sums<4)))))
            for k,t in enumerate(TS):
                for l,u in enumerate(TS):
                    x=yy[:,k]; y=yy[:,l]
                    repair=int(sum((x==0)&(y==1))); harm=int(sum((x==1)&(y==0)))
                    transitions.append(dict(split=split,benchmark=b,n=n,source_threshold=t,target_threshold=u,repair=repair,harm=harm,net=repair-harm,accuracy_delta_pp=100*(repair-harm)/n,mean_tflops_delta=mean(data["tflops"][ix,l]-data["tflops"][ix,k])))
    return patterns,transitions,group_summary

def subgroup(s,te,a,data):
    # Define question-word boundaries from TRAIN only, separately per benchmark.
    words=np.array([len(r["question"].split()) for r in s])
    cuts={b:np.quantile([words[i] for i,r in enumerate(s) if r["split"]=="train" and r["benchmark"]==b],[1/3,2/3]).tolist() for b in BENCH}
    bins=np.array([np.searchsorted(cuts[s[i]["benchmark"]],words[i],side="left") for i in te])
    groups={"overall":np.arange(len(te))}
    for b in BENCH: groups[b]=np.array([k for k,i in enumerate(te) if s[i]["benchmark"]==b])
    for k,n in enumerate(("short","medium","long")): groups["length_"+n]=np.flatnonzero(bins==k)
    for b in BENCH:
        for k,n in enumerate(("short","medium","long")): groups[b+"_length_"+n]=np.intersect1d(groups[b],np.flatnonzero(bins==k))
    if all(type(s[i].get("previously_evaluated")) is bool for i in te):
        for seen in (False,True): groups["seen_test" if seen else "fresh_test"]=np.array([k for k,i in enumerate(te) if s[i]["previously_evaluated"]==seen])
    out=[]
    for group,z in groups.items():
        if not len(z): continue
        for m in (*BASELINES,*METHODS):
            i=te[z]; choice=a[m][z]
            v={metric:mean(x[i,choice]) for metric,x in data.items()}
            v["saving_tflops_pct_vs_09"]=float(100*(1-data["tflops"][i,choice].sum()/data["tflops"][i,3].sum()))
            v["saving_forwards_pct_vs_09"]=float(100*(1-data["forward_calls"][i,choice].sum()/data["forward_calls"][i,3].sum()))
            out.append(dict(group=group,method=m,n=len(z),mean_question_words=mean(words[i]),**v))
    return out,cuts

def seed_refit(s,ids,Y,data,tr,va,te,a,paths,d,seeds,outdir):
    # Exact selected 06 V1/V2/V3 configs; fixed representation/hyperparameter/penalty; no test tuning.
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge,LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from threadpoolctl import threadpool_limits
    import sklearn
    cfg=read(paths["selected"]); C=data["tflops"]; oracle=np.argmin(np.where(Y>0,C,np.inf),axis=1); bad=Y.sum(1)==0; oracle[bad]=C[bad].argmin(1)
    targets={"V1":Y,"V2":np.eye(4,dtype=int)[oracle],"V3":np.column_stack([1-Y[:,0],Y[:,1:]])}
    for v in METHODS:
        require(cfg[v]["head"] in ("histgb","logistic","mlp(32,)"),"Unexpected frozen head "+v)
    fd=d/"features"; require(all((fd/f"{i}.npy").is_file() for i in ids),"Saved hidden states missing for seed refit")
    # Only extract selected layer/pool vectors; avoid loading full tensor stack.
    X={v:[] for v in METHODS}
    for i in ids:
        f=np.load(fd/f"{i}.npy",mmap_mode="r",allow_pickle=False)
        require(f.shape==(26,2,3072),"Unexpected features shape")
        for v in METHODS: X[v].append(np.asarray(f[cfg[v]["layer"],cfg[v]["pooling"]],dtype=np.float32))
    X={v:np.stack(x) for v,x in X.items()}
    require(all(np.isfinite(x).all() for x in X.values()),"Non-finite features")
    results=[]; item=[]
    with threadpool_limits(limits=2):
        for seed in seeds:
            for v in METHODS:
                c=cfg[v]; z=StandardScaler().fit(X[v][tr]).transform(X[v]); dim=c["dimension"]
                x=PCA(n_components=dim,random_state=seed,svd_solver="randomized").fit(z[tr]).transform(z) if dim!=3072 else z
                cost=Ridge(alpha=100).fit(x[tr],C[tr]); q=np.r_[va,te]
                cv=np.maximum(cost.predict(x[q]),0)/C[tr,3].mean()
                def factory():
                    if c["head"]=="histgb": return HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=7,random_state=seed)
                    if c["head"]=="logistic": return LogisticRegression(C=.1,max_iter=500,random_state=seed)
                    return MLPClassifier(hidden_layer_sizes=(32,),alpha=5,max_iter=150,random_state=seed)
                cols=[]; iters=[]; convergence=[]
                import warnings
                from sklearn.exceptions import ConvergenceWarning
                for k in range(targets[v].shape[1]):
                    y=targets[v][tr,k]
                    if np.unique(y).size==1: cols.append(np.full(len(q),y[0])); continue
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always",ConvergenceWarning)
                        model=factory().fit(x[tr],y)
                    convergence.append(sum(issubclass(w.category,ConvergenceWarning) for w in caught))
                    cols.append(np.clip(model.predict_proba(x[q])[:,list(model.classes_).index(1)],0,1))
                    if hasattr(model,"n_iter_"): iters.append(int(np.max(model.n_iter_)))
                p=np.column_stack(cols); lam=c["penalty"]
                score=p-lam*cv if v in ("V1","V2") else np.column_stack([np.zeros(len(q)),p[:,0,None]*p[:,1:]-lam*(cv[:,1:]-cv[:,0,None])])
                chosen=score.argmax(1)
                for split,ix,z in (("validation",va,chosen[:len(va)]),("test",te,chosen[len(va):])):
                    r=dict(method=v,seed=seed,split=split,n=len(ix),convergence_warnings=sum(convergence),max_iterations=max(iters,default=0),**{metric:mean(x[ix,z]) for metric,x in data.items()})
                    r["tflops_saving_pct_vs_09"]=float(100*(1-C[ix,z].sum()/C[ix,3].sum()))
                    r["agreement_with_saved_policy_pct"]=float(100*np.mean(z==a[v])) if split=="test" else None
                    results.append(r)
                    item.extend(dict(method=v,seed=seed,split=split,id=ids[i],threshold=TS[k]) for i,k in zip(ix,z))
                print(f"[SEED] {seed} {v}: test accuracy={results[-1]['accuracy_pct']:.2f}%",flush=True)
                csv_save(outdir/"Seed_Refit_Runs.csv",results); csv_save(outdir/"Seed_Refit_Choices.csv",item)
    summary_rows=[]
    for v in METHODS:
        for metric in ("accuracy_pct","tflops","forward_calls","native_style_nfe","tflops_saving_pct_vs_09","agreement_with_saved_policy_pct"):
            values=np.array([r[metric] for r in results if r["method"]==v and r["split"]=="test"])
            summary_rows.append(dict(method=v,metric=metric,n_seeds=len(values),mean=mean(values),sd=float(values.std(ddof=1)),min=float(values.min()),max=float(values.max())))
    csv_save(outdir/"Seed_Refit_Summary.csv",summary_rows)
    return {"status":"complete","sklearn_version":sklearn.__version__,"seeds":seeds,"note":"Frozen configuration. Seed 42 agreement is a reproduction diagnostic; solver/software differences can change it. No tuning. Seed variation is not an independent test or CI."}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--base",type=Path,default=Path(__file__).resolve().parents[1]); p.add_argument("--replicates",type=int,default=10000); p.add_argument("--skip-seed-refit",action="store_true"); args=p.parse_args()
    require(args.replicates>=1000,"Use at least 1000 replicates")
    base=args.base.resolve(); stamp=time.strftime("%Y%m%d_%H%M%S"); out=base/"results"/("robustness_rerun_"+stamp); out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic(); status={"complete":False,"stage":"load"}; archive=base/"08_Final_Robustness_Audit.zip"
    try:
        s,ids,Y,data,tr,va,te,a,paths,d,parity=load_data(base); print("[LOAD] 600 questions, 2400 outcomes, 120 test; validation passed",flush=True)
        save(out/"Protocol.json",dict(replicates=args.replicates,random_seed=42,methods=list(METHODS),baselines=list(BASELINES),fixed_primary="V3 vs Fixed_0.9",input_sha256={k:sha(v) for k,v in paths.items()},native_parity_ok=parity,notes=["Exploratory post-hoc reuse of the observed test, not a new independent holdout.","Bootstrap resamples paired questions within benchmark; percentile 95% intervals, not noninferiority tests.","McNemar exact two-sided; Holm adjustment across 12 comparisons.","Permutation assigns identical saved thresholds randomly; benchmark-stratified primary, global secondary. One-sided p per metric is descriptive/exploratory, not adjusted; joint dominance is only a frequency.","Word counts use train-defined tertiles within benchmark. Subgroups descriptive; no new difficulty labels.","Native-style NFE=denoise_steps+ceil(output_tokens/32); forward_calls includes prefill/cache updates. Estimated FLOPs exclude selector overhead. No latency claim."]))
        rngs=[np.random.default_rng(seed) for seed in (42,43)]
        status["stage"]="bootstrap"; csv_save(out/"Paired_Bootstrap.csv",bootstrap(s,te,a,data,args.replicates,rngs[0])); print("[1/6] paired bootstrap done",flush=True)
        status["stage"]="mcnemar"; csv_save(out/"McNemar.csv",mcnemar(te,Y,a)); print("[2/6] McNemar done",flush=True)
        status["stage"]="random"; rows,raw=random_control(s,te,a,data,args.replicates,rngs[1]); csv_save(out/"Random_Control.csv",rows); csv_save(out/"Random_Replicates.csv",raw); print("[3/6] matched random control done",flush=True)
        status["stage"]="sensitivity"; pat,trans,groups=sensitivity(s,Y,data); csv_save(out/"Threshold_Patterns.csv",pat); csv_save(out/"Threshold_Transitions.csv",trans); csv_save(out/"Threshold_Sensitivity.csv",groups); print("[4/6] threshold sensitivity done",flush=True)
        status["stage"]="subgroups"; sub,cuts=subgroup(s,te,a,data); csv_save(out/"Subgroup_Metrics.csv",sub); save(out/"Length_Bin_Cutoffs.json",cuts); print("[5/6] subgroup analysis done",flush=True)
        status["stage"]="seed_refit"
        if args.skip_seed_refit: seedstatus={"status":"skipped_by_user"}
        else:
            try: seedstatus=seed_refit(s,ids,Y,data,tr,va,te,a,paths,d,SEEDS,out)
            except Exception as e:
                seedstatus={"status":"failed","error":str(e)}; print("[SEED FAILED]",type(e).__name__,str(e),flush=True)
        save(out/"Seed_Status.json",seedstatus); print("[6/6] seed refit:",seedstatus["status"],flush=True)
        status.update(complete=seedstatus["status"]!="failed",statistical_analyses_complete=True,seed_status=seedstatus,stage="finished")
    except Exception as exc:
        status["error"]=str(exc); print("[FAILED]",type(exc).__name__,str(exc),flush=True)
    finally:
        status["seconds"]=time.monotonic()-start; save(out/"Status.json",status)
        tmp=archive.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for f in sorted(out.iterdir()):
                if f.is_file() and not f.name.endswith(".tmp"): z.write(f,f.name)
            z.write(Path(__file__).resolve(),"Source/08_final_robustness.py")
        with zipfile.ZipFile(tmp) as z: require(z.testzip() is None,"ZIP CRC failed")
        os.replace(tmp,archive); print("AUDIT:",archive,flush=True); print(json.dumps(status,indent=2),flush=True)
    if not status["complete"]: raise SystemExit(2)
if __name__=="__main__": main()
