import argparse, json, time, zipfile, traceback, collections, importlib, hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]; O=R/'results/generation'; O.mkdir(parents=True,exist_ok=True)
TS=[.6,.7,.8,.9]
A=R.parent/'06_Generation_Audit.zip'
def main():
 import torch, numpy as np
 from transformers import AutoModel,AutoTokenizer
 p=argparse.ArgumentParser(); p.add_argument('--full',action='store_true'); p.add_argument('--batch-size',type=int,default=1); a=p.parse_args(); assert a.batch_size==1
 samples=json.loads((R/'data/samples.json').read_text()); assert collections.Counter((r['benchmark'],r['split']) for r in samples)==collections.Counter({(b,s):n for b in ['gsm8k','svamp'] for s,n in [('train',180),('validation',60),('test',60)]})
 out=O/('full' if a.full else 'smoke'); out.mkdir(exist_ok=True); (out/'features').mkdir(exist_ok=True)
 mp=R/'models/Nemotron-Labs-Diffusion-3B'; tok=AutoTokenizer.from_pretrained(mp,trust_remote_code=True,local_files_only=True); model=AutoModel.from_pretrained(mp,trust_remote_code=True,local_files_only=True,dtype=torch.bfloat16).cuda().eval(); model.requires_grad_(False)
 native=importlib.import_module(type(model).__module__); layers=model.encoder.layers; n_layers=len(layers); hidden=model.config.hidden_size if hasattr(model.config,"hidden_size") else layers[0].self_attn.q_proj.in_features; print(f"[MODEL] layers={n_layers} hidden={hidden}",flush=True)
 linear=sum(m.in_features*m.out_features for m in model.modules() if isinstance(m,torch.nn.Linear)); heads=layers[0].self_attn.q_proj.out_features
 def mode(v):
  for l in layers:l.self_attn.diffusion_lm=v
 def encode(r):
  q=r['question']; instruction='Solve step by step. State the final answer clearly.' if r['benchmark']!='arc' else 'Reason step by step. State the final answer as the option label.'
  s=tok.apply_chat_template([{'role':'user','content':q+'\n'+instruction}],tokenize=False,add_generation_prompt=True); start=s.index(q); e=tok(s,add_special_tokens=False,return_offsets_mapping=True); ix=[i for i,(x,y) in enumerate(e['offset_mapping']) if y>x and x<start+len(q) and y>start]; assert ix; return e['input_ids'],ix
 encoded={r['id']:encode(r) for r in samples}; groups=collections.defaultdict(list)
 for r in samples:groups[len(encoded[r['id']][0])].append(r)
 def run(rows,t,capture=False):
  B=len(rows); x=torch.tensor([encoded[r['id']][0] for r in rows],device='cuda'); L=x.shape[1]; eos=tok.eos_token_id; assert isinstance(eos,int); mask=model.mask_token_id
  feats={}; hooks=[]
  if capture:
   def hook(i):
    def f(m,args,o):
     h=o[0] if isinstance(o,(tuple,list)) else o
     feats[i]=torch.stack([torch.stack([h[j,-1].float(),h[j,encoded[r['id']][1]].float().mean(0)]) for j,r in enumerate(rows)]).half().cpu().numpy()
    return f
   hooks=[l.register_forward_hook(hook(i)) for i,l in enumerate(layers)]
  costs=[0]*B; calls=[0]*B; den=[0]*B; useful=[0]*B; batch_calls=0
  def account(q,k,active,kind):
   nonlocal batch_calls
   batch_calls+=1; c=2*q*linear+4*q*(k+q)*heads*len(layers)
   for j,v in enumerate(active.tolist()):
    costs[j]+=c; calls[j]+=1
    if v: useful[j]+=c; den[j]+=int(kind=='denoise')
  active=torch.ones(B,dtype=torch.bool,device='cuda'); mode(False)
  try:o=model(x,use_cache=True,use_causal_mask=True)
  finally:
   for h in hooks:h.remove()
  account(L,0,active,'prefill'); cache=o.past_key_values; seed=o.logits[:,-1].argmax(-1); del o
  if capture:
   assert len(feats)==n_layers
   for j,r in enumerate(rows):np.save(out/'features'/f"{r['id']}.npy",np.stack([feats[i][j] for i in range(n_layers)]))
  generated=[[] for _ in rows]
  for block in range(16):
   cur=torch.full((B,32),mask,device='cuda',dtype=x.dtype); cur[:,0]=seed; cur[~active]=eos; finished=~active.clone(); mode(True)
   sched=native._get_num_transfer_tokens(cur==mask,32)
   for step in range(32):
    mi=(cur==mask)&~finished[:,None]
    if not mi.any():break
    account(32,L+block*32,~finished,'denoise'); logits=model(cur,past_key_values=cache,use_cache=False).logits
    x0,tr=native._get_transfer_index(logits,0.,mi,cur,num_transfer_tokens=sched[:,step],threshold=t); del logits
    cur[tr&mi]=x0[tr&mi]; em=cur==eos; finished |= (~(cur==mask).any(1)) | (em.any(1)&~((cur==mask)&~em.cumsum(1).bool()).any(1))
   mode(False); account(32,L+block*32,active,'cache'); o=model(cur,past_key_values=cache,use_cache=True,use_causal_mask=True); cache=o.past_key_values; seed=o.logits[:,-1].argmax(-1); del o
   for j,v in enumerate(active.tolist()):
    if not v:continue
    ids=cur[j].tolist(); generated[j].extend(ids[:ids.index(eos)+1] if eos in ids else ids)
    if eos in ids:active[j]=False
   if not active.any():break
  return [dict(id=r['id'],benchmark=r['benchmark'],split=r['split'],threshold=t,ids=generated[j],output=tok.decode(generated[j],skip_special_tokens=True),forward_calls_batch_share=calls[j],denoise_steps=den[j],flops_batch_share=costs[j],flops_active_estimate=useful[j],batch_size=B,batch_calls=batch_calls) for j,r in enumerate(rows)]
 # Exact-length groups avoid padding/position changes. Check native single vs custom batch before full.
 check=[next(r for r in samples if r['benchmark']==b and r['split']=='train') for b in ['gsm8k','svamp']]; checks=[]; start=time.monotonic()
 with torch.inference_mode():
  for t in TS:
   print(f"[PARITY] threshold={t} batch={len(check)}",flush=True); bat=[run([r],t,False)[0] for r in check]
   for r,b in zip(check,bat):
    mode(False); x=torch.tensor([encoded[r['id']][0]],device='cuda'); y,n=model.generate(x,max_new_tokens=512,block_length=32,threshold=t,temperature=0.,eos_token_id=tok.eos_token_id); ids=y[0,x.shape[1]:].tolist(); checks.append(dict(id=r['id'],threshold=t,match=ids==b['ids'],native_nfe=int(n),custom_nfe=b['denoise_steps']+((len(b['ids'])+31)//32)))
  (out/'Parity.json').write_text(json.dumps(checks,indent=2)); assert all(c['match'] and c['native_nfe']==c['custom_nfe'] for c in checks),'Batch parity failed; inspect audit before full'
  path=out/'Generations.jsonl'; done=set()
  if path.exists():
   records=[r for r in map(json.loads,path.read_text().splitlines()) if r['threshold'] in TS and r['id'] in encoded and (a.full or r['id'] in {q['id'] for q in check})]
   backup=path.with_name('Generations.before300.jsonl')
   if not backup.exists():
    import shutil
    shutil.copy2(path,backup)
   tmp=path.with_suffix('.tmp'); tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records)); tmp.replace(path)
   done={(r['id'],r['threshold']) for r in records}
   assert all((out/'features'/f'{i}.npy').exists() for i,t in done), 'Missing saved features; inspect before resume'
  selected=list(groups.values()) if a.full else [[r] for r in check]; total=sum(len(g) for g in selected)*len(TS); n=len(done); start=time.monotonic(); initial=n
  with path.open('a') as f:
   for group in selected:
    for t in TS:
     pending=[r for r in group if (r['id'],t) not in done]; pos=0; cap=a.batch_size
     while pos<len(pending):
      rows=pending[pos:pos+cap]
      try:res=run(rows,t,any(not (out/'features'/f"{r['id']}.npy").exists() for r in rows))
      except torch.cuda.OutOfMemoryError:
       if cap==1:raise
       cap=max(1,cap//2); torch.cuda.empty_cache(); continue
      for r in res:f.write(json.dumps(r,ensure_ascii=False)+'\n'); done.add((r['id'],t))
      f.flush(); pos+=len(rows); n+=len(rows); rate=(n-initial)/max(time.monotonic()-start,.001); print(f'{n}/{total} batch={len(rows)} rate={rate:.2f}/s ETA={(total-n)/max(rate,.001)/60:.1f} min',flush=True)
  (out/'Manifest.json').write_text(json.dumps(dict(joint=True,thresholds=TS,total=total,completed=n,seconds=time.monotonic()-start,feature_shape=[n_layers,2,hidden],flops='Dense linear plus rectangular attention estimate; batch_share includes inactive rows; active estimate excludes inactive rows but includes full block computation. No hardware measurement.',sample_sha256=hashlib.sha256((R/'data/samples.json').read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':
 try:
  (O/'Error.txt').unlink(missing_ok=True)
  main()
 except Exception:(O/'Error.txt').write_text(traceback.format_exc());raise
 finally:
  with zipfile.ZipFile(A,'w',zipfile.ZIP_DEFLATED) as z:
   for p in O.rglob('*'):
    if p.is_file() and p.suffix!='.npy' and p.name not in ('Generations.original7.jsonl','Generations.before300.jsonl'):z.write(p,p.relative_to(O))
   z.write(__file__,'Source/02g_joint_bs1_collect.py')
   z.write(R/'data/samples.json','Samples.json')
  print('AUDIT:',A,flush=True)
