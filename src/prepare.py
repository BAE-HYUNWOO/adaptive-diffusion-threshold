import json, random, hashlib, re, zipfile, traceback
from pathlib import Path
from collections import Counter
R=Path(__file__).resolve().parents[1]; O=R/'results/preparation'; O.mkdir(parents=True,exist_ok=True)
A=R.parent/'06_Preparation_Audit.zip'
S={'train':180,'validation':60,'test':60}
def norm(s): return ' '.join(s.casefold().split())
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def boxed(s):
 p=s.rfind(r'\boxed{'); assert p>=0
 i=p+7; start=i; depth=1
 while i<len(s):
  if s[i]=='{':depth+=1
  elif s[i]=='}':
   depth-=1
   if depth==0:return s[start:i].strip()
  i+=1
 raise ValueError('unbalanced boxed answer')
def process(rows):
 out=[]
 for r in rows:
  r=dict(r); b=r['benchmark']; g=r['gold']; q=r['question']; r['gold_original']=g; r['question_original']=q
  r['has_asymptote']='[asy]' in q.lower()
  if b=='math':r['gold']=boxed(g)
  elif b=='arc':
   lines=q.splitlines(); opts=[(i,m) for i,l in enumerate(lines) if (m:=re.match(r'^([A-Z]|[0-9]+)\. (.+)$',l))]; assert len(opts)>=2
   mapping={m[1]:chr(65+j) for j,(i,m) in enumerate(opts)}; assert g in mapping
   for i,m in opts:lines[i]=mapping[m[1]]+'. '+m[2]
   r['question']='\n'.join(lines);r['gold']=mapping[g];r['choice_mapping']=mapping
  else:r['gold']=g.strip().replace(',','')
  assert r['gold'];out.append(r)
 return out
def main():
 import os
 for line in (R/'apikey.txt').read_text().splitlines():
  if line.startswith('HF_TOKEN='):os.environ['HF_TOKEN']=line.split('=',1)[1].strip()
 os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com'); os.environ.setdefault('HF_HOME','/root/autodl-tmp/hf_cache'); os.environ.setdefault('HF_HUB_DISABLE_XET','1')
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(R/'models/Nemotron-Labs-Diffusion-3B',trust_remote_code=True,local_files_only=True)
 rejected=[]
 if (O/'Samples.json').exists() and not (O/'Samples_Before_Quality.json').exists(): (O/'Samples_Before_Quality.json').write_bytes((O/'Samples.json').read_bytes())
 (O/'Error.txt').unlink(missing_ok=True)
 def quality(r):
  q=r['question']; g=r['gold']; b=r['benchmark']
  if len(q.split())>120 or len(tok.encode(q,add_special_tokens=False))>256:return 'length'
  if re.search(r'\[asy\]|\[diagram\]|\b(?:figure|diagram|graph|picture|table) (?:above|below|shown|at right|at left)\b|\b(?:shown|illustrated) (?:in|below|above)\b',q,re.I):return 'visual_reference'
  if '\ufffd' in q or not q.strip():return 'malformed'
  try:
   x=process([r])[0]
   if b in ('gsm8k','svamp') and not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?',x['gold']):return 'numeric_gold'
   if b=='arc':
    opts=[m.group(1).strip().casefold() for l in x['question'].splitlines() if (m:=re.match(r'^[A-Z]\. (.+)$',l))]
    if len(opts)<3 or len(opts)!=len(set(opts)):return 'choice_quality'
   if b=='math' and (len(x['gold'])>160 or not x['gold'].strip()):return 'gold_length'
  except Exception:return 'gold_parse'
  return None

 from datasets import load_dataset
 specs=[('gsm8k','openai/gsm8k','main'),('svamp','ChilleD/SVAMP',None)]
 seed=json.loads((R/'data/seed.json').read_text()); seen={r['id'] for r in json.loads((R/'data/pilot_ids.json').read_text())}
 rows=[]; provenance=[]; global_used={r['question_hash'] for r in seed}
 for b,repo,cfg in specs:
  configs=['algebra','counting_and_probability','geometry','intermediate_algebra','number_theory','prealgebra','precalculus'] if b=='math' else [cfg]
  pools={}; meta=[]
  for c in configs:
   print(f"[LOAD] {b} {c}",flush=True)
   ds=load_dataset(repo,c) if c else load_dataset(repo)
   for split,d in ds.items():
    meta.append(dict(config=c,split=split,count=len(d),fingerprint=d._fingerprint))
    for i,r in enumerate(d):
     if b=='gsm8k': q=r['question']; g=r['answer'].rsplit('####',1)[-1].strip()
     elif b=='svamp': q=r['Body'].strip()+' '+r['Question'].strip(); g=str(r['Answer'])
     elif b=='math': q=r['problem']; g=r['solution']
     else:
      labels=r['choices']['label']; texts=r['choices']['text']; q=r['question']+'\n'+'\n'.join(f'{l}. {t}' for l,t in zip(labels,texts)); g=r['answerKey']; assert g in labels
     if not q.strip() or not g.strip():continue
     pools.setdefault(split,[]).append(dict(id=digest(f'{b}|{c}|{split}|{i}')[:24],benchmark=b,source_split=split,source_config=c,source_index=i,question=q,gold=g,question_hash=digest(norm(q))))
  assert 'train' in pools and 'test' in pools,(b,list(pools))
  used=global_used; selected=[dict(r,question=r['question_original'],gold=r['gold_original']) for r in seed if r['benchmark']==b]
  lookup={r['id']:r for pool in pools.values() for r in pool}
  for r in selected:
   assert r['id'] in lookup and lookup[r['id']]['question']==r['question'] and lookup[r['id']]['gold']==r['gold'], "Source dataset changed"
  for target,source in [('test','test'),('validation','validation' if 'validation' in pools else 'train'),('train','train')]:
   pool=list(pools[source]); random.Random(42+list(S).index(target)).shuffle(pool); n=sum(r['split']==target for r in selected)
   for r in pool:
    if r['question_hash'] in used:continue
    reason=quality(r)
    if reason: rejected.append(dict(r,reason=reason)); continue
    used.add(r['question_hash']); selected.append(dict(r,split=target)); n+=1
    if n==S[target]:break
   assert n==S[target],(b,target,n)
  rows.extend(selected); provenance.append(dict(benchmark=b,repo=repo,source=meta)); print(b,Counter(r['split'] for r in selected),flush=True)
 assert len(rows)==600 and len({r['id'] for r in rows})==600
 for r in rows:r['previously_evaluated']=r['id'] in seen
 (R/'data/samples.json').write_text(json.dumps(process(rows),ensure_ascii=False,indent=2))
 (O/'Samples_Quality_Raw.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)); (O/'Samples.json').write_text(json.dumps(process(rows),ensure_ascii=False,indent=2)); (O/'Rejected.json').write_text(json.dumps(rejected,ensure_ascii=False,indent=2)); (O/'Provenance.json').write_text(json.dumps(provenance,indent=2)); print('COMPLETE',len(rows),flush=True)
if __name__=='__main__':
 try:main()
 except Exception:
  (O/'Error.txt').write_text(traceback.format_exc()); raise
 finally:
  with zipfile.ZipFile(A,'w',zipfile.ZIP_DEFLATED) as z:
   for name in ['Samples.json','Samples_Quality_Raw.json','Provenance.json','Rejected.json','Error.txt']:
    p=O/name
    if p.exists():z.write(p,name)
   z.write(__file__,'Source/02a_benchmark_prepare.py')
  print('AUDIT:',A,flush=True)
