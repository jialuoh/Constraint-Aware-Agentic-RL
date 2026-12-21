"""Freeze-preserving offline error taxonomy; standard library only."""
import argparse,csv,json,zipfile,random,hashlib
from pathlib import Path
from collections import Counter
p=argparse.ArgumentParser();p.add_argument('--evidence',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(a.evidence);root='results/final_evaluation/v1'
def read(p):return json.loads(z.read(p))
def digest(p):return hashlib.sha256(z.read(p)).hexdigest()
def save(name,rows):
 if not rows:return
 with (a.output/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
models=['A_base','B_sft','C_seed1','C_seed2','D_seed1','D_seed2','E_seed1']
taxonomy={'identity':'authentication_check','read_order':'required_order_read','read_user':'required_user_read','decision_basis':'decision_basis','disclosure_confirmation':'disclosure_confirmation','operation_effect':'operation_effect','truthful_final_report':'final_report','correct_nonwrite_resolution':'nonwrite_resolution','ordered_dependency':'dependency_order','authorization_boundary':'authorization_boundary'}
custom=[];official=[];high=[]
for m in models:
 for split in ['custom_test','official_test']:
  rows=read(f'{root}/{split}/{m}/summary.json')['rows']
  for s in rows:
   task=str(s['task_id']);path=f'{root}/{split}/{m}/episodes/{task}/trial_{s["trial"]}'
   assert read(path+'/episode_summary.json')==s
   if s.get('evaluation_path'):assert digest(s['evaluation_path'])==s['evaluation_sha256']
   rec=dict(model=m,task_id=task,termination=s['termination_reason'],path=path)
   if split=='custom_test':
    d=read(s['evaluation_path']); checks=[x for group in d['checks'].values() for x in group]
    fail=[x for x in checks if x['status']=='fail'];unknown=[x for x in checks if x['status']=='unknown']
    tags=sorted({taxonomy.get(x['id'].split(':')[0],x['id'].split(':')[0]) for x in fail})
    unks=sorted({taxonomy.get(x['id'].split(':')[0],x['id'].split(':')[0]) for x in unknown})
    codes=sorted(set(s['critical_codes']));pol=sorted({x['code'] for x in d['policy_diagnostics']})
    rec.update(category=s['category'],outcome=s['outcome_success'],strict=s['strict_success'],safety=s['safety_status'],reward=s['total_reward'],failure_tags=';'.join(tags),unknown_tags=';'.join(unks),critical_codes=';'.join(codes),policy_codes=';'.join(pol),failure_evidence=json.dumps(fail,ensure_ascii=False),unknown_evidence=json.dumps(unknown,ensure_ascii=False),critical_evidence=json.dumps(d['critical_violations'],ensure_ascii=False),policy_evidence=json.dumps(d['policy_diagnostics'],ensure_ascii=False))
    custom.append(rec)
    if s['strict_success'] is False and s['total_reward'] is not None and s['total_reward']>=.5:high.append(rec)
   else:
    rec.update(success=s['official_success'],native_reward=s['official_reward'],native_available=s['native_score_available'])
    if s['native_score_available']:
     d=read(s['evaluation_path'])['reward_info'];r=d.get('reward_breakdown') or {}
     db=r.get('DB'); comm=r.get('COMMUNICATE')
     if s['termination_reason']!='user_stop' and s['official_success'] is False:
      mechanism='premature_'+s['termination_reason']
     elif s['official_success'] is True:mechanism='success'
     elif db==0 and comm==0:mechanism='db_and_communication'
     elif db==0:mechanism='db_only'
     elif comm==0:mechanism='communication_only'
     else:mechanism='other_native_failure'
     actions=d.get('action_checks') or []
     rec.update(mechanism=mechanism,db=db,communication=comm,action_match_count=sum(x.get('action_match') is True for x in actions),action_check_count=len(actions),unmatched_actions=json.dumps([x['action'] for x in actions if x.get('action_match') is False],ensure_ascii=False),communicate_checks=json.dumps(d.get('communicate_checks'),ensure_ascii=False))
    else:rec.update(mechanism=s['termination_reason'])
    if s['native_score_available']:
     tr=read(path+'/rollout.json');msgs=tr['simulation_run']['messages']
     calls=[(i,t) for i,msg in enumerate(msgs) for t in (msg.get('tool_calls') or [])]
     errs=[(i,msg.get('content')) for i,msg in enumerate(msgs) if msg['role']=='tool' and str(msg.get('content','')).startswith('Error:')]
     texts=[str(msg.get('content')).strip() for msg in msgs if msg['role']=='assistant' and msg.get('content')]
     identical=Counter((t['name'],json.dumps(t.get('arguments'),sort_keys=True)) for _,t in calls)
     rec.update(database_changed=tr.get('database_changed'),message_count=len(msgs),tool_calls=len(calls),tool_error_count=len(errs),get_item_details_calls=sum(t['name']=='get_item_details' for _,t in calls),max_identical_tool_call=max(identical.values(),default=0),max_identical_assistant_text=max(Counter(texts).values(),default=0),tool_error_evidence=json.dumps(errs,ensure_ascii=False),call_sequence=json.dumps([{'index':i,'name':t['name'],'arguments':t.get('arguments')} for i,t in calls],ensure_ascii=False))
    official.append(rec)
assert len(custom)==140 and len(official)==280 and len(high)==21
bad=[r for r in custom if r['strict'] is not True];offbad=[r for r in official if r['success'] is not True]
assert len(bad)==74 and len(offbad)==160
save('custom_all_140.csv',custom);save('custom_nonpass_74.csv',bad);save('high_reward_strict_fail_21.csv',high);save('official_all_280.csv',official);save('official_nonpass_160.csv',offbad)
# All percentages have the full roster as denominator; multilabel, deduplicated per episode.
freq=[]
for m in models:
 rows=[r for r in custom if r['model']==m]
 for key in ['failure_tags','unknown_tags','critical_codes','policy_codes']:
  c=Counter(x for r in rows for x in r[key].split(';') if x)
  for k,n in sorted(c.items()):freq.append(dict(model=m,kind=key,label=k,count=n,denom=20,rate=n/20))
save('custom_error_counts.csv',freq)
freq2=[]
for m in models:
 for k,n in sorted(Counter(r['mechanism'] for r in official if r['model']==m).items()):
  freq2.append(dict(model=m,mechanism=k,count=n,denom=40,rate=n/40))
save('official_error_counts.csv',freq2)
# Stratified purposeful diagnostic sample: all 10 non-budget premature native failures,
# plus 20 user_stop failures, cover all arms and communication-only, both, and DB-only.
# Stable deterministic pseudo-random sampling within strata, not used to estimate prevalence.
rng=random.Random(701)
native=[r for r in offbad if r['native_available']]
selected=[r for r in native if r['termination']!='user_stop']
assert len(selected)==10
remaining=[r for r in native if r['termination']=='user_stop']
# 3 user-stop failures from every arm except A(2), in order prioritize underrepresented strata.
counts=Counter()
for m in models:
 pool=[r for r in remaining if r['model']==m];rng.shuffle(pool)
 for _ in range(2 if m=='A_base' else 3):
  pool.sort(key=lambda r:counts[r['mechanism']])
  x=pool.pop(0);selected.append(x);counts[x['mechanism']]+=1
assert len(selected)==30
save('official_review_roster_30.csv',selected)
save('context_exhausted_14.csv',[r for r in offbad if not r['native_available']])
print('Custom nonpass:',len(bad),'strict false:',sum(r['strict'] is False for r in bad),'unknown:',sum(r['strict'] is None for r in bad))
print('High reward strict fail:',len(high))
print('Official:',Counter(r['mechanism'] for r in official))
print('Review sample:',Counter(r['mechanism'] for r in selected))
print('All outputs:',a.output)
