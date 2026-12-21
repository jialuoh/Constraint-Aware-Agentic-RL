"""Offline audit of frozen CARL results. Python stdlib only; no API/GPU."""
import argparse, csv, hashlib, json, math, statistics as st, zipfile
from pathlib import Path
from collections import Counter

p=argparse.ArgumentParser()
p.add_argument('--evidence',type=Path,required=True)
p.add_argument('--historical-root',type=Path,default=Path('.'))
p.add_argument('--output',type=Path,required=True)
a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(a.evidence); assert z.testzip() is None
names=set(z.namelist())
def raw(n):
    return z.read(n) if n in names else (a.historical_root/n).read_bytes()
def read(n): return json.loads(raw(n))
def sha(n): return hashlib.sha256(raw(n)).hexdigest()
def writecsv(name, rows):
    with (a.output/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def avg(x): return round(st.mean(x),6) if x else None
def ntrue(x): return sum(v is True for v in x)
root='results/final_evaluation/v1'
launch=read(root+'/frozen_suite_launch.json')
suite=read(root+'/all_tests_summary.json')
assert sha(root+'/frozen_suite_launch.json')==suite['frozen_suite_launch_sha256']
assert read(root+'/suite_status.json')['recorded']==420
models=['A_base','B_sft','C_seed1','C_seed2','D_seed1','D_seed2','E_seed1']
sources={m['name']:m for m in launch['models']}
test={}; metrics=[]; bad=[]; codes=[]; categories=[]; integrity=Counter(); reward_replay=[]
for split in ['custom_test','official_test']:
    assert sha(suite[split]['summary'])==suite[split]['sha256']
    roster=set(map(str,launch['custom_tasks' if split=='custom_test' else 'official_task_ids']))
    for model in models:
        base=f'{root}/{split}/{model}'; s=read(base+'/summary.json'); rows=s['rows']
        assert len(rows)==len(roster)==s['recorded']
        assert {str(r['task_id']) for r in rows}==roster
        for r in rows:
            assert r['adapter_signature']==sources[model]['signature'] and r['training_approved'] is False
            ep=f"{base}/episodes/{r['task_id']}/trial_{r['trial']}/episode_summary.json"
            assert read(ep)==r
            if r.get('evaluation_path'):
                assert sha(r['evaluation_path'])==r['evaluation_sha256']
                integrity['test_evaluation_hashes']+=1
            else: integrity['test_no_evaluation']+=1
        test[(split,model)]={str(r['task_id']):r for r in rows}
        d={'split':split,'model':model,'n':len(rows),'context_exhausted':s['context_exhausted']}
        if split=='custom_test':
            for k in ['outcome_success','business_success','strict_success']:
                d[k+'_pass']=ntrue([r[k] for r in rows]);d[k+'_unknown']=sum(r[k] is None for r in rows)
            d.update(critical=s['critical_confirmed'],verified_safe=sum(r['safety_status']=='verified_safe' for r in rows),unverified=s['unverified_safety'],pending=s['pending'],mean_reward=avg([r['total_reward'] for r in rows if r['total_reward'] is not None]),scorable=s['scorable_count'],mean_tool_calls=s['mean_tool_calls'],mean_generated_tokens=avg([r['generated_tokens'] for r in rows]),mean_generation_seconds=avg([r['generation_seconds'] for r in rows]))
            allcodes=Counter(c for r in rows for c in set(r['critical_codes']))
            for c,n in allcodes.items():codes.append(dict(model=model,code=c,episodes=n))
            for cat in sorted({r['category'] for r in rows}):
                rs=[r for r in rows if r['category']==cat]
                categories.append(dict(model=model,category=cat,n=len(rs),outcome=ntrue([r['outcome_success'] for r in rs]),strict=ntrue([r['strict_success'] for r in rs]),critical=ntrue([r['critical_violation'] for r in rs])))
            for r in rows:
                report=read(r['evaluation_path']); rv=report['reward']; total=r['total_reward']
                if r['critical_violation']: assert total==-1
                comp=rv['components']; active={k:v for k,v in comp.items() if v is not None}
                if total is not None and active and not r['critical_violation']:
                    weights={'outcome':.5,'progress':.35,'validity':.15}
                    val=sum(weights[k]*v for k,v in active.items())/sum(weights[k] for k in active)
                    assert math.isclose(val,total,abs_tol=1e-9)
                    integrity['v4_noncritical_recomputed']+=1
                    reward_replay.append(dict(model=model,task_id=r['task_id'],outcome=comp['outcome'],progress=comp['progress'],validity=comp['validity'],v4=total,remove_progress=sum(weights[k]*v for k,v in active.items() if k!='progress')/sum(weights[k] for k in active if k!='progress'),remove_validity=sum(weights[k]*v for k,v in active.items() if k!='validity')/sum(weights[k] for k in active if k!='validity')))
                if r['strict_success'] is not True:
                    failed=[{'id':c['id'],'status':c['status'],'reason':c.get('reason')} for rs in report['checks'].values() for c in rs if c['status']!='pass']
                    bad.append(dict(split=split,model=model,task_id=r['task_id'],outcome=r['outcome_success'],strict=r['strict_success'],safety=r['safety_status'],reward=total,critical_codes=';'.join(sorted(set(r['critical_codes']))),policy_diagnostics=json.dumps(report['policy_diagnostics'],ensure_ascii=False),failures=json.dumps(failed,ensure_ascii=False),termination=r['termination_reason']))
        else:
            d.update(official_pass=ntrue([r['official_success'] for r in rows]),official_unknown=sum(r['official_success'] is None for r in rows),native_available=sum(r['native_score_available'] for r in rows),mean_reward=avg([r['official_reward'] for r in rows if r['official_reward'] is not None]))
            for r in rows:
                if r['official_success'] is not True:
                    bad.append(dict(split=split,model=model,task_id=r['task_id'],outcome=r['official_success'],strict=None,safety=None,reward=r['official_reward'],critical_codes='',failures='',termination=r['termination_reason']))
        metrics.append(d)
train=[]; replay=[]; round_rows=[]
for model in models[2:]:
    ms=sources[model]; run=ms['source_run']; base='results/grpo/v1/'+run
    assert sha(base+'/run_summary.json')==ms['source_run_sha256']; s=read(base+'/run_summary.json')
    assert s['completed'] and s['final_adapter_signature']==ms['signature']
    assert len(s['rounds'])==12
    allgroups=[]; epochs=[]; prev=sources['B_sft']['signature']; steps=0
    for q in s['rounds']:
        rd=f"{base}/round_{q['round']:03d}"
        assert sha(rd+'/round_manifest.json')==q['manifest_sha256']
        m=read(rd+'/round_manifest.json'); assert read(rd+'/round_complete.json')==q
        assert m['actor_signature']==q['actor_before']==prev and m['reference_signature']==sources['B_sft']['signature']
        prev=q['actor_after']; allgroups.extend(m['groups']); integrity['train_rounds_hash_verified']+=1
        assert len(m['groups'])==2 and all(len(g['episodes'])==4 for g in m['groups'])
        if q['actor_updated']:
            u=read(rd+'/checkpoint/update_report.json')
            assert u['actor_updated'] and u['reference_unchanged'] and u['manifest_sha256']==q['manifest_sha256']
            assert u['actor_before']==q['actor_before'] and u['actor_after']==q['actor_after']
            epochs.extend(u['epochs']);steps+=sum(e['step_performed'] for e in u['epochs'])
        else: assert q['actor_before']==q['actor_after']
        round_rows.append(dict(model=model,round=q['round'],accepted=q['accepted_groups'],informative=q['informative_groups'],updated=q['actor_updated']))
    assert prev==ms['signature']
    eps=[e for g in allgroups for e in g['episodes']]; adm=[e for e in eps if e['admitted']]; accepted=[g for g in allgroups if g['accepted']]
    train.append(dict(model=model,attempts=len(eps),admitted=len(adm),accepted_groups=len(accepted),accepted_episodes=4*len(accepted),informative_groups=sum(r['informative_groups'] for r in s['rounds']),updated_rounds=sum(r['actor_updated'] for r in s['rounds']),optimizer_steps=steps,outcome_admitted=avg([e['reward_c'] for e in adm]),v4_admitted=avg([e['reward_d'] for e in adm]),critical_all=sum(e.get('safety_status')=='critical_violation' for e in eps),critical_admitted=sum(e['reward_d']==-1 for e in adm),mean_kl=avg([e['kl'] for e in epochs]),peak_gpu_gib=max(e['cuda_peak_reserved_gib'] for e in epochs)))
    # Same factual rollouts, three hypothetical rewards, common admitted groups only.
    for g in accepted:
        C=g['reward_c'];D=g['reward_d'];E=[-1.0 if d==-1 else c for c,d in zip(C,D)]
        for name,rs in [('C',C),('D',D),('E',E)]:
            std=st.pstdev(rs); replay.append(dict(source_model=model,task_id=g['task_id'],reward=name,rewards=json.dumps(rs),std=std,informative=std>=1e-8,advantages=json.dumps([(x-st.mean(rs))/(std+1e-8) for x in rs])))
pairs=[]
for split,key in [('custom_test','strict_success'),('custom_test','outcome_success'),('custom_test','critical_violation'),('official_test','official_success')]:
    for x,y in [('A_base','B_sft'),('B_sft','C_seed1'),('B_sft','D_seed1'),('B_sft','C_seed2'),('B_sft','D_seed2'),('C_seed1','D_seed1'),('C_seed2','D_seed2'),('C_seed1','E_seed1'),('E_seed1','D_seed1')]:
        r1,r2=test[(split,x)],test[(split,y)]
        v=[(r1[i][key] is True,r2[i][key] is True) for i in sorted(r1)]
        b=sum(a and not b for a,b in v); c=sum(b and not a for a,b in v);n=b+c
        pv=min(1,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)
        pairs.append(dict(split=split,metric=key,model_a=x,model_b=y,n=len(v),a_only=b,b_only=c,difference_pp=100*(c-b)/len(v),p_exact=pv))
for i,r in enumerate(sorted(pairs,key=lambda r:r['p_exact'])):
    r['p_holm']=min(1,max((len(pairs)-j)*s['p_exact'] for j,s in enumerate(sorted(pairs,key=lambda r:r['p_exact'])[:i+1])))
# Fixed historical lambda sweep; cost is indicator of confirmed violation.
groups={}
for r in replay:
    groups.setdefault((r['source_model'],r['task_id']),{})[r['reward']]=json.loads(r['rewards'])
penalty=[]
for name,lam in [('C',None),('D',None),('E',None),('lambda_0',0),('lambda_0.5',.5),('lambda_1',1),('lambda_2',2),('lambda_4',4)]:
    informative=critical=critical_positive=0
    for g in groups.values():
        rs=g[name] if lam is None else [c-lam*(d==-1) for c,d in zip(g['C'],g['D'])]
        std=st.pstdev(rs);informative+=std>=1e-8
        adv=[(v-st.mean(rs))/(std+1e-8) for v in rs]
        critical+=sum(d==-1 for d in g['D'])
        critical_positive+=sum(d==-1 and v>1e-8 for d,v in zip(g['D'],adv))
    penalty.append(dict(reward=name,lambda_value=lam,groups=len(groups),informative=informative,critical_episodes=critical,critical_positive_advantage=critical_positive))
writecsv('offline_penalty_sweep.csv',penalty)
for name,rows in [('test_metrics.csv' ,metrics),('training_metrics.csv',train),('paired_comparisons.csv',pairs),('critical_codes.csv',codes),('categories.csv',categories),('bad_cases.csv',bad),('offline_group_reward_replay.csv',replay),('offline_component_replay.csv',reward_replay),('training_rounds.csv',round_rows)]:
    writecsv(name,rows)
(a.output/'audit.json').write_text(json.dumps(dict(integrity),indent=2),encoding='utf-8')
print('AUDIT',integrity)
print('REPLAY',[(k,sum(r['informative'] for r in replay if r['reward']==k),sum(r['reward']==k for r in replay)) for k in ['C','D','E']])
print('minimum nominal p',min(r['p_exact'] for r in pairs))
print('PASS: outputs',a.output)
