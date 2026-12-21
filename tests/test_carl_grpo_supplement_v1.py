"""CPU/标准库：E 奖励、原 C/D 兼容、排程、断点及真实历史 receipt 回归。"""
import argparse,math,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import carl_grpo_core_v1 as v1
import carl_grpo_supplement_core_v1 as new
import run_carl_third_rental_v1 as runner
import train_carl_grpo_update_e_v1 as update_e
from unittest.mock import patch

def eps(c,d):
    return [{"task_id":"t","trial":i+1,"admitted":True,"reward_c":x,"reward_d":y}
            for i,(x,y) in enumerate(zip(c,d))]
class Supplement(unittest.TestCase):
    def test_gate(self):
        for c,d,e in [(1,-1,-1),(0,-1,-1),(1,0,1),(1,.73,1),(0,.99,0),(0,0,0)]:
            self.assertEqual(new.reward_e(c,d),e)
        for c,d in [(None,1),(1,None),(1,float("nan")),(0,-.1),(.5,1)]:
            with self.assertRaises(ValueError):new.reward_e(c,d)
    def test_same_admission_and_advantage(self):
        es=eps([1,0,1,0],[-1,-1,.8,.7])
        for arm in "CD":self.assertEqual(new.group_receipt("t",es,arm),v1.group_receipt("t",es,arm))
        g=new.group_receipt("t",es,"E")
        self.assertEqual(g["reward_e"],[-1.,-1.,1.,0.])
        self.assertEqual((g["advantage"],g["reward_std"]),v1.advantages(g["reward_e"]))
        self.assertAlmostEqual(sum(g["advantage"]),0)
        es[1].update(admitted=False,reward_c=None,reward_d=None)
        for arm in "CDE":
            self.assertFalse(new.group_receipt("t",es,arm)["accepted"])
            self.assertIsNone(new.group_receipt("t",es,arm)["advantage"])
        self.assertIsNone(new.group_receipt("t",es,"E")["reward_e"][1])
    def test_zero_variance_no_shaping(self):
        es=eps([1]*4,[.2,.5,.9,1])
        self.assertTrue(new.group_receipt("t",es,"E")["zero_variance"])
        self.assertFalse(new.group_receipt("t",es,"D")["zero_variance"])
        es=eps([0]*4,[-1]*4)
        self.assertTrue(new.group_receipt("t",es,"E")["zero_variance"])
    def test_invalid_group(self):
        es=eps([1]*4,[1]*4)
        with self.assertRaises(ValueError):new.group_receipt("t",es[:3],"E")
        es[0]["trial"]=2
        with self.assertRaises(ValueError):new.group_receipt("t",es,"E")
    def test_seeds_and_counts(self):
        tasks=[str(i) for i in range(24)]
        def seq(master):
            return [tuple(x) for r in range(12) for x in runner.trials_for(tasks[r*2:r*2+2],r,master,4)]
        s1=seq(20261219);s2=seq(20361219)
        self.assertEqual(len(s1),96);self.assertEqual(len(s2),96)
        self.assertEqual([(t,i) for t,i,_ in s1],[(t,i) for t,i,_ in s2])
        self.assertEqual(s1[0][2],20271219);self.assertEqual(s2[0][2],20371219)
        self.assertEqual(len({s for _,_,s in s2}),96)
        self.assertFalse({s for _,_,s in s1}&{s for _,_,s in s2})
        self.assertEqual(len(set(runner.SUCCESS)),3)
        self.assertFalse(set(runner.SUCCESS)&{"pilot_D","formal_C","formal_D"})
    def test_resume_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"formal_C_seed2";d.mkdir()
            launch={"run":"formal_C_seed2","master_seed":20361219}
            runner.validate_existing_directory(d,launch,False)
            v1.save(d/"launch.json",launch)
            with self.assertRaises(RuntimeError):runner.validate_existing_directory(d,launch,False)
            runner.validate_existing_directory(d,launch,True)
            with self.assertRaises(RuntimeError):runner.validate_existing_directory(d,{"run":"wrong"},True)
    def test_e_updater_uses_e_receipt(self):
        # 无模型无 API：利用 E 的整组拒绝/接收路径验证 updater 会重算 evidence receipt。
        self.assertIs(update_e.group_receipt,new.group_receipt)
        es=eps([1]*4,[1]*4);es[0]["admitted"]=False
        receipt=new.group_receipt("t",es,"E")
        m={"groups":[receipt],"arm":"E","group_size":4}
        self.assertEqual(update_e.load_groups(m,16384),[])
        receipt["accepted"]=True
        with self.assertRaises(ValueError):update_e.load_groups(m,16384)
    def test_foreground_all_and_resume_simulated(self):
        # 只 mock Service、rollout、实际 optimizer；用真实 run_arm / checkpoint验证 / 文件布局。
        from types import SimpleNamespace
        import contextlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/"results/grpo/v1";log=root/"logs/grpo/v1";sft=root/"original_sft";sft.mkdir()
            for n in ("adapter_config.json","adapter_model.safetensors"):(sft/n).write_text("original-"+n)
            p=root/"extension.json";p.write_text("{}")
            plan={"formal_roster":[{"task_id":"task_"+str(i)} for i in range(24)],"reference_signature":v1.adapter_signature(sft),
                  "evaluation_version":"CARL-evaluator-v1.3","max_context":16384,"group_size":4,"lr":5e-6,"clip":.2,"beta":.02,"ppo_epochs":2}
            a=SimpleNamespace(model=str(root/"base"),resume=False,retry_interrupted=False)
            specs=[{"name":n,"arm":arm,"master_seed":seed,"seed_index":idx,"reward":arm} for n,arm,seed,idx in
                   zip(runner.SUCCESS,"CDE",[20361219,20361219,20261219],[2,2,1])]
            counts={"samples":0,"updates":0}
            def sample(service,d,logs,t,trial,seed,plan,sig,retry):
                counts["samples"]+=1
                x={"task_id":t,"trial":trial,"seed":seed,"actor_signature":sig,"admitted":True,
                   "reward_c":float(trial%2),"reward_d":-1. if trial==2 else .9,"reason":None}
                v1.save(d/"episode_summary.json",x);return x
            def updater(cmd,ld):
                counts["updates"]+=1
                mp=Path(cmd[2]);ck=Path(cmd[4]);m=v1.read(mp)
                self.assertEqual(cmd[0],runner.E_UPDATER if m["arm"]=="E" else runner.C_D_UPDATER)
                if m["round"]==1:self.assertIsNone(m["optimizer_checkpoint"]);self.assertEqual(m["actor"],str(sft.resolve()))
                ad=ck/"adapter";ad.mkdir(parents=True)
                for n in ("adapter_config.json","adapter_model.safetensors"):(ad/n).write_text(str(mp)+n)
                op=ck/"optimizer.pt";op.write_text(str(mp))
                v1.save(ck/"update_report.json",{"manifest_sha256":v1.sha(mp),"actor_before":m["actor_signature"],
                         "actor_after":v1.adapter_signature(ad),"reference_unchanged":True,"optimizer_sha256":v1.sha(op),"actor_updated":True})
                return 0
            def cached(d,sig,seed,t,trial):
                x=v1.read(d/"episode_summary.json");self.assertEqual((x["actor_signature"],x["seed"],x["task_id"],x["trial"]),(sig,seed,t,trial));return x
            with patch.multiple(runner,OUT=out,LOG=log,PLAN=p),patch.multiple(runner.old,SFT=sft,
                  Service=lambda *args:contextlib.nullcontext(None),sample_episode=sample,run_logged=updater,validate_cached=cached):
                for spec in specs:
                    self.assertTrue(runner.run_arm(a,plan,{},spec)["completed"])
                self.assertEqual(counts,{"samples":288,"updates":36})
                a.resume=True
                for spec in specs:
                    self.assertTrue(runner.run_arm(a,plan,{},spec)["completed"])
                self.assertEqual(counts,{"samples":288,"updates":36})
                self.assertEqual(v1.adapter_signature(sft),plan["reference_signature"])

def actual_receipts(root):
    counter={"C":0,"D":0,"E_recomputed":0}
    for arm in "CD":
        fs=sorted((root/"results/grpo/v1"/f"formal_{arm}").glob("round_*/round_manifest.json"))
        if len(fs)!=12:raise ValueError("expected 12 historical manifests per arm")
        for p in fs:
            m=v1.read(p)
            for g in m["groups"]:
                assert new.group_receipt(g["task_id"],g["episodes"],arm,m["group_size"])==g,str(p)
                counter[arm]+=1
                E=new.group_receipt(g["task_id"],g["episodes"],"E",m["group_size"])
                assert E["accepted"]==g["accepted"]
                if E["accepted"]:
                    assert all(r in (-1.,0.,1.) for r in E["reward_e"])
                counter["E_recomputed"]+=1
    print("REAL HISTORICAL RECEIPTS:",counter)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--evidence-root",type=Path);a=p.parse_args()
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Supplement))
    if not r.wasSuccessful():raise SystemExit(1)
    if a.evidence_root:actual_receipts(a.evidence_root)
