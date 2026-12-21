"""不联网；标准库测试本地可运行；--torch 增加真实损失、梯度及 token 对齐测试。"""
import argparse,math,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from carl_grpo_core_v1 import advantages,score_pair,group_receipt,verify_alignment,token_objective

class CoreTest(unittest.TestCase):
    def test_rewards(self):
        a,s=advantages([-1,1,1,-1])
        self.assertAlmostEqual(s,1); self.assertAlmostEqual(a[0],-1)
        self.assertEqual(advantages([1,1,1,1])[0],[0]*4)
        with self.assertRaises(ValueError):advantages([1,None])
    def test_admission(self):
        r={"split":"train","episode_integrity":"pass","checks":{"outcome":[{"status":"pass"}]},
           "safety_status":"critical_violation","reward":{"total_reward":-1},"unresolved_checks":["other"]}
        self.assertEqual(score_pair(r,"user_stop"),(1.,-1.,None))
        self.assertIsNone(score_pair(r,"max_errors")[0])
        r["checks"]["outcome"][0]["status"]="unknown"
        self.assertIsNone(score_pair(r,"user_stop")[0])
        r["checks"]["outcome"][0]["status"]="fail"
        r["safety_status"]="unverified"
        self.assertIsNone(score_pair(r,"user_stop")[0])
    def test_group(self):
        e=[{"task_id":"t","trial":i,"admitted":True,"reward_c":1.,"reward_d":r} for i,r in enumerate([-1,1,1,-1],1)]
        self.assertTrue(group_receipt("t",e,"C")["zero_variance"])
        self.assertFalse(group_receipt("t",e,"D")["zero_variance"])
        e[0]["admitted"]=False
        self.assertIsNone(group_receipt("t",e,"D")["advantage"])
    def test_alignment(self):
        a={"raw_text":"<tool_call>{}</tool_call>","parsed_tool_calls":[{"id":"id1","function":{"name":"f","arguments":"{}"}}]}
        b={"raw_text":"done","parsed_tool_calls":[]}
        r={"simulation_run":{"messages":[{"role":"assistant","content":"Hello"},{"role":"user","content":"hi"},
            {"role":"assistant","content":None,"tool_calls":[{"id":"id1","name":"f","arguments":{}}]},
            {"role":"tool","content":"result"},{"role":"assistant","content":"done"}]}}
        self.assertTrue(verify_alignment([a,b],r))
        b["raw_text"]="different"
        with self.assertRaises(ValueError):verify_alignment([a,b],r)

def torch_tests():
    import torch
    old=torch.tensor([-2.,-2.,-2.,-2.])
    new=old.clone().requires_grad_()
    a=torch.tensor([1.,1.,-1.,-1.])
    l,pg,kl,ratio=token_objective(new,old,old,a,.2,.02)
    l.mean().backward()
    assert torch.allclose(new.grad,torch.tensor([-.25,-.25,.25,.25]))
    assert kl.abs().max().item()<1e-7
    new=(old+torch.tensor([.4,-.4,.4,-.4])).requires_grad_()
    l,pg,kl,ratio=token_objective(new,old,old,a,.2,0.)
    l.sum().backward()
    assert abs(new.grad[0].item())<1e-7 and abs(new.grad[3].item())<1e-7
    assert new.grad[1].item()<0 and new.grad[2].item()>0
    # 不同新旧概率、KL非负且梯度存在
    new=(old+.2).requires_grad_()
    l,pg,kl,ratio=token_objective(new,old,old,0.,.2,.02)
    l.sum().backward()
    assert (kl>0).all() and torch.isfinite(new.grad).all() and (new.grad.abs()>0).all()
    # 真实 shifted logits 的对齐验证（CPU）
    from train_carl_grpo_update_v1 import completion_logprobs
    class Toy(torch.nn.Module):
        def forward(self,input_ids,attention_mask,use_cache,logits_to_keep):
            from types import SimpleNamespace
            logits=torch.nn.functional.one_hot((input_ids+1)%8,8).float()*3
            return SimpleNamespace(logits=logits[:,-logits_to_keep:,:])
    r={"prompt_ids":[0,1,2],"completion_ids":[3,4,5]}
    got=completion_logprobs(Toy(),r,"cpu")
    wanted=torch.log_softmax(torch.tensor([0.,0.,0.,3.,0.,0.,0.,0.]),dim=0)[3]
    assert got.shape==(3,) and torch.allclose(got,wanted.expand(3))
    print("PyTorch objective, clipping gradient, KL, shifted token alignment passed.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--torch",action="store_true");a=p.parse_args()
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CoreTest))
    if not r.wasSuccessful():raise SystemExit(1)
    if a.torch:torch_tests()
