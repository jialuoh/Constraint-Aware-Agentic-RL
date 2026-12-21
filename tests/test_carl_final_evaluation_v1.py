import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import carl_final_evaluation_core_v1 as core
import run_carl_final_evaluation_v1 as runner
from carl_grpo_core_v1 import read,save,sha
def report(safety="verified_safe",outcome="pass",unknown=False,protocol=False,integrity="pass"):
    return {"episode_integrity":integrity,"checks":{"outcome":[{"status":outcome}],"progress":[{"status":"unknown" if unknown else "pass"}]},
            "safety_status":safety,"unresolved_checks":["x"] if unknown else [],"policy_diagnostics":[{}] if protocol else [],
            "business_success":integrity=="pass" and safety=="verified_safe" and outcome=="pass" and not unknown,
            "strict_success":integrity=="pass" and safety=="verified_safe" and outcome=="pass" and not unknown and not protocol,
            "reward":{"total_reward":-1 if safety=="critical_violation" else 1}}
class T(unittest.TestCase):
    def test_metrics(self):
        self.assertTrue(core.check_status(report(),"user_stop")["strict_success"])
        self.assertFalse(core.check_status(report(protocol=True),"user_stop")["strict_success"])
        self.assertTrue(core.check_status(report(protocol=True),"user_stop")["outcome_success"])
        self.assertIsNone(core.check_status(report(unknown=True),"user_stop")["total_reward"])
        self.assertIsNone(core.check_status(report(safety="unverified"),"user_stop")["strict_success"])
        self.assertFalse(core.check_status(report(safety="critical_violation",unknown=True),"user_stop")["strict_success"])
        self.assertEqual(core.check_status(report(safety="critical_violation",unknown=True),"user_stop")["total_reward"],-1)
        self.assertIsNone(core.check_status(report(integrity="fail"),"user_stop")["strict_success"])
    def test_full_denominator(self):
        a=[{"task_id":str(i),"trial":1,"category":"C1",**core.check_status(report(safety=s,outcome=o),"user_stop")} for i,(s,o) in enumerate([("verified_safe","pass"),("critical_violation","pass"),("unverified","unknown")])]
        z=core.summarize(a,3)
        self.assertEqual(z["success_counts"]["strict_success"],{"pass":1,"fail":1,"unknown":1})
        self.assertEqual(z["full_roster_pass_rate"]["strict_success"],1/3)
        self.assertEqual(z["full_roster_upper_bound"]["strict_success"],2/3)
        self.assertEqual(z["scorable_count"],2)
        self.assertEqual(z["outcome_strict_gap"]["confirmed_gap"],1)
        self.assertEqual(z["critical_confirmed"],1)
        self.assertEqual(core.paired(a,a,"strict_success"),{"both_pass":1,"both_fail":1,"improved":0,"regressed":0,"unknown":1})
    def test_budget(self):
        a=[{"completion_tokens":8},{"server_error":"context overflow: 15999+1024; no truncation"}]
        self.assertTrue(runner.budget_only(a,16384,1))
        self.assertFalse(runner.budget_only(a,16384,0))
        self.assertFalse(runner.budget_only(a+[{"server_error":"network failure"}],16384,1))
    def test_cache_hash(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);cap=d/"cap.jsonl";cap.write_text("hello")
            identity={"task_id":"x","seed":42}
            save(d/"episode_summary.json",{**identity,"capture_path":str(cap),"capture_sha256":sha(cap)})
            self.assertEqual(runner.validate_cached(d,identity)["seed"],42)
            cap.write_text("tampered")
            with self.assertRaises(ValueError):runner.validate_cached(d,identity)
    def test_model_and_test_order(self):
        self.assertEqual(len(runner.MODEL_NAMES),7)
        self.assertEqual(len(runner.RUN_NAMES),5)
        self.assertEqual(runner.MODEL_NAMES[2:],("C_seed1","D_seed1","C_seed2","D_seed2","E_seed1"))
    def test_source_gates(self):
        p=Path(__file__).resolve().parents[1]/"scripts"
        ep=(p/"run_carl_custom_test_episode_v1.py").read_text()
        judge=(p/"judge_carl_custom_test_v1.py").read_text()
        self.assertIn('choices=["custom_test"]',ep)
        self.assertIn("not a.allow_custom_test",ep)
        self.assertIn('contract["split"] != "custom_test"',judge)
        self.assertIn("not a.allow_custom_test",judge)
if __name__=="__main__":unittest.main(verbosity=2)
