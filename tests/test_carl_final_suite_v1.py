import contextlib,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import run_carl_final_suite_v1 as suite
import run_carl_official_test_episode_v1 as official
from carl_grpo_core_v1 import save,read,sha

class TestSuite(unittest.TestCase):
    def test_native_scores(self):
        rows=[{"task_id":str(i),"trial":1,"official_reward":r,"official_success":v,"native_score_available":r is not None,
            "termination_reason":"context_budget_exhausted" if i==3 else "user_stop","episode_integrity":"pass" if r is not None else "incomplete"}
            for i,(r,v) in enumerate([(1,True),(.5,False),(None,None),(None,False)])]
        s=suite.official_stats(rows,4)
        self.assertEqual(s["official_success_counts"],{"pass":1,"fail":2,"unknown":1})
        self.assertEqual(s["native_mean_reward_scorable_only"],.75)
        self.assertEqual(s["full_roster_success_rate"],.25)
        self.assertEqual(s["native_full_roster_reward_upper_bound"],.625)
    def test_native_split_guard(self):
        # The native plan must reject changes to official data before any rollouts.
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);save(d/"tasks.json",[]);save(d/"split_tasks.json",{})
            with self.assertRaises(ValueError):official.native_tasks(d)
    def test_native_basis(self):
        class Task:
            @staticmethod
            def model_validate(raw):
                return SimpleNamespace(id=raw["id"],initial_state=None,evaluation_criteria=SimpleNamespace(reward_basis=raw["basis"]),
                    user_scenario=SimpleNamespace(instructions=Instructions()))
        class Instructions:pass
        types=(Task,Instructions,SimpleNamespace(NL_ASSERTION="nl"),None,SimpleNamespace(ALL="all"),None,None)
        self.assertEqual(official.task_and_type({"id":"5","basis":["db"]},types)[2],"all")
        with self.assertRaises(RuntimeError):official.task_and_type({"id":"5","basis":["nl"]},types)
    def test_pause_resume_all_420(self):
        # Exercise real scheduling/receipts/pause, with fake I/O instead of GPU/API.
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"results";log=Path(tmp)/"logs";marker=out/"PAUSE_REQUESTED"
            p=read(suite.custom.PLAN)
            launch={"model":"fake","models":[{"name":x,"signature":None} for x in suite.custom.MODEL_NAMES],
                    "custom_tasks":p["custom_tasks"],"official_task_ids":p["official_retail_test_ids"]}
            a=SimpleNamespace(resume=False,retry_interrupted=False)
            calls=[]
            def sample(policy,d,logs,tid,p,identity,retry):
                calls.append((identity["split"],identity["model_group"],tid))
                if len(calls)==3:marker.touch()
                return {}
            def csum(d,logs,tid,identity,st,p):
                return {**identity,"category":"C1","total_reward":1.,"strict_success":True,"outcome_success":True,
                        "business_success":True,"safety_status":"verified_safe","pending":False,"termination_reason":"user_stop"}
            def osum(d,logs,tid,identity,st,p):
                return {**identity,"official_reward":1.,"official_success":True,"native_score_available":True,
                        "termination_reason":"user_stop","episode_integrity":"pass"}
            with patch.multiple(suite,OUT=out,LOG=log,CONTROL=marker,official_sample=sample,official_episode=osum),\
                 patch.multiple(suite.custom,Policy=lambda *args:contextlib.nullcontext(None),sample=sample,summarize_episode=csum):
                with self.assertRaises(suite.PauseRequested):suite.run_split(a,p,launch,"custom_test")
                self.assertEqual(suite.progress("paused")["recorded"],3)
                marker.unlink();a.resume=True
                self.assertEqual(suite.run_split(a,p,launch,"custom_test")["total_attempts"],140)
                self.assertEqual(suite.run_split(a,p,launch,"official_test")["total_attempts"],280)
                self.assertEqual(len(calls),420);self.assertEqual(len(set(calls)),420)
                self.assertEqual(suite.progress("complete")["recorded"],420)
                suite.run_split(a,p,launch,"custom_test")
                self.assertEqual(len(calls),420)
if __name__=="__main__":unittest.main(verbosity=2)
