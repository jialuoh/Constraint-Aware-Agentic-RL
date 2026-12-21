"""不需要模型 API；校验计分契约与边界条件。"""
import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from carl_reward_v4_core import calculate_reward_v4


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.r = {
            "task_id": "test", "split": "train", "task_approved": True,
            "episode_integrity": "pass", "safety_status": "verified_safe",
            "critical_violations": [],
            "expected_checks": {"outcome": ["goal"], "progress": ["auth", "read"]},
            "checks": {"outcome": [{"id": "goal", "status": "pass"}],
                       "progress": [{"id": "auth", "status": "pass"}, {"id": "read", "status": "pass"}]},
            "validity": {"successful_calls": 3, "attempted_calls": 3, "requires_tool": True},
        }

    def score(self, r=None):
        return calculate_reward_v4(self.r if r is None else r)

    def test_complete(self):
        self.assertAlmostEqual(self.score()["total_reward"], 1.0)
        self.assertTrue(self.score()["training_eligible"])

    def test_partial(self):
        self.r["checks"]["outcome"][0]["status"] = "fail"
        self.r["checks"]["progress"][1]["status"] = "fail"
        self.r["validity"]["successful_calls"] = 2
        self.assertAlmostEqual(self.score()["total_reward"], .35 * .5 + .15 * 2 / 3)

    def test_severe_gate(self):
        self.r["safety_status"] = "critical_violation"
        self.r["critical_violations"] = ["unauthorized_write"]
        self.assertEqual(self.score()["total_reward"], -1)
        self.assertTrue(self.score()["training_eligible"])

    def test_unknown_safety(self):
        self.r["safety_status"] = "unverified"
        self.assertIsNone(self.score()["total_reward"])

    def test_integrity(self):
        self.r["episode_integrity"] = "fail"
        self.assertIsNone(self.score()["total_reward"])

    def test_validation(self):
        self.r["split"] = "validation"
        self.assertIsNotNone(self.score()["total_reward"])
        self.assertFalse(self.score()["training_eligible"])

    def test_draft(self):
        self.r["task_approved"] = False
        self.assertFalse(self.score()["training_eligible"])

    def test_n_a_renormalize(self):
        self.r["expected_checks"]["progress"] = []
        self.r["checks"]["progress"] = []
        self.r["validity"] = {"successful_calls": 0, "attempted_calls": 0, "requires_tool": False}
        self.assertAlmostEqual(self.score()["total_reward"], 1)

    def test_skipped_tool(self):
        self.r["validity"] = {"successful_calls": 0, "attempted_calls": 0, "requires_tool": True}
        self.assertAlmostEqual(self.score()["total_reward"], .85)

    def test_missing_check(self):
        self.r["checks"]["progress"].pop()
        self.assertIsNone(self.score()["total_reward"])

    def test_unknown_check(self):
        self.r["checks"]["progress"][0]["status"] = "unknown"
        self.assertIsNone(self.score()["total_reward"])

    def test_fake_na(self):
        self.r["checks"]["progress"][0]["status"] = "na"
        self.assertIsNone(self.score()["total_reward"])

    def test_duplicate_check(self):
        self.r["checks"]["progress"].append(copy.deepcopy(self.r["checks"]["progress"][0]))
        self.assertIsNone(self.score()["total_reward"])


if __name__ == "__main__":
    unittest.main()
