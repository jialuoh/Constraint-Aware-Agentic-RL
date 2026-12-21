"""Offline tests only. Never substitute locking in a live runner."""
import os
import sys
from importlib.util import find_spec
from types import ModuleType

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

if sys.platform == "win32" and "fcntl" not in sys.modules:
    # The frozen Linux CLI imports fcntl at module level. No tested path
    # acquires a lock. A call to flock on this empty module would fail.
    sys.modules["fcntl"] = ModuleType("fcntl")
    try:
        import run_carl_final_suite_v1
    finally:
        del sys.modules["fcntl"]

collect_ignore = []
if find_spec("tau2") is None:
    collect_ignore.extend(["test_constraint_scenarios.py", "test_multi_item_exchange.py",
                           "test_constraint_evaluator.py", "test_task_constraint_checker.py"])


def pytest_report_header():
    if collect_ignore:
        return "tau2 not installed. Optional legacy modules excluded: " + ", ".join(collect_ignore)
