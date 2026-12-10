import yaml

from brain.config import config_with
from brain.runtime import Life
from evals.benchmarks import run_suite


def test_benchmark_suite_runs_on_a_short_life(cfg, tmp_path):
    c = config_with(cfg, **{"run.runs_dir": str(tmp_path), "governor.max_train_updates_per_s": 1000})
    life = Life(c, run_id="b")
    life.run(80)
    life.close()
    thr = yaml.safe_load(open("configs/benchmarks.yaml"))
    thr["foraging"]["steps"] = 20
    thr["memory_use"].update(steps=10, delay=3)
    thr["social_following"]["steps"] = 3
    res = run_suite(c, tmp_path / "b", thr, [0])
    names = {r["name"] for r in res}
    assert {"reflex_integration", "stability", "foraging", "object_permanence", "causal_prediction",
            "habituation", "memory_use", "social_following", "language_grounding"} <= names
    for r in res:
        assert "score" in r and "passed" in r, r["name"]
    stab = next(r for r in res if r["name"] == "stability")
    assert stab["drives_in_range"]
