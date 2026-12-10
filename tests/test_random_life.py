from brain.random_life import run_random


def test_random_agent_end_to_end(cfg, tmp_path):
    log = run_random(cfg, 300, tmp_path / "r")
    n = log.query("SELECT COUNT(*) FROM metrics")[0][0]
    assert n > 0
    names = {r[0] for r in log.query("SELECT DISTINCT name FROM metrics")}
    assert "intero/energy" in names
    row = log.query("SELECT step, world_t, real_t FROM metrics LIMIT 1")[0]
    assert row[1] > 0 and row[2] > 1e9  # both clocks recorded
    log.close()
