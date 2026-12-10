import pytest
from fastapi.testclient import TestClient

from brain.config import config_with
from brain.runtime import Life
from dashboard.server import create_app, start_dashboard


@pytest.fixture
def client(cfg, tmp_path):
    c = config_with(cfg, **{"run.runs_dir": str(tmp_path), "governor.max_train_updates_per_s": 1000})
    life = Life(c, run_id="dash")
    life.run(40)
    yield TestClient(create_app(life)), life
    life.close()


def test_dashboard_endpoints(client):
    c, life = client
    assert "MIND" in c.get("/").text and "no claim of consciousness" in c.get("/").text
    s = c.get("/api/state").json()
    assert s["run_id"] == "dash" and "hunger" in s["drives"]
    assert c.get("/api/camera.png").content[:4] == b"\x89PNG"
    assert c.get("/api/prediction.png").content[:4] == b"\x89PNG"
    m = c.get("/api/metrics", params={"names": "drives/hunger,brainstem/blend"}).json()
    assert len(m["drives/hunger"]) > 0
    mems = c.get("/api/memories", params={"order": "recent"}).json()
    assert mems and c.get(f"/api/memory/0/{mems[0]['t']}.png").status_code == 200
    assert c.get("/api/table/sleeps").status_code == 200
    assert c.get("/api/table/nope").status_code == 404
    assert c.get("/api/concepts").status_code == 200
    sm = c.get("/api/self").json()
    assert {"temperament", "body_err", "inner", "outward", "curriculum"} <= set(sm)
    assert sm["adapter"] is None and sm["curriculum"]["stage"] == "nursery"
    assert c.get("/api/table/episodes").status_code == 200 and c.get("/api/table/inner_voice").status_code == 200


def test_dashboard_controls(client):
    c, life = client
    assert c.post("/api/control", json={"action": "pause"}).status_code == 200 and life.paused.is_set()
    c.post("/api/control", json={"action": "resume"})
    c.post("/api/control", json={"action": "speed", "value": 4})
    assert life.cfg.run.time_multiplier == 4
    c.post("/api/caregiver", json={"action": "take_over"})
    c.post("/api/caregiver", json={"action": "say", "args": {"tokens": "baba"}})
    life.run(2)
    assert life.envs[0].world.caregiver.human
    assert c.post("/api/caregiver", json={"action": "fly"}).status_code == 400
    c.post("/api/control", json={"action": "kill"})
    assert life.run(10) == "killed"


def test_dashboard_refuses_public_bind(client):
    _, life = client
    with pytest.raises(ValueError):
        start_dashboard(life, host="0.0.0.0")
