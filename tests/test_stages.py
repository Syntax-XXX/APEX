"""Spezifikation Tempo-Lehrplan fuer den Sensor-APEX: Start 30 km/h, +10 nach 3 sauberen Fahrten in Folge
(>= 1500 m, kein Crash, Spur im Schnitt <= 0.5 m, >= 85 % in der Spur). Stufenwechsel nur am Generationsende."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.argv = [sys.argv[0], "--once"]
import selftrain as S


def ep(prog=1600, lat=0.3, crashes=0, n=200):
    rows = np.zeros((n, 8 + S.NF), np.float32)
    rows[:, 8 + 37] = lat / 5
    ev = np.zeros(n, np.float32)
    ev[:crashes] = 1
    return {"prog": prog, "time": 200, "reason": "Zeitlimit", "rows": rows, "ev": ev, "rv": np.zeros(n, np.float32)}


def setup(tmp_path, monkeypatch, st=None):
    monkeypatch.setattr(S, "GAME", tmp_path)
    (tmp_path / "assist.txt").write_text("0.40\n")
    return st if st is not None else {}


def test_quality():
    q = S.ep_quality(ep(lat=0.3))
    assert abs(q["lat"] - 0.3) < 1e-5 and q["lane"] == 1.0 and q["crashes"] == 0 and q["dist"] == 1600
    assert S.ep_quality(ep(lat=1.2))["lane"] == 0.0
    assert S.ep_quality(ep(crashes=2))["crashes"] == 2


def test_pass_rules():
    assert S.stage_pass(S.ep_quality(ep()))
    assert not S.stage_pass(S.ep_quality(ep(prog=1400)))
    assert not S.stage_pass(S.ep_quality(ep(lat=0.6)))
    assert not S.stage_pass(S.ep_quality(ep(crashes=1)))


def test_starts_at_30(tmp_path, monkeypatch):
    st = setup(tmp_path, monkeypatch)
    _, kmh = S.curriculum(st, 500)
    assert kmh == 30 and (tmp_path / "maxkmh.txt").read_text().strip() == "30"


def test_promotion_only_at_generation_end_after_3_in_a_row(tmp_path, monkeypatch):
    st = setup(tmp_path, monkeypatch)
    S.curriculum(st, 500)
    S.stage_track(st, ep()); S.stage_track(st, ep())
    assert S.curriculum(st, 500)[1] == 30
    S.stage_track(st, ep())
    assert st["curr"]["cap"] == 30                       # erst am Generationsende
    assert S.curriculum(st, 500)[1] == 40
    assert st["curr"]["streak"] == 0


def test_failure_resets_streak(tmp_path, monkeypatch):
    st = setup(tmp_path, monkeypatch)
    S.curriculum(st, 500)
    for e in (ep(), ep(), ep(crashes=1), ep(), ep()):
        S.stage_track(st, e)
    assert S.curriculum(st, 500)[1] == 30


def test_demotion_after_six_very_short(tmp_path, monkeypatch):
    st = setup(tmp_path, monkeypatch, {"curr": {"cap": 50}})
    for _ in range(6):
        S.stage_track(st, ep(prog=100, crashes=1))
    assert S.curriculum(st, 100)[1] == 40


def test_max_130(tmp_path, monkeypatch):
    st = setup(tmp_path, monkeypatch, {"curr": {"cap": 130}})
    for _ in range(3):
        S.stage_track(st, ep())
    assert S.curriculum(st, 5000)[1] == 130


def test_lane_offset_costs_from_first_centimetre():
    import dauertrain as D
    assert D.lane_penalty(np.array([0.0, 0.5, 1.0, 2.0])).tolist() == [0.0, 0.075, 0.15, 0.3]
