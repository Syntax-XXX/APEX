"""Ende-zu-Ende ohne Spiel: simuliertes Spiel (gleiches UDP-Protokoll wie apex.lua) <-> drive.py (Testbild),
dann train.py kurz, dann drive.py mit Schueler-Modell. Dauert ~45 s."""
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vision import proto  # noqa: E402

PY = str(ROOT / ".venv" / "bin" / "python")
GP, MP = 48801, 48802


class FakeGame:
    def __init__(self, attempt_s=4.0, speed=8.0, crash_when_student=False, human=False):
        self.human = human
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("127.0.0.1", GP))
        self.s.settimeout(0.01)
        self.rx = []
        self.raw = []
        self.speed = speed
        self.crash_when_student = crash_when_student
        self.crash = 0
        self.reset = None
        self.cap = 0.0
        self.teacher = 0
        self.stop = False
        self.attempt_s = attempt_s
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        n, t0 = 1, time.time()
        while not self.stop:
            try:
                while True:
                    data, _ = self.s.recvfrom(65536)
                    self.raw.append(data)
                    d = proto.decode(data)
                    if d and d["type"] == "R":
                        self.reset = d["reason"]
                    if d:
                        self.rx.append(d)
                        if d["type"] == "C":
                            self.cap = d["cap"]
                        if d["type"] == "A":
                            self.teacher = d["teacher"]
                            if self.crash_when_student and not d["teacher"]:
                                self.crash = 1
            except socket.timeout:
                pass
            clock = time.time() - t0
            if clock > self.attempt_s or self.reset:
                self.s.sendto(proto.encode_end(n, self.reset or "Zeitlimit", self.speed * clock, clock, self.crash),
                              ("127.0.0.1", MP))
                n, t0, self.reset, self.crash = n + 1, time.time(), None, 0
                continue
            t = dict(n=100000 + n if self.human else n, clock=clock, v=8.0, rpm=3000, maxrpm=8000, gear=2, cap=self.cap, cmd=0,
                     t_st=0.2 * math.sin(clock), t_th=0.4, t_br=0.0, t_cl=0.0, t_sh=0, t_rv=0,
                     x_st=0, x_th=0.4, x_br=0, x_cl=0, x_sh=0, x_rv=0,
                     lat=0.1, head=0.0, prog=self.speed * clock, crash=self.crash, off=0, teacher=2 if self.human else self.teacher)
            self.s.sendto(proto.encode_tele(t, np.zeros(100, np.float32)), ("127.0.0.1", MP))
            if self.human:
                self.s.sendto(proto.encode_cam((0, 0, 256, 128)), ("127.0.0.1", MP))
            time.sleep(1 / 30)

    def close(self):
        self.stop = True
        self.t.join(2)
        self.s.close()


def env(tmp):
    e = dict(os.environ, APEX_VISION_DIR=str(tmp), APEX_VISION_LOG=str(tmp / "vision.log"), APEX_GAME_DIR=str(tmp), APEX_VISION_GAME_PORT=str(GP),
             APEX_VISION_MY_PORT=str(MP), APEX_VISION_DEV="cpu", APEX_VISION_MIN="50", APEX_VISION_SAVE="3",
             APEX_VISION_BATCH="16", APEX_VISION_EXAM_EVERY="4", APEX_VISION_EXAM_MIN_STEPS="0",
             APEX_VISION_EXAM_MIN_FRAMES="0")
    return e


def run_for(args, tmp, secs):
    p = subprocess.Popen([PY, "-u"] + args, cwd=ROOT, env=env(tmp), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(secs)
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=30)
    return out


@pytest.mark.slow
def test_watch_mode_learns_from_apex_without_steering(tmp_path):
    game = FakeGame(attempt_s=5.0)
    try:
        out = run_for(["src/vision/drive.py", "--fake-screen", "--watch"], tmp_path, 12)
        assert "Traceback" not in out, out
        assert not [d for d in game.rx if d["type"] in ("A", "C", "R")]       # steuert NICHT
        eps = sorted(p for p in (tmp_path / "episodes").iterdir() if (p / "meta.npz").exists())
        assert len(eps) >= 2
        m = np.load(eps[0] / "meta.npz")
        # Label = Fahrlehrer (t_*): Gas 0.4, Lenkung 0.2*sin(Zeit) - nicht die ausgefuehrte Aktion (x_st = 0)
        assert np.allclose(m["label"][:, 1], 0.4) and np.abs(m["label"][:, 0]).max() > 0.05
        n = int(json.loads((eps[1] / "summary.json").read_text())["n"])        # eps[0] begann vor dem Fahrer-Start
        assert 65 <= n <= 80, n                                                # ~15 Bilder pro Spielsekunde (5 s)
    finally:
        game.close()


@pytest.mark.slow
def test_human_drives_camera_learns_his_inputs(tmp_path):
    """Elias faehrt (teacher=2, Abschnitte n=100000+k): nichts ans Spiel senden, Bilder mit SEINEN Eingaben aufzeichnen."""
    game = FakeGame(attempt_s=4.0, human=True)
    try:
        out = run_for(["src/vision/drive.py", "--fake-screen"], tmp_path, 12)
        assert "Traceback" not in out, out
        assert not [d for d in game.rx if d["type"] in ("A", "C", "R", "M")], game.rx[:5]   # greift NIE ein
        assert not [b for b in game.raw if b.startswith(b"M|")]
        eps = sorted(p for p in (tmp_path / "episodes").iterdir() if (p / "summary.json").exists())
        assert len(eps) >= 2
        ss = [json.loads((p / "summary.json").read_text()) for p in eps]
        assert all(s["src"] == "mensch" for s in ss), ss
        m = np.load(eps[0] / "meta.npz")
        assert np.allclose(m["label"][:, 1], 0.4) and np.abs(m["label"][:, 0]).max() > 0.05
        assert "ELIAS FAEHRT" in (tmp_path / "vision.log").read_text()
    finally:
        game.close()


@pytest.mark.slow
def test_rotation_switches_from_vision_to_apex(tmp_path):
    """Wechsel-Modus: nach rotate s schaltet drive.py vom Kamera-Netz (drive) auf APEX (watch) um."""
    (tmp_path / "exam.json").write_text(json.dumps({"phase": "drive", "rotate": 5, "switch_at": time.time() + 5}))
    game = FakeGame(attempt_s=30.0)
    try:
        out = run_for(["src/vision/drive.py", "--fake-screen"], tmp_path, 10)
        assert "Traceback" not in out, out
        resets = [d["reason"] for d in game.rx if d["type"] == "R"]
        assert "Wechsel" in resets, resets
        assert b"M|zuschauen" in game.raw and b"M|fahren" in game.raw
        st = json.loads((tmp_path / "exam.json").read_text())
        assert st["phase"] == "watch" and st["rotate"] == 5
        assert "WECHSEL: APEX" in (tmp_path / "vision.log").read_text()
    finally:
        game.close()


@pytest.mark.slow
def test_long_watch_run_is_saved_in_sections(tmp_path):
    """lange APEX-Fahrt: alle ROLL Bilder ein fertiger Abschnitt (Trainer wartet nicht bis zum Fahrtende)."""
    game = FakeGame(attempt_s=60.0)
    try:
        e = env(tmp_path)
        e["APEX_VISION_ROLL"] = "40"
        p = subprocess.Popen([PY, "-u", "src/vision/drive.py", "--fake-screen", "--watch"], cwd=ROOT, env=e,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(10)
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=30)
        assert "Traceback" not in out, out
        ss = [json.loads((d / "summary.json").read_text()) for d in sorted((tmp_path / "episodes").iterdir())
              if (d / "summary.json").exists()]
        sec = [s for s in ss if s["reason"] == "Abschnitt"]
        assert len(sec) >= 2 and len({s["n"] for s in sec}) == 1, ss          # gleiche Fahrt, mehrere Abschnitte
    finally:
        game.close()


@pytest.mark.slow
def test_end_to_end(tmp_path):
    game = FakeGame()
    try:
        # 1) ohne Modell: Fahrlehrer faehrt, alles wird aufgezeichnet
        out = run_for(["src/vision/drive.py", "--fake-screen", "--drive"], tmp_path, 10)
        assert "Traceback" not in out, out
        cs = [d for d in game.rx if d["type"] == "C"]
        acts = [d for d in game.rx if d["type"] == "A"]
        assert len(cs) >= 2 and cs[0]["cap"] == 30.0
        assert len(acts) > 50 and all(a["teacher"] == 1 for a in acts)
        eps = sorted(p for p in (tmp_path / "episodes").iterdir() if (p / "meta.npz").exists())
        assert len(eps) >= 2
        ss = [json.loads((p / "summary.json").read_text()) for p in eps]
        assert any(s["reason"] == "Zeitlimit" and s["n"] > 30 and s["lane_frac"] == 1.0 for s in ss), ss
        # 2) Trainer lernt daraus und speichert ein Modell
        out = run_for(["src/vision/train.py"], tmp_path, 14)
        assert "Traceback" not in out, out
        assert "Schritt" in out and "beendet" in out, out
        assert (tmp_path / "models" / "student_latest.pt").exists()
        # 3) mit Modell + Lehrer-Anteil 0: der Schueler faehrt selbst
        (tmp_path / "state.json").write_text(json.dumps({"cap": 30, "beta": 0.0}))
        game.rx.clear()
        out = run_for(["src/vision/drive.py", "--fake-screen", "--drive"], tmp_path, 10)
        assert "Traceback" not in out, out
        assert "Schueler-Modell geladen" in out, out
        acts = [d for d in game.rx if d["type"] == "A"]
        assert sum(1 for a in acts if a["teacher"] == 0) > 30
        st = json.loads((tmp_path / "status.json").read_text())
        assert st["last"]["student_frac"] > 0.5
    finally:
        game.close()

def _model(tmp):
    import torch
    from vision import net
    (tmp / "models").mkdir(parents=True, exist_ok=True)
    net.save(net.Student(), tmp / "models" / "student_latest.pt", {"step": 5000})


@pytest.mark.slow
def test_exam_loop_pass_switches_to_vision_driving(tmp_path):
    _model(tmp_path)
    game = FakeGame(attempt_s=60, speed=300.0)           # 1500 m nach 5 s
    try:
        out = run_for(["src/vision/drive.py", "--fake-screen"], tmp_path, 24)
        assert "Traceback" not in out, out
        assert b"M|zuschauen" in game.raw and b"M|fahren" in game.raw
        assert "PRUEFUNG startet" in out and "PRUEFUNG BESTANDEN (2/2)" in out, out
        ex = json.loads((tmp_path / "exam.json").read_text())
        assert ex["phase"] == "drive" and ex["history"][-1]["passed"] is True
        acts = [d for d in game.rx if d["type"] == "A"]
        assert any(a["teacher"] == 0 for a in acts)                       # Kamera-Netz ist gefahren
        cfgs = [d for d in game.rx if d["type"] == "C"]
        assert any(c["eval"] == 1 for c in cfgs)
        assert any(p.startswith(b"N|") for p in game.raw) and any(p.startswith(b"W|") for p in game.raw)
        srcs = [json.loads((p / "summary.json").read_text())["src"] for p in (tmp_path / "episodes").iterdir()
                if (p / "summary.json").exists()]
        assert "exam" in srcs and "watch" in srcs                         # Pruefungsfahrten = eigene Fehler -> Lernstoff
    finally:
        game.close()


@pytest.mark.slow
def test_exam_loop_fail_goes_back_to_watching(tmp_path):
    _model(tmp_path)
    game = FakeGame(attempt_s=60, speed=8.0, crash_when_student=True)
    try:
        out = run_for(["src/vision/drive.py", "--fake-screen"], tmp_path, 16)
        assert "Traceback" not in out, out
        assert "PRUEFUNG startet" in out and "nicht bestanden" in out, out
        ex = json.loads((tmp_path / "exam.json").read_text())
        assert ex["history"][0]["passed"] is False
        assert game.raw.count(b"M|zuschauen") >= 2                        # zurueck zum Mitlernen
    finally:
        game.close()
