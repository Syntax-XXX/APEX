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
    def __init__(self, attempt_s=4.0):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("127.0.0.1", GP))
        self.s.settimeout(0.01)
        self.rx = []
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
                    d = proto.decode(data)
                    if d:
                        self.rx.append(d)
                        if d["type"] == "C":
                            self.cap = d["cap"]
                        if d["type"] == "A":
                            self.teacher = d["teacher"]
            except socket.timeout:
                pass
            clock = time.time() - t0
            if clock > self.attempt_s:
                self.s.sendto(proto.encode_end(n, "Zeitlimit", 8 * clock, clock, 0), ("127.0.0.1", MP))
                n, t0 = n + 1, time.time()
                continue
            t = dict(n=n, clock=clock, v=8.0, rpm=3000, maxrpm=8000, gear=2, cap=self.cap, cmd=0,
                     t_st=0.2 * math.sin(clock), t_th=0.4, t_br=0.0, t_cl=0.0, t_sh=0, t_rv=0,
                     x_st=0, x_th=0.4, x_br=0, x_cl=0, x_sh=0, x_rv=0,
                     lat=0.1, head=0.0, prog=8 * clock, crash=0, off=0, teacher=self.teacher)
            self.s.sendto(proto.encode_tele(t, np.zeros(100, np.float32)), ("127.0.0.1", MP))
            time.sleep(1 / 30)

    def close(self):
        self.stop = True
        self.t.join(2)
        self.s.close()


def env(tmp):
    e = dict(os.environ, APEX_VISION_DIR=str(tmp), APEX_VISION_LOG=str(tmp / "vision.log"), APEX_GAME_DIR=str(tmp), APEX_VISION_GAME_PORT=str(GP),
             APEX_VISION_MY_PORT=str(MP), APEX_VISION_DEV="cpu", APEX_VISION_MIN="50", APEX_VISION_SAVE="3",
             APEX_VISION_BATCH="16")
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
        assert np.allclose(m["label"][:, 1], 0.4) and np.allclose(m["label"][:, 0], 0.0)   # = was APEX tat (x_*)
        n = int(json.loads((eps[1] / "summary.json").read_text())["n"])        # eps[0] begann vor dem Fahrer-Start
        assert 65 <= n <= 80, n                                                # ~15 Bilder pro Spielsekunde (5 s)
    finally:
        game.close()


@pytest.mark.slow
def test_end_to_end(tmp_path):
    game = FakeGame()
    try:
        # 1) ohne Modell: Fahrlehrer faehrt, alles wird aufgezeichnet
        out = run_for(["src/vision/drive.py", "--fake-screen"], tmp_path, 10)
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
        out = run_for(["src/vision/drive.py", "--fake-screen"], tmp_path, 10)
        assert "Traceback" not in out, out
        assert "Schueler-Modell geladen" in out, out
        acts = [d for d in game.rx if d["type"] == "A"]
        assert sum(1 for a in acts if a["teacher"] == 0) > 30
        st = json.loads((tmp_path / "status.json").read_text())
        assert st["last"]["student_frac"] > 0.5
    finally:
        game.close()
