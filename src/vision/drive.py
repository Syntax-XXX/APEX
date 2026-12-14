"""APEX Vision Fahrer: Bildschirm -> Schueler-Netz -> Spiel. Zeichnet jedes Bild mit Fahrlehrer-Label auf (DAgger).

Ablauf je Versuch (Versuche startet/beendet das Spiel wie bisher, inkl. Selbstbefreiung):
  - Fahrlehrer-Plan (curriculum.Coach): Tempolimit (Start 30 km/h, +10 nach 3 bestandenen Pruefungen),
    Lehrer-Anteil beta (in 3-s-Abschnitten faehrt mit Wahrscheinlichkeit beta der Fahrlehrer), Pruefungsfahrten (beta 0).
  - Pruefung bestanden bei 1500 m ohne Crash, Spur genau gehalten (Schnitt <= 0.4 m, >= 95 % in der Spur).
Start:  .venv/bin/python -u src/vision/drive.py
"""
import argparse
import collections
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision import net, proto, store  # noqa: E402
from vision.curriculum import Coach  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VD = Path(os.environ.get("APEX_VISION_DIR", ROOT / "vision"))
EPS = VD / "episodes"
MD = VD / "models"
LOGF = Path(os.environ.get("APEX_VISION_LOG", ROOT / "logs" / "vision.log"))
GAME = ("127.0.0.1", int(os.environ.get("APEX_VISION_GAME_PORT", 47801)))
ME = ("127.0.0.1", int(os.environ.get("APEX_VISION_MY_PORT", 47802)))
DEV = os.environ.get("APEX_VISION_DEV") or ("cuda:1" if torch.cuda.device_count() > 1 else ("cuda" if torch.cuda.is_available() else "cpu"))


class FakeGrabber:
    """Testbild statt Spielfenster (fuer den Ende-zu-Ende-Test ohne Spiel)"""
    def __init__(self):
        self.i = 0

    def grab(self, masks=()):
        self.i += 1
        a = np.zeros((net.H, net.W, 3), np.uint8)
        a[:, (self.i * 2) % net.W:, 1] = 200
        return a

    def close(self):
        pass


def find_window_id(pattern):
    """groesstes Fenster, dessen Titel passt (xdotool)"""
    import subprocess
    out = subprocess.run(["xdotool", "search", "--name", pattern], capture_output=True, text=True).stdout.split()
    best, area = None, 0
    for w in out:
        g = subprocess.run(["xdotool", "getwindowgeometry", "--shell", w], capture_output=True, text=True).stdout
        kv = dict(line.split("=", 1) for line in g.splitlines() if "=" in line)
        a = int(kv.get("WIDTH", 0)) * int(kv.get("HEIGHT", 0))
        if a > area:
            best, area = int(w), a
    return best

    def close(self):
        pass
GAME_DIR = Path(os.environ.get("APEX_GAME_DIR", Path.home() / ".local/share/BeamNG/BeamNG.drive/current/apex"))
SEG = 3.0                    # s: so lange faehrt einer am Stueck (Lehrer oder Schueler)
IN_LANE = 0.9                # m: |Abstand zur Spurmitte| darunter = in der Spur
STOP = False


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    LOGF.parent.mkdir(exist_ok=True)
    with open(LOGF, "a") as f:
        f.write(line + "\n")


def load_cfg():
    # crop = (oben, unten, links, rechts) als Anteil des Fensters; hz = Bilder pro SPIEL-Sekunde (auch bei Zeitraffer gleich)
    cfg = {"crop": [0.28, 0.80, 0.08, 0.92], "mid": [256, 128], "hz": 15, "window": "^BeamNG.drive - "}
    p = VD / "config.json"
    if p.exists():
        cfg.update(json.loads(p.read_text()))
    return cfg


class Link:
    """UDP zum Spiel. Empfang in eigenem Thread: immer die neueste Telemetrie + Liste der Versuchsenden."""

    def __init__(self):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(ME)
        self.s.settimeout(0.2)
        self.tele, self.tele_t = None, 0.0
        self.rects = []                      # UI-Fenster im Spiel (werden im Lernbild abgedeckt)
        self.ends = collections.deque()
        self.n_rx = 0
        threading.Thread(target=self._rx, daemon=True).start()

    def _rx(self):
        while not STOP:
            try:
                data, _ = self.s.recvfrom(65536)
            except (socket.timeout, OSError):
                continue
            d = proto.decode(data)
            if not d:
                continue
            self.n_rx += 1
            if d["type"] == "T":
                self.tele, self.tele_t = d, time.time()
            elif d["type"] == "E":
                self.ends.append(d)
            elif d["type"] == "U":
                self.rects = d["rects"]

    def send(self, b):
        try:
            self.s.sendto(b, GAME)
        except OSError:
            pass


class Episode:
    def __init__(self, n, cfg, stamp, has_model=False):
        self.n, self.cfg, self.has_model = n, cfg, has_model
        self.writer = store.EpisodeWriter(EPS, f"{stamp}_n{int(n):05d}", H=net.H, W=net.W)
        self.frames = 0
        self.lat_sum = 0.0
        self.in_lane = 0
        self.stud_frames = 0
        self.agree_st = 0.0
        self.teacher_now = True
        self.seg_end = 0.0
        self.passed_sent = False
        self.last = None

    def summary(self, end):
        f = max(1, self.frames)
        return {"n": int(self.n), "eval": bool(self.cfg["eval"]), "cap": self.cfg["cap"], "beta": self.cfg["beta"],
                "reason": end.get("reason", "?"), "dist": float(end.get("dist", 0)), "time": float(end.get("time", 0)),
                "crashes": int(end.get("crashes", 0)), "lat_mean": self.lat_sum / f, "lane_frac": self.in_lane / f,
                "student_frac": self.stud_frames / f,
                "agree_st": self.agree_st / max(1, self.stud_frames)}


def main():
    global STOP
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-model", action="store_true", help="nur Fahrlehrer fahren lassen (Daten sammeln)")
    ap.add_argument("--fake-screen", action="store_true", help="Testbild statt Bildschirm")
    ap.add_argument("--watch", action="store_true",
                    help="Mitlernen: APEX faehrt mit Sensoren, das Kamera-Netz lernt aus dem, was APEX tut (keine Steuerung)")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *a: globals().__setitem__("STOP", True))
    cfg = load_cfg()
    EPS.mkdir(parents=True, exist_ok=True)
    stp = VD / "state.json"
    coach = Coach(state=json.loads(stp.read_text()) if stp.exists() else None)
    if args.fake_screen:
        wid, grab = 0, FakeGrabber()
    else:
        from vision import xcap
        wid = find_window_id(cfg["window"])
        if not wid:
            log("FEHLER: Spielfenster nicht gefunden")
            return
        grab = xcap.WindowCapture(wid, crop=tuple(cfg["crop"]), mid=tuple(cfg["mid"]), out=(net.W, net.H))
    log(f"VISION-{'MITLERNEN' if args.watch else 'FAHRER'}: Fenster {wid} (GPU-Aufnahme), Ausschnitt {cfg['crop']}, "
        f"{cfg['hz']} Bilder pro Spielsekunde, Geraet {DEV} | {coach.status()}")
    link = Link()
    model, m_mtime, m_step = None, 0.0, 0
    rng = np.random.default_rng()
    ring = collections.deque(maxlen=net.K)
    ep = None
    seq = 0
    dt_sim = 1.0 / cfg["hz"]
    last_clock = None
    ended_n = None
    t_stat, n_loop, t_grab = time.time(), 0, 0.0
    live = collections.deque(maxlen=900)       # |Kamera-Netz-Lenkung - APEX-Lenkung| der letzten ~60 s
    t_live = 0.0

    def try_load():
        nonlocal model, m_mtime, m_step
        p = MD / "student_latest.pt"
        if args.no_model or not p.exists():
            return
        mt = p.stat().st_mtime
        if mt > m_mtime:
            try:
                model, meta = net.load(p, DEV)
                m_mtime, m_step = mt, int(meta.get("step", 0))
                log(f"Schueler-Modell geladen (Schritt {m_step})")
            except Exception as ex:  # halbe Datei o. ae. -> beim naechsten Versuch
                log(f"WARNUNG: Modell nicht ladbar: {ex!r}")

    def finish(end):
        nonlocal ep
        if ep is None:
            return
        s = ep.summary(end)
        ep.writer.close(s)
        msg = None
        if ep.has_model and not args.watch:                # erst ab dem ersten Schueler-Modell zaehlt der Plan
            msg = coach.report({"eval": s["eval"], "dist": s["dist"], "time": s["time"], "crashes": s["crashes"],
                                "reason": s["reason"], "lat_mean": s["lat_mean"], "lane_frac": s["lane_frac"]})
            stp.write_text(json.dumps(coach.to_dict()))
        kind = "MITLERNEN" if args.watch else ("PRUEFUNG" if s["eval"] else "Uebung")
        log(f"{kind} #{s['n']} {s['cap']} km/h Lehrer {s['beta']:.0%}: {s['dist']:.0f} m in {s['time']:.0f} s | {s['reason']} | "
            f"Crashs {s['crashes']} | Spur {s['lat_mean']:.2f} m, {s['lane_frac']:.0%} drin | Schueler {s['student_frac']:.0%}"
            + (f", Lenk-Abw. {s['agree_st']:.3f}" if s['student_frac'] > 0 else "")
            + (" -> BESTANDEN" if s["eval"] and coach.passed(s) else ""))
        if msg:
            log(msg)
        write_status(s)
        ep = None

    def write_status(last=None):
        tr = {}
        try:
            tr = json.loads((VD / "train_status.json").read_text())
        except Exception:
            pass
        n_live = len(live)
        st = {"coach": coach.to_dict(), "status": coach.status(), "last": last, "model_step": m_step, "watch": args.watch,
              "live": {"n": n_live, "same": (sum(1 for x in live if x < 0.1) / n_live) if n_live else 0,
                       "st": (sum(live) / n_live) if n_live else 0},
              "train": {"step": tr.get("step"), "samples": tr.get("samples"), "check": tr.get("check")}, "time": time.time()}
        for p in (VD / "status.json", GAME_DIR / "vision_status.json"):
            try:
                p.with_suffix(".tmp").write_text(json.dumps(st))
                p.with_suffix(".tmp").replace(p)
            except OSError:
                pass

    try_load()
    while not STOP:
        t0 = time.perf_counter()
        while link.ends:
            e = link.ends.popleft()
            ended_n = int(e["n"])
            if ep is not None and int(e["n"]) == int(ep.n):
                finish(e)
        tele = link.tele
        if tele is None or time.time() - link.tele_t > 1.0:
            time.sleep(0.1)
            continue
        n = int(tele["n"])
        if n == ended_n:                                       # Nachzuegler-Paket einer schon beendeten Fahrt
            time.sleep(0.002)
            continue
        if ep is not None and n != ep.n:                       # Versuch gewechselt ohne Ende-Paket
            finish({"reason": "?", "dist": ep.last["prog"] if ep.last else 0, "time": ep.last["clock"] if ep.last else 0,
                    "crashes": ep.last["crash"] if ep.last else 0})
        if ep is None:
            try_load()
            if args.watch:
                c = {"cap": tele["cap"], "beta": 1.0, "eval": False}
            else:
                c = coach.next_episode()
                if model is None:
                    c = {"cap": c["cap"], "beta": 1.0, "eval": False}
            ep = Episode(n, c, time.strftime("%Y%m%d_%H%M%S"), has_model=model is not None)
            write_status(json.loads((VD / "status.json").read_text()).get("last") if (VD / "status.json").exists() else None)
            ring.clear()
            last_clock = None
            if not args.watch:
                link.send(proto.encode_config(c["cap"], c["eval"]))
        ep.last = tele
        clock = float(tele["clock"])
        # fester Takt nach SPIELZEIT: Soll-Zeitpunkte alle 1/hz Spielsekunden (auch bei Zeitraffer gleich viele Bilder
        # pro Spielsekunde); Verspaetung wird nicht nachgeholt (kein Bild-Stau)
        if last_clock is None or clock < last_clock - 1.0:
            last_clock = clock                                 # Start / Uhr zurueckgesetzt
        elif clock < last_clock:
            time.sleep(0.002)
            continue
        last_clock = max(last_clock + dt_sim, clock - dt_sim)
        tg = time.perf_counter()
        img = grab.grab(masks=link.rects)
        t_grab += time.perf_counter() - tg
        if img is None:
            continue
        ring.append(img)
        scal = net.scalars(tele)
        lab = net.label_exec(tele) if args.watch else net.label(tele)
        now = time.time()
        if now >= ep.seg_end:
            ep.teacher_now = model is None or rng.random() < ep.cfg["beta"]
            ep.seg_end = now + SEG
        a = None
        if model is not None and len(ring) == net.K:
            with torch.no_grad():
                x = net.to_input(torch.from_numpy(np.stack(ring)[None]).to(DEV))
                a = net.act(model(x, torch.from_numpy(scal)[None].to(DEV))[0])
        if args.watch:
            teacher = True                                    # APEX (Sensoren) faehrt, Kamera-Netz schaut zu
            if a is not None and tele["v"] > 1.0:
                live.append(abs(a["st"] - float(lab[0])))
                ep.stud_frames += 1
                ep.agree_st += abs(a["st"] - float(lab[0]))
            if now - t_live > 5:
                t_live = now
                write_status(None)
        elif a is None or ep.teacher_now:
            teacher = True
            link.send(proto.encode_action(seq, lab[0], lab[1], lab[2], lab[3], int(np.argmax(lab[4:7])) - 1, lab[7], True))
        else:
            teacher = False
            link.send(proto.encode_action(seq, a["st"], a["th"], a["br"], a["cl"], a["sh"], a["rv"], False))
            ep.stud_frames += 1
            ep.agree_st += abs(a["st"] - float(lab[0]))
        seq += 1
        if tele["v"] > 0.3 or ep.frames > 0:
            ep.writer.add(img, scal, lab, tele["feat"].astype(np.float32), teacher=int(teacher))
            ep.frames += 1
            ep.lat_sum += abs(tele["lat"])
            ep.in_lane += abs(tele["lat"]) < IN_LANE
        if ep.cfg["eval"] and not ep.passed_sent and tele["prog"] >= coach.eval_dist():
            ep.passed_sent = True
            link.send(proto.encode_reset("Pruefung bestanden"))
        n_loop += 1
        if now - t_stat > 60:
            log(f"Takt {n_loop / (now - t_stat):.1f} Bilder/s (echt), Aufnahme {1000 * t_grab / max(1, n_loop):.1f} ms, "
                f"Pakete {link.n_rx}, abgedeckte UI-Fenster {len(link.rects)}")
            t_stat, n_loop, t_grab = now, 0, 0.0
    if ep is not None:
        finish({"reason": "Fahrer beendet", "dist": ep.last["prog"] if ep.last else 0,
                "time": ep.last["clock"] if ep.last else 0, "crashes": ep.last["crash"] if ep.last else 0})
    grab.close()
    log("VISION-FAHRER beendet")


if __name__ == "__main__":
    main()
