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
from vision import brain, net, proto, store  # noqa: E402
from vision.curriculum import Coach  # noqa: E402
from vision.exam import ExamLoop  # noqa: E402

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

    def set_rect(self, rect):
        pass


def verdict_text(s):
    """Fahrlehrer-Urteil einer Pruefungsfahrt mit Grund (gleiche Regeln wie Coach.passed)."""
    why = []
    if s["dist"] < 1500:
        why.append(f"nur {s['dist']:.0f} m")
    if s["crashes"] > 0:
        why.append(f"{s['crashes']} Crashs")
    if s["lat_mean"] > 0.4:
        why.append(f"Spur {s['lat_mean']:.2f} m > 0.4")
    if s["lane_frac"] < 0.95:
        why.append(f"{s['lane_frac']:.0%} drin < 95%")
    return "-> BESTANDEN" if not why else "-> nicht bestanden (" + ", ".join(why) + ")"


def overlaps(a, b):
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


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
ROLL = int(os.environ.get("APEX_VISION_ROLL", 1800))   # Bilder: lange Mitlern-Fahrten alle ~2 min abschliessen (Trainer bekommt laufend Daten)
MIN_STEPS = int(os.environ.get("APEX_VISION_EXAM_MIN_STEPS", 3000))     # erst pruefen, wenn das Netz genug gelernt hat
MIN_FRAMES = int(os.environ.get("APEX_VISION_EXAM_MIN_FRAMES", 30000))
ROT_MIN_FRAMES = int(os.environ.get("APEX_VISION_ROT_MIN_FRAMES", 8000))   # Wechsel-Modus: ab ~15 min Lernbilder fahren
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
    cfg = {"crop": [0.28, 0.80, 0.08, 0.92], "mid": [net.W, net.H], "hz": 15, "window": "^BeamNG.drive - "}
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
        self.cam, self.cam_t = None, 0.0     # wo das Bild der APEX-Kamera (ohne UI) im Spielfenster liegt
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
            elif d["type"] == "K":
                self.cam, self.cam_t = d["rect"], time.time()

    def send(self, b):
        try:
            self.s.sendto(b, GAME)
        except OSError:
            pass


class Episode:
    def __init__(self, n, cfg, stamp, has_model=False, record=True):
        self.n, self.cfg, self.has_model = n, cfg, has_model
        # Pruefungsfahrten werden nicht aufgezeichnet (anderes Label: dort gibt es kein "was APEX tat")
        self.writer = store.EpisodeWriter(EPS, f"{stamp}_n{int(n):05d}", H=net.H, W=net.W) if record else None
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
                "src": self.cfg.get("phase", "watch"),
                "reason": end.get("reason", "?"), "dist": float(end.get("dist", 0)), "time": float(end.get("time", 0)),
                "crashes": int(end.get("crashes", 0)), "lat_mean": self.lat_sum / f, "lane_frac": self.in_lane / f,
                "student_frac": self.stud_frames / f,
                "agree_st": self.agree_st / max(1, self.stud_frames)}


def main():
    global STOP
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-model", action="store_true", help="nur Fahrlehrer fahren lassen (Daten sammeln)")
    ap.add_argument("--fake-screen", action="store_true", help="Testbild statt Bildschirm")
    ap.add_argument("--watch", action="store_true", help="nur Mitlernen (keine Pruefungen)")
    ap.add_argument("--drive", action="store_true", help="Kamera-Netz faehrt (Fahrlehrer-Plan), ohne Pruefungs-Loop")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *a: globals().__setitem__("STOP", True))
    cfg = load_cfg()
    EPS.mkdir(parents=True, exist_ok=True)
    stp, exp = VD / "state.json", VD / "exam.json"
    coach = Coach(state=json.loads(stp.read_text()) if stp.exists() else None)
    exam = ExamLoop(state=json.loads(exp.read_text()) if exp.exists() else None, now=time.time())
    if args.watch:
        exam.phase = "watch"
    if args.drive:
        exam.phase = "drive"
    wid, grab = 0, None

    def open_grab():
        """Spielfenster (neu) suchen und Aufnahme daran haengen - nach einem Spiel-Neustart hat es eine neue ID."""
        nonlocal wid, grab
        from vision import xcap
        w = find_window_id(cfg["window"])
        if not w:
            return False
        if grab is not None:
            try:
                grab.close()
            except Exception:
                pass
        wid, grab = w, xcap.WindowCapture(w, crop=tuple(cfg["crop"]), mid=tuple(cfg["mid"]), out=(net.W, net.H))
        return True

    if args.fake_screen:
        grab = FakeGrabber()
    else:
        waited = False
        while not STOP and not open_grab():
            if not waited:
                log("VISION: warte auf das Spielfenster ...")
                waited = True
            time.sleep(5)
        if STOP:
            return
    log(f"VISION: Fenster {wid} (GPU-Aufnahme), Ausschnitt {cfg['crop']}, {cfg['hz']} Bilder pro Spielsekunde, "
        f"Geraet {DEV} | Phase {exam.phase} | {exam.status(time.time())}")
    link = Link()
    model, m_mtime, m_step = None, 0.0, 0
    tap = None
    rng = np.random.default_rng()
    ring = collections.deque(maxlen=net.K)
    ep = None
    seq = 0
    dt_sim = 1.0 / cfg["hz"]
    last_clock = None
    ended_n = None
    t_stat, n_loop, t_grab = time.time(), 0, 0.0
    t_win = time.time()
    live = collections.deque(maxlen=900)       # |Kamera-Netz-Lenkung - APEX-Lenkung| der letzten ~60 s
    t_live = t_w = t_n = 0.0
    train_samples = 0

    def save_exam():
        if not (args.watch or args.drive):              # erzwungene Modi (Tests) aendern den Pruefungsstand nicht
            exp.write_text(json.dumps(exam.to_dict()))

    def try_load():
        nonlocal model, m_mtime, m_step, tap
        p = MD / "student_latest.pt"
        if args.no_model or not p.exists():
            return
        mt = p.stat().st_mtime
        if mt > m_mtime:
            try:
                model, meta = net.load(p, DEV)
                m_mtime, m_step = mt, int(meta.get("step", 0))
                if tap:
                    tap.close()
                tap = brain.BrainTap(model)
                link.send(tap.weights_packet())
                log(f"Schueler-Modell geladen (Schritt {m_step})")
            except Exception as ex:  # halbe Datei o. ae. -> beim naechsten Versuch
                log(f"WARNUNG: Modell nicht ladbar: {ex!r}")

    def need_frames():
        return ROT_MIN_FRAMES if exam.rotate > 0 else MIN_FRAMES

    def model_ready():
        return model is not None and m_step >= MIN_STEPS and train_samples >= need_frames()

    def wait_text():
        if model_ready():
            return None
        return (f"{train_samples // 1000}k/{need_frames() // 1000}k Bilder, {m_step}/{MIN_STEPS} Lernschritte"
                if model is not None else "noch kein Modell")

    def finish(end):
        nonlocal ep, coach
        if ep is None:
            return
        s = ep.summary(end)
        ph = ep.cfg["phase"]
        if ep.writer:
            ep.writer.close(s)
        msg = None
        if ph == "drive" and ep.has_model and not str(s["reason"]).startswith("Wechsel"):   # Abbruch durch Wechsel: nicht werten
            msg = coach.report({"eval": s["eval"], "dist": s["dist"], "time": s["time"], "crashes": s["crashes"],
                                "reason": s["reason"], "lat_mean": s["lat_mean"], "lane_frac": s["lane_frac"]})
            stp.write_text(json.dumps(coach.to_dict()))
        if ph == "exam":
            res = exam.report(s, time.time())
            ok = exam.runs[-1]["passed"] if exam.runs else (exam.history and exam.history[-1]["runs"][-1]["passed"])
            log(f"PRUEFUNGSFAHRT #{s['n']} {s['cap']:.0f} km/h: {s['dist']:.0f} m in {s['time']:.0f} s | {s['reason']} | "
                f"Crashs {s['crashes']} | Spur {s['lat_mean']:.2f} m, {s['lane_frac']:.0%} drin -> "
                f"{'BESTANDEN' if ok else 'nicht bestanden'}")
            if res == "watch":
                link.send(b"M|zuschauen")
                log(f"PRUEFUNG nicht bestanden -> weiter Mitlernen, {exam.status(time.time())}")
            elif res == "drive":
                coach = Coach(state={"cap": ep.cfg["cap"], "beta": 0.3})
                stp.write_text(json.dumps(coach.to_dict()))
                log("PRUEFUNG BESTANDEN (2/2) -> ab jetzt faehrt das Kamera-Netz selbst und lernt weiter")
            save_exam()
        else:
            kind = {"watch": "MITLERNEN", "mensch": "ELIAS FAEHRT", "drive": "PRUEFUNG" if s["eval"] else "Uebung"}[ph]
            verdict = ""
            if ph == "drive" and s["eval"] and not str(s["reason"]).startswith("Wechsel"):
                verdict = " | " + verdict_text(s)
            log(f"{kind} #{s['n']} {s['cap']:.0f} km/h Lehrer {s['beta']:.0%}: {s['dist']:.0f} m in {s['time']:.0f} s | "
                f"{s['reason']} | Crashs {s['crashes']} | Spur {s['lat_mean']:.2f} m, {s['lane_frac']:.0%} drin"
                + (f" | Kamera-Netz Lenk-Abw. {s['agree_st']:.3f}" if s["student_frac"] > 0 else "") + verdict)
        if msg:
            log(msg)
        write_status(s)
        ep = None

    def write_status(last=None):
        nonlocal train_samples
        tr = {}
        try:
            tr = json.loads((VD / "train_status.json").read_text())
            train_samples = int(tr.get("samples") or 0)
        except Exception:
            pass
        n_live = len(live)
        st = {"coach": coach.to_dict(), "status": coach.status(), "last": last, "model_step": m_step,
              "phase": exam.phase, "watch": exam.phase == "watch", "exam": exam.status(time.time(), wait_text()),
              "exam_state": exam.to_dict(),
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
    write_status(None)
    while not STOP:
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
        now = time.time()
        human = float(tele.get("teacher", 0)) > 1.5             # Elias faehrt selbst (APEX-Schattenmodus)
        if ep is not None and n != ep.n:                       # Versuch gewechselt ohne Ende-Paket
            finish({"reason": "Abschnitt" if ep.cfg["phase"] == "mensch" else "?", "dist": ep.last["prog"] if ep.last else 0, "time": ep.last["clock"] if ep.last else 0,
                    "crashes": ep.last["crash"] if ep.last else 0})
        # Pruefung faellig? (laufende Mitlern-Fahrt wird dafuer beendet)
        res = None
        exam_running = ep is not None and ep.cfg.get("eval") and ep.cfg.get("phase") == "drive"
        if ep is not None and not human and not exam_running:   # nie, waehrend Elias faehrt / waehrend einer Pruefung
            res = exam.tick(now, model_ready())     # Kamera-Netz faehrt erst ab 3000 Lernschritten + 30k Bildern
        if res == "switch":
            save_exam()
            if exam.phase == "drive":
                log(f"WECHSEL: das Kamera-Netz faehrt jetzt {exam.rotate / 60:.0f} min und lernt weiter ({coach.status()})")
                link.send(b"M|fahren")
            else:
                log(f"WECHSEL: APEX (Sensoren) faehrt jetzt {exam.rotate / 60:.0f} min und trainiert, das Kamera-Netz lernt mit")
                link.send(b"M|zuschauen")
            link.send(proto.encode_reset("Wechsel"))
            time.sleep(0.05)
            continue
        if res == "exam":
            save_exam()
            log(f"PRUEFUNG startet: das Kamera-Netz faehrt jetzt {2} Fahrten allein (Schritt {m_step}, {train_samples} Bilder gelernt)")
            link.send(b"M|fahren")
            link.send(proto.encode_reset("Pruefung Start"))
            time.sleep(0.05)
            continue
        if ep is None:
            try_load()
            ph = "mensch" if human else exam.phase
            if ph == "mensch":
                c = {"cap": tele["cap"], "beta": 1.0, "eval": False}      # nichts ans Spiel senden: er faehrt
            elif ph == "watch":
                c = {"cap": tele["cap"], "beta": 1.0, "eval": False}
                link.send(b"M|zuschauen")
            elif ph == "exam":
                c = {"cap": tele["cap"] if tele["cap"] > 0 else 30, "beta": 0.0, "eval": True}
                link.send(b"M|fahren")
            else:
                c = coach.next_episode()
                if model is None:
                    c = {"cap": c["cap"], "beta": 1.0, "eval": False}
                link.send(b"M|fahren")
            c["phase"] = ph
            ep = Episode(n, c, time.strftime("%Y%m%d_%H%M%S"), has_model=model is not None, record=True)
            ring.clear()
            last_clock = None
            if ph not in ("watch", "mensch"):
                link.send(proto.encode_config(c["cap"], c["eval"]))
            write_status(json.loads((VD / "status.json").read_text()).get("last") if (VD / "status.json").exists() else None)
        clock = float(tele["clock"])
        if ep.frames > 0 and last_clock is not None and clock < last_clock - 1.0:   # APEX neu geladen (gleiche Nr.)
            finish({"reason": "Neustart", "dist": ep.last["prog"] if ep.last else 0,
                    "time": last_clock, "crashes": ep.last["crash"] if ep.last else 0})
            continue
        ep.last = tele
        # fester Takt nach SPIELZEIT: Soll-Zeitpunkte alle 1/hz Spielsekunden (auch bei Zeitraffer gleich viele Bilder
        # pro Spielsekunde); Verspaetung wird nicht nachgeholt (kein Bild-Stau)
        if last_clock is None or clock < last_clock - 1.0:
            last_clock = clock                                 # Start / Uhr zurueckgesetzt
        elif clock < last_clock:
            time.sleep(0.002)
            continue
        last_clock = max(last_clock + dt_sim, clock - dt_sim)
        if not args.fake_screen and now - t_win > 10:           # Spiel neu gestartet? -> neues Fenster
            t_win = now
            w = find_window_id(cfg["window"])
            if not w:
                time.sleep(1)
                continue
            if w != wid and open_grab():
                log(f"VISION: neues Spielfenster {wid} verbunden")
        if not args.fake_screen:
            if link.cam is None or now - link.cam_t > 2.0:      # ohne APEX-Kamera-Fenster kein Lernbild (sonst UI im Bild)
                time.sleep(0.05)
                continue
            grab.set_rect(link.cam)
        tg = time.perf_counter()
        try:
            # APEX-Kamera liegt in der Vordergrund-Ebene (nichts kann sie verdecken) -> dort nichts abdecken
            img = grab.grab(masks=[] if link.cam else link.rects)
        except Exception as ex:                                 # Fenster weg (Spiel-Absturz) -> neu suchen statt Absturz
            log(f"WARNUNG: Aufnahme-Fehler {type(ex).__name__} -> suche das Spielfenster neu")
            time.sleep(2)
            if open_grab():
                log(f"VISION: Spielfenster {wid} verbunden")
            continue
        t_grab += time.perf_counter() - tg
        if img is None:
            continue
        ring.append(img)
        ph = ep.cfg["phase"]
        scal = net.scalars(tele)
        # Label = Fahrlehrer (Spurmitte + Tempo, ohne Erkundungs-Rauschen, ohne schon eingerechnete Bremsregeln) - in allen
        # Phasen gleich; beim Zuschauen sind die Situationen die von APEX, in Pruefungen die eigenen Fehler (DAgger)
        lab = net.label(tele)
        if now >= ep.seg_end:
            ep.teacher_now = model is None or rng.random() < ep.cfg["beta"]
            ep.seg_end = now + SEG
        a = None
        if model is not None and len(ring) == net.K:
            with torch.no_grad():
                x = net.to_input(torch.from_numpy(np.stack(ring)[None]).to(DEV))
                a = net.act(model(x, torch.from_numpy(scal)[None].to(DEV))[0])
            if tap is not None and now - t_n > 0.2:              # Gehirn-Anzeige im Spiel (5x pro Sekunde)
                t_n = now
                pk = tap.acts_packet(a, img)
                if pk:
                    link.send(pk)
            if tap is not None and now - t_w > 10:
                t_w = now
                link.send(tap.weights_packet())
        if ph in ("watch", "mensch"):
            teacher = True                                    # APEX (Sensoren) bzw. Elias faehrt, Kamera-Netz schaut zu
            if a is not None and tele["v"] > 1.0:
                live.append(abs(a["st"] - float(lab[0])))
                ep.stud_frames += 1
                ep.agree_st += abs(a["st"] - float(lab[0]))
        elif ph == "drive" and (a is None or ep.teacher_now):
            teacher = True
            link.send(proto.encode_action(seq, lab[0], lab[1], lab[2], lab[3], int(np.argmax(lab[4:7])) - 1, lab[7], True))
        elif a is not None:                                   # Pruefung (immer) oder Schueler-Abschnitt
            teacher = False
            link.send(proto.encode_action(seq, a["st"], a["th"], a["br"], a["cl"], a["sh"], a["rv"], False))
            ep.stud_frames += 1
            ep.agree_st += abs(a["st"] - float(lab[0]))
        else:
            teacher = True
        seq += 1
        if tele["v"] > 0.3 or ep.frames > 0:
            if ep.writer:
                ep.writer.add(img, scal, lab, tele["feat"].astype(np.float32), teacher=int(teacher))
            ep.frames += 1
            ep.lat_sum += abs(tele["lat"])
            ep.in_lane += abs(tele["lat"]) < IN_LANE
        if ph in ("watch", "mensch") and ep.frames >= ROLL:   # Abschnitt fertig -> speichern, gleiche Fahrt geht weiter
            finish({"reason": "Abschnitt", "dist": tele["prog"], "time": clock, "crashes": tele["crash"]})
            continue
        if not ep.passed_sent:
            why = None
            if ph == "exam":
                why = exam.abort(tele)
            elif ep.cfg["eval"] and tele["prog"] >= coach.eval_dist():
                why = "Pruefung 1500 m geschafft"     # bestanden erst, wenn auch Crashs/Spur passen (Fahrlehrer-Urteil)
            if why:
                ep.passed_sent = True
                link.send(proto.encode_reset(why))
        if now - t_live > 5:
            t_live = now
            write_status(None)
        n_loop += 1
        if now - t_stat > 60:
            log(f"Takt {n_loop / (now - t_stat):.1f} Bilder/s (echt), Aufnahme {1000 * t_grab / max(1, n_loop):.1f} ms, "
                f"Pakete {link.n_rx}, abgedeckte UI-Fenster {len(link.rects)} | {exam.status(now, wait_text())}")
            t_stat, n_loop, t_grab = now, 0, 0.0
    if ep is not None:
        finish({"reason": "Fahrer beendet", "dist": ep.last["prog"] if ep.last else 0,
                "time": ep.last["clock"] if ep.last else 0, "crashes": ep.last["crash"] if ep.last else 0})
    save_exam()
    grab.close()
    log("VISION-FAHRER beendet")


if __name__ == "__main__":
    main()