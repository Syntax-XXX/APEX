#!/usr/bin/env python3
"""Vision-Waechter: prueft alle 20 min, ob APEX + Kamera-Netz sauber laufen, und druckt einen kurzen Bericht.
Selbstheilung: Vision-Fahrer, Vision-Trainer, Dauer-Trainer und Waechter (watch.py) werden neu gestartet, falls weg.
Start:  python3 -u tools/vision_watch.py   (erste Pruefung nach 2 min, dann alle 20 min)
"""
import datetime
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/mnt/daten/beamng-ai")
GAME = Path.home() / ".local/share/BeamNG/BeamNG.drive/current"
EVERY = int(os.environ.get("VW_EVERY", 1200))
FIRST = int(os.environ.get("VW_FIRST", 120))
PROCS = {   # Name -> (exakte Kommandozeile, Startbefehl)
    "Vision-Fahrer": (".venv/bin/python -u src/vision/drive.py", [".venv/bin/python", "-u", "src/vision/drive.py"]),
    "Vision-Trainer": (".venv/bin/python -u src/vision/train.py", [".venv/bin/python", "-u", "src/vision/train.py"]),
    "Sensor-Trainer": (".venv/bin/python -u src/dauertrain.py", [".venv/bin/python", "-u", "src/dauertrain.py"]),
    "Spiel-Waechter": ("/usr/bin/python3 -u src/watch.py", ["/usr/bin/python3", "-u", "src/watch.py"]),
}
EP_RE = re.compile(r"^(\d\d:\d\d:\d\d) (MITLERNEN|Uebung|PRUEFUNG|PRUEFUNGSFAHRT|ELIAS FAEHRT) #(\d+) .*?: (\d+) m in (\d+) s \| "
                   r"([^|]+) \| Crashs (\d+) \| Spur ([\d.]+) m, (\d+)% drin")


def sh(cmd, timeout=25):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT).stdout.strip()
    except subprocess.TimeoutExpired:
        return None


def lua(code):
    out = sh(["python3", "tools/bmcp.py", "run_lua", json.dumps({"code": code})], timeout=30)
    return out


def alive(cmdline):
    return bool(sh(["pgrep", "-x", "-f", cmdline]))


def restart(name):
    _, cmd = PROCS[name]
    out = open(ROOT / "logs" / f"restart_{name.lower()}.out", "a")
    subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)


def hhmm_age(stamp, now):
    """Alter (s) eines HH:MM:SS-Zeitstempels von heute/gestern"""
    t = datetime.datetime.combine(now.date(), datetime.time.fromisoformat(stamp))
    if t > now + datetime.timedelta(minutes=5):
        t -= datetime.timedelta(days=1)
    return (now - t).total_seconds()


def tail(path, n=400):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 200_000))
            return f.read().decode("utf-8", "replace").splitlines()[-n:]
    except OSError:
        return []


def check(since, lua_pos):
    now = datetime.datetime.now()
    lines, problems = [], []
    # 1) Prozesse (+ Selbstheilung)
    for name, (cmdline, _) in PROCS.items():
        if not alive(cmdline):
            if name == "Spiel-Waechter":
                problems.append(f"{name} lief nicht -> neu gestartet")
            else:
                problems.append(f"{name} lief nicht -> neu gestartet")
            restart(name)
    # 2) Spiel + APEX
    r = lua("local d=jsonDecode(apex.lite()) local v=jsonDecode(apex.visionInfo()) "
            "return string.format('#%d %.0f km/h %.0f m | Kamera faehrt=%s zuschauen=%s stale=%s', d.attempt or 0, d.v or 0, "
            "d.prog or 0, tostring(v.on), tostring(v.watch), tostring(v.stale))")
    if not r or "error" in r.lower():
        problems.append(f"Spiel/APEX antwortet nicht ({(r or 'Zeitueberschreitung')[:80]})")
    else:
        lines.append(f"Spiel: {r}")
    # 3) Vision-Fahrer: frische Takt-Zeile
    vl = tail(ROOT / "logs" / "vision.log")
    takt = [l for l in vl if " Takt " in l]
    if takt:
        m = re.match(r"^(\d\d:\d\d:\d\d) Takt ([\d.]+) Bilder/s.*?\| (.*)$", takt[-1])
        if m:
            age = hhmm_age(m.group(1), now)
            fps = float(m.group(2))
            lines.append(f"Kamera: {fps:.1f} Bilder/s | {m.group(3)}")
            if age > 180:
                problems.append(f"Vision-Fahrer meldet sich seit {age / 60:.0f} min nicht (keine Telemetrie vom Spiel?)")
            elif fps < 5:
                problems.append(f"nur {fps:.1f} Bilder/s (Spiel zu langsam / Kamera-Fenster weg?)")
    else:
        problems.append("keine Takt-Zeile im vision.log")
    # 4) Vision-Trainer
    st = [l for l in vl if re.match(r"^\d\d:\d\d:\d\d Schritt \d+", l)]
    if st:
        m = re.match(r"^(\d\d:\d\d:\d\d) Schritt (\d+) \(([\d.]+)/s\)(?:.*Lenkung ([\d.]+))?", st[-1])
        if m:
            dev = f", Lenk-Abw. Test {float(m.group(4)):.3f}" if m.group(4) else ""
            lines.append(f"Kamera-Netz lernt: Schritt {m.group(2)} ({m.group(3)}/s){dev}")
            if hhmm_age(m.group(1), now) > 600:
                problems.append("Vision-Trainer hat seit > 10 min keinen Schritt gemeldet")
    # 5) Fahrten seit dem letzten Bericht
    eps = []
    for l in vl:
        m = EP_RE.match(l)
        if m and hhmm_age(m.group(1), now) <= (now - since).total_seconds() + 5:
            eps.append(m)
    for kind in ("Uebung", "PRUEFUNG", "MITLERNEN", "ELIAS FAEHRT"):
        sel = [m for m in eps if m.group(2) == kind]
        if sel:
            dist = sum(int(m.group(4)) for m in sel)
            cr = sum(int(m.group(7)) for m in sel)
            lat = sum(float(m.group(8)) for m in sel) / len(sel)
            lane = sum(int(m.group(9)) for m in sel) / len(sel)
            who = {"Uebung": "Kamera-Netz pur", "PRUEFUNG": "Kamera-Netz Pruefung", "MITLERNEN": "APEX (Kamera lernt mit)",
                   "ELIAS FAEHRT": "Elias"}[kind]
            best = max(int(m.group(4)) for m in sel)
            lines.append(f"{who}: {len(sel)} Fahrten/Abschnitte, {dist} m, laengste {best} m, Crashs {cr}, "
                         f"Spur {lat:.2f} m, {lane:.0f}% drin")
    for l in vl:
        if "WECHSEL:" in l and hhmm_age(l[:8], now) <= (now - since).total_seconds() + 5:
            lines.append("  " + l[:150])
        if ("FEHLER" in l or "Traceback" in l or "WARNUNG" in l) and hhmm_age(l[:8], now) <= (now - since).total_seconds() + 5:
            problems.append("vision.log: " + l[:150])
    # 6) Sensor-Trainer
    sl = tail(ROOT / "logs" / "selftrain.log", 200)
    gen = [l for l in sl if "Generation" in l or "CHAMPION" in l.upper()]
    if sl:
        lines.append("Sensor-APEX: " + (gen[-1].strip()[:150] if gen else sl[-1].strip()[:150]))
        m = re.match(r"^(\d\d:\d\d:\d\d)", sl[-1])
        if m and hhmm_age(m.group(1), now) > 900:
            problems.append("Sensor-Trainer schreibt seit > 15 min nichts ins Log")
    # 7) Lua-Fehler seit dem letzten Bericht
    bl = GAME / "beamng.log"
    try:
        size = bl.stat().st_size
        with open(bl, "rb") as f:
            f.seek(lua_pos if lua_pos <= size else 0)
            new = f.read().decode("utf-8", "replace")
        lua_pos = size
        errs = [l for l in new.splitlines() if "apex.lua" in l and "|E|" in l]
        if errs:
            problems.append(f"{len(errs)} Lua-Fehler in apex.lua, z. B.: {errs[-1][-160:]}")
    except OSError:
        pass
    # 8) Platz + GPU
    for p in ("/mnt/daten", "/"):
        free = shutil.disk_usage(p).free / 1e9
        if free < 10:
            problems.append(f"nur noch {free:.0f} GB frei auf {p}")
    lines.append(f"Platz frei: /mnt/daten {shutil.disk_usage('/mnt/daten').free / 1e9:.0f} GB, / "
                 f"{shutil.disk_usage('/').free / 1e9:.0f} GB")
    g = sh(["nvidia-smi", "--query-gpu=index,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"])
    if g:
        temps = []
        for row in g.splitlines():
            i, t, u = [x.strip() for x in row.split(",")]
            temps.append(f"GPU{i} {t}C {u}%")
            if int(t) >= 90:
                problems.append(f"GPU{i} {t} C heiss")
        lines.append(" | ".join(temps))
    return lines, problems, lua_pos


def main():
    bl = GAME / "beamng.log"
    lua_pos = bl.stat().st_size if bl.exists() else 0
    since = datetime.datetime.now()
    print(f"{since:%H:%M:%S} VISION-WAECHTER gestartet: Bericht alle {EVERY // 60} min (erster in {FIRST // 60} min)", flush=True)
    time.sleep(FIRST)
    while True:
        try:
            lines, problems, lua_pos = check(since, lua_pos)
        except Exception as ex:  # der Waechter selbst darf nie sterben
            lines, problems = [], [f"Waechter-Fehler: {ex!r}"]
        now = datetime.datetime.now()
        head = "ALLES OK" if not problems else f"{len(problems)} PROBLEM(E)"
        print(f"===== {now:%H:%M} BERICHT: {head} =====", flush=True)
        for p in problems:
            print("PROBLEM: " + p, flush=True)
        for l in lines:
            print("  " + l, flush=True)
        since = now
        time.sleep(EVERY)


if __name__ == "__main__":
    main()
