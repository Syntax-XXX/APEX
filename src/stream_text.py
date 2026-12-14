#!/usr/bin/env python3
"""Schreibt APEX-Status fuer OBS (Textquelle 'aus Datei lesen') alle 2 s nach logs/stream.txt"""
import json, subprocess, time, re
from pathlib import Path
B = ["python3", "/mnt/daten/beamng-ai/tools/bmcp.py"]
OUT = Path("/mnt/daten/beamng-ai/logs/stream.txt")
STATUS = Path.home() / ".local/share/BeamNG/BeamNG.drive/current/apex/train_status.json"
LOG = Path("/mnt/daten/beamng-ai/logs/selftrain.log")


def record_from_log():
    """laengste Fahrt am Stueck aus dem Trainings-Log (West Coast, seit Nacht-Start)"""
    best = 0
    try:
        lines = LOG.read_text(errors="ignore").splitlines()
        marks = [i for i, l in enumerate(lines) if "=== NACHT-START ===" in l]
        for l in lines[marks[0] if marks else 0:]:
            m = re.search(r"Versuch fertig: .*\| (\d+) m in", l)
            if m:
                best = max(best, int(m.group(1)))
    except Exception:
        pass
    return best


def mio(n):
    return f"{n / 1e6:.1f} Mio".replace(".", ",") if n >= 1e6 else f"{n / 1e3:.0f}k"


record, t_rec = record_from_log(), time.time()
while True:
    try:
        if time.time() - t_rec > 60:
            record, t_rec = max(record, record_from_log()), time.time()
        r = subprocess.run(B + ["run_lua", json.dumps({"code": "return apex.lite()"}), "5000"],
                           capture_output=True, text=True, timeout=10).stdout
        d = json.loads(r)
        ts = {}
        try:
            ts = json.loads(STATUS.read_text())
        except Exception:
            pass
        dist = int(d.get("dist") or 0)
        record = max(record, dist)
        lvl = {"west_coast_usa": "West Coast", "east_coast_usa": "East Coast", "italy": "Italien", "utah": "Utah",
               "jungle_rock_island": "Jungle Rock", "hirochi_raceway": "Hirochi Raceway"}.get(d.get("level"), d.get("level") or "-")
        txt = (f"🤖 APEX lernt Autofahren  ·  {lvl}  ·  Versuch #{d.get('attempt')}  ·  Generation {ts.get('gen', '-')}\n"
               f"🏆 Champion {ts.get('champion', '-')}  ·  Rekord {record} m am Stueck  ·  diese Fahrt {dist} m\n"
               f"⚡ {d.get('v') or 0:.0f} km/h  ·  Gang {d.get('gear')}  ·  {mio(ts.get('steps', 0))} Lernschritte  ·  "
               f"{ts.get('nChampions', 0)} Champions")
        OUT.with_suffix(".tmp").write_text(txt)
        OUT.with_suffix(".tmp").replace(OUT)
    except Exception:
        pass
    time.sleep(2)
