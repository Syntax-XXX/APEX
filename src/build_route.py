"""Baut aus einer Aufnahme die feste APEX-Strecke: eine geschlossene Runde in Elias' Fahrtrichtung,
projiziert auf die Mittellinie (wie die Trainings-Features). Ausgabe: apex/route_<level>.json
"""
import sys, json, math
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from prep import load_graph, Grid

ROOT = Path(__file__).resolve().parents[1]
csv = sys.argv[1] if len(sys.argv) > 1 else str(sorted((ROOT / "recordings").glob("*.csv"))[-1])
df = pd.read_csv(csv)
lvl = str(df["level"][0])
pts, rad = load_graph(ROOT / "data" / f"navgraph_{lvl}.json")
grid = Grid(pts)
X = df[["x", "y", "z"]].to_numpy()
step = np.r_[0, np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1)]
dmg = df["damage"].to_numpy()

# saubere Abschnitte (ohne Teleport/Crash) suchen, darin die erste geschlossene Runde
best = None
seg_start = 0
for i in range(1, len(X) + 1):
    if i == len(X) or step[i] > 10 or dmg[i] - dmg[i - 1] > 500:
        seg = np.arange(seg_start, i)
        if len(seg) > 200:
            cum = np.r_[0, np.cumsum(step[seg][1:])]
            for a in range(0, len(seg), 25):
                far = np.where(cum - cum[a] > 800)[0]
                if not len(far):
                    break
                for b in far:
                    if np.linalg.norm(X[seg[b], :2] - X[seg[a], :2]) < 8:
                        L = cum[b] - cum[a]
                        if best is None or L < best[2]:
                            best = (seg[a], seg[b], L)
                        break
                if best:
                    break
        seg_start = i
if not best:
    sys.exit("keine geschlossene Runde gefunden")
a, b, L = best
print(f"Runde gefunden: Zeilen {a}-{b}, {L:.0f} m, {df.t[b]-df.t[a]:.1f} s (deine Zeit)")

# auf Mittellinie projizieren, Duplikate raus, auf ~2 m ausduennen
route = []
for i in range(a, b + 1):
    k, d = grid.nearest(X[i])
    p = pts[k]
    if not route or np.linalg.norm(p[:2] - np.array(route[-1][:2])) > 2.0:
        route.append([float(p[0]), float(p[1]), float(p[2]), float(rad[k])])
# Startrichtung = Fahrtrichtung
d0 = np.array(route[3][:2]) - np.array(route[0][:2])
out = {"level": lvl, "length": L, "lapTime": float(df.t[b] - df.t[a]), "closed": True, "points": route,
       "startHeading": [float(d0[0]), float(d0[1])]}
dst = Path.home() / ".local/share/BeamNG/BeamNG.drive/current/apex" / f"route_{lvl}.json"
json.dump(out, open(dst, "w"))
json.dump(out, open(ROOT / "data" / f"route_{lvl}.json", "w"))
print(f"{len(route)} Punkte -> {dst}")
