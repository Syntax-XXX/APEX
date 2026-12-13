"""Aufbereitung: Rohaufnahme (hermesRec CSV) + Navgraph -> Trainingsdaten (npz).

Features (alles im Fahrzeug-Koordinatensystem, x = vorne, y = links):
  ego:  speed, v_lat, yawrate, rpm/1000, engine_load, gear one-hot (R,N,1..6)
  road: Mittellinie an AHEAD-Distanzen (x,y) + Abstand zur Mitte + Winkel zur Strasse + Strassenradius
Ziele: steer, throttle, brake, clutch, shift (0=runter, 1=halten, 2=hoch innerhalb SHIFT_WIN s)
Die gleiche Feature-Berechnung wird in apex.lua nachgebaut (siehe FEATURE_SPEC).
"""
import json, sys, glob, math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AHEAD = [5, 10, 15, 20, 30, 40, 50, 65, 80, 100, 125, 150]
GEARS = [-1, 0, 1, 2, 3, 4, 5, 6]
SHIFT_WIN = 0.25
FEATURE_SPEC = {"ahead": AHEAD, "gears": GEARS, "version": 2, "outputs": ["steer", "throttle", "brake", "clutch", "shift_down", "shift_hold", "shift_up"]}


def load_graph(path):
    g = json.load(open(path))["nodes"]
    keys = list(g)
    idx = {k: i for i, k in enumerate(keys)}
    P = np.array([g[k]["p"] for k in keys], dtype=np.float64)
    R = np.array([g[k]["r"] or 3.0 for k in keys])
    pts, rad, seg = [], [], []
    seen = set()
    for k in keys:
        for l in g[k]["l"]:
            if l not in idx:
                continue
            e = tuple(sorted((k, l)))
            if e in seen:
                continue
            seen.add(e)
            a, b = P[idx[k]], P[idx[l]]
            n = max(1, int(np.linalg.norm(b - a) / 1.0))
            for s in range(n + 1):
                t = s / n
                pts.append(a + (b - a) * t)
                rad.append(R[idx[k]] * (1 - t) + R[idx[l]] * t)
    return np.array(pts), np.array(rad)


class Grid:
    def __init__(self, pts, cell=10.0):
        self.pts, self.cell = pts, cell
        self.d = {}
        for i, p in enumerate(pts):
            self.d.setdefault((int(p[0] // cell), int(p[1] // cell)), []).append(i)

    def nearest(self, p):
        cx, cy = int(p[0] // self.cell), int(p[1] // self.cell)
        best, bi = 1e18, -1
        for r in range(0, 4):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    for i in self.d.get((cx + dx, cy + dy), []):
                        q = self.pts[i]
                        d = (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + 0.1 * (q[2] - p[2]) ** 2
                        if d < best:
                            best, bi = d, i
            if bi >= 0 and r >= 1:
                break
        return bi, math.sqrt(best) if bi >= 0 else 1e9


def to_ego(dx, dy, fx, fy):
    # x vorne, y links
    return dx * fx + dy * fy, -dx * fy + dy * fx


def process(csv_path, graph_path):
    df = pd.read_csv(csv_path)
    df = df[df["gearbox"].astype(str) != ""].reset_index(drop=True)
    pts, rad = load_graph(graph_path)
    grid = Grid(pts)
    X, Y = df[["x", "y", "z"]].to_numpy(), None
    n = len(df)
    # Resets/Teleports finden und +-3 s ausschneiden
    step = np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1)
    bad = np.zeros(n, bool)
    t = df["t"].to_numpy()
    for j in np.where(step > 10)[0]:
        bad |= (t > t[j] - 3) & (t < t[j] + 3)
    # Unfaelle: Schadenssprung -> 2 s davor bis 3 s danach raus
    dmg = df["damage"].to_numpy()
    for j in np.where(np.diff(dmg) > 500)[0]:
        bad |= (t > t[j] - 2) & (t < t[j] + 3)
    # Dreher/Ausbrechen: Driftwinkel > 25 Grad bei > 30 km/h -> 1,5 s davor bis 2 s danach raus
    vx_, vy_ = df["vx"].to_numpy(), df["vy"].to_numpy()
    fx_, fy_ = df["dx"].to_numpy(), df["dy"].to_numpy()
    sp_ = np.hypot(vx_, vy_)
    slip = np.degrees(np.abs(np.arctan2(fx_ * vy_ - fy_ * vx_, fx_ * vx_ + fy_ * vy_)))
    spins = np.where((sp_ > 8.3) & (slip > 25))[0]
    for j in spins:
        bad |= (t > t[j] - 1.5) & (t < t[j] + 2)
    print(f"  Dreher/Rutscher-Momente: {len(spins)} Messpunkte -> mit Umgebung entfernt")
    # kumulierte gefahrene Strecke
    cum = np.concatenate([[0], np.cumsum(np.minimum(step, 10))])
    # Mittellinie zu jedem Punkt
    near = np.array([grid.nearest(p) for p in X])
    cidx, cdist = near[:, 0].astype(int), near[:, 1]
    bad |= cdist > 12  # neben der Strasse
    gear = df["gear"].to_numpy()
    feats, targs, keep = [], [], []
    for i in range(n):
        # Stillstand nur behalten, wenn angefahren wird (Gas oder Kupplung aktiv)
        if bad[i] or (df["speed"][i] < 0.5 and df["throttle_in"][i] < 0.1 and df["clutch_in"][i] < 0.1):
            continue
        fx, fy = df["dx"][i], df["dy"][i]
        h = math.hypot(fx, fy); fx, fy = fx / h, fy / h
        # Strasse voraus: entlang der zukuenftigen Fahrt, auf Mittellinie projiziert
        road = []
        j = i
        ok = True
        for d in AHEAD:
            while j < n - 1 and cum[j] - cum[i] < d:
                j += 1
            if cum[j] - cum[i] < d * 0.8 or bad[j]:
                ok = False
                break
            c = pts[cidx[j]]
            road += list(to_ego(c[0] - X[i, 0], c[1] - X[i, 1], fx, fy))
        if not ok:
            continue
        c0 = pts[cidx[i]]
        lat = to_ego(c0[0] - X[i, 0], c0[1] - X[i, 1], fx, fy)[1]
        # Winkel zur Strasse aus Punkt 10 m voraus
        ang = math.atan2(road[3], road[2])
        vx, vy = df["vx"][i], df["vy"][i]
        vlong, vlat = to_ego(vx, vy, fx, fy)
        g1h = [1.0 if gear[i] == g else 0.0 for g in GEARS]
        ego = [df["speed"][i] / 30.0, vlat / 5.0, df["yawrate"][i], df["rpm"][i] / 1000.0, df["engine_load"][i]] + g1h
        feats.append(ego + [r / 50.0 for r in road] + [lat / 5.0, ang, rad[cidx[i]] / 5.0])
        # Schalten in den naechsten SHIFT_WIN s
        k = i
        sh = 1
        while k < n - 1 and t[k] - t[i] < SHIFT_WIN:
            k += 1
            if gear[k] != gear[i]:
                sh = 2 if gear[k] > gear[i] else 0
                break
        targs.append([df["steer_in"][i], df["throttle_in"][i], df["brake_in"][i], df["clutch_in"][i], sh])
        keep.append(i)
    F, T = np.array(feats, np.float32), np.array(targs, np.float32)
    return F, T, t[keep], df.loc[keep, "level"].iloc[0] if keep else ""


if __name__ == "__main__":
    csvs = sys.argv[1:] or sorted(glob.glob(str(ROOT / "recordings" / "*.csv")))
    allF, allT, allG = [], [], []
    for gi, c in enumerate(csvs):
        df0 = pd.read_csv(c, nrows=5)
        lvl = str(df0["level"][0])
        graph = ROOT / "data" / f"navgraph_{lvl}.json"
        if not graph.exists():
            print("kein Navgraph fuer", lvl, "->", c); continue
        F, T, tt, _ = process(c, graph)
        print(f"{Path(c).name}: {len(F)} Samples, Features {F.shape[1]}")
        # Gruppen = 20-s-Bloecke (fuer zeitlich getrennte Validierung)
        allF.append(F); allT.append(T); allG.append(gi * 10000 + (tt // 20).astype(int))
    F, T, G = np.concatenate(allF), np.concatenate(allT), np.concatenate(allG)
    np.savez_compressed(ROOT / "data" / "dataset.npz", F=F, T=T, G=G)
    json.dump(FEATURE_SPEC, open(ROOT / "data" / "feature_spec.json", "w"))
    sh = np.bincount(T[:, 4].astype(int), minlength=3)
    print(f"gesamt {len(F)} Samples | Schalten runter/halten/hoch = {sh.tolist()}")
