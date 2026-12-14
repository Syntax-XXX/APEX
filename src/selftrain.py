"""APEX Selbsttraining (Advantage-Weighted Regression), laeuft als Schleife.
Alle INTERVAL Minuten:
  1. Bewertet das aktuelle Kandidaten-Modell (Bewertungsversuche ohne Zufall)
     -> besser als Champion? behalten : zurueck zum Champion
  2. Trainiert aus Elias' Fahrten + allen eigenen Versuchen ein neues Modell:
     Momente, nach denen es schneller voranging als erwartet, werden staerker gelernt,
     Momente vor Crash/Abflug/Getriebeschaden schwaecher.
  3. Exportiert apex_vN.json und schreibt apex/current.txt -> APEX laedt es beim naechsten Versuch.
python src/selftrain.py [minuten=20] [--once]
"""
import json, sys, time, glob, datetime, os, math
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
GAME = Path.home() / ".local/share/BeamNG/BeamNG.drive/current/apex"
STATE = ROOT / "models" / "selftrain_state.json"
LOG = ROOT / "logs" / "selftrain.log"
dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else ("cuda" if torch.cuda.is_available() else "cpu"))

# ---- Grenzen / Hyperparameter ----
INTERVAL = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1][0].isdigit() else 20
GAMMA = 0.97            # pro 0,1 s  -> Horizont ~3 s
PENALTY = {"Crash": 60, "Abflug": 60, "von der Strasse": 60, "Ueberschlag": 60, "Getriebe": 60, "falsche Richtung": 40, "falsche Spur": 40, "festgesteckt": 30, "zu langsam": 30, "steht": 50, "Wrack": 60, "festgefahren": 40, "weit weg": 60, "Motor springt nicht an": 0, "Zeitlimit": 0}
BETA = 1.0              # Temperatur der Gewichtung (in Std-Abweichungen)
W_MAX = 20.0            # max. Gewicht pro Sample
MAX_SELF = 300_000      # nur die neuesten eigenen Samples (Speicher/Tempo)
HUMAN_SHARE = 0.3       # Anteil Elias-Daten am Gesamtgewicht (Anker gegen Verlernen)
MIN_SELF = 300          # erst trainieren, wenn genug eigene Fahrt da ist
MIN_EVAL = 1            # Bewertungsversuche pro Modell vor Urteil
EPOCHS = 3               # behutsam: nur kleine Schritte weg vom Champion
NF_BASE = 40
NF_V3 = 68              # v3: 40 Basis + 16 Fuehler + 3 Autos x3 + letzte Aktion x3
NF = 100                # v5: + 16 Zwischen-Fuehler (32 rundherum) + Auto-Radar 16 Sektoren

def log(m):
    line = f"{datetime.datetime.now():%H:%M:%S} {m}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    open(LOG, "a").write(line + "\n")

NOUT = 8          # st, th, br, cl, 3x Schalten, rueckwaerts (v4)
RV_BIAS0 = -4.0   # neuer Rueckwaerts-Ausgang startet bei ~2 % -> faehrt anfangs nie von sich aus rueckwaerts

class Net(nn.Module):
    def __init__(s, n, H, nout=NOUT):
        super().__init__()
        s.body = nn.Sequential(nn.Linear(n, H), nn.ReLU(), nn.Dropout(0.1), nn.Linear(H, H), nn.ReLU(), nn.Dropout(0.1), nn.Linear(H, H // 2), nn.ReLU())
        s.head = nn.Linear(H // 2, nout)
    def forward_all(s, x):
        o = s.head(s.body(x))
        rv = torch.sigmoid(o[:, 7]) if o.shape[1] > 7 else torch.zeros_like(o[:, 0])
        return torch.tanh(o[:, 0]), torch.sigmoid(o[:, 1]), torch.sigmoid(o[:, 2]), torch.sigmoid(o[:, 3]), o[:, 4:7], rv
    def forward(s, x):
        return s.forward_all(x)[:5]

def upgrade_state(sd):
    """7-Ausgang-Netz -> 8 (Rueckwaerts-Ausgang: Gewichte 0, Bias RV_BIAS0). Uebrige Ausgaben bleiben identisch."""
    w, b = sd["head.weight"], sd["head.bias"]
    if w.shape[0] >= NOUT:
        return sd
    sd = dict(sd)
    w2 = torch.zeros(NOUT, w.shape[1], dtype=w.dtype, device=w.device); w2[:w.shape[0]] = w
    b2 = torch.full((NOUT,), RV_BIAS0, dtype=b.dtype, device=b.device); b2[:b.shape[0]] = b
    sd["head.weight"], sd["head.bias"] = w2, b2
    return sd

class VNet(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x): return s.f(x)[:, 0]

PAD_EXTRA = [1.0] * 16 + [1.0, 0.0, 0.0] * 3   # freie Sicht, kein Auto

def _sector(ex, ey):
    """Radar-Sektor 0..15 (0 = vorne, 4 = links, 8 = hinten, 12 = rechts) - identisch zu apex.lua"""
    return int(math.floor(math.atan2(ey, ex) / (math.pi / 8) + 0.5)) % 16

def _v5_extra(v3):
    """aus einer v3-Zeile (68) die v5-Zusaetze naeherungsweise: Zwischen-Fuehler = naeherer Nachbar,
    Radar aus den 3 gespeicherten Autos (ex/50, ey/20, closing/20; (1,0,0) = kein Auto)"""
    rays = v3[NF_BASE:NF_BASE + 16]
    mid = [min(rays[j], rays[(j + 1) % 16]) for j in range(16)]
    radar = [1.0] * 16
    for k in range(3):
        a, b, c = v3[56 + 3 * k], v3[57 + 3 * k], v3[58 + 3 * k]
        if a == 1.0 and b == 0.0 and c == 0.0:
            continue
        ex, ey = a * 50, b * 20
        d = math.hypot(ex, ey)
        if d < 50:
            sct = _sector(ex, ey)
            radar[sct] = min(radar[sct], d / 50)
    return mid + radar

def pad_row(feats, st, th, br):
    """alte Zeile (40 oder 68) -> NF=100 (40: Fuehler frei, keine Autos, letzte Aktion ~ aktuelle)"""
    feats = list(feats)
    if len(feats) < NF_V3:
        feats = feats[:NF_BASE] + PAD_EXTRA + [st, th, br]
    feats = feats[:NF_V3]
    return feats + _v5_extra(feats)

def pad_feats(F, A):
    """F (n,40|68), A (n,>=3: st,th,br) -> (n,NF=100), vektorisiert wie pad_row"""
    F = np.asarray(F, dtype=np.float32)
    if F.shape[1] >= NF:
        return F[:, :NF]
    n = len(F)
    if F.shape[1] < NF_V3:
        extra = np.tile(np.array(PAD_EXTRA, dtype=np.float32), (n, 1))
        prev = np.vstack([A[:1, :3], A[:-1, :3]]).astype(np.float32)   # vorherige Aktion
        F = np.hstack([F[:, :NF_BASE], extra, prev]).astype(np.float32)
    F = F[:, :NF_V3]
    rays = F[:, NF_BASE:NF_BASE + 16]
    mid = np.minimum(rays, np.roll(rays, -1, axis=1))
    radar = np.ones((n, 16), np.float32)
    for k in range(3):
        a, b, c = F[:, 56 + 3 * k], F[:, 57 + 3 * k], F[:, 58 + 3 * k]
        ex, ey = a * 50, b * 20
        d = np.hypot(ex, ey)
        ok = ~((a == 1) & (b == 0) & (c == 0)) & (d < 50)
        sct = np.floor(np.arctan2(ey, ex) / (np.pi / 8) + 0.5).astype(int) % 16
        idx = np.nonzero(ok)[0]
        radar[idx, sct[idx]] = np.minimum(radar[idx, sct[idx]], d[idx] / 50)
    return np.hstack([F, mid, radar]).astype(np.float32)

def load_state():
    if STATE.exists(): return json.load(open(STATE))
    return {"champion": "apex_v1", "champion_score": None, "candidate": None, "version": 1, "history": []}

def save_state(st):
    json.dump(st, open(STATE, "w"), indent=1)
    (GAME / "champion.txt").write_text(st["champion"] + "\n")   # fuer apex.test(): immer der beste

def set_current(name):
    (GAME / "current.txt").write_text(name + "\n")

_RC = {}   # Cache je Datei: gelesene Bytes, offene Episoden, fertige Episoden (nur Neues wird geparst)

def _parse_line(line, cur, out):
    p = line.rstrip("\n").split(",")
    if p[0] == "S" and len(p) >= 12 + NF_BASE:
        key = (p[1], p[2])
        e = cur.setdefault(key, {"model": p[2], "eval": p[6] == "1", "rows": [], "rv": [], "ev": []})
        n = len(p) - 12                      # Zeilen-Version an der Laenge erkennen (v2: 40, v3: 68, v4: 68+rv, v5: 100+rv)
        has_ev = False
        if n == NF + 2:                      # v6: + Crash-Ereignis (Selbstbefreiung: Crash beendet den Versuch nicht mehr)
            nfe, has_rv, has_ev = NF, True, True
        elif n in (NF + 1, NF_V3 + 1):
            nfe, has_rv = n - 1, True
        elif n in (NF, NF_V3):
            nfe, has_rv = n, False
        else:
            nfe, has_rv = NF_BASE, False
        try:
            act = [float(x) for x in (p[3], p[4], p[5], p[7], p[8], p[9], p[10], p[11])]
            feats = [float(x) for x in p[12:12 + nfe]]
            rv = float(p[12 + nfe]) if has_rv else 0.0
            ev = float(p[13 + nfe]) if has_ev else 0.0
        except ValueError:
            return
        if len(feats) < NF:
            feats = pad_row(feats, act[3], act[4], act[5])
        # beschaedigte Zeilen verwerfen (ein einziger Ausreisser laesst die Kritiker explodieren)
        if not (-1.01 <= act[3] <= 1.01 and all(-0.01 <= a <= 1.01 for a in act[4:7]) and 0 <= act[7] <= 2
                and all(abs(x) < 1e4 for x in feats) and abs(act[1]) < 1e6):
            return
        e["rows"].append(act + feats)
        e["rv"].append(rv)                   # v4: Rueckwaerts-Aktion
        e["ev"].append(ev)                   # v6: Crash-Ereignisse seit der letzten Zeile
    elif p[0] == "END" and len(p) >= 7:
        key = (p[1], p[2])
        e = cur.pop(key, None)
        if e and len(e["rows"]) > 5:
            e["reason"], e["prog"], e["time"] = p[5], float(p[4]), float(p[3])
            e["rows"] = np.array(e["rows"], dtype=np.float32)
            e["rv"] = np.array(e["rv"], dtype=np.float32)
            e["ev"] = np.array(e["ev"], dtype=np.float32)
            out.append(e)

def read_runs(cached=True):
    """-> Liste von Versuchen: dict(model, eval, reason, rows: np.array [t, prog, v, st, th, br, cl, shc, f*NF])
    cached=True: pro Datei nur neu angehaengte, vollstaendige Zeilen parsen (vorher 11 s CPU pro Aufruf)."""
    files = sorted(glob.glob(str(GAME / "runs" / "run_*.csv")))
    if not cached:
        eps = []
        for fn in files:
            cur = {}
            with open(fn) as f:
                for line in f:
                    if line.endswith("\n"):
                        _parse_line(line, cur, eps)
        return eps
    for fn in list(_RC):
        if fn not in files:
            del _RC[fn]
    eps = []
    for fn in files:
        c = _RC.setdefault(fn, {"off": 0, "cur": {}, "eps": []})
        try:
            size = os.path.getsize(fn)
        except OSError:
            continue
        if size < c["off"]:                      # Datei neu geschrieben -> von vorn
            c.update(off=0, cur={}, eps=[])
        if size > c["off"]:
            with open(fn, "rb") as f:
                f.seek(c["off"])
                data = f.read(size - c["off"])
            cut = data.rfind(b"\n")
            if cut >= 0:
                c["off"] += cut + 1
                for line in data[:cut + 1].decode("utf-8", "replace").splitlines(True):
                    _parse_line(line, c["cur"], c["eps"])
        eps.extend(c["eps"])
    return eps

def model_score(eps, name):
    ev = [e for e in eps if e["model"] == name and e["eval"]]
    if len(ev) < MIN_EVAL: return None, len(ev)
    # mittlerer Fortschritt + Tempo-Bonus
    s = np.mean([e["prog"] + 0.5 * e["prog"] / max(e["time"], 1) * 3.6 for e in ev])
    return float(s), len(ev)

def returns(e):
    r = e["rows"]
    prog = r[:, 1]
    rew = np.diff(prog, append=prog[-1])
    # Sauberkeit: Abstand zur Mitte und hektisches Lenken kosten Punkte
    lat = np.abs(r[:, 8 + 37] * 5)                     # m neben der Ideallinie
    dst = np.abs(np.diff(r[:, 3], prepend=r[0, 3]))    # Lenkwechsel pro 0,1 s
    rew = rew - 0.08 * np.maximum(lat - 1.0, 0) - 1.5 * dst
    rew = rew - 0.4 * (r[:, 8 + 37] * 5 < -3.0)   # Gegenfahrbahn kostet
    pen = next((v for k, v in PENALTY.items() if e["reason"].startswith(k)), 0)
    rew[-1] -= pen
    if e["reason"].startswith("Runde"):
        # Bonus fuer geschaffte Runde, mehr je schneller (Elias: 84 s)
        lt = float(e["reason"].split()[1])
        rew[-1] += 100 + max(0.0, 200 - lt)
    G = np.zeros_like(rew); acc = 0.0
    for i in range(len(rew) - 1, -1, -1):
        acc = rew[i] + GAMMA * acc; G[i] = acc
    return G

def export(net, mu, sd, name):
    layers = [m for m in list(net.body) + [net.head] if isinstance(m, nn.Linear)]
    r6 = lambda a: [float(f"{v:.6g}") for v in a]          # 6 Stellen reichen (float32), JSON ~3x kleiner
    out = {"mu": [float(v) for v in mu], "sd": [float(v) for v in sd],
           "layers": [{"W": [r6(row) for row in l.weight.detach().cpu().numpy().tolist()], "b": r6(l.bias.detach().cpu().numpy().tolist())} for l in layers],
           "spec": json.load(open(ROOT / "data" / "feature_spec.json"))}
    json.dump(out, open(ROOT / "models" / f"{name}.json", "w"), separators=(",", ":"))
    json.dump(out, open(GAME / f"{name}.json", "w"), separators=(",", ":"))

def train_round(st, eps):
    self_eps = [e for e in eps if not e["eval"]] + [e for e in eps if e["eval"]]
    Fs, A_s, Gs = [], [], []
    for e in self_eps:
        Fs.append(e["rows"][:, 8:]); A_s.append(e["rows"][:, 3:8]); Gs.append(returns(e))
    if not Fs: return None
    Fs, A_s, Gs = np.concatenate(Fs)[-MAX_SELF:], np.concatenate(A_s)[-MAX_SELF:], np.concatenate(Gs)[-MAX_SELF:]
    if len(Fs) < MIN_SELF:
        log(f"erst {len(Fs)} eigene Samples (< {MIN_SELF}) - warte"); return None
    ck = torch.load(ROOT / "models" / f"{st.get('base') or st['champion']}.pt", weights_only=False)
    mu, sd, H = ck["mu"], ck["sd"], ck["H"]
    norm = lambda x: torch.tensor((x - mu) / sd, dtype=torch.float32, device=dev)
    Xs, Gt = norm(Fs), torch.tensor(Gs, device=dev)
    # Baseline V(s)
    vn = VNet(NF).to(dev); vo = torch.optim.Adam(vn.parameters(), 1e-3)
    for _ in range(300):
        i = torch.randint(0, len(Xs), (1024,), device=dev)
        l = ((vn(Xs[i]) - Gt[i]) ** 2).mean(); vo.zero_grad(); l.backward(); vo.step()
    with torch.no_grad(): adv = Gt - vn(Xs)
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    w_self = torch.exp(adv / BETA).clamp(max=W_MAX)
    # Elias-Daten als Anker
    d = np.load(ROOT / "data" / "dataset.npz")
    Xh, Yh = norm(pad_feats(d["F"], d["T"])), torch.tensor(d["T"], dtype=torch.float32, device=dev)
    w_h = torch.full((len(Xh),), float(w_self.sum()) * HUMAN_SHARE / (1 - HUMAN_SHARE) / len(Xh), device=dev)
    Ys = torch.tensor(A_s, dtype=torch.float32, device=dev)  # st th br cl shc
    X = torch.cat([Xs, Xh]); Y = torch.cat([Ys, Yh]); W = torch.cat([w_self, w_h])
    W = W / W.mean()
    net = Net(NF, H).to(dev); net.load_state_dict(upgrade_state(ck["state"]))
    opt = torch.optim.AdamW(net.parameters(), 1e-4, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss(reduction="none")
    net.train()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(X), device=dev)
        for b in range(0, len(X), 1024):
            i = perm[b:b + 1024]
            s_, t_, b_, c_, sh = net(X[i]); y = Y[i]
            l = 2 * (s_ - y[:, 0]) ** 2 + (t_ - y[:, 1]) ** 2 + (b_ - y[:, 2]) ** 2 + (c_ - y[:, 3]) ** 2 + 0.3 * ce(sh, y[:, 4].long())
            l = (l * W[i]).mean(); opt.zero_grad(); l.backward(); opt.step()
    net.eval()
    st["version"] += 1
    name = f"apex_v{st['version']}"
    torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "H": H}, ROOT / "models" / f"{name}.pt")
    export(net, mu, sd, name)
    good = (adv > 1).float().mean().item()
    log(f"trainiert {name}: {len(Fs)} eigene + {len(Xh)} Elias-Samples, {len(self_eps)} Versuche, {good:.0%} klar gute Momente")
    return name

def dyn_cycle(n_done):
    """nach jedem Versuch: bewerten, ggf. zurueck zum Champion, nachlernen, live schalten"""
    st = load_state()
    eps = read_runs()
    last = eps[-1] if eps else None
    if last:
        log(f"Versuch fertig: {last['model']} {'BEWERTUNG' if last['eval'] else 'Lernen'} | {last['prog']:.0f} m in {last['time']:.0f} s | {last['reason']}")
    if last and last["eval"]:
        # Bewertung = Durchschnitt der letzten 3 Bewertungsfahrten der aktuellen Lernlinie
        evs = [e for e in eps if e["eval"]][-3:]
        sc = float(np.mean([e["prog"] + 0.5 * e["prog"] / max(e["time"], 1) * 3.6 for e in evs]))
        cs = st["champion_score"]
        log(f"Bewertung (Schnitt letzte {len(evs)}): {sc:.0f} | Champion {st['champion']} {cs}")
        if len(evs) >= 3 and (cs is None or sc >= cs):
            if last["model"] != st["champion"]:
                log(f"NEUER CHAMPION {last['model']}: Schnitt {sc:.0f} (vorher {cs})")
                import shutil; (ROOT / "models" / "champions").mkdir(exist_ok=True)
                for ext in (".pt", ".json"): shutil.copy(ROOT / "models" / f"{last['model']}{ext}", ROOT / "models" / "champions")
                st["history"].append({"zeit": time.time(), "champion": last["model"], "score": sc})
            st["champion"], st["champion_score"] = last["model"], sc
        elif cs is not None and sc < 0.5 * cs and len(evs) >= 3:
            log(f"Lernlinie deutlich schlechter ({sc:.0f} < {cs:.0f}) - zurueck zu Champion {st['champion']}")
            st["base"] = st["champion"]
        # Stuetzraeder abbauen je besser er wird (0.6 -> 0.15)
        assist = float(np.clip(0.6 - 0.45 * sc / 2114, 0.15, 0.6))
        (GAME / "assist.txt").write_text(f"{assist:.2f}\n")
        log(f"Stuetzraeder jetzt {assist:.0%}")
    name = train_round(st, eps)
    if name:
        st["base"] = name
        set_current(name)
        log(f"{name} ist live - faehrt ab naechstem Versuch")
    save_state(st)
    prune(st)

def prune(st, keep_last=5):
    """Speicher-Limit: nur Champion, aktuelle Basis, apex_v1 und die letzten 5 Modelle behalten"""
    keep = {st["champion"], st.get("base"), "apex_v1", (st.get("gen") or {}).get("candidate")} | {h["champion"] for h in st.get("history", [])}
    keep |= {f.stem for f in (ROOT / "models" / "champions").glob("*.pt")}
    vers = sorted(int(f.stem.split("_v")[1]) for f in (ROOT / "models").glob("apex_v*.pt"))
    keep |= {f"apex_v{v}" for v in vers[-keep_last:]}
    for v in vers:
        n = f"apex_v{v}"
        if n not in keep:
            for f in [ROOT / "models" / f"{n}.pt", ROOT / "models" / f"{n}.json", GAME / f"{n}.json"]:
                f.unlink(missing_ok=True)
    # JSON (fuer Lua, mit 1024 Neuronen ~18 MB) nur fuer aktuell gebrauchte Modelle; Archiv = models/champions/*.pt
    need = {st["champion"], st.get("base"), "apex_v1", (st.get("gen") or {}).get("candidate")} | {f"apex_v{v}" for v in vers[-keep_last:]}
    for d in (ROOT / "models", GAME):
        for f in d.glob("apex_v*.json"):
            if f.stem not in need:
                f.unlink(missing_ok=True)

GEN_RUNS = 6   # Versuche pro Modell und Generation

def ep_score(e):
    sc = e["prog"] + 0.5 * e["prog"] / max(e["time"], 1) * 3.6
    r = e["rows"]
    sc -= 60 * float(np.mean(np.abs(r[:, 8 + 37] * 5)))          # Schnitt Abstand zur Mitte
    sc -= 400 * float(np.mean(np.abs(np.diff(r[:, 3]))))           # Lenkunruhe
    ev = e.get("ev")
    if ev is not None and len(ev):
        sc -= 60 * float(np.sum(ev))                                  # jeder Crash kostet (Versuch laeuft weiter)
    if e["reason"].startswith("Runde"):
        sc += 300 + max(0.0, 200 - float(e["reason"].split()[1])) * 3
    return sc

def robust(xs):
    """Mittelwert ohne besten + schlechtesten Versuch (ein Gluecks-/Pechlauf entscheidet nicht allein)"""
    xs = sorted(xs)
    if len(xs) >= 5:
        xs = xs[1:-1]
    return float(np.mean(xs)) if xs else 0.0

STAGE = {"start": 30, "step": 10, "max": 130, "need": 3, "dist": 1500, "lat": 0.5, "lane": 0.85}


def ep_quality(e):
    """Wie sauber war die Fahrt? Strecke, Abstand zur Spurmitte (m), Anteil in der Spur (< 0.9 m), Crashs."""
    r = e["rows"]
    lat = np.abs(r[:, 8 + 37] * 5) if len(r) else np.array([9.0])
    ev = e.get("ev")
    return {"dist": float(e["prog"]), "lat": float(lat.mean()), "lane": float((lat < 0.9).mean()),
            "crashes": int(np.sum(ev)) if ev is not None and len(ev) else 0}


def stage_pass(q):
    return (q["crashes"] == 0 and q["dist"] >= STAGE["dist"] and q["lat"] <= STAGE["lat"]
            and q["lane"] >= STAGE["lane"])


def stage_track(st, e):
    """nach jeder Fahrt des aktiven Modells: Serie sauberer Fahrten zaehlen (Stufenwechsel erst am Generationsende)"""
    c = st.setdefault("curr", {})
    q = ep_quality(e)
    if stage_pass(q):
        c["streak"], c["bad"] = c.get("streak", 0) + 1, 0
    else:
        c["streak"] = 0
        c["bad"] = c.get("bad", 0) + 1 if q["dist"] < 300 else 0
    return q


def curriculum(st, score):
    """Lehrplan wie in der Fahrschule: Tempolimit in Stufen (Start 30 km/h, +10 nach 3 sauberen Fahrten in Folge,
    -10 nach 6 sehr kurzen). Stuetzraeder weiter geglaettet nach dem Koennen (EMA 20 %, max +-0.03 je Generation)."""
    c = st.setdefault("curr", {})
    try:
        cur_assist = float((GAME / "assist.txt").read_text().strip())
    except Exception:
        cur_assist = 0.5
    ema = c.get("ema")
    ema = score if ema is None else 0.8 * ema + 0.2 * score
    c["ema"] = ema
    t_assist = float(np.clip(0.6 - 0.45 * min(ema, 2114) / 2114, 0.15, 0.6))
    assist = float(np.clip(t_assist, cur_assist - 0.03, cur_assist + 0.03))
    cap = int(c.get("cap", STAGE["start"]))
    if c.get("streak", 0) >= STAGE["need"] and cap < STAGE["max"]:
        cap += STAGE["step"]
        c["streak"] = 0
        log(f"LEHRPLAN: {STAGE['need']} saubere Fahrten in Folge -> Stufe hoch auf {cap} km/h")
    elif c.get("bad", 0) >= 6 and cap > STAGE["start"]:
        cap -= STAGE["step"]
        c["bad"] = 0
        log(f"LEHRPLAN: zu viele Fehlstarts -> Stufe zurueck auf {cap} km/h")
    c["cap"] = cap
    (GAME / "assist.txt").write_text(f"{assist:.2f}\n")
    (GAME / "maxkmh.txt").write_text(f"{cap}\n")
    return assist, cap

def gen_cycle():
    """Generationen: Champion 4 Versuche -> Herausforderer trainieren -> 4 Versuche -> Vergleich"""
    st = load_state()
    g = st.setdefault("gen", {"phase": "champ", "champ": [], "cand": [], "candidate": None, "n": 0, "seen": 0})
    eps = read_runs()
    new = eps[g["seen"]:] if g["seen"] <= len(eps) else eps
    g["seen"] = len(eps)
    want = st["champion"] if g["phase"] == "champ" else g["candidate"]
    for e in new:
        tag = "Champion" if e["model"] == st["champion"] else ("Herausforderer" if e["model"] == g["candidate"] else "alt")
        log(f"Versuch fertig: {e['model']} ({tag}) | {e['prog']:.0f} m in {e['time']:.0f} s | {e['reason']} | Punkte {ep_score(e):.0f}")
        if e["model"] != want or e["reason"].startswith(("Pruefung", "Wechsel")):   # vom Kamera-Pruefungs-Loop abgebrochen: nicht werten
            continue
        q = stage_track(st, e)
        log(f"  Spur {q['lat']:.2f} m neben der Mitte, {q['lane']:.0%} in der Spur, Crashs {q['crashes']} | "
            f"saubere Fahrten in Folge {st['curr'].get('streak', 0)}/{STAGE['need']} (Stufe {st['curr'].get('cap', STAGE['start'])} km/h)")
        g[g["phase"]].append(ep_score(e))
    key = g["phase"]
    if len(g[key]) < GEN_RUNS:
        log(f"  Generation {g['n']}: {('Champion ' + st['champion']) if key == 'champ' else ('Herausforderer ' + str(g['candidate']))} {len(g[key])}/{GEN_RUNS}")
        save_state(st); return
    if key == "champ":
        st["champion_score"] = robust(g["champ"])
        st["base"] = st["champion"]
        name = train_round(st, eps)
        if not name:
            g["champ"] = []; save_state(st); return
        g.update(phase="cand", candidate=name, cand=[])
        set_current(name)
        log(f"Generation {g['n']}: Champion {st['champion']} Schnitt {st['champion_score']:.0f} -> Herausforderer {name} faehrt jetzt {GEN_RUNS} Versuche")
    elif key == "cand" and robust(g["cand"]) > robust(g["champ"]) * 1.10:
        # vorne -> Bestaetigungsrunde: noch GEN_RUNS Versuche (an einem Tag 49 Champions = zu viel Zufall)
        g.update(phase="conf", conf=[])
        log(f"Herausforderer {g['candidate']} vorne ({robust(g['cand']):.0f} vs {robust(g['champ']):.0f}) -> Bestaetigungsrunde {GEN_RUNS} Versuche")
    else:
        cm = robust(g["champ"])
        if key == "conf":
            km = robust(g["cand"] + g["conf"])
            win = km > cm * 1.10 and robust(g["conf"]) > cm        # auch die Bestaetigung allein muss besser sein
        else:
            km = robust(g["cand"]); win = False
        if win:
            log(f"NEUER CHAMPION {g['candidate']}: {km:.0f} vs {cm:.0f} (alt {st['champion']})")
            st["history"].append({"zeit": time.time(), "champion": g["candidate"], "score": km})
            import shutil; (ROOT / "models" / "champions").mkdir(exist_ok=True)
            shutil.copy(ROOT / "models" / f"{g['candidate']}.pt", ROOT / "models" / "champions")   # JSON jederzeit aus .pt erzeugbar
            st["champion"], st["champion_score"] = g["candidate"], km
        else:
            log(f"Herausforderer {g['candidate']} verworfen: {km:.0f} vs Champion {cm:.0f}")
        assist, kmh = curriculum(st, max(cm, km))
        log(f"Lehrplan: Tempolimit jetzt {kmh} km/h (Stufe), Stuetzraeder {assist:.0%}")
        g["n"] += 1
        g.update(phase="champ", champ=[], cand=[], conf=[], candidate=None)
        (GAME / "gen.txt").write_text(f"{g['n']}\n")   # neue Startpunkte fuer die neue Generation
        set_current(st["champion"])
        log(f"Generation {g['n']}: Champion {st['champion']} faehrt {GEN_RUNS} Versuche | Stuetzraeder {assist:.0%}")
    save_state(st)
    prune(st)

def count_ends():
    return len(read_runs())          # Cache -> billig (vorher: alle 389 MB alle 2 s lesen)

def cycle():
    st = load_state()
    eps = read_runs()
    log(f"--- Runde: {len(eps)} Versuche im Protokoll, Champion {st['champion']} (Score {st['champion_score']}) ---")
    # 1. Champion-Score aktualisieren
    cs, cn = model_score(eps, st["champion"])
    if cs is not None: st["champion_score"] = cs
    # 2. Kandidat beurteilen
    if st["candidate"]:
        ks, kn = model_score(eps, st["candidate"])
        if ks is None:
            log(f"Kandidat {st['candidate']}: erst {kn} Bewertungsversuche - warte"); save_state(st); return
        if st["champion_score"] is None or ks >= st["champion_score"]:
            log(f"NEUER CHAMPION {st['candidate']}: Score {ks:.0f} vs {st['champion_score']}")
            st["history"].append({"zeit": time.time(), "champion": st["candidate"], "score": ks})
            st["champion"], st["champion_score"] = st["candidate"], ks
        else:
            log(f"Kandidat {st['candidate']} schlechter ({ks:.0f} < {st['champion_score']:.0f}) - zurueck zu {st['champion']}")
        st["candidate"] = None
    # 3. neues Modell trainieren
    name = train_round(st, eps)
    if name:
        st["candidate"] = name
        set_current(name)
        log(f"{name} ist live (Kandidat) - APEX laedt es beim naechsten Versuch")
    else:
        set_current(st["champion"])
    save_state(st)

if __name__ == "__main__":
    if "--interval" not in sys.argv:
        log(f"APEX-Selbsttraining GENERATIONEN gestartet ({GEN_RUNS} Versuche Champion / {GEN_RUNS} Herausforderer), Geraet {dev}")
        seen = count_ends()
        while True:
            try:
                n = count_ends()
                if n > seen:
                    seen = n
                    gen_cycle()
            except Exception as ex:
                log(f"FEHLER: {ex!r}")
            time.sleep(2)
    log(f"APEX-Selbsttraining gestartet, alle {INTERVAL:g} min, Geraet {dev}")
    while True:
        try:
            cycle()
        except Exception as ex:
            log(f"FEHLER: {ex!r}")
        if "--once" in sys.argv: break
        time.sleep(INTERVAL * 60)