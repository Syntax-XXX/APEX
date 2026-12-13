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
import json, sys, time, glob, datetime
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
PENALTY = {"Crash": 60, "Abflug": 60, "Getriebe": 60, "festgesteckt": 30, "zu langsam": 30}
BETA = 1.0              # Temperatur der Gewichtung (in Std-Abweichungen)
W_MAX = 20.0            # max. Gewicht pro Sample
MAX_SELF = 300_000      # nur die neuesten eigenen Samples (Speicher/Tempo)
HUMAN_SHARE = 0.3       # Anteil Elias-Daten am Gesamtgewicht (Anker gegen Verlernen)
MIN_SELF = 1500         # erst trainieren, wenn genug eigene Fahrt da ist
MIN_EVAL = 2            # Bewertungsversuche pro Modell vor Urteil
EPOCHS = 12
NF = 40

def log(m):
    line = f"{datetime.datetime.now():%H:%M:%S} {m}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    open(LOG, "a").write(line + "\n")

class Net(nn.Module):
    def __init__(s, n, H):
        super().__init__()
        s.body = nn.Sequential(nn.Linear(n, H), nn.ReLU(), nn.Dropout(0.1), nn.Linear(H, H), nn.ReLU(), nn.Dropout(0.1), nn.Linear(H, H // 2), nn.ReLU())
        s.head = nn.Linear(H // 2, 7)
    def forward(s, x):
        o = s.head(s.body(x))
        return torch.tanh(o[:, 0]), torch.sigmoid(o[:, 1]), torch.sigmoid(o[:, 2]), torch.sigmoid(o[:, 3]), o[:, 4:7]

class VNet(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x): return s.f(x)[:, 0]

def load_state():
    if STATE.exists(): return json.load(open(STATE))
    return {"champion": "apex_v1", "champion_score": None, "candidate": None, "version": 1, "history": []}

def save_state(st): json.dump(st, open(STATE, "w"), indent=1)

def set_current(name):
    (GAME / "current.txt").write_text(name + "\n")

def read_runs():
    """-> Liste von Versuchen: dict(model, eval, reason, rows: np.array [t, prog, v, st, th, br, cl, shc, f*40])"""
    eps = []
    for fn in sorted(glob.glob(str(GAME / "runs" / "run_*.csv"))):
        cur = {}
        for line in open(fn):
            p = line.rstrip("\n").split(",")
            if p[0] == "S" and len(p) == 12 + NF:
                key = (p[1], p[2])
                e = cur.setdefault(key, {"model": p[2], "eval": p[6] == "1", "rows": []})
                e["rows"].append([float(x) for x in (p[3], p[4], p[5], p[7], p[8], p[9], p[10], p[11])] + [float(x) for x in p[12:]])
            elif p[0] == "END" and len(p) >= 7:
                key = (p[1], p[2])
                e = cur.pop(key, None)
                if e and len(e["rows"]) > 5:
                    e["reason"], e["prog"], e["time"] = p[5], float(p[4]), float(p[3])
                    e["rows"] = np.array(e["rows"], dtype=np.float32)
                    eps.append(e)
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
    pen = next((v for k, v in PENALTY.items() if e["reason"].startswith(k)), 0)
    rew[-1] -= pen
    G = np.zeros_like(rew); acc = 0.0
    for i in range(len(rew) - 1, -1, -1):
        acc = rew[i] + GAMMA * acc; G[i] = acc
    return G

def export(net, mu, sd, name):
    layers = [m for m in list(net.body) + [net.head] if isinstance(m, nn.Linear)]
    out = {"mu": mu.tolist(), "sd": sd.tolist(),
           "layers": [{"W": l.weight.detach().cpu().numpy().tolist(), "b": l.bias.detach().cpu().numpy().tolist()} for l in layers],
           "spec": json.load(open(ROOT / "data" / "feature_spec.json"))}
    json.dump(out, open(ROOT / "models" / f"{name}.json", "w"))
    json.dump(out, open(GAME / f"{name}.json", "w"))

def train_round(st, eps):
    self_eps = [e for e in eps if not e["eval"]] + [e for e in eps if e["eval"]]
    Fs, A_s, Gs = [], [], []
    for e in self_eps:
        Fs.append(e["rows"][:, 8:]); A_s.append(e["rows"][:, 3:8]); Gs.append(returns(e))
    if not Fs: return None
    Fs, A_s, Gs = np.concatenate(Fs)[-MAX_SELF:], np.concatenate(A_s)[-MAX_SELF:], np.concatenate(Gs)[-MAX_SELF:]
    if len(Fs) < MIN_SELF:
        log(f"erst {len(Fs)} eigene Samples (< {MIN_SELF}) - warte"); return None
    ck = torch.load(ROOT / "models" / f"{st['champion']}.pt", weights_only=False)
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
    Xh, Yh = norm(d["F"]), torch.tensor(d["T"], dtype=torch.float32, device=dev)
    w_h = torch.full((len(Xh),), float(w_self.sum()) * HUMAN_SHARE / (1 - HUMAN_SHARE) / len(Xh), device=dev)
    Ys = torch.tensor(A_s, dtype=torch.float32, device=dev)  # st th br cl shc
    X = torch.cat([Xs, Xh]); Y = torch.cat([Ys, Yh]); W = torch.cat([w_self, w_h])
    W = W / W.mean()
    net = Net(NF, H).to(dev); net.load_state_dict(ck["state"])
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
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
    log(f"APEX-Selbsttraining gestartet, alle {INTERVAL:g} min, Geraet {dev}")
    while True:
        try:
            cycle()
        except Exception as ex:
            log(f"FEHLER: {ex!r}")
        if "--once" in sys.argv: break
        time.sleep(INTERVAL * 60)
