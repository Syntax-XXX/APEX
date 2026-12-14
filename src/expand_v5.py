"""Erweitert den Champion auf v5 (100 Eingaenge, 8 Ausgaenge) ohne Verhalten zu aendern:
neue Eingaenge (16 Zwischen-Fuehler + Auto-Radar 16 Sektoren) und der Rueckwaerts-Ausgang bekommen Gewicht 0.
python src/expand_v5.py [modell]  -> neues apex_vN wird Champion
"""
import sys, json, shutil, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
argv = sys.argv[1:]
sys.argv = [sys.argv[0], "--once"]
import selftrain as S

st = S.load_state()
src = argv[0] if argv else st["champion"]
ck = torch.load(S.ROOT / "models" / f"{src}.pt", weights_only=False)
H, mu, sd = ck["H"], np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)
n_old = len(mu)
assert n_old == S.NF_V3, f"{src} hat {n_old} Eingaenge (erwartet {S.NF_V3})"
state = S.upgrade_state(ck["state"])                         # 7 -> 8 Ausgaenge
old = S.Net(n_old, H); old.load_state_dict(state)
new = S.Net(S.NF, H)
sd_new = new.state_dict()
for k, v in state.items():
    if k == "body.0.weight":                                  # erste Schicht: neue Spalten = 0
        w = torch.zeros(v.shape[0], S.NF); w[:, :n_old] = v; sd_new[k] = w
    else:
        sd_new[k] = v.clone()
new.load_state_dict(sd_new)

# Normierung der neuen Eingaenge aus echten (aufgefuellten) Daten
eps = S.read_runs()
R = np.concatenate([e["rows"][:, 8:] for e in eps[-800:]])
mu_x = R[:, n_old:S.NF].mean(0).astype(np.float32)
sd_x = np.maximum(R[:, n_old:S.NF].std(0), 0.1).astype(np.float32)
mu2, sd2 = np.concatenate([mu, mu_x]), np.concatenate([sd, sd_x])
print(f"Normierung neu: Fuehler mu {mu_x[:16].mean():.2f} | Radar mu {mu_x[16:].mean():.3f} (aus {len(R)} Momenten)")

# Pruefung: gleiche Ausgaben, egal was die neuen Eingaenge zeigen
x = (np.random.default_rng(0).normal(size=(64, n_old)) * sd + mu).astype(np.float32)
x2 = np.hstack([x, np.random.default_rng(1).uniform(0, 1, size=(64, S.NF - n_old)).astype(np.float32)])
old.eval(); new.eval()
with torch.no_grad():
    a = old.forward_all(torch.tensor((x - mu) / sd))
    b = new.forward_all(torch.tensor((x2 - mu2) / sd2))
dev = max(float((u - v).abs().max()) for u, v in zip(a, b))
print("max Abweichung alt/neu:", dev)
assert dev < 1e-5

spec = json.load(open(S.ROOT / "data" / "feature_spec.json"))
spec.update(version=5, n_inputs=S.NF,
            extra=spec.get("extra", [])[:3] + ["rays16b (Zwischen-Fuehler, Winkel (i+0.5)*22.5 Grad)",
                                                 "radar16 (naechstes Fahrzeug je 22.5-Grad-Sektor, 0..1 = 0..50 m)"],
            outputs=["steer", "throttle", "brake", "clutch", "shift_down", "shift_hold", "shift_up", "reverse"])
json.dump(spec, open(S.ROOT / "data" / "feature_spec.json", "w"))
st["version"] += 1
name = f"apex_v{st['version']}"
torch.save({"state": new.state_dict(), "mu": mu2, "sd": sd2, "H": H}, S.ROOT / "models" / f"{name}.pt")
S.export(new, mu2, sd2, name)
(S.ROOT / "models" / "champions").mkdir(exist_ok=True)
for ext in (".pt", ".json"):
    shutil.copy(S.ROOT / "models" / f"{name}{ext}", S.ROOT / "models" / "champions")
st["champion"], st["base"], st["champion_score"] = name, name, None
g = st.setdefault("gen", {})
g.update(phase="champ", champ=[], cand=[], conf=[], candidate=None, seen=len(eps))
st["history"].append({"zeit": time.time(), "champion": name, "score": None, "note": f"v5-Erweiterung von {src}"})
S.save_state(st)
S.set_current(name)
(S.GAME / "champion.txt").write_text(name + "\n")
S.log(f"v5: {src} -> {name} (100 Eingaenge: 32 Fuehler rundherum + Auto-Radar, Rueckwaerts-Ausgang) ist Champion")
print(f"{src} -> {name} ist Champion")
