"""Erweitert ein 40-Eingang-Modell auf v3 (68 Eingaenge) ohne Verhalten zu aendern:
neue Eingaenge bekommen Gewicht 0 -> gleiche Ausgaben, aber ab jetzt lernbar.
python src/expand_v3.py [modell]  -> neues apex_vN wird Champion
"""
import sys, json, shutil
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
argv = sys.argv[1:]
sys.argv = [sys.argv[0], "--once"]
import selftrain as S

st = S.load_state()
src = argv[0] if argv else st["champion"]
ck = torch.load(S.ROOT / "models" / f"{src}.pt", weights_only=False)
H, mu, sd = ck["H"], ck["mu"], ck["sd"]
n_old = len(mu)
assert n_old == S.NF_BASE, f"{src} hat schon {n_old} Eingaenge"
old = S.Net(n_old, H); old.load_state_dict(ck["state"])
new = S.Net(S.NF, H)
sd_new = new.state_dict()
for k, v in ck["state"].items():
    if k == "body.0.weight":                      # erste Schicht: neue Spalten = 0
        w = torch.zeros(v.shape[0], S.NF); w[:, :n_old] = v; sd_new[k] = w
    else:
        sd_new[k] = v.clone()
new.load_state_dict(sd_new)
mu2 = np.concatenate([mu, np.array(S.PAD_EXTRA + [0, 0, 0], dtype=mu.dtype)])
sd2 = np.concatenate([sd, np.ones(S.NF - n_old, dtype=sd.dtype)])
# Pruefung: gleiche Ausgabe
x = np.random.default_rng(0).normal(size=(5, n_old)).astype(np.float32) * sd + mu
x2 = S.pad_feats(x, np.zeros((5, 4), np.float32))
old.eval(); new.eval()
with torch.no_grad():
    a = torch.cat([t.unsqueeze(1) if t.dim() == 1 else t for t in old(torch.tensor((x - mu) / sd, dtype=torch.float32))], 1)
    b = torch.cat([t.unsqueeze(1) if t.dim() == 1 else t for t in new(torch.tensor((x2 - mu2) / sd2, dtype=torch.float32))], 1)
print("max Abweichung alt/neu:", float((a - b).abs().max()))
spec = json.load(open(S.ROOT / "data" / "feature_spec.json"))
spec.update(version=3, extra=["rays16 (0..1 = 0..50m)", "cars3 x (ex/50, ey/20, closing/20)", "prev st,th,br"], n_inputs=S.NF)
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
g.update(phase="champ", champ=[], cand=[], candidate=None, seen=len(S.read_runs()))
st["history"].append({"zeit": __import__("time").time(), "champion": name, "score": None, "note": f"v3-Erweiterung von {src}"})
S.save_state(st)
S.set_current(name)
print(f"{src} -> {name} (68 Eingaenge) ist Champion")
