"""Netze verbreitern ohne Verhalten zu aendern (Net2Net-artig):
neue Neuronen bekommen zufaellige Eingangsgewichte (frische Standard-Initialisierung) und Ausgangsgewicht 0.
-> gleiche Ausgaben wie vorher, aber die neuen Neuronen sind aktiv und lernen ab dem ersten Schritt mit.

python src/widen.py [modell] [H]   -> Fahrer-Champion auf H Neuronen (Standard 1024), wird neuer Champion.
Der Kritiker wird beim Start von dauertrain automatisch auf CRIT_W verbreitert.
"""
import sys, time, shutil
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))


def _grow(w, b, out_new, in_new):
    """Linear (out_old x in_old) -> (out_new x in_new): alte Neuronen ignorieren neue Eingaenge (0),
    neue Neuronen sehen alle Eingaenge (zufaellig, Standard-Init)."""
    out_old, in_old = w.shape
    fresh = nn.Linear(in_new, out_new)
    w2 = fresh.weight.detach().clone().to(w.dtype)
    b2 = fresh.bias.detach().clone().to(b.dtype)
    w2[:out_old, :in_old] = w
    w2[:out_old, in_old:] = 0
    b2[:out_old] = b
    return w2, b2


def widen_actor_state(sd, h_old, h_new):
    """S.Net-Zustand: body.0 (H,NF), body.3 (H,H), body.6 (H/2,H), head (8,H/2)"""
    sd = {k: v.detach().cpu().clone() for k, v in sd.items()}
    nf = sd["body.0.weight"].shape[1]
    nout = sd["head.weight"].shape[0]
    plan = [("body.0", h_new, nf), ("body.3", h_new, h_new), ("body.6", h_new // 2, h_new), ("head", nout, h_new // 2)]
    for name, o, i in plan:
        sd[f"{name}.weight"], sd[f"{name}.bias"] = _grow(sd[f"{name}.weight"], sd[f"{name}.bias"], o, i)
    return sd


def widen_critic_state(sd, w_old, w_new):
    """dauertrain.Critic: q*.0 (W, NF+NA), q*.2 (W, W), q*.4 (1, W)"""
    sd = {k: v.detach().cpu().clone() for k, v in sd.items()}
    for q in ("q1", "q2"):
        n_in = sd[f"{q}.0.weight"].shape[1]
        for name, o, i in [(f"{q}.0", w_new, n_in), (f"{q}.2", w_new, w_new), (f"{q}.4", 1, w_new)]:
            sd[f"{name}.weight"], sd[f"{name}.bias"] = _grow(sd[f"{name}.weight"], sd[f"{name}.bias"], o, i)
    return sd


if __name__ == "__main__":
    argv = sys.argv[1:]
    sys.argv = [sys.argv[0], "--once"]
    import selftrain as S
    st = S.load_state()
    src = argv[0] if argv else st["champion"]
    h_new = int(argv[1]) if len(argv) > 1 else 1024
    ck = torch.load(S.ROOT / "models" / f"{src}.pt", weights_only=False)
    h_old = ck["H"]
    assert h_new > h_old, f"{src} hat schon {h_old} Neuronen"
    torch.manual_seed(int(time.time()))
    old = S.Net(S.NF, h_old); old.load_state_dict(S.upgrade_state(ck["state"])); old.eval()
    new = S.Net(S.NF, h_new); new.load_state_dict(widen_actor_state(S.upgrade_state(ck["state"]), h_old, h_new)); new.eval()
    mu, sd = np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)
    x = torch.tensor(np.random.default_rng(0).normal(size=(256, S.NF)).astype(np.float32) * 2)
    with torch.no_grad():
        dev = max(float((a - b).abs().max()) for a, b in zip(old.forward_all(x), new.forward_all(x)))
    print(f"{src}: {h_old} -> {h_new} Neuronen, max Abweichung {dev:.2e}")
    assert dev < 1e-4
    n_old = sum(p.numel() for p in old.parameters()); n_new = sum(p.numel() for p in new.parameters())
    st["version"] += 1
    name = f"apex_v{st['version']}"
    torch.save({"state": new.state_dict(), "mu": mu, "sd": sd, "H": h_new}, S.ROOT / "models" / f"{name}.pt")
    S.export(new, mu, sd, name)
    (S.ROOT / "models" / "champions").mkdir(exist_ok=True)
    shutil.copy(S.ROOT / "models" / f"{name}.pt", S.ROOT / "models" / "champions")
    st["champion"], st["base"], st["champion_score"] = name, name, None
    g = st.setdefault("gen", {})
    g.update(phase="champ", champ=[], cand=[], conf=[], candidate=None, seen=len(S.read_runs()))
    st["history"].append({"zeit": time.time(), "champion": name, "score": None, "note": f"verbreitert {src} {h_old}->{h_new}"})
    S.save_state(st)
    S.set_current(name)
    S.log(f"GROESSERES NETZ: {src} -> {name} | Fahrer {h_old}->{h_new} Neuronen ({n_old/1e6:.2f} -> {n_new/1e6:.2f} Mio Parameter), Verhalten gleich")
    print(f"{name} ist Champion ({n_new/1e6:.2f} Mio Parameter)")
