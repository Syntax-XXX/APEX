"""APEX Dauer-Trainer (TD3+BC, off-policy) - die P100 rechnet ununterbrochen.

- Replay-Speicher: ALLE eigenen Fahrten (apex/runs) als Uebergaenge (s, a, r, s', done), alle 60 s nachgeladen
- Zwei Kritiker Q(s,a) lernen, was eine Aktion in einer Situation langfristig bringt
- Der Fahrer (Actor) wird zu Aktionen mit hohem Q gezogen, bleibt aber nahe an echten Daten (BC-Term)
  + Elias' Fahrten als Anker
- Generationen bleiben: Champion 6 Versuche -> aktueller Dauer-Stand wird Herausforderer -> 6 Versuche -> Vergleich.
  Verliert er, wird der Fahrer auf den Champion zurueckgesetzt (Kritiker behalten ihr Wissen).
python src/dauertrain.py
"""
import sys, os, time, json, copy, subprocess
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).parent))
sys.argv = [sys.argv[0], "--once"] + sys.argv[1:]
import selftrain as S   # Netz, Export, Generationen-Logik, Log

dev = S.dev
NF = S.NF
GAMMA = 0.97
BATCH = 2048           # mit dem grossen Kritiker: halber Batch = doppelt so viele Lernschritte
CRIT_W = 1024          # Kritiker-Breite (vorher 256) - laeuft nur auf der P100
ALPHA = 2.5            # TD3+BC: Gewicht Q gegen Nachahmung
HUMAN_W = 0.5          # Gewicht Elias-Daten im Actor
POLICY_DELAY = 2
CRASH_EV_PEN = 40      # Selbstbefreiung: Strafe pro Crash-Ereignis (Versuch laeuft weiter)
NSTEP = 3              # n-Schritt-Lernen: Belohnungen 3 Schritte (0,3 s) zusammen -> schnellere Rueckmeldung
TAU = 0.005
RELOAD_S = 300              # Replay-Neuaufbau dauert 1,5-5 min (Kamera-Training verdraengt den Datei-Cache) -> seltener
NA = 5                 # Aktionen: st, th, br, cl, rueckwaerts (v4)
LO = torch.tensor([-1, 0, 0, 0, 0], device=dev, dtype=torch.float32)
HI = torch.tensor([1, 1, 1, 1, 1], device=dev, dtype=torch.float32)


class Critic(nn.Module):
    def __init__(s, width=None):
        super().__init__()
        W = width or CRIT_W
        mk = lambda: nn.Sequential(nn.Linear(NF + NA, W), nn.ReLU(), nn.Linear(W, W), nn.ReLU(), nn.Linear(W, 1))
        s.q1, s.q2 = mk(), mk()
    def forward(s, x, a):
        z = torch.cat([x, a], 1)
        return s.q1(z)[:, 0], s.q2(z)[:, 0]


def act5(net, x):
    st, th, br, cl, sh, rv = net.forward_all(x)
    return torch.stack([st, th, br, cl, rv], 1), sh


def expand_critic_state(sd, nf_old=None):
    """alter Kritiker (nf_old Merkmale, 4|5 Aktionen) -> NF Merkmale + NA Aktionen.
    Neue Spalten Gewicht 0 = gleiches Q, Wissen bleibt. Aktions-Spalten wandern hinter die neuen Merkmale."""
    nf_old = NF if nf_old is None else nf_old
    sd = dict(sd)
    for k in ("q1.0.weight", "q2.0.weight"):
        w = sd[k]
        if w.shape[1] < NF + NA:
            na_old = w.shape[1] - nf_old
            w2 = torch.zeros(w.shape[0], NF + NA, dtype=w.dtype, device=w.device)
            w2[:, :nf_old] = w[:, :nf_old]
            w2[:, NF:NF + na_old] = w[:, nf_old:]
            sd[k] = w2
    return sd


def lane_penalty(lat):
    """Strafe je Moment fuer den Abstand zur Spurmitte (m): linear ab 0 (vorher erst ab 1 m)."""
    return 0.15 * np.asarray(lat, dtype=np.float64)


def build_replay(mu, sd):
    eps = S.read_runs()
    X, A, R, X2, D, SH, PR, GN = [], [], [], [], [], [], [], []
    for e in eps:
        r = e["rows"]
        if len(r) < 3:
            continue
        prog = r[:, 1]
        rew = np.diff(prog, append=prog[-1])
        lat = np.abs(r[:, 8 + 37] * 5)
        dst = np.abs(np.diff(r[:, 3], prepend=r[0, 3]))
        rew = rew - lane_penalty(lat) - 1.5 * dst      # jeder cm neben der Spurmitte kostet (so genau wie moeglich)
        rew = rew - 0.4 * (r[:, 8 + 37] * 5 < -3.0)   # Gegenfahrbahn kostet
        evr = e.get("ev")
        if evr is not None and len(evr) == len(r):
            rew = rew - CRASH_EV_PEN * evr                 # Crash ohne Versuchs-Ende: Strafe genau dort
        pen = next((v for k, v in S.PENALTY.items() if e["reason"].startswith(k)), 0)
        rew[-1] -= pen
        if e["reason"].startswith("Runde"):
            rew[-1] += 100
        term = 0 if e["reason"].startswith(("keine Route", "Zeitlimit")) else 1   # Zeitlimit = kein echtes Ende
        f = r[:, 8:]
        # n-Schritt-Rueckgabe: Rn = r_t + g r_t+1 + g^2 r_t+2, Ziel-Zustand t+n, Abzinsung g^k
        T = len(r); ar = np.arange(T)
        Rn = np.zeros(T); disc = np.ones(T); nxt = ar.copy(); alive = np.ones(T, bool)
        for k in range(NSTEP):
            valid = alive & (ar + k <= T - 1)
            j = np.minimum(ar + k, T - 1)
            Rn += np.where(valid, disc * rew[j], 0.0)
            disc = np.where(valid, disc * GAMMA, disc)
            nxt = np.where(valid, np.minimum(j + 1, T - 1), nxt)
            alive = valid & (ar + k < T - 1)
        done = np.where(ar + NSTEP - 1 >= T - 1, term, 0).astype(np.float64)
        # Prioritaet: die letzten 3 s vor einem Fehler 4x so oft ueben
        pr = np.ones(len(r))
        if pen > 0:
            pr[max(0, len(r) - 30):] = 4.0
        rv = e.get("rv")
        rv = rv if rv is not None and len(rv) == len(r) else np.zeros(len(r), np.float32)
        pr[rv > 0.5] *= 3.0                       # seltene Rueckwaerts-Momente oefter ueben
        ev = e.get("ev")
        if ev is not None and len(ev) == len(r) and ev.any():
            for i in np.nonzero(ev > 0)[0]:
                pr[max(0, i - 30):i + 1] = 4.0    # die 3 s vor einem Crash oefter ueben
        X.append(f); X2.append(f[nxt]); A.append(np.column_stack([r[:, 3:7], rv])); R.append(Rn); D.append(done); SH.append(r[:, 7]); PR.append(pr); GN.append(disc)
    if not X:
        return None, len(eps)
    cat = lambda L: np.concatenate(L).astype(np.float32)
    norm = lambda f: torch.tensor(np.clip((f - mu) / sd, -10, 10), dtype=torch.float32, device=dev)
    X, X2 = cat(X), cat(X2)
    return dict(x=norm(X), x2=norm(X2), a=torch.tensor(cat(A), device=dev), r=torch.tensor(cat(R), device=dev),
                d=torch.tensor(cat(D), device=dev), sh=torch.tensor(cat(SH), device=dev).long(),
                p=torch.tensor(cat(PR), device=dev), g=torch.tensor(cat(GN), device=dev)), len(eps)


def main():
    st = S.load_state()
    ck = torch.load(S.ROOT / "models" / f"{st['champion']}.pt", weights_only=False)
    mu, sd, H = ck["mu"], np.maximum(ck["sd"], 0.1), ck["H"]   # Mindest-Streuung: seltene Eingaenge explodieren sonst
    actor = S.Net(NF, H).to(dev); actor.load_state_dict(S.upgrade_state(ck["state"]))
    actor_t = copy.deepcopy(actor)
    critic = Critic().to(dev)
    CK = S.ROOT / "models" / "critic.pt"            # Kritiker ueberlebt Neustarts
    if CK.exists():
        try:
            c = torch.load(CK, weights_only=False)
            if c.get("nf") in (NF, S.NF_V3) and c.get("nstep") == NSTEP:
                cs = expand_critic_state(c["state"], nf_old=c["nf"])
                w_old = cs["q1.0.weight"].shape[0]
                if w_old < CRIT_W:
                    import widen
                    cs = widen.widen_critic_state(cs, w_old, CRIT_W)
                    S.log(f"Kritiker verbreitert {w_old} -> {CRIT_W} Neuronen (Wissen bleibt)")
                critic.load_state_dict(cs); S.log("Kritiker geladen (Wissen von vorher)")
        except Exception as ex:
            S.log(f"Kritiker nicht ladbar ({ex!r}) - neu")
    critic_t = copy.deepcopy(critic)
    oa = torch.optim.Adam(actor.parameters(), 3e-5)
    oc = torch.optim.Adam(critic.parameters(), 3e-4)
    t_save = time.time()
    hd = np.load(S.ROOT / "data" / "dataset.npz")
    Xh = torch.tensor(np.clip((S.pad_feats(hd["F"], hd["T"]) - mu) / sd, -10, 10), dtype=torch.float32, device=dev)
    Yh = torch.tensor(hd["T"], dtype=torch.float32, device=dev)
    ce = nn.CrossEntropyLoss()

    # Generationen-Logik von selftrain nutzen, Herausforderer = aktueller Dauer-Stand
    def snapshot(stt, eps):
        stt["version"] += 1
        name = f"apex_v{stt['version']}"
        torch.save({"state": actor.state_dict(), "mu": mu, "sd": sd, "H": H}, S.ROOT / "models" / f"{name}.pt")   # sd inkl. Boden
        actor.eval(); S.export(actor, mu, sd, name); actor.train()
        S.log(f"Dauer-Stand nach {steps} Schritten -> Herausforderer {name} | Q-Fehler {lc_avg:.3f}")
        return name
    S.train_round = snapshot

    S.log(f"APEX DAUER-TRAINER (TD3+BC) gestartet auf {dev}, Fahrer ab {st['champion']}")
    rb, n_eps = build_replay(mu, sd)
    last_reload, last_check, steps, lc_avg = time.time(), 0, 0, 0.0
    seen_ends = S.count_ends()
    t_rate, s_rate = time.time(), 0
    t_status, t_start, gpu = 0, time.time(), None
    def write_status():
        nonlocal gpu
        try:
            gpu = subprocess.run(["nvidia-smi", "-i", "1", "--query-gpu=utilization.gpu,temperature.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            pass
        stt = S.load_state(); g = stt.get("gen", {})
        hist = [h for h in stt.get("history", []) if h.get("score")]
        try: n_hot = sum(1 for _ in open(S.GAME / "hotspots.csv"))
        except Exception: n_hot = 0
        out = {"steps": steps, "rate": round(s_rate), "qerr": round(lc_avg, 3), "moments": int(len(rb["x"])) if rb else 0,
               "episodes": n_eps, "champion": stt["champion"], "champScore": stt.get("champion_score"),
               "gen": g.get("n", 0), "phase": g.get("phase"), "candidate": g.get("candidate"),
               "champRuns": [round(x) for x in g.get("champ", [])], "candRuns": [round(x) for x in g.get("cand", [])],
               "genRuns": S.GEN_RUNS, "nChampions": len(hist), "bestScore": max([h["score"] for h in hist], default=None),
               "gpu": gpu, "hotspots": n_hot, "uptime": round(time.time() - t_start), "time": time.strftime("%H:%M:%S"), "ts": int(time.time())}
        tmp = S.GAME / "train_status.json.tmp"
        tmp.write_text(json.dumps(out)); tmp.replace(S.GAME / "train_status.json")
    while True:
        if STOP[0]:                                   # SIGTERM: Kritiker sichern, dann sauber beenden
            if "lc" in locals() and torch.isfinite(lc):
                torch.save({"state": critic.state_dict(), "nf": NF, "nstep": NSTEP, "na": NA, "w": CRIT_W}, CK)
            S.log(f"DAUER-TRAINER beendet (Kritiker gespeichert, {steps} Schritte)")
            sys.exit(0)
        if time.time() - t_status > 10:
            t_status = time.time()
            try: write_status()
            except Exception as ex: S.log(f"Status-Datei: {ex!r}")
        # --- neue Daten / Generationen
        if time.time() - last_check > 2:
            last_check = time.time()
            n = S.count_ends()
            if n > seen_ends:
                seen_ends = n
                before = S.load_state()
                S.gen_cycle()
                after = S.load_state()
                gb, ga = before.get("gen", {}), after.get("gen", {})
                if gb.get("phase") in ("cand", "conf") and ga.get("phase") == "champ" and after["champion"] == before["champion"]:
                    # Herausforderer verloren -> Fahrer zurueck auf Champion
                    c2 = torch.load(S.ROOT / "models" / f"{after['champion']}.pt", weights_only=False)
                    actor.load_state_dict(S.upgrade_state(c2["state"])); actor_t.load_state_dict(S.upgrade_state(c2["state"]))
                    S.log(f"Fahrer zurueckgesetzt auf Champion {after['champion']} (Kritiker behalten Wissen)")
        if time.time() - last_reload > RELOAD_S or rb is None:
            last_reload = time.time()
            rb = None                                  # alten Replay erst freigeben (sonst kurz doppelt im Speicher)
            torch.cuda.empty_cache()                   # ... und Reserve zurueckgeben: die P100 teilt sich das Kamera-Netz
            rb, n_eps = build_replay(mu, sd)
            torch.cuda.empty_cache()
            if rb is None:
                time.sleep(5); continue
            S.log(f"Replay: {len(rb['x'])} Momente aus {n_eps} Versuchen | {s_rate:.0f} Schritte/s auf der P100")
        # --- Kritiker-Schritt
        N = len(rb["x"])
        i = torch.multinomial(rb["p"], BATCH, replacement=True)
        x, a, r, x2, d, gn = rb["x"][i], rb["a"][i], rb["r"][i], rb["x2"][i], rb["d"][i], rb["g"][i]
        with torch.no_grad():
            a2, _ = act5(actor_t, x2)
            a2 = torch.max(torch.min(a2 + (0.1 * torch.randn_like(a2)).clamp(-0.25, 0.25), HI), LO)
            q1t, q2t = critic_t(x2, a2)
            y = r + gn * (1 - d) * torch.min(q1t, q2t)
        q1, q2 = critic(x, a)
        y = y.clamp(-300, 300)
        lc = Fn.smooth_l1_loss(q1, y) + Fn.smooth_l1_loss(q2, y)
        oc.zero_grad(); lc.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 10); oc.step()
        lc_avg = 0.99 * lc_avg + 0.01 * lc.item()
        # --- Fahrer-Schritt
        if steps % POLICY_DELAY == 0:
            pa, psh = act5(actor, x)
            q = critic.q1(torch.cat([x, pa], 1))[:, 0]
            lam = ALPHA / q.abs().mean().detach().clamp(min=1e-3)
            w = torch.tensor([2.0, 1, 1, 1], device=dev)
            w5 = torch.tensor([2.0, 1, 1, 1, 1], device=dev)
            bc = (((pa - a) ** 2) * w5).mean()
            j = torch.randint(0, len(Xh), (BATCH // 2,), device=dev)
            ha, hsh = act5(actor, Xh[j])
            hbc = (((ha[:, :4] - Yh[j, :4]) ** 2) * w).mean() + 0.3 * ce(hsh, Yh[j, 4].long())
            la = -lam * q.mean() + bc + 0.3 * ce(psh, rb["sh"][i]) + HUMAN_W * hbc
            oa.zero_grad(); la.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 5); oa.step()
            with torch.no_grad():
                for p, pt in zip(actor.parameters(), actor_t.parameters()): pt.mul_(1 - TAU).add_(TAU * p)
                for p, pt in zip(critic.parameters(), critic_t.parameters()): pt.mul_(1 - TAU).add_(TAU * p)
        steps += 1
        if steps % 500 == 0 and (not torch.isfinite(lc) or any(not torch.isfinite(p).all() for p in actor.parameters())):
            S.log("WARNUNG: Training instabil (NaN) - Fahrer + Kritiker zurueck auf Champion")
            c2 = torch.load(S.ROOT / "models" / f"{S.load_state()['champion']}.pt", weights_only=False)
            actor.load_state_dict(S.upgrade_state(c2["state"])); actor_t.load_state_dict(S.upgrade_state(c2["state"]))
            critic = Critic().to(dev); critic_t = copy.deepcopy(critic); oc = torch.optim.Adam(critic.parameters(), 3e-4)
            oa = torch.optim.Adam(actor.parameters(), 3e-5)
        if steps % 2000 == 0:
            s_rate = 2000 / (time.time() - t_rate); t_rate = time.time()
            if time.time() - t_save > 300 and torch.isfinite(lc):
                t_save = time.time()
                torch.save({"state": critic.state_dict(), "nf": NF, "nstep": NSTEP, "na": NA, "w": CRIT_W}, CK)


STOP = [False]

if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGTERM, lambda *a: STOP.__setitem__(0, True))
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 10)   # Spiel-Physik hat Vorrang vor dem Trainer
    except Exception:
        pass
    while True:
        try:
            main()
        except Exception as ex:
            import traceback
            S.log(f"FEHLER: {ex!r} {traceback.format_exc()[-300:]}")
            time.sleep(10)
