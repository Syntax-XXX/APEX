"""Imitation Learning: MLP lernt Lenkung/Gas/Bremse + Schalten aus dataset.npz.
Exportiert Gewichte als JSON fuer apex.lua (Forward-Pass im Spiel).
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else ("cuda" if torch.cuda.is_available() else "cpu"))

d = np.load(ROOT / "data" / "dataset.npz")
F, T, G = d["F"], d["T"], d["G"]
# zeitlich getrennte Validierung: jeder 5. 20-s-Block
ug = np.unique(G)
rng = np.random.default_rng(0)
val_groups = set(rng.choice(ug, size=max(1, len(ug) // 5), replace=False).tolist())
vmask = np.array([g in val_groups for g in G])
mu, sd = F[~vmask].mean(0), F[~vmask].std(0) + 1e-6

def tens(m):
    return (torch.tensor((F[m] - mu) / sd, device=dev), torch.tensor(T[m], device=dev))
Xtr, Ytr = tens(~vmask); Xva, Yva = tens(vmask)
print(f"Geraet {dev} | train {len(Xtr)} | val {len(Xva)} | features {F.shape[1]}")

H = int(sys.argv[1]) if len(sys.argv) > 1 else 256
class Net(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.body = nn.Sequential(nn.Linear(n, H), nn.ReLU(), nn.Dropout(0.1), nn.Linear(H, H), nn.ReLU(), nn.Dropout(0.1), nn.Linear(H, H // 2), nn.ReLU())
        s.head = nn.Linear(H // 2, 7)  # steer, throttle, brake, clutch, shift x3
    def forward(s, x):
        o = s.head(s.body(x))
        return torch.tanh(o[:, 0]), torch.sigmoid(o[:, 1]), torch.sigmoid(o[:, 2]), torch.sigmoid(o[:, 3]), o[:, 4:7]

net = Net(F.shape[1]).to(dev)
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60)
cnt = torch.bincount(Ytr[:, 4].long(), minlength=3).float()
cw = (cnt.sum() / (3 * cnt.clamp(min=1))).clamp(max=30)
ce = nn.CrossEntropyLoss(weight=cw)

def loss_fn(X, Y):
    st, th, br, cl, sh = net(X)
    l = 2.0 * ((st - Y[:, 0]) ** 2).mean() + ((th - Y[:, 1]) ** 2).mean() + ((br - Y[:, 2]) ** 2).mean() + ((cl - Y[:, 3]) ** 2).mean()
    return l + 0.3 * ce(sh, Y[:, 4].long()), (st, th, br, cl, sh)

best, t0 = 1e9, time.time()
for ep in range(60):
    net.train()
    perm = torch.randperm(len(Xtr), device=dev)
    for b in range(0, len(Xtr), 512):
        i = perm[b:b + 512]
        x = Xtr[i] + 0.02 * torch.randn_like(Xtr[i])  # leichtes Rauschen = robuster
        l, _ = loss_fn(x, Ytr[i])
        opt.zero_grad(); l.backward(); opt.step()
    sched.step()
    net.eval()
    with torch.no_grad():
        lv, (st, th, br, cl, sh) = loss_fn(Xva, Yva)
        mae_cl = (cl - Yva[:, 3]).abs().mean().item()
        mae_st = (st - Yva[:, 0]).abs().mean().item()
        mae_th = (th - Yva[:, 1]).abs().mean().item()
        mae_br = (br - Yva[:, 2]).abs().mean().item()
        pred = sh.argmax(1); y = Yva[:, 4].long()
        shift_rec = [((pred == c) & (y == c)).sum().item() / max(1, (y == c).sum().item()) for c in (0, 2)]
    score = 2 * mae_st + mae_th + mae_br + mae_cl + 0.15 * (2 - shift_rec[0] - shift_rec[1])
    if score < best:
        best = score
        torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "H": H}, ROOT / "models" / "apex_v1.pt")
    if ep % 10 == 9 or ep == 0:
        print(f"ep {ep+1:3d} val {lv.item():.4f} | Fehler Lenkung {mae_st:.3f} Gas {mae_th:.3f} Bremse {mae_br:.3f} Kupplung {mae_cl:.3f} | Schalten erkannt runter {shift_rec[0]:.0%} hoch {shift_rec[1]:.0%}")
print(f"fertig in {time.time()-t0:.0f}s, bester Score {best:.4f}")

# Export fuer Lua
ck = torch.load(ROOT / "models" / "apex_v1.pt", weights_only=False)
net.load_state_dict(ck["state"])
layers = [m for m in list(net.body) + [net.head] if isinstance(m, nn.Linear)]  # Dropout faellt im Export weg
out = {"mu": mu.tolist(), "sd": sd.tolist(),
       "layers": [{"W": l.weight.detach().cpu().numpy().tolist(), "b": l.bias.detach().cpu().numpy().tolist()} for l in layers],
       "spec": json.load(open(ROOT / "data" / "feature_spec.json"))}
json.dump(out, open(ROOT / "models" / "apex_v1.json", "w"))
print("exportiert: models/apex_v1.json")
