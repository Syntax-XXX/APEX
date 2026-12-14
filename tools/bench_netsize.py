"""Misst TD3-Schritte/s auf der P100 fuer verschiedene Fahrer-/Kritiker-Groessen (Batch 4096, wie dauertrain)."""
import sys, time
import torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, "src"); sys.argv = ["x", "--once"]
import selftrain as S

dev = torch.device("cuda:1")
NF, NA, B = S.NF, 5, 4096


def critic(W, depth):
    def mk():
        L = [nn.Linear(NF + NA, W), nn.ReLU()]
        for _ in range(depth - 1):
            L += [nn.Linear(W, W), nn.ReLU()]
        return nn.Sequential(*L, nn.Linear(W, 1))
    return nn.ModuleList([mk(), mk()]).to(dev)


def bench(H, W, depth, n=25):
    actor = S.Net(NF, H).to(dev); actor_t = S.Net(NF, H).to(dev)
    c = critic(W, depth); ct = critic(W, depth)
    oa = torch.optim.Adam(actor.parameters(), 3e-5); oc = torch.optim.Adam(c.parameters(), 3e-4)
    x = torch.randn(B, NF, device=dev); a = torch.rand(B, NA, device=dev); r = torch.randn(B, device=dev)
    def step(k):
        with torch.no_grad():
            o = actor_t.forward_all(x); a2 = torch.stack([o[0], o[1], o[2], o[3], o[5]], 1)
            z2 = torch.cat([x, a2], 1); y = r + 0.97 * torch.min(ct[0](z2)[:, 0], ct[1](z2)[:, 0])
        z = torch.cat([x, a], 1)
        lc = Fn.smooth_l1_loss(c[0](z)[:, 0], y) + Fn.smooth_l1_loss(c[1](z)[:, 0], y)
        oc.zero_grad(); lc.backward(); oc.step()
        if k % 2 == 0:
            o = actor.forward_all(x); pa = torch.stack([o[0], o[1], o[2], o[3], o[5]], 1)
            la = -c[0](torch.cat([x, pa], 1)).mean() + ((pa - a) ** 2).mean()
            oa.zero_grad(); la.backward(); oa.step()
    for k in range(5): step(k)
    torch.cuda.synchronize(dev); t = time.time()
    for k in range(n): step(k)
    torch.cuda.synchronize(dev)
    return n / (time.time() - t)


for H, W, d in [(256, 256, 2), (512, 512, 2), (512, 1024, 2), (512, 1024, 3), (768, 1024, 3), (1024, 1024, 3), (1024, 2048, 3)]:
    print(f"Fahrer {H:4d} | Kritiker {W:4d} x {d} Schichten: {bench(H, W, d):6.1f} Schritte/s", flush=True)
print("Speicher max", round(torch.cuda.max_memory_allocated(dev) / 1e9, 2), "GB")
