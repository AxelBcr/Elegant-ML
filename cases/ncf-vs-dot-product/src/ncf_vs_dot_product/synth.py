"""Synthetic study of Rendle et al. Sec. 4 (`approx_dot.py`): labels from a dot product plus noise, an MLP of widths
[2dw, dw, dw/2] trained to approximate it, and the bilinear control of ablation A10."""

import math

import numpy as np
import torch
import torch.nn as nn

SIGMA_LABEL, SIGMA_Y = 0.85, 1.13


def sigma_emb(d):
    """Var(y) = sigma_label^2 + d sigma_emb^4 = 1.13^2."""
    return ((SIGMA_Y ** 2 - SIGMA_LABEL ** 2) / d) ** 0.25


def generate(d, M, rng, per_user=100, n_fresh=100_000):
    """Users and items (N = M), 100 M distinct pairs split 90 / 10, and a fresh set with new embeddings per tuple."""
    s = sigma_emb(d)
    P = rng.normal(0.0, s, (M, d)).astype(np.float32)
    Q = rng.normal(0.0, s, (M, d)).astype(np.float32)
    flat = rng.choice(M * M, per_user * M, replace=False)
    u, i = (flat // M).astype(np.int64), (flat % M).astype(np.int64)
    y = (np.einsum("ij,ij->i", P[u], Q[i], dtype=np.float64) + rng.normal(0.0, SIGMA_LABEL, len(u))).astype(np.float32)
    n_train = int(0.9 * len(u))
    fp = rng.normal(0.0, s, (n_fresh, d)).astype(np.float32)
    fq = rng.normal(0.0, s, (n_fresh, d)).astype(np.float32)
    fy = (np.einsum("ij,ij->i", fp, fq, dtype=np.float64) + rng.normal(0.0, SIGMA_LABEL, n_fresh)).astype(np.float32)
    return {"P": P, "Q": Q, "train": (u[:n_train], i[:n_train], y[:n_train]),
            "test": (u[n_train:], i[n_train:], y[n_train:]), "fresh": (fp, fq, fy)}


class DotMLP(nn.Module):
    def __init__(self, d, w):
        super().__init__()
        widths = [2 * d, 2 * d * w, d * w, d * w // 2]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths[:-1], widths[1:]))
        self.out = nn.Linear(widths[-1], 1)
        for lin in [*self.layers, self.out]:  # tf.keras defaults: Glorot-uniform weights, zero biases
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, p, q):
        x = torch.cat([p, q], 1)
        for lin in self.layers:
            x = torch.relu(lin(x))
        return self.out(x).squeeze(1)


class Bilinear(nn.Module):
    """p' W q + c, W initialised with Glorot-uniform like the MLP's layers."""

    def __init__(self, d):
        super().__init__()
        self.W = nn.Parameter(torch.empty(d, d))
        nn.init.xavier_uniform_(self.W)
        self.c = nn.Parameter(torch.zeros(1))

    def forward(self, p, q):
        return ((p @ self.W) * q).sum(1) + self.c


def fit(model, data, rng, epochs=32, batch=256, lr=1e-3):
    """Adam (tf.keras defaults, eps 1e-7) on the squared loss; final weights kept."""
    P, Q = torch.from_numpy(data["P"]), torch.from_numpy(data["Q"])
    u, i, y = (torch.from_numpy(a) for a in data["train"])
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-7)
    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(len(u)))
        for a in range(0, len(u), batch):
            idx = order[a:a + batch]
            opt.zero_grad(set_to_none=False)
            loss = ((model(P[u[idx]], Q[i[idx]]) - y[idx]) ** 2).mean()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def approx_error(model, p, q, y, batch=1 << 15):
    """RMSE of the model minus RMSE of the exact dot product on the same tuples."""
    p, q = torch.as_tensor(p), torch.as_tensor(q)
    pred = torch.cat([model(p[a:a + batch], q[a:a + batch]) for a in range(0, len(p), batch)]).double().numpy()
    dot = np.einsum("ij,ij->i", p.numpy(), q.numpy(), dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return math.sqrt(np.mean((pred - y) ** 2)) - math.sqrt(np.mean((dot - y) ** 2))


def run_cell(d, M, w, seed_seq, epochs=32, model="mlp"):
    """One repeat of one cell: returns the approximation error on the test and fresh sets."""
    rng = np.random.Generator(np.random.PCG64(seed_seq))
    torch.manual_seed(int(seed_seq.generate_state(1)[0]))
    data = generate(d, M, rng)
    net = DotMLP(d, w) if model == "mlp" else Bilinear(d)
    fit(net, data, rng, epochs=epochs)
    tu, ti, ty = data["test"]
    P, Q = data["P"], data["Q"]
    return {"test": approx_error(net, P[tu], Q[ti], ty), "fresh": approx_error(net, *data["fresh"])}
