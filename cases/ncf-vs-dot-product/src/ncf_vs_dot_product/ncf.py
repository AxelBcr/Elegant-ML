"""GMF, MLP and NeuMF of He et al. (2017) in PyTorch, rebuilt from `GMF.py`, `MLP.py` and `NeuMF.py` (commit 4aab159)
with Dacrema et al.'s NeuMF configuration; also MF trained with the NCF recipe (ablation A2)."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .evaluate import evaluate_pairs


def _embedding(n, k):
    e = nn.Embedding(n, k)  # dense gradients: Adam's moments move every row at every step, as in Keras
    nn.init.normal_(e.weight, 0.0, 0.01)
    return e


def _hidden(a, b):
    lin = nn.Linear(a, b)
    nn.init.xavier_uniform_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


def _head(a):
    lin = nn.Linear(a, 1)
    bound = math.sqrt(3.0 / a)  # Keras 1 lecun_uniform
    nn.init.uniform_(lin.weight, -bound, bound)
    nn.init.zeros_(lin.bias)
    return lin


class GMFBody(nn.Module):
    def __init__(self, n_users, n_items, k):
        super().__init__()
        self.P, self.Q = _embedding(n_users, k), _embedding(n_items, k)
        self.width = k

    def forward(self, u, i):
        return self.P(u) * self.Q(i)


class MLPBody(nn.Module):
    """layers[0] is the concatenation width (embeddings of layers[0] // 2 per side), then ReLU layers."""

    def __init__(self, n_users, n_items, layers):
        super().__init__()
        self.P, self.Q = _embedding(n_users, layers[0] // 2), _embedding(n_items, layers[0] // 2)
        self.hidden = nn.ModuleList(_hidden(a, b) for a, b in zip(layers[:-1], layers[1:]))
        self.width = layers[-1]

    def forward(self, u, i):
        x = torch.cat([self.P(u), self.Q(i)], 1)
        for lin in self.hidden:
            x = F.relu(lin(x))
        return x


class NCF(nn.Module):
    """Bodies concatenated, then one logistic output: GMF = [GMFBody], MLP = [MLPBody], NeuMF = both."""

    def __init__(self, bodies):
        super().__init__()
        self.bodies = nn.ModuleList(bodies)
        self.out = _head(sum(b.width for b in bodies))

    def forward(self, u, i):
        return self.out(torch.cat([b(u, i) for b in self.bodies], 1)).squeeze(1)


def gmf(n_users, n_items, k=64):
    return NCF([GMFBody(n_users, n_items, k)])


def mlp(n_users, n_items, layers=(256, 128, 64)):
    return NCF([MLPBody(n_users, n_items, list(layers))])


def neumf(n_users, n_items, k=64, layers=(256, 128, 64)):
    return NCF([GMFBody(n_users, n_items, k), MLPBody(n_users, n_items, list(layers))])


@torch.no_grad()
def neumf_from_pretrained(g: NCF, m: NCF) -> NCF:
    """NCF Sec. 3.4.1: embeddings and layers copied, output weights h = [0.5 h_G; 0.5 h_M], bias 0.5 (b_G + b_M)."""
    gb, mb = g.bodies[0], m.bodies[0]
    net = NCF([GMFBody(gb.P.num_embeddings, gb.Q.num_embeddings, gb.width),
               MLPBody(mb.P.num_embeddings, mb.Q.num_embeddings, [mb.hidden[0].in_features]
                       + [lin.out_features for lin in mb.hidden])])
    net.bodies[0].load_state_dict(gb.state_dict())
    net.bodies[1].load_state_dict(mb.state_dict())
    net.out.weight.copy_(torch.cat([0.5 * g.out.weight, 0.5 * m.out.weight], 1))
    net.out.bias.copy_(0.5 * (g.out.bias + m.out.bias))
    return net


class MFTorch(nn.Module):
    """Rendle's MF score b + b_u + b_i + <p_u, q_i> (d - 1 factors) for the NCF recipe of ablation A2."""

    def __init__(self, n_users, n_items, d):
        super().__init__()
        self.P, self.Q = _embedding(n_users, d - 1), _embedding(n_items, d - 1)
        self.bu, self.bi = nn.Embedding(n_users, 1), nn.Embedding(n_items, 1)
        nn.init.zeros_(self.bu.weight)
        nn.init.zeros_(self.bi.weight)
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, u, i):
        return (self.P(u) * self.Q(i)).sum(1) + self.bu(u).squeeze(1) + self.bi(i).squeeze(1) + self.b


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def sample_instances(pos_u, pos_i, train_mask, negatives, rng):
    """NCF's get_train_instances: each positive and `negatives` items absent from the user's training rows
    (rejection sampling), shuffled."""
    n_items = train_mask.shape[1]
    neg_u = np.repeat(pos_u, negatives)
    neg_i = rng.integers(0, n_items, size=len(neg_u))
    idx = np.flatnonzero(train_mask[neg_u, neg_i])
    while len(idx):
        neg_i[idx] = rng.integers(0, n_items, size=len(idx))
        idx = idx[train_mask[neg_u[idx], neg_i[idx]]]
    u = np.concatenate([pos_u, neg_u])
    i = np.concatenate([pos_i, neg_i])
    y = np.concatenate([np.ones(len(pos_u), np.float32), np.zeros(len(neg_u), np.float32)])
    order = rng.permutation(len(u))
    return torch.from_numpy(u[order]), torch.from_numpy(i[order]), torch.from_numpy(y[order])


def make_optimizer(model, name, lr):
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, fused=True)
    return torch.optim.SGD(model.parameters(), lr=lr)


def train(model, split, train_mask, rng, epochs, opt_name, lr, negatives=4, batch=256, on_epoch=None):
    """NCF recipe: per epoch fresh negatives, shuffle, mean binary cross-entropy per batch of 256, no L2.
    `on_epoch(epoch, model, mean_loss)` runs after each epoch. Returns the mean loss of the last epoch."""
    opt = make_optimizer(model, opt_name, lr)
    pos_u, pos_i = split.train[:, 0], split.train[:, 1]
    loss = float("nan")
    for ep in range(1, epochs + 1):
        model.train()
        u, i, y = sample_instances(pos_u, pos_i, train_mask, negatives, rng)
        total = 0.0
        for a in range(0, len(u), batch):
            opt.zero_grad(set_to_none=False)
            out = F.binary_cross_entropy_with_logits(model(u[a:a + batch], i[a:a + batch]), y[a:a + batch])
            out.backward()
            opt.step()
            total += out.item() * len(y[a:a + batch])
        loss = total / len(u)
        if on_epoch is not None:
            on_epoch(ep, model, loss)
    return loss


@torch.no_grad()
def score_pairs(model, users, items, batch=1 << 16):
    """Logits (pre-sigmoid) as float64: a float32 sigmoid rounds to 1.0 above a logit of about 16.6."""
    model.eval()
    u, i = torch.as_tensor(users, dtype=torch.long), torch.as_tensor(items, dtype=torch.long)
    out = np.empty(len(u))
    for a in range(0, len(u), batch):
        out[a:a + batch] = model(u[a:a + batch], i[a:a + batch]).double().numpy()
    return out


def score_rows_fn(model, n_items, users_per_call=16):
    def score_rows(users):
        rows = []
        for a in range(0, len(users), users_per_call):
            us = users[a:a + users_per_call]
            rows.append(score_pairs(model, np.repeat(us, n_items), np.tile(np.arange(n_items), len(us)))
                        .reshape(len(us), n_items))
        return np.concatenate(rows)
    return score_rows


def select_epochs(model, holdout, holdout_mask, rng, max_epochs, opt_name, lr, negatives=4):
    """Train on the holdout-training rows up to `max_epochs`, scoring the holdout after each epoch; return the best
    epoch by holdout HR@10 (NDCG@10 breaks ties), its metrics, the curve and the model state at that epoch."""
    curve, best = [], {"hr": -1.0}

    def on_epoch(ep, m, loss):
        hr, nd = evaluate_pairs(lambda us, its: score_pairs(m, us, its), holdout)
        curve.append({"epoch": ep, "hr": hr, "ndcg": nd, "loss": loss})
        if (hr, nd) > (best["hr"], best.get("ndcg", -1.0)):
            best.update(epoch=ep, hr=hr, ndcg=nd, state={k: v.clone() for k, v in m.state_dict().items()})

    train(model, holdout, holdout_mask, rng, max_epochs, opt_name, lr, negatives, on_epoch=on_epoch)
    return best, curve
