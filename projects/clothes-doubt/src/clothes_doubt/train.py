"""A small fully connected network, trained by gradient descent with momentum, and its log."""

import json
import math
import time

import numpy as np

from .data import CLASSES, ROOT, load, png, scale, split
from .doubt import softmax

SEEDS = range(5)
EPOCHS, BATCH, RATE, MOMENTUM = 40, 128, 0.1, 0.9


def forward(net, x):
    """The input of each layer, then the logits."""
    inputs = [x]
    for W, b in net[:-1]:
        inputs.append(np.maximum(inputs[-1] @ W + b, 0))
    W, b = net[-1]
    return inputs, inputs[-1] @ W + b


def gradients(net, x, y):
    inputs, z = forward(net, x)
    error = softmax(z)
    loss = -np.log(error[np.arange(len(y)), y] + 1e-30).mean()
    error[np.arange(len(y)), y] -= 1
    error /= len(y)
    grads = []
    for layer in reversed(range(len(net))):
        grads.append((inputs[layer].T @ error, error.sum(0)))
        if layer:
            error = (error @ net[layer][0].T) * (inputs[layer] > 0)
    return loss, grads[::-1]


def score(net, x, y):
    p = softmax(forward(net, x)[1])
    return -np.log(p[np.arange(len(y)), y] + 1e-30).mean(), p


def fit(x, y, seed, sizes, epochs, log=lambda **event: None, evaluate=lambda net: {}):
    rng = np.random.default_rng(seed)
    net = [
        (rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32))
        for a, b in zip(sizes, sizes[1:])
    ]
    speed = [(np.zeros_like(W), np.zeros_like(b)) for W, b in net]
    per_epoch = len(x) // BATCH
    for step in range(epochs * per_epoch):
        if step % per_epoch == 0:
            order = rng.permutation(len(x))
        rows = order[step % per_epoch * BATCH :][:BATCH]
        rate = RATE * (1 - step / (epochs * per_epoch))
        loss, grads = gradients(net, x[rows], y[rows])
        for layer, moving, grad in zip(net, speed, grads):
            for weight, v, g in zip(layer, moving, grad):
                v *= MOMENTUM
                v -= rate * g
                weight += v
        done = step + 1
        if done % 50 == 0:
            norm = math.sqrt(sum(float((g**2).sum()) for grad in grads for g in grad))
            log(event="step", step=done, loss=float(loss), grad_norm=norm, lr=rate, examples=done * BATCH)
        if done % per_epoch == 0:
            log(event="eval", step=done, **evaluate(net))
    log(event="end", step=done)
    return net


def train(seed):
    images, labels = load("train")
    parts = split(images, seed)
    x, y = scale(images[parts["training"]]), labels[parts["training"]]
    val, val_y = scale(images[parts["validation"]]), labels[parts["validation"]]

    def evaluate(net):
        val_loss, p = score(net, val, val_y)
        said, sure = p.argmax(1), p.max(1)
        wrong = np.flatnonzero(said != val_y)
        return {
            "train_loss": float(score(net, x[:5000], y[:5000])[0]),
            "val_loss": float(val_loss),
            "val_error": len(wrong) / len(val_y),
            "worst": [
                {"id": f"train-{row}", "image": png(images[row]), "truth": CLASSES[labels[row]],
                 "said": CLASSES[said[i]], "sure": round(float(sure[i]), 4)}
                for i in wrong[np.argsort(-sure[wrong])][:12] for row in [parts["validation"][i]]
            ],
        }

    (ROOT / "out").mkdir(exist_ok=True)
    path = ROOT / ("results/train_log_seed0.jsonl" if seed == 0 else f"out/train_log_seed{seed}.jsonl")
    linear = fit(x, y, seed, (784, 10), 5)
    rival = {"name": "linear model", "val_error": float((score(linear, val, val_y)[1].argmax(1) != val_y).mean())}
    with path.open("w", newline="\n") as file:
        def log(**event):
            event = {k: str(v) if isinstance(v, float) and not math.isfinite(v) else v for k, v in event.items()}
            file.write(json.dumps({**event, "time": round(time.time(), 2)}) + "\n")
            file.flush()

        log(event="start", run=f"clothes seed {seed}", steps=EPOCHS * (len(x) // BATCH), classes=10, rival=rival)
        net = fit(x, y, seed, (784, 256, 128, 10), EPOCHS, log, evaluate)
    np.savez(ROOT / f"out/net{seed}.npz", *[array for layer in net for array in layer])
