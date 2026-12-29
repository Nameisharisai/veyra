"""PyTorch counterpart of block, forward and loss_at in examples/gpt.vey."""

import torch
import torch.nn.functional as F


def block(x, heads, wq, wk, wv, wo, up, down):
    batch, context, width = x.shape
    z = F.layer_norm(x, (width,))
    q, k, v = [(z @ w).view(batch, context, heads, width // heads).transpose(1, 2)
               for w in (wq, wk, wv)]
    mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    h = x + mixed.transpose(1, 2).reshape(batch, context, width) @ wo
    return h + F.relu(F.layer_norm(h, (width,)) @ up) @ down


def forward(ids, weights, heads):
    x = F.embedding(ids, weights["tokens"]) + weights["positions"]
    for layer in ("1", "2"):
        matrices = [weights[name + layer] for name in ("q", "k", "v", "out", "up", "down")]
        x = block(x, heads, *matrices)
    return F.layer_norm(x, (x.size(-1),)) @ weights["readout"]


def loss_at(data, starts, weights, heads):
    context = weights["positions"].size(0)
    windows = data.unfold(0, context + 1, 1)[torch.from_numpy(starts)]
    logits = forward(windows[:, :-1], weights, heads)
    return F.cross_entropy(logits.flatten(0, 1), windows[:, 1:].reshape(-1))
