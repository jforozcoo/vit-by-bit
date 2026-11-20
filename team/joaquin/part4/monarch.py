"""MonarchAttention for the MNIST ViT, written from the equations of the paper
(Yaras et al., "MonarchAttention: Zero-Shot Conversion to Fast, Hardware-Aware Structured
Attention", arXiv 2505.18698). Float PyTorch only: this is for the accuracy experiment, not
the hardware.

Idea. The N tokens are split into M blocks of B consecutive tokens (N = M * B). The N x N
attention matrix is never built. Instead, the attention row of the query at position j of
block l is approximated by

    A[(l, j), (k, i)] = L[j, k, l] * R[k, j, i]

  R[k, j, :]  a distribution over the B keys of block k      (softmax over i)
  L[j, :, l]  a distribution over the M key blocks           (softmax over k)

so a query first picks key blocks (L), then keys inside each block (R). L and R maximize the
same objective softmax attention maximizes (score minus entropy), by alternating updates.
L starts as "every query looks at its own block", so one step (T = 1) is: R, then L, output.

Cost in multiply-accumulates per head (D = head dim): exact attention needs 2 * N * N * D.
Here, with T steps: (3 + 2 * (T - 1)) * N * B * D  +  (2 + 2 * (T - 1)) * N * M * D.
"""
import torch

EPS = 1e-12


def monarch_attention(q, k, v, block, steps=1):
    """q, k, v: [..., N, D] (any leading dims, e.g. batch and heads). Returns [..., N, Dv].
    block = B, the number of tokens per block; N must be a multiple of it."""
    *lead, n, d = q.shape
    assert n % block == 0, f"N = {n} is not a multiple of the block size {block}"
    m = n // block
    scale = d ** -0.5
    qb = q.reshape(*lead, m, block, d)   # [l, j, v]
    kb = k.reshape(*lead, m, block, d)   # [k, i, v]
    vb = v.reshape(*lead, m, block, -1)

    # L = block identity: the summary of the queries that look at block k, position j, is the
    # query at that position itself, with total weight 1.
    ar = qb                                                   # [k, j, v]
    cr = torch.ones_like(qb[..., 0])                          # [k, j]
    for step in range(steps):
        # R-step: keys inside each block. R[k, j, :] = softmax_i(scale * ar[k, j] . K[k, i] / cr)
        scores = scale * torch.einsum("...kjv,...kiv->...kji", ar, kb) / (cr.unsqueeze(-1) + EPS)
        r = torch.softmax(scores, dim=-1)
        al = torch.einsum("...kji,...kiv->...kjv", r, kb)     # mean key per (block, position)
        cl = (r * torch.log(r.clamp_min(EPS))).sum(-1)        # minus the entropy of R[k, j, :]

        # L-step: key blocks. L[j, :, l] = softmax_k(scale * Q[l, j] . al[k, j] - cl[k, j])
        scores = scale * torch.einsum("...kjv,...ljv->...jkl", al, qb) - cl.transpose(-1, -2).unsqueeze(-1)
        l = torch.softmax(scores, dim=-2)
        if step < steps - 1:
            cr = l.sum(-1).transpose(-1, -2)                  # [k, j]
            ar = torch.einsum("...jkl,...ljv->...kjv", l, qb)

    y = torch.einsum("...kji,...kiv->...kjv", r, vb)          # R applied to V
    z = torch.einsum("...jkl,...kjv->...ljv", l, y)           # L applied to that
    return z.reshape(*lead, n, -1)


def monarch_matrix(q, k, block, steps=1):
    """The N x N matrix monarch_attention applies (for tests only)."""
    n = q.shape[-2]
    eye = torch.eye(n, dtype=q.dtype).expand(*q.shape[:-2], n, n)
    return monarch_attention(q, k, eye, block, steps)


def macs_per_head(n, d, block, steps=1):
    """Multiply-accumulates per head: (Monarch, exact attention)."""
    m = n // block
    monarch = (3 + 2 * (steps - 1)) * n * block * d + (2 + 2 * (steps - 1)) * n * m * d
    return monarch, 2 * n * n * d


def use_monarch(model, block, steps=1, order=None):
    """Replace the softmax attention of every encoder block of `model` by MonarchAttention.
    order: optional permutation of the N tokens applied before blocking (and undone after),
    to choose which tokens share a block. block=None restores exact attention."""
    for enc in model.encoder[:-1]:
        att = enc.attention
        if block is None:
            att.forward = type(att).forward.__get__(att)
            continue

        def forward(x, att=att):
            bsz, s, e = x.shape
            split = lambda t: t.view(bsz, s, att.num_heads, att.head_dim).transpose(1, 2)
            q, k, v = split(att.wq(x)), split(att.wk(x)), split(att.wv(x))
            if order is not None:
                inv = torch.argsort(order)
                out = monarch_attention(q[..., order, :], k[..., order, :], v[..., order, :], block, steps)[..., inv, :]
            else:
                out = monarch_attention(q, k, v, block, steps)
            if att.head_mask is not None:
                out = out * att.head_mask.to(dtype=out.dtype, device=out.device).view(1, att.num_heads, 1, 1)
            return out.transpose(1, 2).reshape(bsz, s, e)

        att.forward = forward
