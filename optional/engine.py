"""S3-compatible extraction, coreset selection and squared-distance scoring.

All indices are in the exact stored bank order.  Query IDs refer to source
images in that bank, never to the order of a query batch.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


D = "cuda" if os.environ.get("S5_CPU") != "1" and torch.cuda.is_available() else "cpu"
torch.set_num_threads(int(os.environ.get("NTHREADS", "4")))
torch.backends.cuda.matmul.allow_tf32 = False

WEIGHTS = {
    "res": ("resnet18", "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
    "wide": ("wide_resnet50_2", "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8"),
}


def model_for(enc, path):
    """Load only the two known S2 weight files; no remote lookup."""
    import torchvision.models as models

    name, expected = WEIGHTS[enc]
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Weight SHA-256 mismatch: {path}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    net = getattr(models, name)(weights=None)
    net.load_state_dict(state, strict=True)
    return torch.nn.Sequential(*list(net.children())[:7]).eval().requires_grad_(False).to(D)


@torch.inference_mode()
def encode(model, images):
    """Full-profile S3 patch vectors from a batch of native 224 × 224 RGB images."""
    a = np.stack(images)
    if a.dtype != np.uint8 or a.shape[1:] != (224, 224, 3):
        raise ValueError("Expected uint8 RGB images of shape (224,224,3)")
    x = torch.from_numpy(a).to(D).float().permute(0, 3, 1, 2) / 255
    x = (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor(
        [.229, .224, .225])[None, :, None, None]
    layer2 = model[:6](x)
    layer3 = model[6](layer2)

    def pool(z):
        n = z.shape[-1]
        u = F.unfold(z, 3, padding=1, stride=1)
        v = F.adaptive_avg_pool1d(u.transpose(1, 2).reshape(len(x)*n*n, 1, -1), 1024)
        v = v.reshape(len(x), n, n, 1024).permute(0, 3, 1, 2)
        return F.interpolate(v, size=(28, 28), mode="bilinear", align_corners=False)

    v = torch.cat([pool(layer2), pool(layer3)], 1).flatten(2).transpose(1, 2)
    v = F.adaptive_avg_pool1d(v.reshape(-1, 1, 2048), 1024).reshape(len(x), 784, 1024)
    result = v.cpu().numpy()
    if result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Invalid extracted features")
    return result


def _indices(idx, size):
    x = np.asarray(idx)
    if x.ndim != 1 or not len(x) or x.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty integer index vector")
    if x.min() < 0 or x.max() >= size or np.unique(x).size != x.size:
        raise ValueError("Duplicate or out-of-range coreset index")
    return x.astype(np.int64, copy=False)


@torch.inference_mode()
def select(b, seed, count):
    """Approximate greedy S3 coreset. Pass 4100 + bank seed to reproduce S3."""
    if b.ndim != 2 or b.dtype != torch.float32 or len(b) < 10 or not 1 <= count <= len(b):
        raise ValueError("Invalid flat feature bank or coreset count")
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    limit = 1 / np.sqrt(b.shape[1])
    proj = torch.empty(b.shape[1], 128, dtype=torch.float32, device="cpu")
    z = b @ proj.uniform_(-limit, limit, generator=gen).to(b.device)
    norm = z.square().sum(1)
    start = z[torch.as_tensor(rng.choice(len(z), 10, replace=False), device=b.device)]
    nearest = torch.cdist(z, start).mean(1).square()
    chosen = torch.empty(count, dtype=torch.long, device=b.device)
    for i in range(count):
        k = nearest.argmax()
        chosen[i] = k
        c = torch.index_select(z, 0, k.view(1))[0]
        ds = torch.addmv(norm + c.square().sum(), z, c, alpha=-2)
        nearest = torch.minimum(nearest, ds.clamp_min_(0))
        nearest.scatter_(0, k.view(1), -1.)
    return _indices(chosen.cpu().numpy(), len(b))


def matched(idx, n_images, s, k=784):
    """Resample within each source, keeping its exact greedy count (S3 matched10)."""
    idx = _indices(idx, n_images*k)
    rng = np.random.default_rng(6000 + 100*s + 10)
    counts = np.bincount(idx // k, minlength=n_images)
    sampled = np.concatenate([j*k + rng.choice(k, int(n), replace=False)
                              for j, n in enumerate(counts)])
    sampled = _indices(sampled, n_images*k)
    if not np.array_equal(np.bincount(sampled // k, minlength=n_images), counts):
        raise RuntimeError("Count matching failed")
    return sampled


@torch.inference_mode()
def score(x, b, owners=None, qid=None):
    """Return (unmasked, source-excluded) max-min squared image scores.

    x is N x K x dim. b already contains selected rows, in the original feature
    space. owners has one integer bank image position per row of b. qid has
    one bank position per image of x or -1 for images outside the bank.
    Omitting both ID vectors computes the unmasked path only.
    """
    if (x.ndim != 3 or b.ndim != 2 or x.shape[2] != b.shape[1] or not len(b)
            or x.shape[1] == 0 or x.device != b.device
            or x.dtype != torch.float32 or b.dtype != torch.float32):
        raise ValueError("Invalid query or selected memory")
    n, k, c = x.shape
    if (owners is None) != (qid is None):
        raise ValueError("Supply both owners and qid, or neither")
    mask = qid is not None
    if mask:
        owners, qid = np.asarray(owners), np.asarray(qid)
        if (owners.shape != (len(b),) or qid.shape != (n,)
                or owners.dtype.kind not in "iu" or qid.dtype.kind not in "iu"
                or np.any(owners < 0) or np.any(qid < -1)):
            raise ValueError("Invalid source IDs")
        mask = bool((qid >= 0).any())
        if mask:
            src = torch.as_tensor(owners, dtype=torch.long, device=x.device)
            query = torch.as_tensor(qid, dtype=torch.long, device=x.device).repeat_interleave(k)
    chunk = int(os.environ.get("CHUNK", "1024"))
    if chunk <= 0:
        raise ValueError("CHUNK must be a positive integer")
    if not n:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    flat = x.reshape(n*k, c)
    bs = b.square().sum(1)
    values = torch.empty(n*k, dtype=x.dtype, device=x.device)
    if mask:
        excluded = torch.empty_like(values)
    for l in range(0, n*k, chunk):
        a = flat[l:l+chunk]
        a2 = a.square().sum(1, keepdim=True)
        v = a.new_full((len(a),), float("inf"))
        if mask:
            e = v.clone()
        for j in range(0, len(b), 8192):
            bb = b[j:j+8192]
            d = torch.addmm(bs[j:j+8192][None, :] + a2, a, bb.T, alpha=-2).clamp_min_(0)
            v = torch.minimum(v, d.amin(1))
            if mask:
                d.masked_fill_(query[l:l+chunk, None] == src[None, j:j+8192], float("inf"))
                e = torch.minimum(e, d.amin(1))
            del d
        values[l:l+chunk] = v
        if mask:
            excluded[l:l+chunk] = e
    plain = values.view(n, k).amax(1).cpu().numpy()
    hidden = excluded.view(n, k).amax(1).cpu().numpy() if mask else plain.copy()
    if not np.isfinite(plain).all() or not np.isfinite(hidden).all() or np.any(hidden < plain):
        raise ValueError("Invalid scores or no remaining patches after exclusion")
    if mask and not np.array_equal(plain[qid < 0], hidden[qid < 0]):
        raise RuntimeError("Out-of-bank scores changed under exclusion")
    return plain, hidden


def selftest():
    """Independent small-array checks, run on the configured device."""
    rng = np.random.default_rng(524)
    x = rng.normal(size=(6, 7, 13)).astype(np.float32)
    b = x.reshape(-1, 13)
    seed = 4100
    selected = select(torch.as_tensor(b, device=D), seed, 12)
    # Independent projected-space calculation in double precision.
    lim = 1/np.sqrt(13)
    proj = torch.empty(13, 128).uniform_(-lim, lim, generator=torch.Generator().manual_seed(seed))
    z = b.astype(float) @ proj.numpy()
    dist2 = ((z[:, None] - z[None])**2).sum(-1)
    anchors = np.random.default_rng(seed).choice(len(b), 10, replace=False)
    v = np.sqrt(dist2[:, anchors]).mean(1)**2
    reference = []
    for _ in selected:
        j = int(v.argmax())
        reference.append(j)
        v = np.minimum(v, dist2[:, j])
        v[j] = -1
    np.testing.assert_array_equal(selected, reference)
    alt = matched(selected, 6, 0, 7)
    np.testing.assert_array_equal(np.bincount(alt//7, minlength=6),
                                  np.bincount(selected//7, minlength=6))
    # Include a true held-out image and ensure all retained patches of a source vanish.
    test = np.vstack([x[:3], x[3:4] + .125])
    ids = np.array([0, 1, 2, -1])
    for idx in (selected, alt, np.arange(42)):
        q = torch.as_tensor(test, device=D)
        mem = torch.as_tensor(b[idx], device=D)
        plain, ex = score(q, mem, idx//7, ids)
        a, a2 = score(q, mem)
        brute = ((test[:, :, None].astype(float) - b[idx][None, None])**2).sum(-1)
        expected = brute.min(2).max(1)
        other = np.where(ids[:, None, None] == (idx//7)[None, None, :], np.inf, brute)
        for arr in (plain, a, a2):
            np.testing.assert_allclose(arr, expected, atol=2e-5, rtol=1e-5)
        np.testing.assert_allclose(ex, other.min(2).max(1), atol=2e-5, rtol=1e-5)
    print(f"engine selftest PASS ({D})", flush=True)


if __name__ == "__main__":
    selftest()
