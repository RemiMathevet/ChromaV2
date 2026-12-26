#!/usr/bin/env python3
"""Inference-time stain normalisation on PLISM (CHROMA preprint, Tables 3 and 4).

CHROMA (H&E mode), Macenko, Vahadane and Reinhard are fitted PER PLISM SLIDE on 302 tiles (1 in 27 of plismbench's
8,139-tile subset, the same tiles on all 91 slides) and applied tile by tile on GPU towards one COMMON target, the GTEx
appearance. Targets (shipped in results/params.npz, keys *_t): CHROMA = chroma.he_target() of the 1,967 GTEx
calibrations (results/gtex_he_calibrations.jsonl); the three others = the same fits on 2,000 GTEx patches (10 per
slide, 200 slides). Encoders follow plismbench: CLS token, 224-px tiles at 0.5 µm/px as is, each model's own
normalisation, float16.

Layout under --root (default: $PLISM_ROOT, else the current directory):
    tiles/data/train-*.parquet                          owkin/plism-dataset-tiles (Hugging Face, 146 GB)
    features/<encoder>[__<method>]/<slide>/features.npy  plismbench format (native = no suffix)
    metrics/8139_tiles/<extractor>/                     plismbench metrics
    norm/params.npz, norm/mlab.npy, norm/dispersion.json

    python plism_inference_norm.py fit                          # per-slide fits -> norm/params.npz (~1 h, 12 CPUs)
    python plism_inference_norm.py features h0_mini dinov2_vits [--vit name=vit.pth] [--dispersion]
    python plism_inference_norm.py dispersion                   # Table 3
    python plism_inference_norm.py evaluate h0_mini h0_mini__reinhard ...   # Table 4 (plismbench top-k)

`fit` can be skipped: copy results/params.npz to norm/. plismbench must be installed from its git clone
(https://github.com/owkin/plism-benchmark) for the tile subset (assets/tiles_subset_8139.npy) and `evaluate`.

ponytail: Vahadane's concentrations are bounded least squares (no per-pixel lasso) so that it runs on GPU; CHROMA is
the linear rank-3 transfer of training (chroma.transfer_linear / TorchTransfer), without NNLS or saturation fade.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))           # chroma.py at the repository root
import chroma  # noqa: E402

ROOT = Path(os.environ.get("PLISM_ROOT", "."))
SHIPPED = Path(__file__).resolve().parent / "results" / "params.npz"
METHODS = ("native", "chroma", "macenko", "vahadane", "reinhard")
FIT_STEP = 27                                       # 1 rank in 27 of the 8,139-tile subset -> 302 tiles per slide
N_TILES = 16278
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
BIOPTIMUS = ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517))
VIT = {}                                            # --vit name=path : extra DINOv2-S weights (e.g. distilled students)


def subset_path():
    import plismbench
    return Path(plismbench.__file__).resolve().parents[1] / "assets" / "tiles_subset_8139.npy"


# ── colour: CIE Lab (sRGB, D65), channels last ───────────────────────────────────────────────────────────────────
_M = torch.tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]],
                  dtype=torch.float64)
_W = torch.tensor([0.950456, 1.0, 1.088754], dtype=torch.float64)


def rgb2lab(x):
    """(..., 3) in [0, 1] -> Lab."""
    lin = torch.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    xyz = lin @ _M.T.to(x) / _W.to(x)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-12) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab2rgb(lab):
    fy = (lab[..., 0] + 16) / 116
    f = torch.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = torch.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * _W.to(lab)
    lin = (xyz @ torch.linalg.inv(_M).T.to(lab)).clamp(0, 1)
    return torch.where(lin > 0.0031308, 1.055 * lin.clamp(min=1e-12) ** (1 / 2.4) - 0.055, 12.92 * lin)


# ── fitting (CPU, numpy) ─────────────────────────────────────────────────────────────────────────────────────────

def _sample(a, n, seed=0):
    return a if len(a) <= n else a[np.random.default_rng(seed).choice(len(a), n, replace=False)]


def fit_macenko(px, io=240.0, beta=0.15, alpha=1.0):
    """Macenko et al. 2009, as torchstain: plane of the 2 main OD eigenvectors, extreme angles (1st / 99th pct)."""
    od = -np.log((px.astype(np.float64) + 1) / io)
    odh = _sample(od[~np.any(od < beta, axis=1)], 2_000_000)
    _, V = np.linalg.eigh(np.cov(odh.T))
    V = V[:, 1:3]
    t = odh @ V
    phi = np.arctan2(t[:, 1], t[:, 0])
    lo, hi = np.percentile(phi, [alpha, 100 - alpha])
    a, b = V @ [np.cos(lo), np.sin(lo)], V @ [np.cos(hi), np.sin(hi)]
    a, b = (a if a.sum() > 0 else -a), (b if b.sum() > 0 else -b)
    he = np.stack([a, b] if a[0] > b[0] else [b, a])                # H = the vector with more red OD
    he /= np.linalg.norm(he, axis=1, keepdims=True)
    c = _sample(od, 2_000_000) @ np.linalg.pinv(he)
    return he, np.percentile(c, 99, axis=0)


def fit_vahadane(px, lab_l, lam=0.1):
    """Vahadane et al. 2016, as staintools: positive dictionary learning (λ = 0.1) on tissue OD (L* < 80), I0 = 255."""
    from sklearn.decomposition import DictionaryLearning
    od = -np.log(np.clip(px.astype(np.float64), 1, None) / 255)
    odt = _sample(od[(lab_l < 80) & (od.sum(1) > 0)], 20_000)
    d = DictionaryLearning(2, alpha=lam, fit_algorithm="cd", transform_algorithm="lasso_cd", positive_code=True,
                           positive_dict=True, max_iter=200, random_state=0).fit(odt).components_
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    he = d if d[0, 0] >= d[1, 0] else d[::-1]
    c = np.clip(_sample(od, 2_000_000) @ np.linalg.pinv(he), 0, None)
    return he, np.percentile(c, 99, axis=0)


def fit_pixels(tiles):
    """(n, h, w, 3) uint8 -> parameters of the 4 methods (CHROMA: chroma.calibrate_he on the tile mosaic)."""
    px = tiles.reshape(-1, 3)
    lab = rgb2lab(torch.from_numpy(_sample(px, 4_000_000).astype(np.float64) / 255)).numpy()
    r = {"reinhard_mu": lab.mean(0), "reinhard_sd": lab.std(0)}
    r["macenko_he"], r["macenko_maxc"] = fit_macenko(px)
    pv = _sample(px, 4_000_000, seed=1)
    r["vahadane_he"], r["vahadane_maxc"] = fit_vahadane(pv, rgb2lab(torch.from_numpy(pv / 255.0))[:, 0].numpy())
    c = chroma.calibrate_he(tiles.reshape(-1, tiles.shape[2], 3))
    if c is None:
        raise RuntimeError("CHROMA: too little tissue")
    r["chroma_W"] = np.array([c["stain_vectors"][k] for k in "HES"])
    r["chroma_mu"] = np.array(c["stats"]["mu"])
    r["chroma_I0"] = np.array(c["I0"])
    return r


def _fit(args):
    s, t = args
    return s, fit_pixels(t)


def _decode(b):
    return cv2.imdecode(np.frombuffer(b["bytes"] if isinstance(b, dict) else b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


def order():
    """{slide: {tile_id: rank in plismbench's (x, y) order}} and {slide: 16,278 sorted coordinates}."""
    import pyarrow.parquet as pq
    ids = {}
    for f in sorted((ROOT / "tiles" / "data").glob("*.parquet")):
        t = pq.read_table(f, columns=["slide_id", "tile_id"]).to_pydict()
        for s, ti in zip(t["slide_id"], t["tile_id"]):
            ids.setdefault(s, []).append(ti)
    rank, coords = {}, {}
    for s, L in ids.items():
        c = np.array([ti.split("_")[1:] for ti in L]).astype(int)
        o = np.lexsort((c[:, 2], c[:, 1]))                              # by x then y (plismbench sort_coords)
        rank[s] = {L[i]: r for r, i in enumerate(o)}
        coords[s] = c[o]
    assert len(rank) == 91 and all(len(v) == N_TILES for v in rank.values())
    return rank, coords


def tiles_per_slide(ranks):
    """{slide: (n, 224, 224, 3)} for the requested ranks (the same on every slide)."""
    import pyarrow.parquet as pq
    rank, _ = order()
    par = {}
    with ThreadPoolExecutor(16) as ex:
        for f in sorted((ROOT / "tiles" / "data").glob("*.parquet")):
            t = pq.read_table(f, columns=["slide_id", "tile_id", "png"]).to_pydict()
            sel = [(s, rank[s][ti], im) for s, ti, im in zip(t["slide_id"], t["tile_id"], t["png"]) if rank[s][ti] in ranks]
            for (s, r, _), x in zip(sel, ex.map(lambda u: _decode(u[2]), sel)):
                par.setdefault(s, {})[r] = x
    return {s: np.stack([d[r] for r in sorted(d)]) for s, d in par.items()}


def fit(target):
    (ROOT / "norm").mkdir(parents=True, exist_ok=True)
    ranks = set(np.sort(np.load(subset_path()))[::FIT_STEP].tolist())
    T = tiles_per_slide(ranks)
    slides, par = sorted(T), {}
    with get_context("spawn").Pool(12) as pool:
        for s, r in pool.imap_unordered(_fit, [(s, T[s]) for s in slides]):
            par[s] = r
            print(f"  {s} fitted", flush=True)
    out = {k: np.stack([par[s][k] for s in slides]) for k in par[slides[0]]}
    z = np.load(target)
    out.update({k: z[k] for k in z.files if k.endswith("_t")})
    np.savez(ROOT / "norm" / "params.npz", slides=np.array(slides), **out)
    print(f"-> {ROOT / 'norm' / 'params.npz'}", flush=True)


# ── application (GPU) ────────────────────────────────────────────────────────────────────────────────────────────

def params_gpu(dev="cuda"):
    z = np.load(ROOT / "norm" / "params.npz")
    P = {k: torch.tensor(z[k], dtype=torch.float32, device=dev) for k in z.files if k != "slides"}
    for m in ("macenko", "vahadane"):
        P[f"{m}_pinv"] = torch.linalg.pinv(P[f"{m}_he"])                # (n, 3, 2): od ≈ c @ he  ->  c = od @ pinv
    P["chroma_Wi"] = torch.linalg.inv(P["chroma_W"])
    return list(z["slides"]), P


def apply(m, x, i, P):
    """x (B, h, w, 3) float 0-255, i (B,) slide indices -> image normalised towards the GTEx target, 0-255."""
    if m == "native":
        return x
    if m == "reinhard":
        lab = (rgb2lab(x / 255) - P["reinhard_mu"][i][:, None, None]) / P["reinhard_sd"][i][:, None, None]
        return lab2rgb(lab * P["reinhard_sd_t"] + P["reinhard_mu_t"]) * 255
    if m in ("macenko", "vahadane"):
        i0 = 240.0 if m == "macenko" else 255.0
        od = -torch.log((x + 1) / i0) if m == "macenko" else -torch.log(x.clamp(min=1) / i0)
        c = od @ P[f"{m}_pinv"][i][:, None]                             # (B, h, w, 2)
        if m == "vahadane":
            c = c.clamp(min=0)
        c = c * (P[f"{m}_maxc_t"] / P[f"{m}_maxc"][i])[:, None, None]
        return (i0 * torch.exp(-(c @ P[f"{m}_he_t"]))).clamp(0, 255)
    I0 = P["chroma_I0"][i][:, None, None]                               # CHROMA: chroma.transfer_linear, batched
    c = (-torch.log((x + 1) / (I0 + 1))) @ P["chroma_Wi"][i][:, None]
    g = (P["chroma_mu_t"] / P["chroma_mu"][i].clamp(min=1e-3)).clamp(0.5, 2.0)
    return ((P["chroma_I0_t"] + 1) * torch.exp(-((c * g[:, None, None]) @ P["chroma_W_t"])) - 1).clamp(0, 255)


# ── features (plismbench format) ─────────────────────────────────────────────────────────────────────────────────

def load_encoder(name):
    """-> (module returning the CLS token or the token sequence, (mean, std))."""
    import timm
    if name == "h_optimus_0":
        return timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5,
                                 dynamic_img_size=False), BIOPTIMUS
    if name == "h0_mini":                                               # as plismbench.models.bioptimus.H0Mini (gated)
        return timm.create_model("hf-hub:bioptimus/H0-mini", pretrained=True, mlp_layer=timm.layers.SwiGLUPacked,
                                 act_layer=torch.nn.SiLU), BIOPTIMUS
    if name == "dinov2_vits":
        return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14"), IMNET
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=False)
    m.load_state_dict(torch.load(VIT[name], map_location="cpu"))
    return m, IMNET


def features(encs, dispersion=False, bs=64):
    import pyarrow.parquet as pq
    rank, coords = order()
    keep = set(np.load(subset_path()).tolist())
    slides, P = params_gpu()
    si = {s: k for k, s in enumerate(slides)}
    mods = {}
    for e in encs:
        m, (mu, sd) = load_encoder(e)
        mods[e] = (m.cuda().eval().half(), torch.tensor(mu).view(1, 3, 1, 1).cuda(), torch.tensor(sd).view(1, 3, 1, 1).cuda())
    out = {(e, m): {} for e in mods for m in METHODS}
    mlab = np.zeros((len(METHODS), len(slides), N_TILES, 3), np.float32) if dispersion else None
    t0, n = time.time(), 0

    def batch(X, S, R):
        x = torch.from_numpy(np.stack(X)).cuda().float()
        i = torch.tensor([si[s] for s in S], device="cuda")
        with torch.inference_mode():
            for k, m in enumerate(METHODS):
                xn = apply(m, x, i, P)
                if dispersion:
                    mlab[k, i.cpu().numpy(), R] = rgb2lab(xn / 255).mean((1, 2)).cpu().numpy()
                xn = xn.permute(0, 3, 1, 2) / 255
                for e, (mod, mu, sd) in mods.items():
                    f = mod(((xn - mu) / sd).half()).float()
                    f = (f[:, 0] if f.ndim == 3 else f).cpu().numpy()   # H0-mini returns the token sequence: CLS
                    d = out[e, m]
                    for s, r, v in zip(S, R, f):
                        if s not in d:
                            d[s] = np.zeros((N_TILES, 3 + f.shape[1]), np.float32)
                        d[s][r, 3:] = v

    X, S, R = [], [], []
    with ThreadPoolExecutor(16) as ex:
        for f in sorted((ROOT / "tiles" / "data").glob("*.parquet")):
            for b in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["slide_id", "tile_id", "png"]):
                sel = [(s, rank[s][ti], im) for s, ti, im in zip(*(b.column(k).to_pylist() for k in ("slide_id", "tile_id", "png")))
                       if rank[s][ti] in keep]
                for (s, r, _), x in zip(sel, ex.map(lambda u: _decode(u[2]), sel)):
                    X.append(x); S.append(s); R.append(r)
                    if len(X) == bs:
                        batch(X, S, R); n += len(X); X, S, R = [], [], []
            print(f"  {f.name}: {n} tiles, {n / (time.time() - t0):.0f} tiles/s", flush=True)
        if X:
            batch(X, S, R); n += len(X)
    for (e, m), par in out.items():
        for s, M in par.items():
            M[:, :3] = coords[s]
            d = ROOT / "features" / (e if m == "native" else f"{e}__{m}") / s
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "features.npy", M)
    if dispersion:
        np.save(ROOT / "norm" / "mlab.npy", mlab)


def colour_dispersion():
    """Same tile across the 91 slides: ΔE76 of its mean Lab colour to its centroid (median per slide). Table 3."""
    mlab = np.load(ROOT / "norm" / "mlab.npy")[:, :, np.sort(np.load(subset_path()))]
    slides, _ = params_gpu("cpu")
    hr = [k for k, s in enumerate(slides) if s.startswith("HR_")]
    res = {}
    for k, m in enumerate(METHODS):
        per_slide = np.median(np.linalg.norm(mlab[k] - mlab[k].mean(0, keepdims=True), axis=-1), axis=1)   # (91,)
        res[m] = {"median": float(np.median(per_slide)), "HR_mean": float(np.mean(per_slide[hr])),
                  "worst": float(per_slide.max())}
        print(f"  {m:10s} median {res[m]['median']:5.2f}   HR {res[m]['HR_mean']:5.2f}   worst {res[m]['worst']:5.2f}")
    with open(ROOT / "norm" / "dispersion.json", "w") as f:
        json.dump(res, f, indent=1)


# ── plismbench evaluation (GPU) ──────────────────────────────────────────────────────────────────────────────────

def evaluate(extractors, official=False):
    """plismbench compute_metrics (float16 cosines, top-1/3/5/10 over 4,095 slide pairs).

    By default the top-k of each pair uses torch.topk instead of cupy.argpartition (~60% of the time per pair): same
    float16 cosine matrix, ~3.5x faster, cupy pool capped at 5 GB. Only float16 ties break differently (arbitrary in
    cupy too). On H0-mini's 4,095 pairs: signed mean difference +9e-6 (top-10), +1.5e-4 (top-3), leaderboard
    identical to 3 decimals. --official keeps plismbench untouched."""
    import plismbench.engine.evaluate as ev
    from plismbench.utils.metrics import get_leaderboard_results
    if not official:
        import functools
        import cupy as cp
        cp.get_default_memory_pool().set_limit(size=5 * 2**30)
        cp.argpartition = lambda a, kth, axis=-1: cp.from_dlpack(
            torch.topk(torch.from_dlpack(a), max(kth) + 1, dim=1, largest=False, sorted=True).indices)
        ev.load_features = functools.lru_cache(maxsize=None)(ev.load_features)
    met = ROOT / "metrics"
    for e in extractors:
        if (met / "8139_tiles" / e / "metrics.csv").exists():          # compute_metrics would sys.exit()
            print(f"{e}: already evaluated", flush=True)
            continue
        ev.compute_metrics(features_root_dir=ROOT / "features", metrics_save_dir=met, extractor=e, device="gpu", workers=12)
        if not official:
            ev.load_features.cache_clear()
    t = get_leaderboard_results(met).iloc[:, [1, 2, 3]]
    t["mean of 3"] = t.mean(axis=1)
    print(t.reindex([e for e in extractors if e in t.index]).round(3).to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("action", choices=["fit", "features", "dispersion", "evaluate"])
    a.add_argument("names", nargs="*", help="encoders (features) or extractors (evaluate)")
    a.add_argument("--root", type=Path, default=ROOT)
    a.add_argument("--target", type=Path, default=SHIPPED, help="npz holding the GTEx targets (*_t keys)")
    a.add_argument("--vit", action="append", default=[], help="extra DINOv2-S encoder: name=state_dict.pth")
    a.add_argument("--dispersion", action="store_true", help="also store each tile's mean Lab colour (norm/mlab.npy)")
    a.add_argument("--official", action="store_true", help="evaluate with plismbench's own top-k (cupy)")
    a = a.parse_args()
    ROOT = a.root
    VIT.update(v.split("=", 1) for v in a.vit)
    {"fit": lambda: fit(a.target), "features": lambda: features(a.names, a.dispersion),
     "dispersion": colour_dispersion, "evaluate": lambda: evaluate(a.names, a.official)}[a.action]()
