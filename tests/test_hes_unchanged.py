"""Regression: the HES paths of chroma.py give the same bits as CHROMA 2.3 (commit 33fb8fe),
and the H&E mode added in 2.4 behaves (identity transfer, GPU = CPU equation).

    python tests/test_hes_unchanged.py [git_ref]        # or: pytest tests/
Needs the git history (the reference version is read with `git show`)."""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = "33fb8fe"                                         # CHROMA 2.3


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def reference(ref=REF):
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:chroma.py"],
                         capture_output=True, text=True, check=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "chroma_ref.py"
        f.write_text(src)
        return load(f, "chroma_ref")


def _require(*modules):
    for mod in modules:
        if "pytest" in sys.modules:
            import pytest
            pytest.importorskip(mod)
        else:
            __import__(mod)


def thumbs(seed, he=False):
    """Synthetic HES (or H&E) thumbnails: gamma concentrations on the canonical vectors, noise, a glass band."""
    rng = np.random.default_rng(seed)
    S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
    S /= np.linalg.norm(S, axis=0)
    out = []
    for _ in range(3):
        c = rng.gamma(1.5, 0.25, (128, 128, 3)) * rng.uniform(0.6, 1.4, 3)
        if he:
            c[..., 2] = 0
        img = 235 * 10 ** -(c @ S.T + 0.03 * rng.standard_normal((128, 128, 3)))
        img[:, :32] = 235 + rng.normal(0, 3, (128, 32, 3))
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


def same(a, b, path="out"):
    if isinstance(a, dict):
        ka, kb = set(a) - {"chroma_version"}, set(b) - {"chroma_version"}
        assert ka == kb, f"{path}: keys {ka ^ kb}"
        for k in ka:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple, np.ndarray)):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape and np.array_equal(a, b), f"{path}: differs (max |Δ| {np.abs(a - b).max()})"
    else:
        assert a == b, f"{path}: {a} != {b}"


def hes_outputs(m):
    tgt, src = m.auto_calibrate(thumbs(0)), m.auto_calibrate(thumbs(1))
    norm, img = m.CHROMA(tgt), thumbs(2)[0]
    d = norm.decompose(img)
    return {"target": tgt, "source": src, "site_target": m.site_target([tgt, src]),
            "normalize": m.apply_calib(img, src, norm), "transfer": m.apply_calib(img, src, norm, rank3=True),
            "decompose": {k: v for k, v in d.items()}}


def test_hes_unchanged(ref=REF):
    _require("cv2", "sklearn")
    same(hes_outputs(load(ROOT / "chroma.py", "chroma_new")), hes_outputs(reference(ref)))


def test_he_mode():
    _require("skimage", "sklearn")
    m = load(ROOT / "chroma.py", "chroma_new")
    img = thumbs(0, he=True)[0]
    cal = m.calibrate_he(img)
    assert cal is not None and min(cal["cos_canonical"]) > 0.95, cal and cal["cos_canonical"]
    tgt = m.he_target([cal, m.calibrate_he(thumbs(1, he=True)[0])])
    assert np.abs(m.transfer_linear(img, cal, cal).astype(int) - img).max() <= 1, "src == tgt must be identity"
    try:
        import torch
    except ImportError:
        return
    tt = m.TorchTransfer([cal, tgt], device="cpu")
    x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
    gpu = tt(x, torch.tensor([0]), torch.tensor([1]))[0].permute(1, 2, 0).numpy() * 255
    assert np.abs(gpu - m.transfer_linear(img, cal, tgt)).max() <= 1.01, "TorchTransfer != transfer_linear"


if __name__ == "__main__":
    test_hes_unchanged(*sys.argv[1:2])
    test_he_mode()
    print("OK: HES outputs bit-identical to", sys.argv[1] if len(sys.argv) > 1 else REF, "; H&E mode checks pass")
