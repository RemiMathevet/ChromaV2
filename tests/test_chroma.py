"""Unit and regression tests for CHROMA (numerical stability, edge cases, bit-identity)."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chroma  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & fixtures
# ---------------------------------------------------------------------------

def _load_git_ref(ref: str):
    src = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{ref}:chroma.py"],
        capture_output=True, text=True, check=True,
    ).stdout
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / f"chroma_{ref}.py"
        p.write_text(src)
        spec = importlib.util.spec_from_file_location(f"chroma_{ref}", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _canonical_S():
    S = np.column_stack([
        [0.65, 0.70, 0.29],
        [0.09, 0.99, 0.11],
        [0.10, 0.21, 0.97],
    ])
    return S / np.linalg.norm(S, axis=0)


def _make_hes_calib(seed=0, with_stats_full=True, with_brightness=True):
    rng = np.random.default_rng(seed)
    S = _canonical_S() + rng.normal(0, 0.02, (3, 3))
    S = np.clip(S, 0.01, None)
    S /= np.linalg.norm(S, axis=0)
    I0 = (240.0 + rng.uniform(-5, 10, 3)).tolist()
    stats = {
        "mu": rng.uniform(0.15, 0.45, 3).tolist(),
        "sigma": rng.uniform(0.05, 0.15, 3).tolist(),
    }
    if with_brightness:
        stats.update({
            "brightness_mu": float(rng.uniform(0.15, 0.35)),
            "brightness_sigma": float(rng.uniform(0.05, 0.15)),
            "sat_mu": float(rng.uniform(0.10, 0.25)),
            "sat_sigma": float(rng.uniform(0.03, 0.10)),
        })
    calib = {
        "method": "NMF_auto_chroma_separated",
        "chroma_version": chroma.__version__,
        "I0": I0,
        "stain_vectors": {"H": S[:, 0].tolist(), "E": S[:, 1].tolist(), "S": S[:, 2].tolist()},
        "stats": stats,
    }
    if with_stats_full:
        calib["stats_full"] = {
            "mu": rng.uniform(0.2, 0.5, 3).tolist(),
            "sigma": rng.uniform(0.05, 0.2, 3).tolist(),
        }
    calib["calib_id"] = chroma.calib_id(calib)
    return calib


def _synthetic_patch(seed=42, shape=(64, 64)):
    rng = np.random.default_rng(seed)
    S = _canonical_S()
    c = rng.gamma(1.5, 0.25, (*shape, 3))
    od = c.reshape(-1, 3) @ S.T
    img = 240.0 * (10.0 ** (-od.reshape(*shape, 3)))
    return np.clip(img, 0, 255).astype(np.uint8)


def _load_gtex_calibs(limit=None):
    path = ROOT / "benchmarks" / "plism" / "results" / "gtex_he_calibrations.jsonl"
    out = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# 1. Bit-for-bit regression against v2.3 (33fb8fe) and v2.4 (79d7313)
# ---------------------------------------------------------------------------

def test_hes_core_bit_identical_to_v23():
    """Pure-numpy HES paths stay bit-identical to CHROMA 2.3 (commit 33fb8fe)."""
    ref = _load_git_ref("33fb8fe")
    c1, c2, c3 = _make_hes_calib(1), _make_hes_calib(2), _make_hes_calib(3)
    img = _synthetic_patch(99)

    tgt_new = chroma.site_target([c1, c2, c3], site="test")
    tgt_ref = ref.site_target([c1, c2, c3], site="test")
    for k in set(tgt_ref) - {"chroma_version"}:
        assert tgt_new[k] == tgt_ref[k], f"site_target.{k} differs"

    norm_new, norm_ref = chroma.CHROMA(tgt_new), ref.CHROMA(tgt_ref)

    d_new, d_ref = norm_new.decompose(img), norm_ref.decompose(img)
    assert set(d_new) == set(d_ref)
    for k in d_ref:
        assert np.array_equal(d_new[k], d_ref[k]), f"decompose.{k} differs"

    for gains in (None, (1.0, 1.0, 1.0, 1.0), (1.2, 0.8, 1.1, 0.9)):
        out_new = chroma.apply_calib(img, c1, norm_new, gains=gains, rank3=False)
        out_ref = ref.apply_calib(img, c1, norm_ref, gains=gains, rank3=False)
        assert np.array_equal(out_new, out_ref), f"normalize differs for gains={gains}"

        t_new = chroma.apply_calib(img, c1, norm_new, gains=gains, rank3=True)
        t_ref = ref.apply_calib(img, c1, norm_ref, gains=gains, rank3=True)
        assert np.array_equal(t_new, t_ref), f"transfer differs for gains={gains}"


def test_he_target_and_transfer_linear_bit_identical_to_v24_and_params_npz():
    """he_target on all 1,967 GTEx slides matches shipped params.npz and v2.4 bit-for-bit."""
    ref24 = _load_git_ref("79d7313")
    gtex = _load_gtex_calibs()
    tgt_new = chroma.he_target(gtex)
    tgt_ref = ref24.he_target(gtex)
    assert tgt_new == tgt_ref

    z = np.load(ROOT / "benchmarks" / "plism" / "results" / "params.npz")
    W_new = np.array([tgt_new["stain_vectors"][k] for k in "HES"])
    assert np.allclose(W_new, z["chroma_W_t"], rtol=0, atol=1e-14)
    assert np.allclose(np.array(tgt_new["stats"]["mu"]), z["chroma_mu_t"], rtol=0, atol=1e-14)
    assert np.allclose(np.array(tgt_new["I0"]), z["chroma_I0_t"], rtol=0, atol=1e-14)

    img = _synthetic_patch(7)
    out_new = chroma.transfer_linear(img, gtex[0], tgt_new)
    out_ref = ref24.transfer_linear(img, gtex[0], tgt_ref)
    assert np.array_equal(out_new, out_ref)


# ---------------------------------------------------------------------------
# 2. Scientific invariants & API behavior
# ---------------------------------------------------------------------------

def test_builtin_demo_passes():
    chroma._demo()


def test_make_stain_fn_handles_rgb_rgba_and_grayscale_pil():
    c1, c2 = _make_hes_calib(10), _make_hes_calib(11)
    norm = chroma.CHROMA(c2)
    fn = chroma.make_stain_fn(c1, norm, rank3=True)
    arr = _synthetic_patch(5, shape=(16, 16))
    for mode in ("RGB", "RGBA", "L"):
        pil_in = Image.fromarray(arr).convert(mode)
        pil_out = fn(pil_in)
        assert isinstance(pil_out, Image.Image)
        assert pil_out.mode == "RGB"
        assert pil_out.size == (16, 16)


def test_chroma_accepts_he_calib_without_sigma():
    gtex = _load_gtex_calibs(limit=2)
    norm = chroma.CHROMA(gtex[0])
    img = _synthetic_patch(3, shape=(16, 16))
    ch = norm.decompose(img)
    assert ch["H"].shape == (16, 16)
    out = chroma.apply_calib(img, gtex[1], norm, rank3=False)
    assert out.shape == (16, 16, 3) and out.dtype == np.uint8


def test_calib_id_accepts_ndarrays_and_matches_lists():
    c = _make_hes_calib(0)
    c_arr = {
        "I0": np.array(c["I0"]),
        "stain_vectors": {k: np.array(v) for k, v in c["stain_vectors"].items()},
    }
    assert chroma.calib_id(c_arr) == chroma.calib_id(c)


# ---------------------------------------------------------------------------
# 3. Edge cases: degenerate tiles, zero sigma, overflow, empty/single-pixel
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fill", [0, 1, 128, 255])
def test_uniform_tiles_produce_finite_outputs(fill):
    c1, c2 = _make_hes_calib(1), _make_hes_calib(2)
    norm = chroma.CHROMA(c2)
    tile = np.full((8, 8, 3), fill, dtype=np.uint8)

    d = norm.decompose(tile)
    for k, v in d.items():
        assert np.all(np.isfinite(v)), f"non-finite values in decompose[{k!r}] for fill={fill}"

    for rank3 in (False, True):
        out = chroma.apply_calib(tile, c1, norm, rank3=rank3)
        assert out.shape == (8, 8, 3) and out.dtype == np.uint8

    out_lin = chroma.transfer_linear(tile, c1, c2)
    assert out_lin.shape == (8, 8, 3) and out_lin.dtype == np.uint8


@pytest.mark.parametrize("shape", [(0, 0, 3), (0, 5, 3), (1, 1, 3)])
def test_empty_and_single_pixel_images(shape):
    c1, c2 = _make_hes_calib(1), _make_hes_calib(2)
    norm = chroma.CHROMA(c2)
    img = np.full(shape, 120, dtype=np.uint8)

    d = norm.decompose(img)
    assert d["H"].shape == shape[:2]
    assert d["od"].shape == shape

    assert chroma.apply_calib(img, c1, norm, rank3=False).shape == shape
    assert chroma.apply_calib(img, c1, norm, rank3=True).shape == shape
    assert chroma.transfer_linear(img, c1, c2).shape == shape


def test_normalize_zero_brightness_sigma_no_div_by_zero():
    """Regression: brightness_source=(bmu, 0.0) previously divided by zero and turned image black."""
    c = _make_hes_calib(0)
    norm = chroma.CHROMA(c)
    S = np.column_stack([c["stain_vectors"][k] for k in "HES"])
    I0 = np.array(c["I0"])
    img = np.full((8, 8, 3), 120, dtype=np.uint8)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = norm.normalize(
            img, I0, S, c["stats"]["mu"], c["stats"]["sigma"],
            brightness_source=(c["stats"]["brightness_mu"], 0.0),
        )
    assert not any(issubclass(x.category, RuntimeWarning) for x in w)
    # Must remain near gray 120, NOT collapse to all-black [0, 0, 0]
    assert out.mean() > 80


def test_normalize_negative_brightness_sigma_raises():
    c = _make_hes_calib(0)
    norm = chroma.CHROMA(c)
    S = np.column_stack([c["stain_vectors"][k] for k in "HES"])
    img = np.full((4, 4, 3), 120, dtype=np.uint8)
    with pytest.raises(ValueError, match="sigma"):
        norm.normalize(img, c["I0"], S, c["stats"]["mu"], c["stats"]["sigma"],
                       brightness_source=(0.2, -0.1))


def test_extreme_gains_no_overflow_warning():
    c = _make_hes_calib(0)
    norm = chroma.CHROMA(c)
    img = _synthetic_patch(1, shape=(8, 8))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out_n = chroma.apply_calib(img, c, norm, gains=(1000.0, -1000.0, 1000.0, 1000.0), rank3=False)
        out_t = chroma.apply_calib(img, c, norm, gains=(1000.0, -1000.0, 1000.0, 1000.0), rank3=True)
    assert not any(issubclass(x.category, RuntimeWarning) for x in w)
    assert out_n.dtype == np.uint8 and out_t.dtype == np.uint8


def test_transfer_linear_negative_float_input_and_extreme_gmax_no_nan():
    gtex = _load_gtex_calibs(limit=2)
    arr = np.array([[[-5.0, 0.0, 255.0], [100.0, 120.0, 140.0]]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = chroma.transfer_linear(arr, gtex[0], gtex[1], g_max=1000.0)
    assert not any(issubclass(x.category, RuntimeWarning) for x in w)
    assert out.shape == (1, 2, 3) and out.dtype == np.uint8


# ---------------------------------------------------------------------------
# 4. Input validation & iterator handling
# ---------------------------------------------------------------------------

def test_site_target_and_he_target_accept_generators():
    c1, c2 = _make_hes_calib(1), _make_hes_calib(2)
    assert chroma.site_target(c for c in [c1, c2]) == chroma.site_target([c1, c2])

    gtex = _load_gtex_calibs(limit=5)
    assert chroma.he_target(c for c in gtex) == chroma.he_target(gtex)


def test_site_target_validation():
    with pytest.raises(ValueError, match="empty"):
        chroma.site_target([])
    with pytest.raises(ValueError, match="None"):
        chroma.site_target([_make_hes_calib(0), None])
    with pytest.raises(ValueError, match="stats_full"):
        chroma.site_target([_make_hes_calib(0, with_stats_full=False)])
    bad = _make_hes_calib(0)
    bad["stain_vectors"]["H"] = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="zero"):
        chroma.site_target([bad])


def test_he_target_validation():
    with pytest.raises(ValueError, match="empty"):
        chroma.he_target([])
    gtex = _load_gtex_calibs(limit=1)
    with pytest.raises(ValueError, match="None"):
        chroma.he_target([gtex[0], None])
    collinear = json.loads(json.dumps(gtex[0]))
    collinear["stain_vectors"]["E"] = list(collinear["stain_vectors"]["H"])
    with pytest.raises(ValueError, match="collinear"):
        chroma.he_target([collinear])


def test_chroma_and_transfer_linear_validation():
    c = _make_hes_calib(0)
    with pytest.raises(ValueError, match="z_clip"):
        chroma.CHROMA(c, z_clip=0.5)
    with pytest.raises(ValueError, match="z_clip"):
        chroma.CHROMA(c, z_clip=0.0)

    bad_i0 = json.loads(json.dumps(c))
    bad_i0["I0"] = [240.0, 0.0, 240.0]
    with pytest.raises(ValueError, match="I0"):
        chroma.CHROMA(bad_i0)

    norm = chroma.CHROMA(c)
    for bad_img in (np.zeros((8, 8), np.uint8), np.zeros((8, 3), np.uint8), np.zeros((8, 8, 4), np.uint8)):
        with pytest.raises(ValueError, match="RGB"):
            norm.decompose(bad_img)
        with pytest.raises(ValueError, match="RGB"):
            chroma.apply_calib(bad_img, c, norm, rank3=False)
        with pytest.raises(ValueError, match="RGB"):
            chroma.apply_calib(bad_img, c, norm, rank3=True)

    img = np.full((4, 4, 3), 120, np.uint8)
    with pytest.raises(ValueError, match="gains"):
        chroma.apply_calib(img, c, norm, gains=(1.0, 1.0, 1.0), rank3=False)
    with pytest.raises(ValueError, match="gains"):
        chroma.apply_calib(img, c, norm, gains=(1.0, 1.0, 1.0), rank3=True)

    c_no_full = _make_hes_calib(0, with_stats_full=False)
    with pytest.raises(ValueError, match="stats_full"):
        chroma.apply_calib(img, c_no_full, norm, rank3=True)

    gtex = _load_gtex_calibs(limit=2)
    with pytest.raises(ValueError, match="g_max"):
        chroma.transfer_linear(img, gtex[0], gtex[1], g_max=0.5)
    with pytest.raises(ValueError, match="RGB"):
        chroma.transfer_linear(np.zeros((8, 8, 4), np.uint8), gtex[0], gtex[1])


# ---------------------------------------------------------------------------
# 5. Calibration validation & edge-case tests (stubbed + real when installed)
# ---------------------------------------------------------------------------

def test_auto_calibrate_input_validation():
    with pytest.raises(ValueError, match="at least one"):
        chroma.auto_calibrate([])
    with pytest.raises(ValueError, match="RGB"):
        chroma.auto_calibrate([np.zeros((16, 16), dtype=np.uint8)])
    with pytest.raises(ValueError, match="uint8"):
        chroma.auto_calibrate([np.zeros((16, 16, 3), dtype=np.float32)])
    with pytest.raises(ValueError, match="empty"):
        chroma.auto_calibrate([np.zeros((0, 0, 3), dtype=np.uint8)])
    with pytest.raises(ValueError, match="n_pixels_per"):
        chroma.auto_calibrate([np.zeros((16, 16, 3), dtype=np.uint8)], n_pixels_per=0)


def test_auto_calibrate_generator_caching_and_edge_cases(monkeypatch):
    """Verify generator support, single Otsu call per thumb, blank tile error, degenerate NMF error."""
    otsu_calls = []

    def fake_otsu(thumb):
        otsu_calls.append(thumb.shape)
        sat = thumb.max(axis=2) - thumb.min(axis=2)
        return sat > 10

    monkeypatch.setattr(chroma, "_otsu_tissue", fake_otsu)

    # Blank white thumbnail -> clear ValueError (no tissue pixels)
    white = np.full((32, 32, 3), 250, dtype=np.uint8)
    with pytest.raises(ValueError, match="aucun pixel tissulaire"):
        chroma.auto_calibrate([white])
    assert len(otsu_calls) == 1

    # Inject lightweight sklearn.decomposition stub to test degenerate NMF & generator path
    fake_sklearn = types.ModuleType("sklearn")
    fake_decomp = types.ModuleType("sklearn.decomposition")

    def fake_nmf_zero(X, n_components, init, H, W, update_H, max_iter, random_state):
        H_bad = H.copy()
        H_bad[2] = 0.0
        return W, H_bad, 1

    fake_decomp.non_negative_factorization = fake_nmf_zero
    fake_sklearn.decomposition = fake_decomp
    monkeypatch.setitem(sys.modules, "sklearn", fake_sklearn)
    monkeypatch.setitem(sys.modules, "sklearn.decomposition", fake_decomp)

    patch = _synthetic_patch(12, shape=(32, 32))
    with pytest.raises(ValueError, match="norme nulle"):
        chroma.auto_calibrate([patch])

    # Valid NMF via generator: _otsu_tissue must be called only ONCE per thumb
    def fake_nmf_ok(X, n_components, init, H, W, update_H, max_iter, random_state):
        return W, H.copy(), 1

    fake_decomp.non_negative_factorization = fake_nmf_ok
    otsu_calls.clear()
    cal = chroma.auto_calibrate(p for p in [patch, patch])
    assert len(otsu_calls) == 2
    assert cal["n_slides"] == 2
    assert "stats_full" in cal and "calib_id" in cal


def test_calibrate_he_input_validation_and_blank_tile():
    with pytest.raises(ValueError, match="RGB"):
        chroma.calibrate_he(np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="RGB"):
        chroma.calibrate_he(np.zeros((32, 32, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="non-negative"):
        chroma.calibrate_he(np.full((8, 8, 3), -1.0))

    assert chroma.calibrate_he(np.zeros((0, 0, 3), dtype=np.uint8)) is None
    # Constant/uniform tiles return None cleanly without calling skimage
    assert chroma.calibrate_he(np.full((64, 64, 3), 255, dtype=np.uint8)) is None
    assert chroma.calibrate_he(np.full((64, 64, 3), 0, dtype=np.uint8)) is None
    assert chroma.calibrate_he(np.full((64, 64, 3), 128, dtype=np.uint8)) is None


def test_calibrate_he_clips_negative_od_and_handles_degenerate_nmf(monkeypatch):
    """Regression: bright pink tissue pixels with channel > I0 yield negative OD; NMF must receive >= 0."""
    fake_skimage = types.ModuleType("skimage")
    fake_filters = types.ModuleType("skimage.filters")
    fake_filters.threshold_otsu = lambda sat: float(0.5 * (sat.min() + sat.max()))
    fake_skimage.filters = fake_filters

    fake_sklearn = types.ModuleType("sklearn")
    fake_decomp = types.ModuleType("sklearn.decomposition")

    seen_min = []

    class FakeNMF:
        def __init__(self, n_components, **kwargs):
            self.n_components = n_components
            self.reconstruction_err_ = 0.01

        def fit(self, X, W=None, H=None):
            seen_min.append(float(X.min()))
            if X.min() < 0:
                raise ValueError("Negative values in data passed to NMF (input X)")
            self.components_ = H.copy()
            return self

    fake_decomp.NMF = FakeNMF
    fake_sklearn.decomposition = fake_decomp
    monkeypatch.setitem(sys.modules, "skimage", fake_skimage)
    monkeypatch.setitem(sys.modules, "skimage.filters", fake_filters)
    monkeypatch.setitem(sys.modules, "sklearn", fake_sklearn)
    monkeypatch.setitem(sys.modules, "sklearn.decomposition", fake_decomp)

    # Construct slide where glass background has I0 ≈ 220, while bright eosin tissue has R=250 > I0!
    img = np.full((80, 80, 3), 220, dtype=np.uint8)
    img[:, 20:] = np.array([250, 90, 180], dtype=np.uint8)  # R > I0 -> negative OD[0] before clip!

    cal = chroma.calibrate_he(img)
    assert cal is not None
    assert seen_min and seen_min[0] >= 0.0

    # Degenerate collinear NMF components -> returns None instead of NaN
    class CollinearNMF(FakeNMF):
        def fit(self, X, W=None, H=None):
            self.components_ = np.stack([chroma.HE_H0, chroma.HE_H0])
            return self

    fake_decomp.NMF = CollinearNMF
    assert chroma.calibrate_he(img) is None

    # Degenerate zero-norm NMF component -> returns None instead of NaN
    class ZeroNMF(FakeNMF):
        def fit(self, X, W=None, H=None):
            self.components_ = np.stack([chroma.HE_H0, np.zeros(3)])
            return self

    fake_decomp.NMF = ZeroNMF
    assert chroma.calibrate_he(img) is None


def test_calibrate_he_bright_eosin_real_sklearn():
    """End-to-end test with real scikit-image & scikit-learn when installed."""
    pytest.importorskip("skimage")
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    img = np.full((100, 100, 3), 215, dtype=np.uint8)
    # Tissue region with R=252 > I0=215 (guaranteed negative OD on R channel)
    tissue = np.zeros((100, 70, 3), dtype=np.float64)
    tissue[:50] = [252, 95, 185]   # bright eosin (R > I0)
    tissue[50:] = [95, 85, 165]    # hematoxylin
    tissue += rng.normal(0, 4, tissue.shape)
    img[:, 30:] = np.clip(tissue, 0, 255).astype(np.uint8)

    cal = chroma.calibrate_he(img)
    assert cal is not None
    assert all(np.all(np.isfinite(v)) for v in cal["stain_vectors"].values())


def test_torch_transfer_validation():
    with pytest.raises(ValueError, match="empty"):
        chroma.TorchTransfer([])
    gtex = _load_gtex_calibs(limit=2)
    with pytest.raises(ValueError, match="None"):
        chroma.TorchTransfer([gtex[0], None])

    torch = pytest.importorskip("torch")
    tt = chroma.TorchTransfer((c for c in gtex), device="cpu")
    x = torch.rand(2, 3, 8, 8)
    idx = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="g_max"):
        tt(x, idx, idx, g_max=0.5)
    with pytest.raises(ValueError, match="p must be"):
        tt.augment(x, idx, p=1.5)
