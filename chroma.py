#!/usr/bin/env python3
"""CHROMA — normaliseur colorimétrique HES par décomposition CMYK en densité optique.

Calibrated Histological Reconstruction Of Multiplexed Absorbances. Les 3 colorants HES
(Hématoxyline/Éosine/Safran) = 3 primaires soustractives (C/M/Y) ; le passage en densité
optique (OD = -log10(I/I0), loi de Beer-Lambert) rend le mélange additif → déconvolution
linéaire par matrice de stain S (3x3, inversible). Canal K = résiduel HORS-CÔNE, non
normalisé (à mesurer sur méconium natif avant d'en faire un argument : un brun est un
mélange POSITIF de H+E+S, donc dans le cône → K ne s'allume pas dessus).

Deux chemins distincts, à ne pas confondre :
  - `normalize()`  : gris séparé (S⊥, rang 2) — robuste à la dérive d'exposition/I0 ;
  - `decompose()`  : rang 3 plein — concentrations identifiables et K défini.

Calibration AUTOMATIQUE par NMF (aucune annotation, décision Prefect chroma 2026-07-18) :
pool de pixels tissulaires OD sur ~10 lames HES → NMF 3 comp → vecteurs H/E/S appariés par
cosinus à la base canonique H0. Un fichier JSON de calib par site.

API :
    calib = auto_calibrate([thumb_rgb, ...])          # dict cible (sérialisable JSON)
    src   = auto_calibrate([thumb_rgb_de_la_lame])    # calib source d'UNE lame
    norm  = CHROMA(calib)
    fn    = make_stain_fn(src, norm)                  # PIL->PIL, branché dans embed_multimag

Mode H&E (2.4) :
    cal   = calibrate_he(thumb_rgb)                   # 2 colorants + direction résiduelle
    cible = he_target([cal, ...])                     # cible médiane
    out   = transfer_linear(patch, cal, cible)        # numpy ; TorchTransfer = même équation sur GPU
"""
import hashlib
import json
from itertools import combinations, permutations

import numpy as np

__version__ = "2.4"

# Transfert rang 3 : fondu vers le natif quand le capteur sature (OD max de 1,2 à 1,8 ;
# au-delà la décomposition n'a plus de sens). Fondu et pas coupure : pas de bord net.
FADE_OD = (1.2, 1.8)

# Axe gris unitaire : direction [1,1,1] en OD = variation d'épaisseur/brightness sans
# couleur. On la retire de l'OD avant décomposition pour que le safran ne capte pas le
# gris (Test 2 spec : séparation brightness/safran).
GRAY = np.ones(3) / np.sqrt(3.0)

# Pénalité de norme du NNLS sur le chemin NORMALISATION seulement (voir _nnls3). Effet
# identique de 0,003 à 0,03 ; écart aux pixels sains 0,06 niveau de gris. La calibration
# (auto_calibrate) reste à 0 : les 2214 calibs et les cibles ne bougent pas.
LAM_NORM = 0.01


def _validate_rgb(img, *, require_uint8=False):
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got shape {arr.shape}")
    if require_uint8 and arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB image, got dtype {arr.dtype}")
    return arr


def _validate_I0(I0):
    arr = np.asarray(I0, float)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)) or not np.all(arr > 0):
        raise ValueError(f"I0 must be a finite 3-element vector with values > 0, got {I0!r}")
    return arr


def _validate_S(S):
    arr = np.asarray(S, float)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Stain matrix S must be a finite (3, 3) array, got shape {arr.shape}")
    return arr


def _gray_removed(S):
    """Matrice de stain (colonnes H/E/S) projetée hors de l'axe gris : S⊥ = S − ĝ(ĝᵀS).
    Chaque colonne devient purement chromatique (somme des composantes = 0)."""
    return S - np.outer(GRAY, GRAY @ S)


def _nnls3(x, S, lam=0.0):
    """NNLS exact batché : argmin_c≥0 ‖x − S·cᵀ‖ pour 3 colonnes (x (N,3), S (3,3)).
    L'optimum non-négatif à 3 variables appartient à l'un des 7 ensembles actifs non
    vides ou à la solution nulle ; on les énumère (déterministe, vectorisé, sans SciPy).
    Sur S⊥ (rang 2) la solution min-norm à 3 actifs sort souvent négative → écartée, et
    le NNLS retombe sur une combinaison 1-2 colonnes propre (calme la sur-sat. de E).

    lam > 0 : choix de l'ensemble actif sur ‖résidu‖² + lam·‖c‖². Sur S⊥, H⊥ et S⊥ sont
    presque opposés : un bruit chromatique perpendiculaire à leur axe (pixels quasi blancs)
    n'est atteint EXACTEMENT que par c_H, c_S ~30x le signal qui s'annulent, et des gains
    différents par colorant cassent l'annulation → mouchetures cyan (7 % des patchs avec la
    cible v2, Prefect 2026-10-06). Avec lam la solution approchée l'emporte, le reste part
    dans K (recopié tel quel par normalize). lam = 0 : comportement historique."""
    x = np.asarray(x, np.float64)
    best_c = np.zeros((len(x), 3))
    best_err = np.einsum("ij,ij->i", x, x)
    for size in (1, 2, 3):
        for sub in combinations(range(3), size):
            A = S[:, sub]
            coeff = x @ np.linalg.pinv(A, rcond=1e-10).T
            feas = np.all(coeff >= -1e-10, axis=1)
            if not feas.any():
                continue
            coeff = np.maximum(coeff, 0.0)
            res = x - coeff @ A.T
            err = np.einsum("ij,ij->i", res, res) + lam * np.einsum("ij,ij->i", coeff, coeff)
            imp = feas & (err < best_err)
            if imp.any():
                best_c[imp] = 0.0
                for j, s in enumerate(sub):
                    best_c[imp, s] = coeff[imp, j]
                best_err[imp] = err[imp]
    return best_c


def _robust_loc_scale(a, axis=0):
    """Médiane + échelle robuste (1.4826·MAD ≈ σ pour du gaussien). Résiste aux
    pixels sombres/pigments qui gonflent mean/std. Pour T/Sat (non zéro-inflés)."""
    med = np.median(a, axis=axis)
    scale = 1.4826 * np.median(np.abs(a - med), axis=axis) + 1e-6
    return med, scale


def _conc_stats(c):
    """loc/scale robustes par colorant, sur le SUPPORT POSITIF. Les concentrations
    sont zéro-inflées (la plupart des pixels n'ont pas un colorant donné) : médiane
    et MAD GLOBALES s'effondrent à 0 → le canal serait annulé à la normalisation. On
    estime donc médiane/MAD sur c[:,j] > eps (le lobe « colorant présent »)."""
    med = np.zeros(c.shape[1]); scale = np.zeros(c.shape[1])
    for j in range(c.shape[1]):
        pos = c[c[:, j] > 1e-4, j]
        if len(pos) < 16:
            med[j], scale[j] = 0.0, 1e-6
        else:
            med[j] = np.median(pos)
            scale[j] = 1.4826 * np.median(np.abs(pos - med[j])) + 1e-6
    return med, scale


def _rank3_stats(od, S):
    """Stats de concentration en RANG 3 (c = NNLS(S, od)) : gains de `CHROMA.transfer`.
    `stats.mu` (rang 2) n'y convient pas : H⊥ et S⊥ s'y substituent, les concentrations
    sont zéro-inflées et mu_t/mu_s explose (gain H jusqu'à 1e4 mesuré sur 40 lames)."""
    c, K = _channels_rank3(od, S)
    mu, sigma = _conc_stats(c)
    kn = np.linalg.norm(K, axis=1)
    return {"mu": mu.tolist(), "sigma": sigma.tolist(),
            "frac_pos": (c > 1e-4).mean(0).tolist(), "frac_3": float((c > 1e-4).all(1).mean()),
            "K_p50": float(np.median(kn)), "K_p95": float(np.percentile(kn, 95)),
            "n_pixels": int(len(od))}


def site_target(calibs, site=None):
    """Cible MÉDIANE d'un site à partir de calibs source (chacune avec `stats_full`) :
    vecteurs H/E/S médians renormalisés, I0 et stats médians. Pas de lecture de lame.
    Préférée à une NMF sur un petit pool : la cible v2 (10 lames) avait un H tiré vers le
    rouge → noyaux bleu-vert après transfert (5,5 % de patchs vs 0,2 % avec la médiane)."""
    calibs = list(calibs)
    if not calibs:
        raise ValueError("calibs must not be empty")
    if any(c is None for c in calibs):
        raise ValueError("calibs contains None entries")
    if any("stats_full" not in c for c in calibs):
        raise ValueError("site_target requires `stats_full` in every calibration (chroma >= 2.3)")
    sv = {}
    for k in ("H", "E", "S"):
        vecs = []
        for c in calibs:
            vk = np.asarray(c["stain_vectors"][k], float)
            nk = np.linalg.norm(vk)
            if not np.isfinite(nk) or nk <= 0:
                raise ValueError(f"stain vector {k!r} has zero or non-finite norm")
            vecs.append(vk / nk)
        v = np.median(vecs, axis=0)
        nv = np.linalg.norm(v)
        if not np.isfinite(nv) or nv <= 0:
            raise ValueError(f"median stain vector {k!r} has zero or non-finite norm")
        sv[k] = (v / nv).tolist()
    med = lambda f: np.median([f(c) for c in calibs], axis=0).tolist()
    st = {k: med(lambda c, k=k: c["stats"][k]) for k in calibs[0]["stats"]}
    out = {"method": "site_median", "chroma_version": __version__,
           "I0": med(lambda c: c["I0"]), "stain_vectors": sv, "stats": st,
           "stats_full": {"mu": med(lambda c: c["stats_full"]["mu"]),
                          "sigma": med(lambda c: c["stats_full"]["sigma"])},
           "n_slides": len(calibs)}
    if site:
        out["site"] = site
    out["calib_id"] = calib_id(out)
    return out


def calib_id(calib: dict) -> str:
    """Empreinte courte (8 hex) de la matrice de calib — identifie sa version."""
    sv = calib["stain_vectors"]
    to_list = lambda v: v.tolist() if isinstance(v, np.ndarray) else v
    key = json.dumps([to_list(calib["I0"]), to_list(sv["H"]), to_list(sv["E"]), to_list(sv["S"])],
                     sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
#  Calibration automatique (NMF) — pas d'annotation
# ---------------------------------------------------------------------------

def _otsu_tissue(thumb):
    """Masque tissu (True=tissu) sur la saturation HSV, seuil Otsu assoupli."""
    import cv2
    sat = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)[:, :, 1]
    t, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return sat >= max(1, int(t * 0.4))


def auto_calibrate(thumbs, n_pixels_per=500_000, seed=0):
    """Calibration NMF sur une liste de vignettes RGB uint8 (HES routine uniquement).

    Retourne dict {I0, stain_vectors{H,E,S}, stats{mu,sigma}, meta}. `thumbs` = liste de
    ndarray (H,W,3) uint8 déjà chargés (découplé de l'I/O lame).
    """
    thumbs = [_validate_rgb(t, require_uint8=True) for t in thumbs]
    if not thumbs:
        raise ValueError("auto_calibrate requires at least one RGB uint8 thumbnail")
    if any(t.size == 0 for t in thumbs):
        raise ValueError("auto_calibrate received an empty thumbnail")
    if n_pixels_per <= 0:
        raise ValueError(f"n_pixels_per must be > 0, got {n_pixels_per}")
    rng = np.random.default_rng(seed)

    # --- I0 = verre (fond clair) : non-tissu ET brillant. Le >180 écarte le padding
    # noir des vignettes OMNISSIAH (tuiles manquantes = zéros), sinon I0 s'effondre. ---
    masks = [_otsu_tissue(t) for t in thumbs]
    bg = []
    for t, m in zip(thumbs, masks):
        b = t[(~m) & (t.max(2) > 180)]
        if len(b):
            bg.append(b.astype(np.float64))
    # 95e percentile (verre le plus clair), pas la moyenne : robuste au tissu clair
    # résiduel mal masqué. Borné [180,255].
    I0 = (np.clip(np.percentile(np.concatenate(bg), 95, axis=0), 180., 255.)
          if bg else np.array([240., 240., 240.]))

    # --- pool de pixels tissulaires en OD (+ brightness/saturation OD gris-axe) ---
    # ĝ = axe gris unitaire. T (brightness) = od·ĝ = épaisseur tissulaire ;
    # Sat = ‖od − T·ĝ‖ = intensité chromatique (perpendiculaire au gris). Spec CHROMA.
    gray_axis = np.ones(3) / np.sqrt(3.0)
    pool, bright, sat = [], [], []
    for t, m in zip(thumbs, masks):
        px = t[m].astype(np.float64)
        if len(px) > n_pixels_per:
            px = px[rng.choice(len(px), n_pixels_per, replace=False)]
        od = -np.log10(np.clip(px, 1.0, None) / I0)
        T = od @ gray_axis
        bright.append(T)
        sat.append(np.linalg.norm(od - T[:, None] * gray_axis, axis=1))
        od = od[np.linalg.norm(od, axis=1) > 0.15]     # vire les quasi-blancs
        if len(od):
            pool.append(od)
    if not pool:
        raise ValueError("auto_calibrate: aucun pixel tissulaire exploitable (‖OD‖ > 0.15)")
    pool = np.concatenate(pool)
    if len(pool) < 3:
        raise ValueError(f"auto_calibrate: trop peu de pixels tissulaires ({len(pool)} < 3)")
    bright, sat = np.concatenate(bright), np.concatenate(sat)

    # --- NMF ANCRÉE sur base HES canonique. Sans seed, la NMF est non identifiable
    # sur un cône HES : elle tombe sur des axes RGB (H=bleu pur), curseurs S/K morts
    # (dégénérescence constatée 2026-07-18, invariante à la diversité du pool). Le seed
    # custom la garde dans le bassin physique tout en s'ajustant au site. ---
    from sklearn.decomposition import non_negative_factorization
    H0 = np.array([[0.65, 0.70, 0.29],    # H hématoxyline : OD dominante R+G (paraît bleu)
                   [0.09, 0.99, 0.11],    # E éosine       : OD dominante G   (paraît magenta)
                   [0.10, 0.21, 0.97]])   # S safran        : OD dominante B   (paraît jaune)
    H0 /= np.linalg.norm(H0, axis=1, keepdims=True)
    X = np.clip(pool, 0, None)
    W0 = np.clip(X @ np.linalg.pinv(H0), 0, None)
    best_W, best_H, _ = non_negative_factorization(
        X, n_components=3, init="custom", H=H0.copy(), W=W0,
        update_H=True, max_iter=500, random_state=seed)
    # RMSE par pixel sur le W AJUSTÉ (pas W0 : le H bouge, le W initial ne le suit pas
    # → ×18 mesuré) et normalisée par la taille du pool, sinon deux lames de pool
    # différent ne sont pas comparables (Frobenius ∝ √N).
    best_err = float(np.linalg.norm(X - best_W @ best_H) / np.sqrt(X.size))
    norms = np.linalg.norm(best_H, axis=1)
    if not np.all(np.isfinite(best_H)) or np.any(norms <= 0):
        raise ValueError("auto_calibrate: composante NMF dégénérée (norme nulle)")
    vecs = np.array([v / np.linalg.norm(v) for v in best_H])   # 3 vecteurs unitaires

    # --- assignation H/E/S : permutation qui maximise le cosinus à la base canonique H0.
    # On matche le VECTEUR entier (pas un seul canal) → robuste, l'inversion H↔S d'un
    # argmax mono-canal devient structurellement impossible. ---
    best_perm = min(permutations(range(3)),
                    key=lambda p: float(np.sum(1.0 - np.sum(vecs[list(p)] * H0, axis=1))))
    assign = {name: vecs[best_perm[i]] for i, name in enumerate(("H", "E", "S"))}

    # --- stats des concentrations (mu, sigma) sur la CHROMATICITÉ (gris retiré) ---
    # NNLS exact (comme la décompo) + loc/scale ROBUSTES (médiane, MAD) : mu/sigma
    # portent médiane et échelle robuste, mêmes clés JSON (schéma inchangé).
    S = np.column_stack([assign["H"], assign["E"], assign["S"]])
    S_chroma = _gray_removed(S)
    chroma_pool = pool - (pool @ GRAY)[:, None] * GRAY
    c = _nnls3(chroma_pool, S_chroma)
    c_med, c_scale = _conc_stats(c)
    b_med, b_scale = _robust_loc_scale(bright)
    s_med, s_scale = _robust_loc_scale(sat)
    out = {
        "method": "NMF_auto_chroma_separated",
        "chroma_version": __version__,
        "I0": I0.tolist(),
        "stain_vectors": {k: v.tolist() for k, v in assign.items()},
        "stats": {"mu": c_med.tolist(), "sigma": c_scale.tolist(),
                  "brightness_mu": float(b_med), "brightness_sigma": float(b_scale),
                  "sat_mu": float(s_med), "sat_sigma": float(s_scale)},
        "stats_full": _rank3_stats(pool, S),
        "n_slides": len(thumbs),
        "n_pixels": int(len(pool)),
        "nmf_reconstruction_error": float(best_err),
    }
    out["calib_id"] = calib_id(out)
    return out


# ---------------------------------------------------------------------------
#  H&E mode (2.4) — two-stain calibration and linear rank-3 transfer
#  (preprint: GTEx calibrations, training transfer, PLISM inference benchmark).
#  Additive: nothing above or below changes, HES outputs are bit-identical to 2.3
#  (tests/test_hes_unchanged.py).
# ---------------------------------------------------------------------------

HE_H0 = np.array([0.650, 0.704, 0.286]) / np.linalg.norm([0.650, 0.704, 0.286])   # Ruifrok & Johnston
HE_E0 = np.array([0.072, 0.990, 0.105]) / np.linalg.norm([0.072, 0.990, 0.105])


def calibrate_he(rgb):
    """Two-stain (H&E) calibration of ONE slide, from an RGB uint8 thumbnail or tile mosaic (H,W,3).

    I0 = 95th percentile of the glass (bounded to 180-255), OD in log10, NMF with 2 components
    anchored on Ruifrok's H and E. The third vector ("S" key, for API compatibility) is the
    RESIDUAL direction H×E, not saffron: it makes the 3×3 matrix invertible and its mu is small.
    stats.mu = median concentration on each stain's positive support (|c| for the residual).
    Returns the calibration dict, or None if there is too little tissue (< 1,000 OD pixels).
    Needs scikit-image (Otsu on the continuous saturation, as for the published calibrations)."""
    th = np.asarray(rgb, np.float64)
    if th.ndim != 3 or th.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got shape {th.shape}")
    if th.size == 0:
        return None
    mx, mn = th.max(-1), th.min(-1)
    if mn.min() < 0:
        raise ValueError("RGB values must be non-negative")
    sat = (mx - mn) / (mx + 1)
    if sat.max() == sat.min():
        return None
    from skimage.filters import threshold_otsu
    from sklearn.decomposition import NMF
    tis = (sat > threshold_otsu(sat)) & (mx > 40)
    bg = ~tis & (mx > 180)
    I0 = np.clip(np.percentile(th[bg], 95, axis=0), 180, 255) if bg.sum() > 100 else np.full(3, 255.0)
    od = -np.log10(np.clip(th[tis], 1, None) / I0)
    od = od[(od.sum(1) > 0.15) & (od.max(1) < 3)]
    if len(od) < 1000:
        return None
    od = od[np.random.default_rng(0).choice(len(od), min(200_000, len(od)), replace=False)]
    od_nmf = np.clip(od, 0.0, None)
    W0 = np.stack([HE_H0, HE_E0])
    A0 = np.clip(od_nmf @ np.linalg.pinv(W0), 1e-4, None)
    nmf = NMF(2, init="custom", max_iter=500, random_state=0).fit(od_nmf, W=A0, H=W0.copy())
    norms = np.linalg.norm(nmf.components_, axis=1, keepdims=True)
    if not np.all(np.isfinite(nmf.components_)) or np.any(norms <= 0):
        return None
    V = nmf.components_ / norms
    if V[0] @ HE_H0 < V[1] @ HE_H0:
        V = V[::-1]
    H, E = V
    R = np.cross(H, E)
    r_norm = np.linalg.norm(R)
    if not np.isfinite(r_norm) or r_norm < 1e-12:
        return None
    R /= r_norm
    c = od @ np.linalg.inv(np.stack([H, E, R]))
    mu = [float(np.median(c[c[:, j] > 1e-4, j])) if (c[:, j] > 1e-4).sum() > 16 else 1e-3 for j in range(2)]
    mu.append(max(float(np.median(np.abs(c[:, 2]))), 1e-3))
    out = {"method": "HE_NMF2_residual", "chroma_version": __version__, "I0": I0.tolist(),
           "stain_vectors": {"H": H.tolist(), "E": E.tolist(), "S": R.tolist()},
           "stats": {"mu": mu}, "cos_canonical": [float(H @ HE_H0), float(E @ HE_E0)],
           "nmf_error": float(nmf.reconstruction_err_)}
    out["calib_id"] = calib_id(out)
    return out


def he_target(calibs):
    """Median H&E target from per-slide `calibrate_he` outputs: median H and E renormalised,
    residual recomputed as H×E, median I0 and mu (the preprint's GTEx target, 1,967 slides)."""
    calibs = list(calibs)
    if not calibs:
        raise ValueError("calibs must not be empty")
    if any(c is None for c in calibs):
        raise ValueError("calibs contains None entries")
    H, E = (np.median([c["stain_vectors"][k] for c in calibs], 0) for k in "HE")
    nh, ne = np.linalg.norm(H), np.linalg.norm(E)
    if not (np.isfinite(nh) and nh > 0 and np.isfinite(ne) and ne > 0):
        raise ValueError("median H or E stain vector has zero or non-finite norm")
    H, E = H / nh, E / ne
    R = np.cross(H, E)
    nr = np.linalg.norm(R)
    if not np.isfinite(nr) or nr < 1e-12:
        raise ValueError("median H and E stain vectors are collinear")
    R /= nr
    out = {"method": "HE_median", "chroma_version": __version__,
           "I0": np.median([c["I0"] for c in calibs], 0).tolist(),
           "stain_vectors": {"H": H.tolist(), "E": E.tolist(), "S": R.tolist()},
           "stats": {"mu": np.median([c["stats"]["mu"] for c in calibs], 0).tolist()},
           "n_slides": len(calibs)}
    out["calib_id"] = calib_id(out)
    return out


def transfer_linear(rgb, src, tgt, g_max=2.0):
    """RGB uint8 patch → RGB uint8 recoloured from calibration `src` to `tgt` (H&E or HES).

    Linear rank-3 transfer, the equation of the training augmentation (`TorchTransfer`):
    c = OD·W_src⁻¹, OD' = (c·g)·W_tgt, g = mu_tgt/mu_src bounded to [1/g_max, g_max].
    Natural-log OD with +1 offsets; no NNLS, no saturation fade (see CHROMA.transfer)."""
    if not np.isfinite(g_max) or g_max < 1.0:
        raise ValueError(f"g_max must be finite and >= 1.0, got {g_max!r}")
    arr = np.asarray(rgb, np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected RGB array with last dimension 3, got shape {arr.shape}")
    Ws, Wt = (np.array([c["stain_vectors"][k] for k in "HES"], dtype=np.float64) for c in (src, tgt))
    I0s, I0t = _validate_I0(src["I0"]), _validate_I0(tgt["I0"])
    g = np.clip(np.array(tgt["stats"]["mu"], dtype=np.float64)
                / np.maximum(src["stats"]["mu"], 1e-3), 1 / g_max, g_max)
    od = -np.log((np.maximum(arr, 0.0) + 1) / (I0s + 1))
    od2 = (od @ np.linalg.inv(Ws) * g) @ Wt
    return np.clip((I0t + 1) * np.exp(np.clip(-od2, -700.0, 700.0)) - 1, 0, 255).astype(np.uint8)


class TorchTransfer:
    """`transfer_linear` on GPU, batched: the CHROMA arm of the preprint's distillation.

        tt = TorchTransfer([calib_slide_0, calib_slide_1, ...])
        x = tt.augment(x, src)          # x float [0,1] (B,3,H,W), src (B,) slide indices
        x = tt(x, src, tgt)             # explicit targets (B,)
    """

    def __init__(self, calibs, device="cuda"):
        calibs = list(calibs)
        if not calibs:
            raise ValueError("calibs must not be empty")
        if any(c is None for c in calibs):
            raise ValueError("calibs contains None entries")
        import torch
        f = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
        self.W = f([[c["stain_vectors"][k] for k in "HES"] for c in calibs])    # (n, 3 stains, 3 RGB)
        self.Wi = torch.linalg.inv(self.W)
        self.mu = f([c["stats"]["mu"] for c in calibs]).clamp(min=1e-3)
        self.I0 = f([c["I0"] for c in calibs])
        self.n = len(calibs)

    def __call__(self, x, src, tgt, g_max=2.0):
        if not np.isfinite(g_max) or g_max < 1.0:
            raise ValueError(f"g_max must be finite and >= 1.0, got {g_max!r}")
        import torch
        xi = x.permute(0, 2, 3, 1) * 255                                        # (B,H,W,3)
        od = -torch.log((xi + 1) / (self.I0[src][:, None, None] + 1))
        c = od @ self.Wi[src][:, None]
        g = (self.mu[tgt] / self.mu[src]).clamp(1 / g_max, g_max)
        od2 = (c * g[:, None, None]) @ self.W[tgt][:, None]
        xo = ((self.I0[tgt][:, None, None] + 1) * torch.exp(-od2) - 1) / 255
        return xo.clamp(0, 1).permute(0, 3, 1, 2)

    def augment(self, x, src, p=0.5, g_max=2.0):
        """Recolour a fraction p of the batch towards slides drawn at random (training: p = 0.5)."""
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {p!r}")
        import torch
        m = torch.rand(x.shape[0], device=x.device) < p
        if not m.any():
            return x
        t = torch.randint(self.n, (int(m.sum()),), device=x.device)
        x = x.clone()
        x[m] = self(x[m], src[m], t, g_max)
        return x


# ---------------------------------------------------------------------------
#  Normaliseur
# ---------------------------------------------------------------------------

def _channels_rank3(od, S):
    """od (N,3) → (c, K) en RANG 3 PLEIN, sans retirer le gris. c = NNLS(S, od) ≥ 0,
    K = od − S·c = résidu hors-cône HES (pigments : méconium, hémosidérine).

    Pourquoi pas S⊥ ici : S⊥ (rang 2) engendre TOUT le plan chromatique où vit le signal,
    son cône couvre le plan → K ≡ 0 (mesuré 1e-16 sur tissu réel, méconium compris) et
    aucun pixel ne peut porter les 3 colorants à la fois. Le cône simplicial de S (rang 3)
    est un sous-ensemble strict de R³ : un absorbeur hors-cône y laisse un vrai résidu.
    L'invariance d'épaisseur s'obtient par les ratios (od = t·S·c les laisse inchangés),
    pas par la projection. Chemin décomposition sémantique uniquement — la normalisation
    garde `_channels_from_od` (gris séparé), robuste à la dérive d'exposition."""
    c = _nnls3(od, S)
    return c, od - c @ S.T


def _channels_from_od(od, S):
    """od (N,3) → (T, Sat, c, K). Chemin NORMALISATION. Sépare la brightness AVANT la
    décomposition :
      T   = od·ĝ                     brightness (épaisseur tissulaire), scalaire/pixel
      Sat = ‖od − T·ĝ‖               intensité chromatique
      c   = NNLS(S⊥, od − T·ĝ) ≥ 0   concentrations sur la chromaticité (gris retiré)
      K   = od − (T·ĝ + S⊥·c)        résiduel non expliqué (pigments : méconium/sidérine)
    S⊥ = S gray-removed est de rang 2. NNLS exact (pas pinv+clip) : la brightness reste
    portée par T (le safran ne s'allume pas sur le gris) et la non-négativité est résolue
    proprement → moins de sur-saturation du canal E. Reconstruction T·ĝ + S⊥·c + K = od."""
    S_chroma = _gray_removed(S)
    T = od @ GRAY
    chroma = od - T[:, None] * GRAY
    Sat = np.linalg.norm(chroma, axis=1)
    c = _nnls3(chroma, S_chroma, lam=LAM_NORM)
    K = od - (T[:, None] * GRAY + c @ S_chroma.T)
    return T, Sat, c, K


class CHROMA:
    def __init__(self, target_calib: dict, z_clip: float = 6.0):
        if not np.isfinite(z_clip) or z_clip < 1.0:
            raise ValueError(f"z_clip must be finite and >= 1.0, got {z_clip!r}")
        sv = target_calib["stain_vectors"]
        st = target_calib["stats"]
        self.I0_target = _validate_I0(target_calib["I0"])
        self.S_target = _validate_S(np.column_stack([np.asarray(sv[k], float) for k in ("H", "E", "S")]))
        self.S_target_chroma = _gray_removed(self.S_target)
        self.mu_target = np.asarray(st["mu"], float)
        self.sigma_target = np.asarray(st.get("sigma", [1.0, 1.0, 1.0]), float)
        self.z_clip = float(z_clip)     # borne le z-score src→cible (stats robustes)
        # stats brightness/saturation (optionnelles : absentes des calibs v1)
        self.bmu = st.get("brightness_mu")
        self.bsig = st.get("brightness_sigma")
        # stats rang 3 (optionnelles : calibs < 2.3) — requises par transfer()
        sf = target_calib.get("stats_full")
        self.mu_full_target = None if sf is None else np.asarray(sf["mu"], float)

    @staticmethod
    def _od(img, I0):
        I0 = _validate_I0(I0)
        return -np.log10(np.clip(np.asarray(img, dtype=np.float64), 1.0, None) / I0)

    def decompose(self, img, I0=None):
        """img (H,W,3) uint8 → dict des canaux (H,E,S,K,T,Sat + ratios + od), maps 2D.

        Rang 3 plein (gris NON retiré) : concentrations identifiables et K = vrai résidu
        hors-cône. T et Sat restent fournis comme covariables descriptives, plus comme
        quelque chose qu'on soustrait avant."""
        img = _validate_rgb(img)
        I0 = self.I0_target if I0 is None else _validate_I0(I0)
        h, w = img.shape[:2]
        od = self._od(img, I0).reshape(-1, 3)
        c, K = _channels_rank3(od, self.S_target)
        T = od @ GRAY
        Sat = np.linalg.norm(od - T[:, None] * GRAY, axis=1)
        H, E, S = c[:, 0], c[:, 1], c[:, 2]
        # plancher physique au dénominateur (~10% d'une concentration présente typique
        # ≈0.13) : borne les ratios là où le colorant de référence est absent (sinon
        # H/E explose à ~1e9 sur les 9% de pixels sans éosine). Ratio ceiling ≈ 1/eps.
        eps = 1e-2
        return {"H": H.reshape(h, w), "E": E.reshape(h, w), "S": S.reshape(h, w),
                "K": np.linalg.norm(K, axis=1).reshape(h, w),
                "K_vector": K.reshape(h, w, 3),   # résiduel signé → direction (méconium vs sidérine)
                "T": T.reshape(h, w), "Sat": Sat.reshape(h, w),
                "Cellularite": (H / (E + eps)).reshape(h, w),      # noyau/cytoplasme
                "Fibrose": (S / (H + E + eps)).reshape(h, w),      # proportion collagène
                "od": od.reshape(h, w, 3)}

    get_channels = decompose

    def normalize(self, img, I0_source, S_source, mu_source, sigma_source,
                  brightness_source=None, gains=None):
        """img RGB uint8 → RGB uint8 normalisé vers la cible.

        Brightness (T) et chromaticité (concentrations) normalisées SÉPARÉMENT :
          - concentrations : gain multiplicatif médiane src→cible (voir plus bas) ;
          - brightness T : match affine src→cible si stats dispo (sinon T inchangé) ;
          - résiduel K (pigments) : INCHANGÉ.
        gains = (gH,gE,gS,gK) multiplient concentrations + K avant recomposition (défaut 1).

        Concentrations : gain multiplicatif médiane source→cible par canal
        (c·mu_target/mu_source), PAS z-score affine. Le z-score clippait à 0 les canaux
        très en-dessous de la médiane de leur lame (éosine effacée sur les membranes
        méconium d'une lame éosine-riche) → destruction de signal. Le ratio préserve les
        canaux faibles. sigma_source ignoré (gardé dans la signature pour les appelants)."""
        img = _validate_rgb(img)
        S_source = _validate_S(S_source)
        if gains is not None and len(gains) != 4:
            raise ValueError(f"gains must have 4 elements (gH, gE, gS, gK), got {len(gains)}")
        h, w = img.shape[:2]
        od = self._od(img, I0_source).reshape(-1, 3)
        T, _, c_pos, K = _channels_from_od(od, S_source)
        # gain borné [1/z_clip, z_clip] contre l'amplification quand mu_source→0 ;
        # mu_source≈0 → gain 1 (identité, cf _demo mu=0).
        gain = np.divide(self.mu_target, mu_source,
                         out=np.ones_like(np.asarray(mu_source, float)),
                         where=np.asarray(mu_source, float) > 1e-6)
        gain = np.clip(gain, 1.0 / self.z_clip, self.z_clip)
        c_norm = c_pos * gain
        if brightness_source is not None and self.bmu is not None and self.bsig is not None:
            bmu_s, bsig_s = brightness_source
            if bsig_s < 0:
                raise ValueError(f"brightness_source sigma must be >= 0, got {bsig_s!r}")
            if bsig_s > 0:
                T = (T - bmu_s) / bsig_s * self.bsig + self.bmu
            else:
                T = (T - bmu_s) + self.bmu
        if gains is not None:
            c_norm = c_norm * np.asarray(gains[:3], float)
            K = K * float(gains[3])
        od_norm = T[:, None] * GRAY + c_norm @ self.S_target_chroma.T + K
        rgb = self.I0_target * (10.0 ** np.clip(-od_norm.reshape(h, w, 3), -300.0, 300.0))
        return np.clip(rgb, 0, 255).astype(np.uint8)

    def transfer(self, img, I0_source, S_source, mu_full_source, gains=None):
        """img RGB uint8 → RGB uint8 vers la cible, en RANG 3 PLEIN (2.3).

        c = NNLS(S_source, od), gain multiplicatif mu_full_cible/mu_full_source borné
        [1/z_clip, z_clip], recomposition sur les colorants cible, résidu K inchangé, fondu
        vers le natif sur les pixels saturés (FADE_OD). Pas d'axe gris retiré : l'épaisseur
        est proportionnelle dans c, donc conservée. Évite le défaut de normalize() (S⊥ de
        rang 2, H⊥ ≈ −S⊥) : sur les pixels sombres c_H et c_S s'y annulent, des gains
        différents cassent l'annulation → noyaux verts/cyan.
        gains = (gH,gE,gS,gK) comme normalize (défaut 1)."""
        if self.mu_full_target is None:
            raise ValueError("cible sans stats_full : recalibrer en ≥ 2.3 ou utiliser site_target")
        img = _validate_rgb(img)
        S_source = _validate_S(S_source)
        if gains is not None and len(gains) != 4:
            raise ValueError(f"gains must have 4 elements (gH, gE, gS, gK), got {len(gains)}")
        h, w = img.shape[:2]
        od = self._od(img, I0_source).reshape(-1, 3)
        c, K = _channels_rank3(od, S_source)
        mu_s = np.asarray(mu_full_source, float)
        g = np.divide(self.mu_full_target, mu_s, out=np.ones(3), where=mu_s > 1e-6)
        c = c * np.clip(g, 1.0 / self.z_clip, self.z_clip)
        if gains is not None:
            c = c * np.asarray(gains[:3], float)
            K = K * float(gains[3])
        od2 = c @ self.S_target.T + K
        lo, hi = FADE_OD
        wt = np.clip((hi - od.max(1)) / (hi - lo), 0.0, 1.0)[:, None]   # 1 = transféré
        od2 = wt * od2 + (1.0 - wt) * od
        rgb = self.I0_target * (10.0 ** np.clip(-od2.reshape(h, w, 3), -300.0, 300.0))
        return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)   # rint : natif rendu au bit près


def apply_calib(rgb_uint8, source_calib: dict, norm: CHROMA, gains=None, rank3=False):
    """RGB uint8 → RGB uint8 normalisé, à partir d'une calib source (dict). Cœur partagé
    par make_stain_fn (série) et le worker CHROMA du pool CPU (stain_norm.worker_init).
    rank3=True : CHROMA.transfer (2.3, exige stats_full source et cible) ; défaut False =
    normalize() historique, pour ne pas changer les embeddings déjà calculés."""
    sv = source_calib["stain_vectors"]
    st = source_calib["stats"]
    I0_s = np.asarray(source_calib["I0"], float)
    S_s = np.column_stack([np.asarray(sv[k], float) for k in ("H", "E", "S")])
    if rank3:
        if "stats_full" not in source_calib:
            raise ValueError("source sans stats_full : recalibrer en ≥ 2.3")
        return norm.transfer(rgb_uint8, I0_s, S_s, source_calib["stats_full"]["mu"], gains=gains)
    mu_s = np.asarray(st["mu"], float)
    sig_s = np.asarray(st.get("sigma", [1.0, 1.0, 1.0]), float)
    bright_s = ((st["brightness_mu"], st["brightness_sigma"])
                if ("brightness_mu" in st and "brightness_sigma" in st) else None)
    return norm.normalize(rgb_uint8, I0_s, S_s, mu_s, sig_s, brightness_source=bright_s,
                          gains=gains)


def make_stain_fn(source_calib: dict, norm: CHROMA, rank3=False):
    """Fabrique un callable PIL→PIL bindé à la calib source d'une lame (branché comme
    transforms.Lambda dans embed_multimag._build_transform)."""
    from PIL import Image
    return lambda im: Image.fromarray(
        apply_calib(np.asarray(im.convert("RGB")), source_calib, norm, rank3=rank3))


def _demo():
    """Self-check. Les tests 1-3 portent sur `decompose` (rang 3) et PEUVENT échouer :
    une matrice de stain fausse ou permutée fait tomber le test 1."""
    rng = np.random.default_rng(0)
    # vecteurs d'ABSORBANCE (pas de couleur apparente) : H absorbe R+G donc paraît bleue,
    # E absorbe G donc paraît magenta, S absorbe B donc paraît jaune.
    S = np.column_stack([[0.65, 0.70, 0.29],   # H hématoxyline
                         [0.09, 0.99, 0.11],   # E éosine
                         [0.10, 0.21, 0.97]])  # S safran
    S /= np.linalg.norm(S, axis=0)
    c_true = rng.uniform(0, 1.2, size=(64, 64, 3))
    I0 = np.array([240., 240., 240.])
    od = c_true.reshape(-1, 3) @ S.T
    img = np.clip(I0 * 10.0 ** (-od.reshape(64, 64, 3)), 0, 255).astype(np.uint8)

    calib = {"I0": I0.tolist(),
             "stain_vectors": {"H": S[:, 0].tolist(), "E": S[:, 1].tolist(), "S": S[:, 2].tolist()},
             "stats": {"mu": [0., 0., 0.], "sigma": [1., 1., 1.]}}
    norm = CHROMA(calib)

    def patch(od_vec, n=16):
        return np.clip(I0 * 10.0 ** (-np.tile(od_vec, (n, n, 1))), 0, 255).astype(np.uint8)

    # 1) un colorant pur n'allume QUE son canal (c'est ce test qui attrape une inversion
    #    H↔S à l'assignation NMF, cf. bug 2026-07-19)
    for i, name in enumerate(("H", "E", "S")):
        ch = norm.decompose(patch(0.8 * S[:, i]), I0)
        others = [n_ for n_ in ("H", "E", "S") if n_ != name]
        assert abs(ch[name].mean() - 0.8) < 0.05, f"{name} pur : {name}={ch[name].mean():.3f} au lieu de 0.8"
        for o in others:
            assert ch[o].mean() < 0.02, f"{name} pur allume {o} ({ch[o].mean():.3f})"

    # 2) K = résidu hors-cône. Un mélange HES est DANS le cône → K≈0 ; un absorbeur
    #    achromatique (ĝ, pigment formolé/carbone) est hors-cône → K s'allume.
    k_hes = norm.decompose(patch(S @ np.array([0.5, 0.4, 0.3])), I0)["K"].mean()
    k_pig = norm.decompose(patch(1.0 * GRAY), I0)["K"].mean()
    assert k_hes < 0.02, f"K devrait être nul sur du HES pur (K={k_hes:.3f})"
    assert k_pig > 0.05, f"K devrait capter un absorbeur hors-cône (K={k_pig:.3f})"

    # 3) invariance d'épaisseur : od = t·S·c, les RATIOS ne doivent pas bouger (c'est par
    #    les ratios qu'on obtient l'invariance, pas par la projection hors du gris)
    base = S @ np.array([0.35, 0.30, 0.20])
    r1 = norm.decompose(patch(base), I0)["Cellularite"].mean()
    r2 = norm.decompose(patch(2 * base), I0)["Cellularite"].mean()
    assert abs(r1 - r2) / r1 < 0.15, f"ratio non invariant à l'épaisseur ({r1:.3f} vs {r2:.3f})"

    # 4) reconstruction : normalize(src==cible) ≈ identité (chemin gris-séparé, inchangé)
    out = norm.normalize(img, I0, S, np.zeros(3), np.ones(3))
    assert np.abs(out.astype(int) - img.astype(int)).mean() < 2.0, "identité off"
    out_g1 = norm.normalize(img, I0, S, np.zeros(3), np.ones(3), gains=(1, 1, 1, 1))
    assert np.array_equal(out_g1, out), "gains=(1,1,1,1) doit être identité"

    # 5) gains=0 → plus de chroma ni pigment, il reste la brightness grise (R≈G≈B)
    out_g0 = norm.normalize(img, I0, S, np.zeros(3), np.ones(3), gains=(0, 0, 0, 0))
    spread = out_g0.astype(float).std(axis=2).mean()
    assert spread < 2.0, f"gains=0 doit donner du gris (spread={spread:.2f})"

    # 6) transfer (rang 3) : source == cible → identité
    norm.mu_full_target = np.array([0.5, 0.5, 0.5])
    out_t = norm.transfer(img, I0, S, norm.mu_full_target)
    assert np.abs(out_t.astype(int) - img.astype(int)).mean() < 1.0, "transfer identité off"

    # 7) noyau sombre, H doublé : reste bleu-violet (B ≥ G), jamais vert — le défaut de
    #    normalize() que transfer corrige ; pixel saturé (OD max > FADE_OD[1]) laissé natif
    nuc = patch(S @ np.array([1.2, 0.15, 0.05]))
    o = norm.transfer(nuc, I0, S, norm.mu_full_target / np.array([2.0, 1.0, 1.0]))
    assert o[..., 2].mean() >= o[..., 1].mean(), f"noyau vert après transfer : {o[0, 0]}"
    sat = patch(np.full(3, 2.0))
    assert np.array_equal(norm.transfer(sat, I0, S, norm.mu_full_target / 2), sat), "saturé modifié"
    print("chroma _demo OK — colorants purs séparés, K hors-cône, ratios invariants, "
          "normalisation ≈ identité, transfer rang 3 (identité, noyau sombre, saturés)")


if __name__ == "__main__":
    _demo()
