# Inference-time stain normalisation on PLISM

Code and results behind Tables 3 and 4 of the CHROMA preprint (in preparation). Four normalisers
are fitted on each of the 91 PLISM slides and map every slide to one common target, the GTEx
appearance. Frozen encoders are then evaluated with [plismbench](https://github.com/owkin/plism-benchmark).
Everything here uses public data: PLISM tiles (CC BY 4.0) and GTEx histology.

## Results

Colour dispersion of the same tile across the 91 slides (ΔE76 of the tile's mean Lab colour to its
centroid; median over the 8,139 tiles of each slide), `results/colour_dispersion.json`:

| | Median over slides | HR slides (mean) | Worst slide |
|---|---|---|---|
| Native | 10.5 | 37.9 | 45.7 |
| CHROMA (H&E) | 5.5 | 25.6 | 32.7 |
| Macenko | 8.2 | 20.8 | 25.5 |
| Vahadane | 7.3 | 17.6 | 21.1 |
| Reinhard | **3.1** | **8.7** | **9.7** |

plismbench, mean of the three top-10 retrieval scores (cross-scanner, cross-staining, both),
`results/plismbench_leaderboard.csv`:

| Encoder | Native | CHROMA | Macenko | Vahadane | Reinhard |
|---|---|---|---|---|---|
| H0-mini | 0.455 | 0.486 | 0.354 | 0.283 | **0.548** |
| H-optimus-0 | 0.413 | 0.447 | 0.286 | 0.250 | **0.521** |
| DINOv2-S | 0.436 | 0.432 | 0.405 | 0.398 | **0.496** |
| Student trained with CHROMA | 0.354 | 0.352 | 0.223 | 0.212 | **0.361** |
| Student control | 0.248 | 0.266 | 0.180 | 0.186 | **0.317** |

Reinhard gave the lowest dispersion and the best retrieval for every encoder. Macenko and
Vahadane reduced dispersion but lowered retrieval. No normaliser applied to the control student
reached the student trained with CHROMA as an augmentation (`chroma.TorchTransfer`), and every
one lowered its cross-staining retrieval. The students are two one-epoch DINOv2-S distillations
on GTEx; their weights are not part of this repository.

`results/tissue_detector_per_slide.csv` gives, for each slide and each encoder × normaliser, the
accuracy of a GTEx-trained tissue classifier (anatomical family, 26 cores shared with GTEx). The
classifier's code is not part of this repository.

## Protocol

- **Fit.** Per slide, on 302 tiles (1 in 27 of plismbench's 8,139-tile subset, the same tiles on
  every slide):
  - **CHROMA:** `chroma.calibrate_he`.
  - **Macenko:** I₀ 240, β 0.15, α 1, 99th percentile, as torchstain.
  - **Vahadane:** dictionary learning λ = 0.1 on L* < 80, as staintools.
  - **Reinhard:** Lab mean and standard deviation.
- **Targets** (`results/params.npz`, keys `*_t`):
  - **CHROMA:** `chroma.he_target` of the 1,967 GTEx calibrations in `results/gtex_he_calibrations.jsonl`.
  - **The three others:** the same fits on 2,000 GTEx patches (10 per slide, 200 slides).
- **Application,** on GPU, tile by tile:
  - **CHROMA:** the linear rank-3 transfer (`chroma.transfer_linear`), gains bounded to [1/2, 2].
  - **Vahadane:** concentrations are bounded least squares, not the per-pixel lasso. This
    simplification may handicap Vahadane.
- **Encoders:** CLS token, 224-px tiles at 0.5 µm/px as they are, each model's own
  normalisation, float16 (plismbench conventions).
- **Evaluation:**
  - plismbench's float16 cosines over 4,095 slide pairs. The top-k of each pair uses
    `torch.topk` instead of `cupy.argpartition` (3.5× faster, GPU memory capped at 5 GB).
  - Only float16 ties break differently. On H0-mini, the mean signed difference from the
    official code was +9×10⁻⁶ (top-10) and +1.5×10⁻⁴ (top-3); the leaderboard is identical to
    3 decimals (last row of the CSV).
  - `--official` runs plismbench unchanged.

## Reproduce

```bash
# 1. data: owkin/plism-dataset-tiles (Hugging Face, 146 GB) under $PLISM_ROOT/tiles/data/
# 2. plismbench from its git clone (the tile subset lives in assets/), plus cupy, timm, pyarrow
git clone https://github.com/owkin/plism-benchmark && pip install -e plism-benchmark
export PLISM_ROOT=/path/to/plism

mkdir -p $PLISM_ROOT/norm && cp results/params.npz $PLISM_ROOT/norm/   # or: python plism_inference_norm.py fit
python plism_inference_norm.py features h0_mini dinov2_vits h_optimus_0 --dispersion   # native + 4 normalisers
python plism_inference_norm.py dispersion
python plism_inference_norm.py evaluate h0_mini h0_mini__chroma h0_mini__macenko h0_mini__vahadane h0_mini__reinhard
```

H0-mini is gated on Hugging Face (bioptimus, access on request). `--vit name=state_dict.pth` adds
any DINOv2-S checkpoint. On an RTX 3090, evaluation takes 9–14 min per arm.
