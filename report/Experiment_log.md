# ClearDoc Experiment Log

Values come from the CSV files in `results/`. Experiments 01–07 use development images. Experiment 08 uses the held-out test images.

## 01. Image analysis
- **Goal:** understand intensity ranges, histograms, neighborhoods and adjacency.
- **Observation:** on page 001_001 (544 × 960) intensities span 1–250. At (272, 480) the value is 172; with V = 0–127 it has no adjacent pair because it lies outside V.
- **Output:** `results/analysis/`

## 02. Intensity transformations
- **Goal:** compare gamma, contrast stretching, logarithm and negative on low contrast and uneven illumination.
- **Output:** `results/intensity/`

## 03. Histogram equalization
- **Method:** manual NumPy equalization compared with OpenCV and with the transformations (mean PSNR, dB).

| Condition | Input | Stretch | Gamma | Equalization |
|---|---|---|---|---|
| Low contrast | 14.03 | 35.61 | 17.42 (γ = 0.7) | 12.24 |
| Uneven illumination | 11.31 | 13.05 | 17.87 (γ = 0.5) | 9.98 |

- **Finding:** manual and OpenCV results gave the same scores. Equalization moved both cases further from the clean reference.
- **Conclusion:** stretching suits low contrast; gamma 0.5 was better for uneven illumination.

## 04. Spatial filtering
- **Method:** mean, median and Gaussian filters with kernels 3, 5, 7 and 9 on Gaussian and salt-and-pepper noise.
- **Impulse noise:** median 3 × 3 was best (SSIM 0.929), falling to 0.571 at 9 × 9.
- **Gaussian noise:** Gaussian 5 × 5 had the highest SSIM (0.729), but edge similarity fell from 0.846 (3 × 3) to 0.721.
- **OpenCV check:** mean and median matched exactly; Gaussian differed by at most 1 gray level.

## 05. Frequency filtering
- **Method:** ideal, Gaussian and Butterworth filters with cutoffs 10, 30, 50, 100 and 150.
- **Gaussian low-pass on Gaussian noise:** cutoff 100 gave the best SSIM (0.732); cutoff 150 gave higher PSNR (24.48 dB against 21.93 dB).
- **Against spatial filtering:** on impulse noise, Gaussian low-pass at cutoff 100 reached SSIM 0.640, well below median 3 × 3 (0.929, experiment 04).
- **Ringing at cutoff 30:** ideal 9.02%, Gaussian 0%, Butterworth orders 2 / 4 / 8: 3.32% / 6.85% / 8.39%.
- **Output:** `results/frequency/`

## 06. Quality metrics
- **Check:** MSE, PSNR, SSIM and entropy compared with library implementations.
- **Result:** all 180 cases passed for each metric (tolerance 1e-8).

## 07. Processing order
- **Method:** 38 configurations and 9 baselines on 12 development pages.
- **Three orders on noisy low contrast:**

| Order | SSIM | PSNR (dB) | Edge score |
|---|---|---|---|
| Median → Stretch → Laplacian (selected) | 0.830 | 16.55 | 0.750 |
| Stretch → Median → Laplacian | 0.802 | 19.32 | 0.623 |
| Median → Laplacian → Stretch | 0.838 | 18.99 | 0.709 |

- **Decision:** the selected order was kept because it was frozen before this supplementary check. It has the best edge score but not the best SSIM or PSNR.
- **Settings:** `experiments/frozen.json`

## 08. Final testing on held-out images
- **Method:** frozen presets on 6 clean test pages × 9 conditions (54 cases).
- **Result:** mean SSIM 0.563 → 0.840, PSNR 15.78 → 23.72 dB. SSIM improved in all cases; PSNR dropped in 7.
- **Real shadow pairs:** both aligned pairs got worse (SSIM 0.913 → 0.882 and 0.958 → 0.936). Pair 009_005 failed alignment and was not scored.
- **Limitation:** global gamma cannot correct local shadows, and the user must choose the degradation type.
