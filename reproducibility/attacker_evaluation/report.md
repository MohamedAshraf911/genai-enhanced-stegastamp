# Attacker benchmark

Confidence intervals are cover-clustered 95% percentile bootstrap intervals.

| Condition | Decoder | Correct bits | Packet accuracy | Exact messages | Mean PSNR | Mean SSIM |
|---|---|---:|---|---|---:|---:|
| clean | Original | 5753/5760 | 99.878% [99.774, 99.965] | 100.0% [100.0, 100.0] | Identical | 1.000 |
| clean | Improved v4 | 5757/5760 | 99.948% [99.896, 100.000] | 100.0% [100.0, 100.0] | Identical | 1.000 |
| jpeg70 | Original | 5751/5760 | 99.844% [99.688, 99.965] | 100.0% [100.0, 100.0] | 30.81 | 0.917 |
| jpeg70 | Improved v4 | 5758/5760 | 99.965% [99.913, 100.000] | 100.0% [100.0, 100.0] | 30.81 | 0.917 |
| vae_q1 | Original | 5712/5760 | 99.167% [98.698, 99.531] | 98.3% [95.0, 100.0] | 24.06 | 0.689 |
| vae_q1 | Improved v4 | 5737/5760 | 99.601% [99.375, 99.809] | 100.0% [100.0, 100.0] | 24.06 | 0.689 |
| diffusion_t30 | Original | 736/864 | 85.185% [79.514, 91.319] | 22.2% [0.0, 66.7] | 19.44 | 0.560 |
| diffusion_t30 | Improved v4 | 756/864 | 87.500% [80.556, 93.056] | 0.0% [0.0, 0.0] | 19.44 | 0.560 |
| diffusion_t60 | Original | 4586/5760 | 79.618% [75.816, 83.125] | 3.3% [0.0, 8.3] | 19.55 | 0.520 |
| diffusion_t60 | Improved v4 | 4777/5760 | 82.934% [79.410, 86.181] | 8.3% [0.0, 20.0] | 19.55 | 0.520 |
| diffusion_t100 | Original | 637/864 | 73.727% [70.139, 80.556] | 0.0% [0.0, 0.0] | 18.23 | 0.490 |
| diffusion_t100 | Improved v4 | 674/864 | 78.009% [73.264, 82.639] | 0.0% [0.0, 0.0] | 18.23 | 0.490 |

## Paired v4 gain over original

| Condition | Raw-accuracy gain | Exact-message gain |
|---|---:|---:|
| clean | +0.069 pp [-0.017, +0.174] | +0.0 pp [+0.0, +0.0] |
| jpeg70 | +0.122 pp [+0.017, +0.278] | +0.0 pp [+0.0, +0.0] |
| vae_q1 | +0.434 pp [+0.156, +0.781] | +1.7 pp [+0.0, +5.0] |
| diffusion_t30 | +2.315 pp [+1.042, +4.167] | -22.2 pp [-66.7, +0.0] |
| diffusion_t60 | +3.316 pp [+2.552, +4.062] | +5.0 pp [+0.0, +13.3] |
| diffusion_t100 | +4.282 pp [+2.083, +7.639] | +0.0 pp [+0.0, +0.0] |

## Watermark visibility

Clean watermarked PNG versus the preprocessed cover: 27.83 dB PSNR and 0.894 SSIM across 60 cases.
