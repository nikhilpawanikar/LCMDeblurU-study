# DVD test results (Evaluation Protocol v1.0)

| Method | seeds | PSNR (dB) | SSIM | LPIPS (lower is better) | Params | GFLOPs per 1280x720 frame | U-Net ms/frame | U-Net FPS |
|---|---|---|---|---|---|---|---|---|
| blurry input | n/a | 27.29 | 0.8145 | 0.2380 | n/a | n/a | n/a | n/a |
| baseline | 3 | 27.92 ± 0.00 | 0.8308 ± 0.0006 | 0.2153 ± 0.0010 | 368,515 | 327.2 | 28.73 ± 0.02 | 34.8 ± 0.0 |
| adjacent_control | 3 | 28.68 ± 0.01 | 0.8447 ± 0.0007 | 0.1871 ± 0.0007 | 371,971 | 333.6 | 29.14 ± 0.04 | 34.3 ± 0.0 |
| configA | 3 | 28.39 ± 0.00 | 0.8391 ± 0.0003 | 0.1971 ± 0.0010 | 371,971 | 333.6 | 29.16 ± 0.03 | 34.3 ± 0.0 |
| configB | 3 | 28.93 ± 0.01 | 0.8609 ± 0.0005 | 0.1790 ± 0.0007 | 371,971 | 333.6 | 29.10 ± 0.02 | 34.4 ± 0.0 |
| configC | 3 | 28.74 ± 0.03 | 0.8549 ± 0.0009 | 0.1861 ± 0.0020 | 371,971 | 333.6 | 29.10 ± 0.02 | 34.4 ± 0.0 |
| configC_no_gating | 3 | 28.73 ± 0.01 | 0.8546 ± 0.0007 | 0.1866 ± 0.0008 | 371,971 | 333.6 | 29.13 ± 0.04 | 34.3 ± 0.0 |

Mean ± sample std (ddof=1) over seeds [42, 123, 2024]. Each seed's value is the mean over all 1000 frames, scored on 8-bit RGB at native size with no border crop (docs/metrics.md). Checkpoint: best validation PSNR. LPIPS: AlexNet, v0.1.
Timing: U-Net only, one 1280x720 frame, batch 1, median of repeated calls, on NVIDIA A100-SXM4-80GB; CLIP and RAFT are not included (reported separately). FLOPs: torch FlopCounterMode, 1 multiply-add = 2 FLOPs.

## Per video: PSNR gain over the blurry input (dB, mean ± std over seeds)

| video | blurry PSNR | baseline | adjacent_control | configA | configB | configC | configC_no_gating |
|---|---|---|---|---|---|---|---|
| 720p_240fps_2 | 27.89 | 0.50 ± 0.01 | 0.89 ± 0.01 | 0.62 ± 0.01 | 1.55 ± 0.02 | 1.14 ± 0.01 | 1.14 ± 0.01 |
| IMG_0003 | 23.72 | 0.75 ± 0.03 | 1.43 ± 0.02 | 1.16 ± 0.01 | 1.51 ± 0.03 | 1.34 ± 0.04 | 1.35 ± 0.03 |
| IMG_0021 | 28.99 | 0.33 ± 0.08 | 1.28 ± 0.01 | 1.03 ± 0.03 | 1.11 ± 0.01 | 0.98 ± 0.02 | 1.00 ± 0.01 |
| IMG_0030 | 25.06 | 0.58 ± 0.01 | 1.14 ± 0.00 | 0.89 ± 0.01 | 1.75 ± 0.02 | 1.44 ± 0.06 | 1.44 ± 0.03 |
| IMG_0031 | 27.45 | 0.75 ± 0.01 | 1.54 ± 0.02 | 1.14 ± 0.01 | 1.52 ± 0.01 | 1.25 ± 0.01 | 1.25 ± 0.01 |
| IMG_0032 | 22.71 | 0.43 ± 0.01 | 0.93 ± 0.03 | 0.74 ± 0.02 | 1.42 ± 0.02 | 1.21 ± 0.04 | 1.20 ± 0.04 |
| IMG_0033 | 29.34 | 0.87 ± 0.03 | 1.62 ± 0.03 | 1.34 ± 0.01 | 2.00 ± 0.03 | 1.88 ± 0.04 | 1.87 ± 0.03 |
| IMG_0037 | 26.52 | 0.64 ± 0.02 | 1.32 ± 0.02 | 1.01 ± 0.00 | 2.12 ± 0.02 | 1.93 ± 0.04 | 1.94 ± 0.02 |
| IMG_0039 | 31.21 | 0.95 ± 0.01 | 2.13 ± 0.01 | 1.75 ± 0.03 | 1.46 ± 0.06 | 1.47 ± 0.07 | 1.41 ± 0.03 |
| IMG_0049 | 29.97 | 0.53 ± 0.04 | 1.66 ± 0.04 | 1.35 ± 0.02 | 1.94 ± 0.03 | 1.87 ± 0.02 | 1.87 ± 0.02 |

## Paired comparisons (unit: test video, n = number of videos)

| metric | comparison | mean diff [95% CI] | Cohen's d_z | paired t p (Holm) | Wilcoxon p (Holm) | videos favouring first |
|---|---|---|---|---|---|---|
| psnr | configC vs configC_no_gating | 0.004 [-0.012, 0.019] | 0.17 | 0.5979 (0.5979) | 0.8457 (0.8457) | 4/10 |
| psnr | configC vs configA | 0.347 [0.097, 0.596] | 0.99 | 0.0118 (0.0354) | 0.0195 (0.0586) | 8/10 |
| psnr | configC vs configB | -0.188 [-0.275, -0.101] | -1.55 | 0.0008 (0.0034) | 0.0039 (0.0195) | 1/10 |
| psnr | adjacent_control vs baseline | 0.762 [0.577, 0.948] | 2.94 | 0.0000 (0.0001) | 0.0020 (0.0195) | 10/10 |
| psnr | configA vs baseline | 0.472 [0.308, 0.637] | 2.05 | 0.0001 (0.0006) | 0.0020 (0.0195) | 10/10 |
| psnr | configB vs baseline | 1.007 [0.789, 1.226] | 3.30 | 0.0000 (0.0000) | 0.0020 (0.0195) | 10/10 |
| psnr | configC vs baseline | 0.819 [0.604, 1.034] | 2.72 | 0.0000 (0.0001) | 0.0020 (0.0195) | 10/10 |
| psnr | configC_no_gating vs baseline | 0.815 [0.595, 1.036] | 2.64 | 0.0000 (0.0001) | 0.0020 (0.0195) | 10/10 |
| psnr | configA vs adjacent_control | -0.290 [-0.335, -0.245] | -4.58 | 0.0000 (0.0000) | 0.0020 (0.0195) | 0/10 |
| psnr | configB vs adjacent_control | 0.245 [-0.074, 0.564] | 0.55 | 0.1161 (0.2322) | 0.1602 (0.3203) | 7/10 |
| ssim | configC vs configC_no_gating | 0.0003 [0.0001, 0.0004] | 1.34 | 0.0022 (0.0056) | 0.0020 (0.0195) | 10/10 |
| ssim | configC vs configA | 0.0158 [0.0079, 0.0237] | 1.43 | 0.0014 (0.0056) | 0.0039 (0.0195) | 9/10 |
| ssim | configC vs configB | -0.0060 [-0.0090, -0.0030] | -1.44 | 0.0014 (0.0056) | 0.0020 (0.0195) | 0/10 |
| ssim | adjacent_control vs baseline | 0.0140 [0.0104, 0.0175] | 2.79 | 0.0000 (0.0001) | 0.0020 (0.0195) | 10/10 |
| ssim | configA vs baseline | 0.0083 [0.0062, 0.0105] | 2.74 | 0.0000 (0.0001) | 0.0020 (0.0195) | 10/10 |
| ssim | configB vs baseline | 0.0302 [0.0193, 0.0410] | 1.99 | 0.0001 (0.0010) | 0.0020 (0.0195) | 10/10 |
| ssim | configC vs baseline | 0.0241 [0.0150, 0.0332] | 1.89 | 0.0002 (0.0012) | 0.0020 (0.0195) | 10/10 |
| ssim | configC_no_gating vs baseline | 0.0239 [0.0148, 0.0330] | 1.87 | 0.0002 (0.0012) | 0.0020 (0.0195) | 10/10 |
| ssim | configA vs adjacent_control | -0.0056 [-0.0073, -0.0039] | -2.39 | 0.0000 (0.0003) | 0.0020 (0.0195) | 0/10 |
| ssim | configB vs adjacent_control | 0.0162 [0.0076, 0.0249] | 1.34 | 0.0022 (0.0056) | 0.0039 (0.0195) | 9/10 |
| lpips | configC vs configC_no_gating | -0.0005 [-0.0012, 0.0002] | -0.51 | 0.1429 (0.1439) | 0.1602 (0.1602) | 6/10 |
| lpips | configC vs configA | -0.0110 [-0.0187, -0.0034] | -1.03 | 0.0099 (0.0297) | 0.0195 (0.0586) | 8/10 |
| lpips | configC vs configB | 0.0071 [0.0034, 0.0108] | 1.38 | 0.0018 (0.0072) | 0.0020 (0.0195) | 0/10 |
| lpips | adjacent_control vs baseline | -0.0282 [-0.0317, -0.0247] | -5.81 | 0.0000 (0.0000) | 0.0020 (0.0195) | 10/10 |
| lpips | configA vs baseline | -0.0182 [-0.0204, -0.0160] | -5.95 | 0.0000 (0.0000) | 0.0020 (0.0195) | 10/10 |
| lpips | configB vs baseline | -0.0364 [-0.0461, -0.0267] | -2.69 | 0.0000 (0.0001) | 0.0020 (0.0195) | 10/10 |
| lpips | configC vs baseline | -0.0293 [-0.0367, -0.0218] | -2.80 | 0.0000 (0.0001) | 0.0020 (0.0195) | 10/10 |
| lpips | configC_no_gating vs baseline | -0.0288 [-0.0362, -0.0213] | -2.77 | 0.0000 (0.0001) | 0.0020 (0.0195) | 10/10 |
| lpips | configA vs adjacent_control | 0.0100 [0.0078, 0.0121] | 3.29 | 0.0000 (0.0000) | 0.0020 (0.0195) | 0/10 |
| lpips | configB vs adjacent_control | -0.0082 [-0.0173, 0.0009] | -0.64 | 0.0719 (0.1439) | 0.0645 (0.1289) | 8/10 |

Each difference is first minus second for one test video (mean over its frames, averaged over seeds). Cohen's d_z = mean / std (ddof=1) of the paired differences. Holm correction over the comparisons of the same metric, fixed in advance. LPIPS: lower is better, so a negative difference favours the first config.
