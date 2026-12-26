# Results on the GoPro test set (trained on GoPro)

| Method | seeds | PSNR (dB) | SSIM | LPIPS (lower is better) | Params | GFLOPs per 1280x720 frame | U-Net ms/frame | U-Net FPS |
|---|---|---|---|---|---|---|---|---|
| blurry input | n/a | 25.64 | 0.7903 | 0.2910 | n/a | n/a | n/a | n/a |
| baseline | 1 | 26.04 | 0.7982 | 0.2624 | 368,515 | 327.2 | 28.80 | 34.7 |
| adjacent_control | 1 | 26.39 | 0.8025 | 0.2546 | 371,971 | 333.6 | 29.23 | 34.2 |
| configA | 1 | 26.15 | 0.7993 | 0.2618 | 371,971 | 333.6 | 29.18 | 34.3 |
| configB | 1 | 26.50 | 0.8151 | 0.2378 | 371,971 | 333.6 | 29.18 | 34.3 |
| configC | 1 | 26.29 | 0.8071 | 0.2516 | 371,971 | 333.6 | 29.09 | 34.4 |
| configC_no_gating | 1 | 26.30 | 0.8081 | 0.2477 | 371,971 | 333.6 | 29.21 | 34.2 |

Mean ± sample std (ddof=1) over seeds [42]. Each seed's value is the mean over all 1111 frames, scored on 8-bit RGB at native size with no border crop (docs/metrics.md). Checkpoint: best validation PSNR. LPIPS: AlexNet, v0.1.
Timing: U-Net only, one 1280x720 frame, batch 1, median of repeated calls, on NVIDIA A100-SXM4-80GB; CLIP and RAFT are not included (reported separately). FLOPs: torch FlopCounterMode, 1 multiply-add = 2 FLOPs.

## Per video: PSNR gain over the blurry input (dB, mean ± std over seeds)

| video | blurry PSNR | baseline | adjacent_control | configA | configB | configC | configC_no_gating |
|---|---|---|---|---|---|---|---|
| GOPR0384_11_00 | 28.44 | 0.51 | 0.83 | 0.61 | 1.22 | 1.04 | 1.04 |
| GOPR0384_11_05 | 27.61 | 0.82 | 1.44 | 1.16 | 1.07 | 1.07 | 1.01 |
| GOPR0385_11_01 | 26.43 | 0.40 | 0.96 | 0.63 | 0.45 | 0.45 | 0.47 |
| GOPR0396_11_00 | 29.75 | 0.51 | 1.21 | 0.87 | 0.71 | 0.67 | 0.66 |
| GOPR0410_11_00 | 26.35 | 0.25 | 0.48 | 0.33 | 0.48 | 0.38 | 0.39 |
| GOPR0854_11_00 | 23.36 | 0.27 | 0.44 | 0.24 | 0.94 | 0.52 | 0.53 |
| GOPR0862_11_00 | 22.91 | 0.22 | 0.49 | 0.25 | 0.89 | 0.65 | 0.69 |
| GOPR0868_11_00 | 22.74 | 0.24 | 0.43 | 0.26 | 0.93 | 0.51 | 0.51 |
| GOPR0869_11_00 | 24.91 | 0.24 | 0.45 | 0.26 | 0.89 | 0.52 | 0.57 |
| GOPR0871_11_00 | 22.96 | 0.33 | 0.57 | 0.34 | 0.71 | 0.44 | 0.47 |
| GOPR0881_11_01 | 25.73 | 0.63 | 0.98 | 0.68 | 1.31 | 0.99 | 1.00 |

## Paired comparisons (unit: test video, n = number of videos)

| metric | comparison | mean diff [95% CI] | Cohen's d_z | paired t p (Holm) | Wilcoxon p (Holm) | videos favouring first |
|---|---|---|---|---|---|---|
| psnr | configC vs configC_no_gating | -0.011 [-0.029, 0.007] | -0.41 | 0.2039 (0.4077) | 0.1016 (0.2031) | 3/11 |
| psnr | configC vs configA | 0.147 [-0.005, 0.299] | 0.65 | 0.0568 (0.1704) | 0.0537 (0.1611) | 8/11 |
| psnr | configC vs configB | -0.215 [-0.323, -0.107] | -1.34 | 0.0013 (0.0063) | 0.0010 (0.0098) | 0/11 |
| psnr | adjacent_control vs baseline | 0.349 [0.224, 0.475] | 1.87 | 0.0001 (0.0008) | 0.0010 (0.0098) | 11/11 |
| psnr | configA vs baseline | 0.108 [0.017, 0.200] | 0.80 | 0.0244 (0.0975) | 0.0098 (0.0391) | 10/11 |
| psnr | configB vs baseline | 0.470 [0.303, 0.637] | 1.89 | 0.0001 (0.0008) | 0.0010 (0.0098) | 11/11 |
| psnr | configC vs baseline | 0.255 [0.159, 0.351] | 1.78 | 0.0002 (0.0009) | 0.0010 (0.0098) | 11/11 |
| psnr | configC_no_gating vs baseline | 0.266 [0.169, 0.363] | 1.84 | 0.0001 (0.0008) | 0.0010 (0.0098) | 11/11 |
| psnr | configA vs adjacent_control | -0.241 [-0.284, -0.198] | -3.75 | 0.0000 (0.0000) | 0.0010 (0.0098) | 0/11 |
| psnr | configB vs adjacent_control | 0.121 [-0.149, 0.391] | 0.30 | 0.3421 (0.4077) | 0.4648 (0.4648) | 8/11 |
| ssim | configC vs configC_no_gating | -0.0010 [-0.0017, -0.0003] | -1.01 | 0.0075 (0.0150) | 0.0137 (0.0410) | 1/11 |
| ssim | configC vs configA | 0.0082 [0.0036, 0.0128] | 1.19 | 0.0028 (0.0112) | 0.0068 (0.0273) | 9/11 |
| ssim | configC vs configB | -0.0082 [-0.0122, -0.0041] | -1.36 | 0.0011 (0.0057) | 0.0010 (0.0098) | 0/11 |
| ssim | adjacent_control vs baseline | 0.0044 [0.0030, 0.0058] | 2.17 | 0.0000 (0.0003) | 0.0010 (0.0098) | 11/11 |
| ssim | configA vs baseline | 0.0011 [-0.0004, 0.0025] | 0.49 | 0.1374 (0.1374) | 0.2402 (0.2402) | 7/11 |
| ssim | configB vs baseline | 0.0174 [0.0107, 0.0241] | 1.74 | 0.0002 (0.0014) | 0.0010 (0.0098) | 11/11 |
| ssim | configC vs baseline | 0.0093 [0.0054, 0.0131] | 1.61 | 0.0003 (0.0021) | 0.0010 (0.0098) | 11/11 |
| ssim | configC_no_gating vs baseline | 0.0103 [0.0060, 0.0145] | 1.62 | 0.0003 (0.0021) | 0.0010 (0.0098) | 11/11 |
| ssim | configA vs adjacent_control | -0.0033 [-0.0041, -0.0026] | -2.99 | 0.0000 (0.0000) | 0.0010 (0.0098) | 0/11 |
| ssim | configB vs adjacent_control | 0.0130 [0.0056, 0.0205] | 1.17 | 0.0030 (0.0112) | 0.0137 (0.0410) | 8/11 |
| lpips | configC vs configC_no_gating | 0.0039 [0.0024, 0.0053] | 1.79 | 0.0001 (0.0011) | 0.0010 (0.0098) | 0/11 |
| lpips | configC vs configA | -0.0105 [-0.0157, -0.0052] | -1.34 | 0.0012 (0.0050) | 0.0049 (0.0146) | 9/11 |
| lpips | configC vs configB | 0.0141 [0.0069, 0.0213] | 1.32 | 0.0014 (0.0050) | 0.0029 (0.0117) | 1/11 |
| lpips | adjacent_control vs baseline | -0.0078 [-0.0093, -0.0063] | -3.40 | 0.0000 (0.0000) | 0.0010 (0.0098) | 11/11 |
| lpips | configA vs baseline | -0.0005 [-0.0028, 0.0018] | -0.15 | 0.6240 (0.6240) | 0.6377 (0.6377) | 7/11 |
| lpips | configB vs baseline | -0.0251 [-0.0357, -0.0145] | -1.58 | 0.0004 (0.0022) | 0.0010 (0.0098) | 11/11 |
| lpips | configC vs baseline | -0.0110 [-0.0162, -0.0058] | -1.41 | 0.0009 (0.0043) | 0.0020 (0.0098) | 10/11 |
| lpips | configC_no_gating vs baseline | -0.0149 [-0.0208, -0.0089] | -1.68 | 0.0002 (0.0017) | 0.0010 (0.0098) | 11/11 |
| lpips | configA vs adjacent_control | 0.0073 [0.0058, 0.0088] | 3.20 | 0.0000 (0.0000) | 0.0010 (0.0098) | 0/11 |
| lpips | configB vs adjacent_control | -0.0173 [-0.0280, -0.0065] | -1.08 | 0.0050 (0.0100) | 0.0137 (0.0273) | 8/11 |

Each difference is first minus second for one test video (mean over its frames, averaged over seeds). Cohen's d_z = mean / std (ddof=1) of the paired differences. Holm correction over the comparisons of the same metric, fixed in advance. LPIPS: lower is better, so a negative difference favours the first config.
