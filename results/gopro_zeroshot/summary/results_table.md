# Results on the GoPro test set (trained on DVD, zero-shot)

| Method | seeds | PSNR (dB) | SSIM | LPIPS (lower is better) | Params | GFLOPs per 1280x720 frame | U-Net ms/frame | U-Net FPS |
|---|---|---|---|---|---|---|---|---|
| blurry input | n/a | 25.64 | 0.7903 | 0.2910 | n/a | n/a | n/a | n/a |
| baseline | 3 | 26.03 ± 0.01 | 0.7980 ± 0.0002 | 0.2647 ± 0.0020 | 368,515 | 327.2 | 28.80 ± 0.03 | 34.7 ± 0.0 |
| adjacent_control | 3 | 26.54 ± 0.00 | 0.8043 ± 0.0001 | 0.2427 ± 0.0014 | 371,971 | 333.6 | 29.22 ± 0.01 | 34.2 ± 0.0 |
| configA | 3 | 26.26 ± 0.01 | 0.8005 ± 0.0002 | 0.2506 ± 0.0011 | 371,971 | 333.6 | 29.25 ± 0.02 | 34.2 ± 0.0 |
| configB | 3 | 26.59 ± 0.01 | 0.8159 ± 0.0003 | 0.2279 ± 0.0011 | 371,971 | 333.6 | 29.27 ± 0.02 | 34.2 ± 0.0 |
| configC | 3 | 26.42 ± 0.00 | 0.8097 ± 0.0002 | 0.2386 ± 0.0016 | 371,971 | 333.6 | 29.24 ± 0.01 | 34.2 ± 0.0 |
| configC_no_gating | 3 | 26.44 ± 0.01 | 0.8104 ± 0.0004 | 0.2387 ± 0.0006 | 371,971 | 333.6 | 29.21 ± 0.01 | 34.2 ± 0.0 |

Mean ± sample std (ddof=1) over seeds [42, 123, 2024]. Each seed's value is the mean over all 1111 frames, scored on 8-bit RGB at native size with no border crop (docs/metrics.md). Checkpoint: best validation PSNR. LPIPS: AlexNet, v0.1.
Timing: U-Net only, one 1280x720 frame, batch 1, median of repeated calls, on NVIDIA A100-SXM4-80GB; CLIP and RAFT are not included (reported separately). FLOPs: torch FlopCounterMode, 1 multiply-add = 2 FLOPs.

## Per video: PSNR gain over the blurry input (dB, mean ± std over seeds)

| video | blurry PSNR | baseline | adjacent_control | configA | configB | configC | configC_no_gating |
|---|---|---|---|---|---|---|---|
| GOPR0384_11_00 | 28.44 | 0.44 ± 0.01 | 0.97 ± 0.02 | 0.65 ± 0.01 | 1.26 ± 0.02 | 1.16 ± 0.02 | 1.19 ± 0.02 |
| GOPR0384_11_05 | 27.61 | 0.97 ± 0.01 | 1.91 ± 0.02 | 1.63 ± 0.02 | 1.44 ± 0.01 | 1.35 ± 0.01 | 1.35 ± 0.02 |
| GOPR0385_11_01 | 26.43 | 0.31 ± 0.02 | 1.21 ± 0.01 | 0.83 ± 0.01 | 0.57 ± 0.01 | 0.53 ± 0.02 | 0.58 ± 0.01 |
| GOPR0396_11_00 | 29.75 | 0.74 ± 0.02 | 1.60 ± 0.03 | 1.26 ± 0.00 | 1.14 ± 0.01 | 1.07 ± 0.05 | 1.05 ± 0.03 |
| GOPR0410_11_00 | 26.35 | 0.20 ± 0.01 | 0.56 ± 0.01 | 0.36 ± 0.01 | 0.55 ± 0.00 | 0.47 ± 0.00 | 0.52 ± 0.01 |
| GOPR0854_11_00 | 23.36 | 0.22 ± 0.01 | 0.40 ± 0.01 | 0.22 ± 0.01 | 0.87 ± 0.00 | 0.54 ± 0.01 | 0.55 ± 0.01 |
| GOPR0862_11_00 | 22.91 | 0.22 ± 0.00 | 0.48 ± 0.01 | 0.29 ± 0.02 | 0.90 ± 0.03 | 0.77 ± 0.01 | 0.78 ± 0.03 |
| GOPR0868_11_00 | 22.74 | 0.22 ± 0.01 | 0.53 ± 0.00 | 0.31 ± 0.01 | 0.97 ± 0.02 | 0.64 ± 0.01 | 0.63 ± 0.01 |
| GOPR0869_11_00 | 24.91 | 0.23 ± 0.01 | 0.50 ± 0.01 | 0.25 ± 0.01 | 0.93 ± 0.01 | 0.68 ± 0.01 | 0.72 ± 0.01 |
| GOPR0871_11_00 | 22.96 | 0.26 ± 0.01 | 0.67 ± 0.01 | 0.40 ± 0.00 | 0.77 ± 0.01 | 0.54 ± 0.02 | 0.56 ± 0.01 |
| GOPR0881_11_01 | 25.73 | 0.48 ± 0.03 | 1.07 ± 0.01 | 0.68 ± 0.01 | 1.22 ± 0.03 | 0.98 ± 0.01 | 1.00 ± 0.02 |

## Paired comparisons (unit: test video, n = number of videos)

| metric | comparison | mean diff [95% CI] | Cohen's d_z | paired t p (Holm) | Wilcoxon p (Holm) | videos favouring first |
|---|---|---|---|---|---|---|
| psnr | configC vs configC_no_gating | -0.019 [-0.035, -0.004] | -0.84 | 0.0196 (0.0587) | 0.0322 (0.0967) | 3/11 |
| psnr | configC vs configA | 0.168 [-0.034, 0.369] | 0.56 | 0.0941 (0.1882) | 0.0830 (0.1660) | 8/11 |
| psnr | configC vs configB | -0.172 [-0.242, -0.101] | -1.64 | 0.0003 (0.0014) | 0.0010 (0.0098) | 0/11 |
| psnr | adjacent_control vs baseline | 0.509 [0.323, 0.695] | 1.84 | 0.0001 (0.0007) | 0.0010 (0.0098) | 11/11 |
| psnr | configA vs baseline | 0.236 [0.086, 0.386] | 1.06 | 0.0056 (0.0226) | 0.0010 (0.0098) | 11/11 |
| psnr | configB vs baseline | 0.575 [0.450, 0.700] | 3.08 | 0.0000 (0.0000) | 0.0010 (0.0098) | 11/11 |
| psnr | configC vs baseline | 0.403 [0.304, 0.503] | 2.72 | 0.0000 (0.0000) | 0.0010 (0.0098) | 11/11 |
| psnr | configC_no_gating vs baseline | 0.423 [0.324, 0.522] | 2.86 | 0.0000 (0.0000) | 0.0010 (0.0098) | 11/11 |
| psnr | configA vs adjacent_control | -0.273 [-0.323, -0.223] | -3.68 | 0.0000 (0.0000) | 0.0010 (0.0098) | 0/11 |
| psnr | configB vs adjacent_control | 0.066 [-0.210, 0.342] | 0.16 | 0.6053 (0.6053) | 0.8311 (0.8311) | 7/11 |
| ssim | configC vs configC_no_gating | -0.0006 [-0.0011, -0.0000] | -0.68 | 0.0470 (0.0470) | 0.0537 (0.0547) | 4/11 |
| ssim | configC vs configA | 0.0096 [0.0037, 0.0155] | 1.09 | 0.0046 (0.0186) | 0.0137 (0.0547) | 8/11 |
| ssim | configC vs configB | -0.0062 [-0.0094, -0.0030] | -1.29 | 0.0016 (0.0079) | 0.0010 (0.0098) | 0/11 |
| ssim | adjacent_control vs baseline | 0.0064 [0.0042, 0.0086] | 1.95 | 0.0001 (0.0006) | 0.0010 (0.0098) | 11/11 |
| ssim | configA vs baseline | 0.0025 [0.0004, 0.0046] | 0.81 | 0.0228 (0.0457) | 0.0186 (0.0547) | 9/11 |
| ssim | configB vs baseline | 0.0183 [0.0119, 0.0248] | 1.90 | 0.0001 (0.0007) | 0.0010 (0.0098) | 11/11 |
| ssim | configC vs baseline | 0.0121 [0.0076, 0.0167] | 1.79 | 0.0001 (0.0009) | 0.0010 (0.0098) | 11/11 |
| ssim | configC_no_gating vs baseline | 0.0127 [0.0082, 0.0172] | 1.90 | 0.0001 (0.0007) | 0.0010 (0.0098) | 11/11 |
| ssim | configA vs adjacent_control | -0.0039 [-0.0046, -0.0031] | -3.43 | 0.0000 (0.0000) | 0.0010 (0.0098) | 0/11 |
| ssim | configB vs adjacent_control | 0.0119 [0.0041, 0.0197] | 1.03 | 0.0067 (0.0201) | 0.0137 (0.0547) | 8/11 |
| lpips | configC vs configC_no_gating | -0.0002 [-0.0011, 0.0008] | -0.13 | 0.6723 (0.6723) | 0.5771 (0.5771) | 7/11 |
| lpips | configC vs configA | -0.0123 [-0.0190, -0.0056] | -1.23 | 0.0022 (0.0066) | 0.0068 (0.0205) | 9/11 |
| lpips | configC vs configB | 0.0109 [0.0059, 0.0159] | 1.46 | 0.0007 (0.0027) | 0.0010 (0.0098) | 0/11 |
| lpips | adjacent_control vs baseline | -0.0219 [-0.0271, -0.0168] | -2.87 | 0.0000 (0.0000) | 0.0010 (0.0098) | 11/11 |
| lpips | configA vs baseline | -0.0140 [-0.0187, -0.0093] | -1.99 | 0.0001 (0.0003) | 0.0010 (0.0098) | 11/11 |
| lpips | configB vs baseline | -0.0372 [-0.0448, -0.0296] | -3.30 | 0.0000 (0.0000) | 0.0010 (0.0098) | 11/11 |
| lpips | configC vs baseline | -0.0263 [-0.0300, -0.0226] | -4.76 | 0.0000 (0.0000) | 0.0010 (0.0098) | 11/11 |
| lpips | configC_no_gating vs baseline | -0.0261 [-0.0297, -0.0225] | -4.87 | 0.0000 (0.0000) | 0.0010 (0.0098) | 11/11 |
| lpips | configA vs adjacent_control | 0.0079 [0.0063, 0.0096] | 3.25 | 0.0000 (0.0000) | 0.0010 (0.0098) | 0/11 |
| lpips | configB vs adjacent_control | -0.0152 [-0.0252, -0.0052] | -1.02 | 0.0068 (0.0136) | 0.0137 (0.0273) | 9/11 |

Each difference is first minus second for one test video (mean over its frames, averaged over seeds). Cohen's d_z = mean / std (ddof=1) of the paired differences. Holm correction over the comparisons of the same metric, fixed in advance. LPIPS: lower is better, so a negative difference favours the first config.
