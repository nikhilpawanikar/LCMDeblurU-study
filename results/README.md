# Results

Score files behind the tables and figures of the paper, copied from the run
folders with `python scripts/collect_results.py`. Images are not included.

| Folder | What it holds | Used for |
| --- | --- | --- |
| `dvd/<config>/seed<N>/` | `per_frame.csv`, `per_video.csv` (DVD test, 1,000 frames); `history.csv` (loss and validation PSNR per epoch) | Tables 3-4, Figures 2 and 4; Figure S2, Tables S1-S4 |
| `dvd/blurry_input/` | the blurry input scored against the sharp frames | first row of Table 3 |
| `dvd/summary/` | mean ± std over seeds, per-video means, paired comparisons | Tables 3-4 |
| `dvd/published/<model>/` | Shift-Net-s and RVRT outputs scored with our code | Table 6 |
| `dvd/clip_picks/<settings>/` | the two frames CLIP picked for every reference frame: `35b40ebaa8ae` = whole frame, all 71 videos (used for training and testing); `b9ee0e0bde1d` = centre crop, train and validation videos only (comparison) | Section 5.4, Figures 3 and 4 |
| `gopro/` | the same for the six configurations trained on GoPro (seed 42); CLIP picks in `gopro/clip_picks/467ecd7a75b7` | Table 7 |
| `gopro_zeroshot/` | DVD-trained models scored on the GoPro test set | Table 8 |

`checksums.json` lists the SHA-256 of every file.

All scores: RGB, 8-bit, no border crop, every test frame. SSIM from
scikit-image 0.26.0 with a Gaussian window (sigma 1.5); LPIPS with AlexNet (v0.1).
