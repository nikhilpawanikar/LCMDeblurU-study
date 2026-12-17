# Semantic neighbour selection for lightweight video deblurring

Code for the paper *Does Semantic Neighbour Selection Help Lightweight Video
Deblurring? A Controlled Study with CLIP*.

A small U-Net (0.37 M parameters) restores each frame from the blurry frame and
two neighbouring frames. Six configurations differ only in how the neighbours are
chosen (adjacent frames or CLIP similarity) and whether they are aligned with
RAFT-Small flow and weighted by a confidence map:

| Config | Neighbours | Warping | Gating |
| --- | --- | --- | --- |
| `baseline` | none | - | - |
| `adjacent_control` | t-1, t+1 | no | no |
| `configA` | CLIP top-2 within ±10 frames | no | no |
| `configB` | t-1, t+1 | yes | yes |
| `configC` | CLIP top-2 within ±10 frames | yes | yes |
| `configC_no_gating` | CLIP top-2 within ±10 frames | yes | no |

The score files behind every table are in [`results/`](results/README.md).

## Setup

    pip install -r requirements.txt
    python -m pytest -q

Data, frame stores, checkpoints and outputs stay outside the repo
(`~/data`, `~/lmdb`, `~/checkpoints`, `~/outputs`; see `configs/defaults.yaml`).

Datasets:

- DVD (Su et al., CVPR 2017), quantitative_datasets, in `~/data/DVD/DeepVideoDeblurring_Dataset/`.
  Splits: `splits/dvd_*.txt` (57 train, 4 validation, the official 10 test videos).
- GoPro (Nah et al., CVPR 2017), unzipped into `~/data/GoPro/{train,test}/`, then
  `python scripts/prepare_gopro.py`. Splits: `splits/gopro_*.txt`.

## Reproducing the experiments (DVD)

    # frame store
    python scripts/run_frame_lmdb.py
    # CLIP neighbour picks (configs A, C, C without gating)
    python scripts/select_neighbours.py --config configs/configA.yaml --splits train,val,test
    # RAFT-Small store of warped neighbours and confidence maps (configs B, C, C without gating)
    python scripts/run_raft_store.py --stage full
    # training, three seeds per configuration
    python scripts/run_training.py --configs configs/baseline.yaml configs/adjacent_control.yaml \
        configs/configA.yaml configs/configB.yaml configs/configC.yaml configs/configC_no_gating.yaml \
        --seeds 42 123 2024
    # test scores, tables and paired comparisons
    python scripts/run_eval.py --configs configs/baseline.yaml configs/adjacent_control.yaml \
        configs/configA.yaml configs/configB.yaml configs/configC.yaml configs/configC_no_gating.yaml \
        --seeds 42 123 2024

Results go to `~/outputs/test_results/<time>/`. Progress of running jobs:
`python scripts/training_status.py --configs ... --seeds ...`.

GoPro (training, scoring and the zero-shot test of the DVD models) runs with
`python scripts/run_gopro_prep.py` followed by `python scripts/run_gopro_all.py`.

Published models (Shift-Net-s, RVRT) are scored with `scripts/run_external.py`;
see `external/` for the wrappers.

## Notes

- Every run records the commit it was trained with, and `eval.py` refuses to score
  a checkpoint whose network code has changed since. To score weights trained from
  another copy of this code, add `--code-match config_only`.
- The DVD videos show people. Frames are only written to `PRIVATE_visuals/`
  folders for checking and are not part of the results.
- `python -m utils.config configs/configC.yaml` prints a resolved config.

## Licence

MIT, see `LICENSE`.

## Licence

MIT, see `LICENSE`.
