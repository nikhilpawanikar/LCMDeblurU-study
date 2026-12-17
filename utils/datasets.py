"""Dataset names and where zero-shot results go."""

from __future__ import annotations

from pathlib import Path

from utils.config import ConfigError

DATASETS = ("dvd", "gopro")


def counts_root_for(cfg: dict) -> Path | None:
    """Frame counts live in the repo's splits/ for every dataset."""
    name = cfg["data"]["dataset"]
    if name not in DATASETS:
        raise ConfigError(f"data.dataset = {name!r}; known datasets: {list(DATASETS)}")
    return None


def resolve_counts_root(cfg: dict, counts_root: str | Path | None) -> Path | None:
    """An explicit counts root (tests) wins."""
    return Path(counts_root) if counts_root else counts_root_for(cfg)


def zeroshot_outputs_root(train_cfg: dict, data_cfg: dict) -> Path:
    """<outputs_root of the test dataset>/zeroshot_<training dataset>/"""
    src, dst = train_cfg["data"]["dataset"], data_cfg["data"]["dataset"]
    if src == dst:
        raise ConfigError(f"zero-shot scoring needs two different datasets, both configs say {src!r}")
    return Path(data_cfg["paths"]["outputs_root"]) / f"zeroshot_{src}"
