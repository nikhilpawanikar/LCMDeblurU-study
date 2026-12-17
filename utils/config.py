"""Config loading for LCMDeblurU."""

from __future__ import annotations

import argparse
import re
import copy
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TODO_PREFIX = "TODO"
NEIGHBOUR_MODES = ("none", "adjacent", "semantic")
MISSING_FILLS = ("reflection", "zeros")  # never the reference itself
VAL_MODES = ("full_frame", "centre_crop")
MODEL_OUTPUTS = ("residual", "direct")


class ConfigError(ValueError):
    """Raised for any invalid config file, merge or override."""


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads 1e-4 / 3E+2 as floats."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def _yaml_load(text):
    return yaml.load(text, Loader=_Loader)  # noqa: S506 (SafeLoader subclass)


# Loading and merging

def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = _yaml_load(f)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def _is_todo(value: Any) -> bool:
    return isinstance(value, str) and value.strip().startswith(TODO_PREFIX)


def merge(base: dict, child: dict, *, where: str = "", strict: bool = True) -> dict:
    """Return a new dict: ``child`` merged onto ``base``. Inputs are not changed."""
    out = copy.deepcopy(base)
    for key, value in child.items():
        dotted = f"{where}.{key}" if where else str(key)
        if key not in out:
            if strict:
                raise ConfigError(
                    f"Unknown key '{dotted}': it is not defined in the base config. "
                    f"Add it to configs/defaults.yaml first (or fix the spelling)."
                )
            out[key] = copy.deepcopy(value)
            continue
        old = out[key]
        if isinstance(old, dict) and isinstance(value, dict):
            out[key] = merge(old, value, where=dotted, strict=strict)
        elif isinstance(old, dict) != isinstance(value, dict):
            # A TODO placeholder or null in the base may be filled with anything.
            if old is None or _is_todo(old):
                out[key] = copy.deepcopy(value)
            else:
                raise ConfigError(
                    f"Type mismatch at '{dotted}': base has "
                    f"{type(old).__name__}, child has {type(value).__name__}"
                )
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_chain(path: Path, seen: tuple[Path, ...]) -> tuple[dict, list[Path]]:
    path = path.resolve()
    if path in seen:
        cycle = " -> ".join(str(p.name) for p in (*seen, path))
        raise ConfigError(f"Circular base: chain: {cycle}")
    data = _read_yaml(path)
    base_ref = data.pop("base", None)
    if base_ref is None:
        return data, [path]
    if not isinstance(base_ref, str):
        raise ConfigError(f"{path}: 'base' must be a file name, got {base_ref!r}")
    if _is_todo(base_ref):
        raise ConfigError(f"{path}: base is still a placeholder ({base_ref!r}). Decide it first.")
    base_path = (path.parent / base_ref).resolve()
    parent, chain = _load_chain(base_path, (*seen, path))
    return merge(parent, data), [*chain, path]


# Overrides from the command line:  key.sub=value  (value parsed as YAML)

def apply_override(cfg: dict, item: str) -> None:
    if "=" not in item:
        raise ConfigError(f"Override must look like key.sub=value, got {item!r}")
    dotted, raw = item.split("=", 1)
    dotted = dotted.strip()
    if not dotted:
        raise ConfigError(f"Empty key in override {item!r}")
    value = _yaml_load(raw) if raw.strip() != "" else ""
    parts = dotted.split(".")
    node = cfg
    for i, part in enumerate(parts):
        here = ".".join(parts[: i + 1])
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"Override key '{here}' does not exist in the config")
        if i == len(parts) - 1:
            old = node[part]
            if isinstance(old, dict) and not isinstance(value, dict):
                raise ConfigError(f"Override '{dotted}' would replace a section with a value")
            node[part] = merge(old, value, where=dotted) if isinstance(old, dict) else value
        else:
            node = node[part]


# Paths, checks, TODOs

def _resolve_paths(cfg: dict) -> None:
    for key, value in cfg.get("paths", {}).items():
        if not isinstance(value, str) or _is_todo(value):
            continue
        expanded = os.path.expandvars(os.path.expanduser(value))
        if not os.path.isabs(expanded):
            raise ConfigError(
                f"paths.{key} = {value!r} is not an absolute path. Data, LMDBs, "
                f"checkpoints and outputs must use full paths outside the repo."
            )
        cfg["paths"][key] = os.path.normpath(expanded)

    splits = cfg.get("data", {}).get("splits", {})
    for key, value in splits.items():
        if not isinstance(value, str) or _is_todo(value):
            continue
        p = Path(value)
        p = p if p.is_absolute() else (REPO_ROOT / p)
        p = p.resolve()
        if not p.is_file():
            raise ConfigError(f"data.splits.{key}: file not found: {p}")
        splits[key] = str(p)


def read_split(path: str | Path) -> list[str]:
    """Video names in a split file: one per line, blank lines and # comments ignored."""
    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                names.append(line)
    if len(names) != len(set(names)):
        raise ConfigError(f"Duplicate video names in split file {path}")
    return names


def _check_splits(cfg: dict) -> None:
    data = cfg.get("data", {})
    splits = data.get("splits", {})
    if not splits:
        return
    videos = {k: read_split(v) for k, v in splits.items() if isinstance(v, str) and not _is_todo(v)}

    expected = data.get("expected_videos", {}) or {}
    for k, n in expected.items():
        if k in videos and len(videos[k]) != n:
            raise ConfigError(
                f"data.splits.{k} has {len(videos[k])} videos, expected {n} (protocol)"
            )

    held_out = [k for k in ("train", "val", "test") if k in videos]
    for i, a in enumerate(held_out):
        for b in held_out[i + 1:]:
            common = set(videos[a]) & set(videos[b])
            if common:
                raise ConfigError(f"Splits '{a}' and '{b}' share videos: {sorted(common)}")
    if "train_full" in videos and {"train", "val"} <= videos.keys():
        if sorted(videos["train"] + videos["val"]) != sorted(videos["train_full"]):
            raise ConfigError("train + val is not equal to train_full")
    if "train_full" in videos and "test" in videos:
        common = set(videos["train_full"]) & set(videos["test"])
        if common:
            raise ConfigError(f"train_full contains test videos: {sorted(common)}")


def _check_model(cfg: dict) -> None:
    model = cfg.get("model")
    if not isinstance(model, dict):
        return
    nb = model.get("neighbours", {})
    mode, top_k = nb.get("mode"), nb.get("top_k")
    if _is_todo(mode) or _is_todo(top_k):
        return
    if mode not in NEIGHBOUR_MODES:
        raise ConfigError(f"model.neighbours.mode = {mode!r}, must be one of {NEIGHBOUR_MODES}")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
        raise ConfigError(f"model.neighbours.top_k must be an integer >= 0, got {top_k!r}")
    if (mode == "none") != (top_k == 0):
        raise ConfigError(
            f"model.neighbours: mode={mode!r} with top_k={top_k} is inconsistent "
            f"(mode 'none' needs top_k 0, other modes need top_k >= 1)"
        )
    for flag in ("use_warping", "use_gating"):
        if model.get(flag) is True and mode == "none":
            raise ConfigError(f"model.{flag} is true but there are no neighbours (mode 'none')")
    fill = nb.get("missing_fill")
    if fill is not None and not _is_todo(fill) and fill not in MISSING_FILLS:
        raise ConfigError(f"model.neighbours.missing_fill = {fill!r}, must be one of {MISSING_FILLS}")
    out = model.get("output")
    if out is not None and not _is_todo(out) and out not in MODEL_OUTPUTS:
        raise ConfigError(f"model.output = {out!r}, must be one of {MODEL_OUTPUTS}")
    for key in ("base_channels", "down_levels"):
        v = model.get(key)
        if v is not None and not _is_todo(v) and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
            raise ConfigError(f"model.{key} must be an integer >= 1, got {v!r}")
    if "warp_before_crop" in model and model["warp_before_crop"] is not True:
        raise ConfigError("model.warp_before_crop must be true (cropping before warping "
                          "samples border pixels where flow leaves the patch)")


def _check_flow_and_training(cfg: dict) -> None:
    """Fixed rules that every config must follow."""
    flow = cfg.get("preprocess", {}).get("flow", {}) or {}
    if "direction" in flow and flow["direction"] != "ref_to_neighbour":
        raise ConfigError("preprocess.flow.direction must be 'ref_to_neighbour' "
                          "(grid_sample(neighbour, x + flow) needs flow from reference to neighbour)")
    if "confidence_grid" in flow and flow["confidence_grid"] != "reference":
        raise ConfigError("preprocess.flow.confidence_grid must be 'reference' "
                          "(the map multiplies the warped neighbour, which is on the reference grid)")
    if "input_range" in flow and flow["input_range"] != [-1, 1]:
        raise ConfigError("preprocess.flow.input_range must be [-1, 1] (torchvision RAFT weights)")
    tr = cfg.get("training", {}) or {}
    vm = tr.get("val_mode")
    if vm is not None and not _is_todo(vm) and vm not in VAL_MODES:
        raise ConfigError(f"training.val_mode = {vm!r}, must be one of {VAL_MODES}")
    clamp = tr.get("clamp_output_in_loss")
    if clamp is not None and not _is_todo(clamp) and not isinstance(clamp, bool):
        raise ConfigError(f"training.clamp_output_in_loss must be true or false, got {clamp!r}")


def find_todos(cfg: Any, where: str = "") -> list[str]:
    """Dotted keys whose value is still a TODO placeholder."""
    found: list[str] = []
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            found += find_todos(v, f"{where}.{k}" if where else str(k))
    elif isinstance(cfg, list):
        for i, v in enumerate(cfg):
            found += find_todos(v, f"{where}[{i}]")
    elif _is_todo(cfg):
        found.append(where)
    return found


def require_no_todos(cfg: dict) -> None:
    todos = find_todos(cfg)
    if todos:
        lines = "\n".join(f"  - {k}: {get(cfg, k)}" for k in todos)
        raise ConfigError(f"Config has undecided values; settle these before running:\n{lines}")


def get(cfg: dict, dotted: str) -> Any:
    """cfg['a']['b'] as get(cfg, 'a.b'). List indices like 'x[0]' are not supported."""
    node: Any = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def input_channels(cfg: dict) -> int:
    """Channels fed to the restoration network: reference + top_k neighbours, RGB."""
    return 3 * (1 + int(cfg["model"]["neighbours"]["top_k"]))


def run_dirs(cfg: dict, seed: int) -> dict[str, Path]:
    """Checkpoint and output folders for one run: <root>/<experiment>/seed<N>/."""
    name = cfg["experiment"]["name"]
    if _is_todo(name) or not name:
        raise ConfigError("experiment.name is not set")
    return {
        "checkpoints": Path(cfg["paths"]["checkpoints_root"]) / name / f"seed{seed}",
        "outputs": Path(cfg["paths"]["outputs_root"]) / name / f"seed{seed}",
    }


# Public entry point

def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    """Load a config file with its base: chain, apply overrides, resolve and check it."""
    path = Path(path)
    if not path.is_absolute():
        path = Path.cwd() / path
    cfg, chain = _load_chain(path, ())
    if "_meta" in cfg:
        raise ConfigError("'_meta' is reserved and set by the loader")
    for item in overrides:
        apply_override(cfg, item)
    _resolve_paths(cfg)
    _check_splits(cfg)
    _check_model(cfg)
    _check_flow_and_training(cfg)
    cfg["_meta"] = {
        "config_file": str(chain[-1]),
        "base_chain": [str(p) for p in chain],
        "overrides": list(overrides),
    }
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    """Write the fully resolved config (e.g. next to a run's outputs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Print a resolved LCMDeblurU config and its open TODOs.")
    ap.add_argument("config")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    yaml.safe_dump(cfg, sys.stdout, sort_keys=False, default_flow_style=False)
    todos = find_todos(cfg)
    try:
        print(f"\n# input channels: {input_channels(cfg)}")
    except (TypeError, ValueError):
        print("\n# input channels: undecided (model.neighbours.top_k is a TODO)")
    print(f"# open TODOs: {len(todos)}")
    for k in todos:
        print(f"#   {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
