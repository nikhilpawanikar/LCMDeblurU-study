"""Semantic neighbour selection and its durable record."""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCHEMA = "lcmdeblur.neighbour_selection"
SCHEMA_VERSION = 1
ALGORITHM = "clip_cosine_topk_v1"
TIE_BREAK = "similarity desc, then |offset| asc, then frame index asc"
IMAGE_MODES = ("full_frame_pad", "centre_crop")
# OpenAI/OpenCLIP normalisation mean (0.48145466, 0.4578275, 0.40821073) x 255,
# rounded: padding with it becomes ~0 after CLIP's normalisation.
CLIP_PAD_FILL = (123, 117, 104)


class SelectionError(ValueError):
    """Raised when a selection record is missing, stale or inconsistent."""


# Settings and their hash

def _is_todo(v: Any) -> bool:
    return isinstance(v, str) and v.strip().startswith("TODO")


def effective_resize(cfg: dict):
    """preprocess.resize as used: None (native) while it is still a TODO."""
    r = cfg["preprocess"].get("resize")
    if r is None or _is_todo(r):
        return None
    if not (isinstance(r, list) and len(r) == 2 and all(isinstance(x, int) and x > 0 for x in r)):
        raise SelectionError(f"preprocess.resize must be null or [height, width], got {r!r}")
    return [int(r[0]), int(r[1])]


def selection_settings(cfg: dict) -> dict:
    """Every setting that changes which frames are picked. This is what is hashed."""
    nb = cfg["model"]["neighbours"]
    clip = cfg["preprocess"]["clip"]
    resize = effective_resize(cfg)
    image_mode = clip.get("image_mode")
    if image_mode not in IMAGE_MODES:
        raise SelectionError(f"preprocess.clip.image_mode = {image_mode!r}, must be one of {IMAGE_MODES}")
    top_k, radius = nb["top_k"], nb["radius"]
    for name, v in (("top_k", top_k), ("radius", radius)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise SelectionError(f"model.neighbours.{name} must be an integer >= 1, got {v!r}")
    return {
        "algorithm": ALGORITHM,
        "dataset": cfg["data"]["dataset"],
        "frames": cfg["data"]["blurry_subdir"],       # CLIP sees the blurry input only
        "clip_model": clip["model"],
        "clip_pretrained": clip["pretrained"],
        "clip_embed_dim": int(clip["embed_dim"]),
        "clip_normalize": bool(clip["normalize"]),
        "clip_image_mode": image_mode,
        "clip_pad_fill": list(CLIP_PAD_FILL) if image_mode == "full_frame_pad" else None,
        "clip_image_transform": "open_clip preprocess (eval transform of the pretrained model)",
        "resize": resize,
        "resize_interpolation": cfg["preprocess"]["resize_interpolation"] if resize else None,
        "similarity": "cosine, float32",
        "radius": int(radius),
        "exclude_reference": bool(nb["exclude_reference"]),
        "top_k": int(top_k),
        "tie_break": TIE_BREAK,
    }


def settings_hash(settings: dict) -> str:
    blob = json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def pad_to_square(img, fill=CLIP_PAD_FILL):
    """Centre a PIL RGB image on a square canvas of side max(w, h). Nothing is cut."""
    from PIL import Image
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), tuple(fill))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def prepare_for_clip(img, settings: dict):
    """Apply the record's image_mode before open_clip's own transform."""
    if settings["clip_image_mode"] == "full_frame_pad":
        return pad_to_square(img, settings["clip_pad_fill"])
    return img


def default_record_dir(cfg: dict) -> Path:
    """<paths.outputs_root>/neighbour_selection/<first 12 hex of the settings hash>."""
    h = settings_hash(selection_settings(cfg))
    return Path(cfg["paths"]["outputs_root"]) / "neighbour_selection" / h[:12]


# Ranking and selection (pure numpy, no CLIP needed)

def normalise(emb: np.ndarray) -> np.ndarray:
    """L2-normalise rows in float32. A zero or non-finite row is an error."""
    e = np.asarray(emb, dtype=np.float32)
    if e.ndim != 2:
        raise SelectionError(f"embeddings must be 2-D (frames, dim), got shape {e.shape}")
    if not np.all(np.isfinite(e)):
        raise SelectionError("embeddings contain NaN or inf")
    norms = np.linalg.norm(e, axis=1, keepdims=True).astype(np.float32)
    if np.any(norms == 0):
        raise SelectionError("an embedding has zero length")
    return (e / norms).astype(np.float32)


def similarity_matrix(emb_normalised: np.ndarray, dtype=np.float32) -> np.ndarray:
    e = np.asarray(emb_normalised, dtype=dtype)
    return (e @ e.T).astype(dtype)


def candidates_for(t: int, n: int, radius: int, exclude_reference: bool) -> list[int]:
    lo, hi = max(0, t - radius), min(n - 1, t + radius)
    return [j for j in range(lo, hi + 1) if not (exclude_reference and j == t)]


def rank_from_similarity(sim: np.ndarray, radius: int, exclude_reference: bool = True
                         ) -> list[list[tuple[int, float]]]:
    """For every t, its candidates as (index, similarity), best first (module rule)."""
    n = sim.shape[0]
    ranked = []
    for t in range(n):
        cands = candidates_for(t, n, radius, exclude_reference)
        scored = [(j, sim[t, j]) for j in cands]
        # Sort key: -similarity (compared in the matrix dtype), |offset|, index.
        scored.sort(key=lambda js: (-js[1], abs(js[0] - t), js[0]))
        ranked.append([(int(j), float(s)) for j, s in scored])
    return ranked


def rank_candidates(emb: np.ndarray, radius: int, exclude_reference: bool = True
                    ) -> list[list[tuple[int, float]]]:
    """Rank candidates from raw embeddings (normalised here, float32 throughout)."""
    return rank_from_similarity(similarity_matrix(normalise(emb)), radius, exclude_reference)


def select(ranked: list[list[tuple[int, float]]], top_k: int) -> list[list[int]]:
    out = []
    for t, row in enumerate(ranked):
        if len(row) < top_k:
            raise SelectionError(
                f"frame {t}: only {len(row)} candidates for top_k={top_k}; video too short for the radius")
        out.append([j for j, _ in row[:top_k]])
    return out


# Writing and reading the record

def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def build_video_record(video: str, frame_names: Sequence[str], frame_sha256: Sequence[str] | None,
                       emb: np.ndarray, settings: dict, provenance: dict | None = None) -> dict:
    """The per-video record, from raw embeddings. ``emb`` rows follow ``frame_names``."""
    n = len(frame_names)
    e = normalise(emb)
    if e.shape[0] != n:
        raise SelectionError(f"{video}: {e.shape[0]} embeddings for {n} frames")
    if e.shape[1] != settings["clip_embed_dim"]:
        raise SelectionError(f"{video}: embedding size {e.shape[1]}, config says {settings['clip_embed_dim']}")
    ranked = rank_from_similarity(similarity_matrix(e), settings["radius"], settings["exclude_reference"])
    chosen = select(ranked, settings["top_k"])
    k = settings["top_k"]
    frames = []
    for t in range(n):
        row = ranked[t]
        margin = row[k - 1][1] - row[k][1] if len(row) > k else None
        frames.append({
            "ref": t,
            "chosen": chosen[t],
            "offsets": [j - t for j in chosen[t]],
            "similarities": [s for _, s in row[:k]],
            # last chosen minus best not chosen; 0.0 means an exact tie at the cut
            "margin": margin,
            "ranked": [[j, s] for j, s in row],
        })
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "settings_sha256": settings_hash(settings),
        "settings": settings,
        "video": video,
        "n_frames": n,
        "frame_files": list(frame_names),
        "frame_sha256": list(frame_sha256) if frame_sha256 is not None else None,
        "created_utc": _now(),
        "provenance": provenance or {},
        "frames": frames,
    }


def _record_csv(rec: dict) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["ref_index", "ref_file", "chosen_indices", "chosen_offsets",
                "chosen_similarities", "margin", "n_candidates"])
    for fr in rec["frames"]:
        w.writerow([
            fr["ref"], rec["frame_files"][fr["ref"]],
            " ".join(map(str, fr["chosen"])),
            " ".join(f"{o:+d}" for o in fr["offsets"]),
            " ".join(f"{s:.6f}" for s in fr["similarities"]),
            "" if fr["margin"] is None else f"{fr['margin']:.3e}",
            len(fr["ranked"]),
        ])
    return buf.getvalue().encode("utf-8")


def write_video_record(record_dir: str | Path, rec: dict, emb: np.ndarray) -> dict:
    """Write videos/<v>.json, videos/<v>.csv, embeddings/<v>.npy and update the manifest."""
    record_dir = Path(record_dir)
    v = rec["video"]
    js = json.dumps(rec, indent=1).encode("utf-8")
    cs = _record_csv(rec)
    npy = io.BytesIO()
    np.save(npy, np.asarray(emb, dtype=np.float32), allow_pickle=False)
    npy_b = npy.getvalue()

    manifest_path = record_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text("utf-8"))
        if manifest.get("settings_sha256") != rec["settings_sha256"]:
            raise SelectionError(
                f"{record_dir} holds selections made with other settings "
                f"({manifest.get('settings_sha256', '?')[:12]} vs {rec['settings_sha256'][:12]}). "
                f"Use another folder.")
    else:
        manifest = {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "settings_sha256": rec["settings_sha256"],
            "settings": rec["settings"],
            "created_utc": _now(),
            "videos": {},
        }

    _atomic_write(record_dir / "videos" / f"{v}.json", js)
    _atomic_write(record_dir / "videos" / f"{v}.csv", cs)
    _atomic_write(record_dir / "embeddings" / f"{v}.npy", npy_b)
    manifest["videos"][v] = {
        "n_frames": rec["n_frames"],
        "json_sha256": _sha256_bytes(js),
        "csv_sha256": _sha256_bytes(cs),
        "embeddings_sha256": _sha256_bytes(npy_b),
        "frames_sha256": (_sha256_bytes("\n".join(rec["frame_sha256"]).encode())
                          if rec["frame_sha256"] else None),
        "created_utc": rec["created_utc"],
    }
    manifest["videos"] = dict(sorted(manifest["videos"].items()))
    manifest["updated_utc"] = _now()
    _atomic_write(manifest_path, json.dumps(manifest, indent=1).encode("utf-8"))
    return manifest


def read_manifest(record_dir: str | Path) -> dict:
    p = Path(record_dir) / "manifest.json"
    if not p.is_file():
        raise SelectionError(f"No selection record at {record_dir} (manifest.json missing)")
    m = json.loads(p.read_text("utf-8"))
    if m.get("schema") != SCHEMA or m.get("schema_version") != SCHEMA_VERSION:
        raise SelectionError(f"{p}: schema {m.get('schema')} v{m.get('schema_version')}, "
                             f"this code reads {SCHEMA} v{SCHEMA_VERSION}")
    return m


def load_video_selection(record_dir: str | Path, video: str, cfg: dict | None = None,
                         frame_names: Sequence[str] | None = None) -> dict:
    """Read and check one video's record."""
    record_dir = Path(record_dir)
    m = read_manifest(record_dir)
    if video not in m["videos"]:
        raise SelectionError(f"Video {video!r} is not in the selection record {record_dir}")
    p = record_dir / "videos" / f"{video}.json"
    raw = p.read_bytes()
    if _sha256_bytes(raw) != m["videos"][video]["json_sha256"]:
        raise SelectionError(f"{p} was changed after it was written (hash mismatch with manifest)")
    rec = json.loads(raw.decode("utf-8"))
    if rec.get("schema_version") != SCHEMA_VERSION or rec.get("settings_sha256") != m["settings_sha256"]:
        raise SelectionError(f"{p}: schema or settings differ from the manifest")
    if cfg is not None:
        want = settings_hash(selection_settings(cfg))
        if want != rec["settings_sha256"]:
            diff = _settings_diff(rec["settings"], selection_settings(cfg))
            raise SelectionError(
                f"Selection record {record_dir} was made with other settings than this config: "
                f"{diff}. Re-run scripts/select_neighbours.py.")
    if frame_names is not None and list(frame_names) != rec["frame_files"]:
        raise SelectionError(f"{video}: frame files on disk differ from the record")
    if len(rec["frames"]) != rec["n_frames"] or any(fr["ref"] != i for i, fr in enumerate(rec["frames"])):
        raise SelectionError(f"{p}: frames are missing or out of order")
    return rec


def chosen_array(rec: dict) -> np.ndarray:
    """(n_frames, top_k) int array of chosen neighbour indices."""
    return np.asarray([fr["chosen"] for fr in rec["frames"]], dtype=np.int64)


def load_embeddings(record_dir: str | Path, video: str) -> np.ndarray:
    record_dir = Path(record_dir)
    m = read_manifest(record_dir)
    p = record_dir / "embeddings" / f"{video}.npy"
    raw = p.read_bytes()
    if _sha256_bytes(raw) != m["videos"][video]["embeddings_sha256"]:
        raise SelectionError(f"{p} hash does not match the manifest")
    return np.load(io.BytesIO(raw), allow_pickle=False)


def _settings_diff(a: dict, b: dict) -> str:
    keys = sorted(set(a) | set(b))
    parts = [f"{k}: record={a.get(k)!r} config={b.get(k)!r}" for k in keys if a.get(k) != b.get(k)]
    return "; ".join(parts) or "(hash differs)"
