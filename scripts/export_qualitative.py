"""Export small, publishable inputs for the paper's Figures 4-6 (CPU, ~1 min)."""

from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.config import load_config  # noqa: E402
from utils.runlog import Run, RunError  # noqa: E402

DEFAULT_FRAMES = "IMG_0030:34,IMG_0033:30,720p_240fps_2:70,IMG_0021:41,IMG_0037:16"
DEFAULT_EXPERIMENTS = ["baseline", "adjacent_control", "configA", "configB", "configC", "configC_no_gating"]
DEFAULT_EXTERNAL = ["shiftnet_s", "rvrt"]
SEEDS = (42, 123, 2024)


class ExportError(RuntimeError):
    pass


def parse_frames(spec: str) -> list[tuple[str, int]]:
    out = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        video, _, idx = part.rpartition(":")
        if not video or not idx.isdigit():
            raise ExportError(f"frame {part!r} must be VIDEO:INDEX (0-based)")
        out.append((video, int(idx)))
    return out


def read_rgb(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def dvd_file(dvd_root: Path, video: str, subdir: str, index: int) -> Path:
    folder = dvd_root / video / subdir
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not 0 <= index < len(files):
        raise ExportError(f"{video}: frame {index} not in {folder} ({len(files)} frames)")
    return files[index]


def centre_crop(a: np.ndarray, c: int) -> np.ndarray:
    h, w = a.shape[:2]
    c = min(c, h, w)
    top, left = (h - c) // 2, (w - c) // 2
    return a[top:top + c, left:left + c]


def crops_from_panel(panel: np.ndarray, c: int) -> tuple[np.ndarray, np.ndarray]:
    """(output crop, sharp crop) from the bottom row of a write_visual panel."""
    hh, ww = panel.shape[:2]
    cw = ww // 3
    if hh < c or cw < c:
        raise ExportError(f"panel {ww}x{hh} too small for {c}-pixel crops")
    row = panel[hh - c:hh]
    return row[:, cw:cw + c], row[:, 2 * cw:2 * cw + c]


def external_finished(outputs_root: Path, name: str) -> bool:
    """True when <outputs_root>/external/<name>/inference.json says the run finished."""
    import json
    p = outputs_root / "external" / name / "inference.json"
    try:
        return json.loads(p.read_text("utf-8")).get("status") == "finished"
    except (OSError, ValueError):
        return False


def export_crops(outputs_root: Path, dvd_root: Path, blurry_sub: str, sharp_sub: str, experiments, external,
                 frames, seed: int, crop: int, out: Path, log=print) -> list[dict]:
    from PIL import Image
    from utils.metrics import psnr
    (out / "crops").mkdir(parents=True, exist_ok=True)
    rows = []

    def save(video, idx, column, img, ref):
        Image.fromarray(img).save(out / "crops" / f"{video}_{idx:05d}_{column}.png")
        rows.append({"video": video, "frame": idx, "column": column,
                     "crop_psnr": "" if ref is None else round(psnr(img, ref), 4)})

    for video, idx in frames:
        bfile, sfile = dvd_file(dvd_root, video, blurry_sub, idx), dvd_file(dvd_root, video, sharp_sub, idx)
        blurry, sharp = read_rgb(bfile), read_rgb(sfile)
        if blurry.shape != sharp.shape:
            raise ExportError(f"{video}:{idx}: blurry {blurry.shape} vs sharp {sharp.shape}")
        c = min(crop, *sharp.shape[:2])
        s_c = centre_crop(sharp, c)
        save(video, idx, "blurry", centre_crop(blurry, c), s_c)
        save(video, idx, "sharp", s_c, None)
        for exp in experiments:
            p = outputs_root / exp / f"seed{seed}" / "eval" / "test" / "PRIVATE_visuals" / f"{video}_{idx:05d}.png"
            if not p.exists():
                raise ExportError(f"missing {p} (was run_eval.py run with --visuals for this frame?)")
            out_c, panel_sharp = crops_from_panel(read_rgb(p), c)
            if not np.array_equal(panel_sharp, s_c):
                raise ExportError(f"{p}: its sharp crop differs from {sfile}'s centre crop "
                                  "(wrong frame index or panel layout)")
            save(video, idx, exp, out_c, s_c)
        for name in external:
            if not external_finished(outputs_root, name):
                log(f"note: {name} inference not finished (inference.json); column skipped")
                continue
            p = outputs_root / "external" / name / "frames" / video / (bfile.stem + ".png")
            if not p.exists():
                log(f"note: no {name} output {p}; column skipped")
                continue
            full = read_rgb(p)
            if full.shape != sharp.shape:
                raise ExportError(f"{p}: shape {full.shape}, sharp frame {sharp.shape}")
            save(video, idx, name, centre_crop(full, c), s_c)
        log(f"{video}:{idx}: crops written")
    return rows


def frame_table(outputs_root: Path, experiments, seed: int, log=print) -> list[dict]:
    """One row per test frame: mean scores over seeds and the neighbours used (seed <seed>)."""
    table: dict[tuple[str, int], dict] = {}
    for exp in experiments:
        base = outputs_root / exp
        found = [s for s in SEEDS if (base / f"seed{s}" / "eval" / "test" / "per_frame.csv").exists()]
        if seed not in found:
            raise ExportError(f"{exp}: no test per_frame.csv for seed {seed}")
        sums: dict[tuple[str, int], list] = {}
        for s in found:
            with open(base / f"seed{s}" / "eval" / "test" / "per_frame.csv", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    k = (r["video"], int(r["frame"]))
                    sums.setdefault(k, []).append(r)
        for k, rs in sums.items():
            if len(rs) != len(found):
                raise ExportError(f"{exp}: frame {k} scored in {len(rs)} of {len(found)} seeds")
            row = table.setdefault(k, {"video": k[0], "frame": k[1]})
            for m in ("psnr", "ssim", "lpips"):
                vals = [float(r[m]) for r in rs if r[m] not in ("", None)]
                row[f"{exp}_{m}"] = round(sum(vals) / len(vals), 5) if vals else ""
            row[f"{exp}_seeds"] = len(found)
        with open(base / f"seed{seed}" / "eval" / "test" / "frame_meta.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = (r["video"], int(r["frame"]))
                if k not in table:
                    raise ExportError(f"{exp}: frame_meta has {k} but per_frame does not")
                table[k][f"{exp}_neighbours"] = r["neighbours"]
        log(f"{exp}: {len(sums)} frames, seeds {found}")
    return [table[k] for k in sorted(table)]


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def inner(args) -> int:
    cfg = load_config(REPO / "configs" / "baseline.yaml")
    outputs_root, out = Path(cfg["paths"]["outputs_root"]), Path(args.out)
    crops = export_crops(outputs_root, Path(cfg["paths"]["dvd_root"]), cfg["data"]["blurry_subdir"],
                         cfg["data"]["sharp_subdir"], args.experiments, args.external,
                         parse_frames(args.frames), args.seed, args.crop, out)
    write_csv(out / "crops_psnr.csv", crops)
    table = frame_table(outputs_root, args.experiments, args.seed)
    if len(table) != args.expect_frames:
        raise ExportError(f"frame table has {len(table)} frames, expected {args.expect_frames}")
    write_csv(out / "frame_table.csv", table)
    z = out / "qualitative_export.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((out / "crops").iterdir()):
            zf.write(p, f"crops/{p.name}")
        zf.write(out / "crops_psnr.csv", "crops_psnr.csv")
        zf.write(out / "frame_table.csv", "frame_table.csv")
    print(f"OK: {len(crops)} crops, {len(table)} frames in frame_table.csv")
    print(f"download this file: {z} ({z.stat().st_size / 1e6:.1f} MB)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", default=DEFAULT_EXPERIMENTS)
    ap.add_argument("--external", nargs="*", default=DEFAULT_EXTERNAL,
                    help="published models; skipped (with a note) if their frames are missing")
    ap.add_argument("--frames", default=DEFAULT_FRAMES, help="VIDEO:INDEX,... (0-based), people-free only")
    ap.add_argument("--seed", type=int, default=42, help="seed whose panels and neighbours are used")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--expect-frames", type=int, default=1000)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.inner:
        try:
            return inner(args)
        except ExportError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
    cfg = load_config(REPO / "configs" / "baseline.yaml")
    try:
        run = Run("qualitative_export", cfg["paths"]["outputs_root"], REPO, allow_dirty=args.allow_dirty,
                  argv=[sys.argv[0], *(argv if argv is not None else sys.argv[1:])])
    except RunError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(Path(__file__).resolve()), "--inner", "--out", str(run.dir),
           "--frames", args.frames, "--seed", str(args.seed), "--crop", str(args.crop),
           "--expect-frames", str(args.expect_frames), "--experiments", *args.experiments,
           "--external", *args.external]
    try:
        run.step("export", cmd, cwd=REPO)
    except RunError as e:
        run.fail(str(e))
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
