"""The precomputed RAFT store: warped neighbours + confidence maps.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from utils import raft_flow as RF

SCHEMA = "lcmdeblur.flow_store"
SCHEMA_VERSION = 1
MANIFEST_KEY = b"__manifest__"
KINDS = ("warp", "conf", "flow_fwd", "flow_bwd")
SPLITS = ("train", "val", "test")
# The configs whose pairs the store holds (all three use warping).
NEEDS_CONFIGS = ("configs/configB.yaml", "configs/configC.yaml", "configs/configC_no_gating.yaml")
FLOW_SAMPLE_REFS = 2   # reference frames per video whose raw flows are kept


class StoreError(ValueError):
    """The store is missing, incomplete, or does not belong to this config / CLIP record / frames.
    """


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _json_hash(obj) -> str:
    return _sha(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def pair_key(kind: str, video: str, ref_file: str, nbr_file: str) -> bytes:
    if kind not in KINDS:
        raise StoreError(f"kind must be one of {KINDS}, got {kind!r}")
    r, n = Path(ref_file).stem, Path(nbr_file).stem
    if not video or "/" in video or not r or not n:
        raise StoreError(f"bad video or frame name: {video!r} {ref_file!r} {nbr_file!r}")
    if r == n:
        raise StoreError(f"{video}: frame {ref_file} cannot be its own neighbour")
    return f"{kind}/{video}/{r}/{n}".encode("utf-8")


def video_key(video: str) -> bytes:
    return f"__video__/{video}".encode("utf-8")


# Videos, frames and the pairs each config needs

def load_videos(cfg: dict, counts_root: Path | None = None) -> list:
    """Every video of train + val + test once (dataloaders' listing and count checks)."""
    from dataloaders.frame_lmdb import split_videos
    _, videos = split_videos(cfg, SPLITS, counts_root)
    return videos


def split_of(cfg: dict) -> dict:
    """video -> split name (train, val or test)."""
    from utils.config import read_split
    return {v: s for s in SPLITS for v in read_split(cfg["data"]["splits"][s])}


class FrameReader:
    """Blurry frames as uint8 HxWx3, from the frame LMDB or the files (data.frame_source)."""

    def __init__(self, cfg: dict, videos: Sequence):
        self.source = cfg["data"].get("frame_source", "files")
        self.lmdb = None
        if self.source == "lmdb":
            from dataloaders.frame_lmdb import FrameLMDB
            self.lmdb = FrameLMDB(cfg["paths"]["dvd_frames_lmdb"])
            self.lmdb.check_covers(videos, cfg)
        elif self.source != "files":
            raise StoreError(f"data.frame_source = {self.source!r}")

    def read(self, v, t: int) -> np.ndarray:
        if self.lmdb is not None:
            return self.lmdb.read("blurry", v.name, v.blurry[t].name)
        from dataloaders.dvd import read_rgb
        return read_rgb(v.blurry[t])

    def size(self, v) -> tuple[int, int]:
        if self.lmdb is not None:
            return self.lmdb.shape(v.name)[:2]
        from PIL import Image
        with Image.open(v.blurry[0]) as im:
            w, h = im.size
        return h, w


def frames_fingerprint(cfg: dict, videos: Sequence, reader: FrameReader | None = None) -> dict:
    reader = reader or FrameReader(cfg, videos)
    if reader.lmdb is not None:
        return {"source": "lmdb", "fingerprint": reader.lmdb.fingerprint}
    items = {v.name: [[p.name, p.stat().st_size] for p in v.blurry] for v in sorted(videos, key=lambda x: x.name)}
    return {"source": "files", "fingerprint": _json_hash(items)}


def clip_record_dir(cfg: dict, selection_dir=None) -> Path:
    from utils import neighbours as N
    return Path(selection_dir) if selection_dir else N.default_record_dir(cfg)


def clip_fingerprint(cfg: dict, videos: Iterable[str], selection_dir=None) -> dict:
    """Settings hash + sha256 of the per-video record files of ``videos``. Every video must be in
    the record (test included), else this refuses.
    """
    from utils import neighbours as N
    rec = clip_record_dir(cfg, selection_dir)
    try:
        m = N.read_manifest(rec)
    except N.SelectionError as e:
        raise StoreError(f"CLIP record: {e}") from e
    want = N.settings_hash(N.selection_settings(cfg))
    if m["settings_sha256"] != want:
        raise StoreError(f"the CLIP record at {rec} was made with other settings than this config")
    names = sorted(set(videos))
    missing = [v for v in names if v not in m["videos"]]
    if missing:
        raise StoreError(f"the CLIP record {rec} has no picks for {len(missing)} video(s): {missing[:12]}. "
                         "Compute them first (scripts/select_neighbours.py --splits train,val,test).")
    files = {v: m["videos"][v]["json_sha256"] for v in names}
    return {"record": str(rec), "settings_sha256": m["settings_sha256"], "videos": len(names),
            "fingerprint": _json_hash({"settings_sha256": m["settings_sha256"], "files": files})}


def needs_of(cfg: dict) -> dict:
    """The neighbour settings of one warping config (what decides its pairs)."""
    nb = cfg["model"]["neighbours"]
    if not cfg["model"].get("use_warping"):
        raise StoreError(f"{cfg['experiment']['name']}: model.use_warping is false, it needs no RAFT store")
    return {"mode": nb["mode"], "top_k": int(nb["top_k"]), "radius": int(nb["radius"]),
            "exclude_reference": bool(nb["exclude_reference"]), "missing_fill": nb["missing_fill"]}


def needed_pairs(cfg: dict, videos: Sequence, selection_dir=None) -> dict[str, set]:
    """{video: {(t, j), ...}} for one config, from the dataset's own neighbour code
    (dataloaders.dvd.attach_neighbours), so the store holds exactly what the dataset will ask
    for.
    """
    from dataloaders.dvd import ZERO_FILL, DatasetError, attach_neighbours
    needs_of(cfg)
    vids = [copy.copy(v) for v in videos]
    try:
        attach_neighbours(cfg, vids, selection_dir)
    except DatasetError as e:
        raise StoreError(f"{cfg['experiment']['name']}: {e}") from e
    return {v.name: {(t, int(j)) for t, picks in enumerate(v.neighbours) for j in picks if j != ZERO_FILL}
            for v in vids}


def identity(cfg: dict, clip_fp: dict, frames_fp: dict) -> dict:
    """What the store is tied to (hashed into its folder name)."""
    from utils.neighbours import effective_resize
    if effective_resize(cfg) is not None:
        raise StoreError("preprocess.resize must be null (native resolution) for the RAFT store")
    return {"schema": SCHEMA, "schema_version": SCHEMA_VERSION,
            "flow_config": RF.check_flow_config(cfg), "flow": RF.flow_settings(),
            "clip_record": {"settings_sha256": clip_fp["settings_sha256"], "fingerprint": clip_fp["fingerprint"]},
            "frames": frames_fp, "resize": None, "splits": list(SPLITS)}


def default_store_path(cfg: dict, identity_hash: str, suffix: str = "") -> Path:
    return Path(cfg["paths"]["lmdb_root"]) / "raft_store" / (identity_hash[:12] + suffix)


def sample_refs(n: int, k: int = FLOW_SAMPLE_REFS) -> list[int]:
    """k reference frames spread over a video (e.g. at 1/3 and 2/3 of it)."""
    return sorted({min(n - 1, max(0, round((i + 1) * n / (k + 1)))) for i in range(k)}) if k > 0 else []


class Plan:
    """Everything a build or a check needs, derived from the warping configs."""

    def __init__(self, cfgs: Sequence[dict], selection_dir=None, counts_root: Path | None = None,
                 only_videos: Sequence[str] | None = None, flow_sample_refs: int = FLOW_SAMPLE_REFS):
        if not cfgs:
            raise StoreError("no configs given")
        base = cfgs[0]
        for c in cfgs[1:]:
            for sec in ("data", "preprocess", "paths"):
                if {k: v for k, v in c[sec].items()} != {k: v for k, v in base[sec].items()}:
                    raise StoreError(f"{c['experiment']['name']} and {base['experiment']['name']} differ in "
                                     f"'{sec}'; one store serves configs with the same data and flow settings")
        self.cfgs, self.base = list(cfgs), base
        self.all_videos = load_videos(base, counts_root)
        self.split = split_of(base)
        self.reader = FrameReader(base, self.all_videos)
        self.frames_fp = frames_fingerprint(base, self.all_videos, self.reader)
        semantic = next((c for c in cfgs if c["model"]["neighbours"]["mode"] == "semantic"), base)
        self.clip_fp = clip_fingerprint(semantic, [v.name for v in self.all_videos], selection_dir)
        self.identity = identity(base, self.clip_fp, self.frames_fp)
        self.identity_hash = _json_hash(self.identity)
        self.needs = {c["experiment"]["name"]: needs_of(c) for c in cfgs}
        self.per_config = {c["experiment"]["name"]: needed_pairs(c, self.all_videos, selection_dir) for c in cfgs}
        names = [v.name for v in self.all_videos]
        if only_videos:
            unknown = sorted(set(only_videos) - set(names))
            if unknown:
                raise StoreError(f"videos not in train/val/test: {unknown}")
        self.videos = [v for v in self.all_videos if not only_videos or v.name in only_videos]
        self.partial = bool(only_videos)
        self.pairs: dict[str, list[tuple[int, int]]] = {}
        self.needed_by: dict[tuple[str, int, int], list[str]] = {}
        for v in self.videos:
            s = set()
            for name, per in self.per_config.items():
                for p in per[v.name]:
                    s.add(p)
                    self.needed_by.setdefault((v.name, *p), []).append(name)
            self.pairs[v.name] = sorted(s)
        self.sizes = {v.name: self.reader.size(v) for v in self.videos}
        self.flow_refs = {v.name: sample_refs(v.n, flow_sample_refs) for v in self.videos}

    def counts(self) -> dict:
        per_cfg = {n: sum(len(per[v.name]) for v in self.videos) for n, per in self.per_config.items()}
        unique = sum(len(p) for p in self.pairs.values())
        by_split = {s: sum(len(self.pairs[v.name]) for v in self.videos if self.split[v.name] == s) for s in SPLITS}
        return {"videos": len(self.videos), "frames": sum(v.n for v in self.videos),
                "pairs_per_config": per_cfg, "pairs_unique": unique,
                "pairs_shared_saved": sum(per_cfg.values()) - unique, "pairs_by_split": by_split}

    def bytes_estimate(self) -> dict:
        """Bytes of stored values (LMDB adds a little for keys, pages and the JSON records)."""
        pair_b, flow_b = 0, 0
        by_size: dict[str, dict] = {}
        for v in self.videos:
            h, w = self.sizes[v.name]
            n = len(self.pairs[v.name])
            pair_b += n * h * w * 4                      # warped (3) + confidence (1), uint8
            nf = sum(1 for t, _ in self.pairs[v.name] if t in self.flow_refs[v.name])
            flow_b += nf * h * w * 2 * 4 * 2             # fwd + bwd, float32 x, y
            k = f"{w}x{h}"
            d = by_size.setdefault(k, {"videos": 0, "pairs": 0})
            d["videos"] += 1
            d["pairs"] += n
        return {"pairs_bytes": pair_b, "flow_sample_bytes": flow_b, "total_bytes": pair_b + flow_b,
                "total_gb": round((pair_b + flow_b) / 1e9, 2), "by_frame_size": by_size}


# Machine checks before a build

def _meminfo() -> dict:
    out = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


def resources(plan: Plan, out_parent: Path) -> dict:
    """Free disk at the store's folder and RAM, against the estimate."""
    est = plan.bytes_estimate()
    out_parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_parent).free
    need = int(est["total_bytes"] * 1.1) + (2 << 30)
    mem = _meminfo()
    frames = None
    if plan.reader.lmdb is not None:
        frames = (plan.reader.lmdb.path / "data.mdb").stat().st_size
    return {"store_folder": str(out_parent), "estimate_gb": est["total_gb"],
            "need_free_gb_incl_margin": round(need / 1e9, 2), "disk_free_gb": round(free / 1e9, 2),
            "disk_ok": free >= need, "ram_total_gb": round(mem.get("MemTotal", 0) / 1e9, 1),
            "ram_available_gb": round(mem.get("MemAvailable", 0) / 1e9, 1),
            "frame_lmdb_gb": round(frames / 1e9, 2) if frames else None,
            "note_ram": "The store is read from disk through the OS page cache; it does not have to fit in RAM. "
                        "If frames + store fit, reads after the first epoch come from memory (faster); "
                        "otherwise from disk (slower, same values)."}


# Build

def _lmdb():
    from dataloaders.frame_lmdb import _lmdb as get
    return get()


def _used_bytes(env) -> int:
    info, stat = env.info(), env.stat()
    return int((info["last_pgno"] + 1) * stat["psize"])


def build_store(plan: Plan, out_path: Path, raft, log: Callable[[str], None] = print,
                check_space: bool = True, commit_every: int = 16, measure: dict | None = None) -> dict:
    """Compute and write every pair of ``plan``. Writes to <out>.partial, renames at the end."""
    import torch
    lmdb = _lmdb()
    out_path = Path(out_path)
    partial = out_path.with_name(out_path.name + ".partial")
    if out_path.exists():
        raise StoreError(f"{out_path} already exists; delete it yourself first if you mean to rebuild")
    est = plan.bytes_estimate()
    res = resources(plan, out_path.parent)
    log(f"store: {out_path}\n  {plan.counts()['pairs_unique']} pairs in {len(plan.videos)} videos, "
        f"estimate {est['total_gb']} GB; free disk {res['disk_free_gb']} GB")
    if check_space and not res["disk_ok"]:
        raise StoreError(f"not enough disk: need about {res['need_free_gb_incl_margin']} GB free at "
                         f"{out_path.parent}, have {res['disk_free_gb']} GB")
    map_size = int(est["total_bytes"] * 1.25) + (1 << 30)
    resume = partial.exists()
    env = lmdb.open(str(partial), map_size=map_size, subdir=True, meminit=False, readahead=False)
    done: set[str] = set()
    try:
        with env.begin(write=True) as txn:
            raw = txn.get(MANIFEST_KEY)
            if raw is not None:
                old = json.loads(bytes(raw))
                if old.get("identity_hash") != plan.identity_hash:
                    raise StoreError(f"{partial} was started with other settings/CLIP picks/frames; "
                                     "delete it first")
                done = {v for v in old.get("videos_done", []) if txn.get(video_key(v)) is not None}
            manifest = {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "status": "building",
                        "identity": plan.identity, "identity_hash": plan.identity_hash,
                        "clip_record": plan.clip_fp, "needs": plan.needs, "partial_videos": plan.partial,
                        "videos": [v.name for v in plan.videos], "videos_done": sorted(done),
                        "counts": plan.counts(), "estimate": est, "started_utc": _now(),
                        "raft_weights_url": getattr(raft, "weights_url", None)}
            txn.put(MANIFEST_KEY, json.dumps(manifest, sort_keys=True).encode())
        if resume:
            log(f"resuming {partial}: {len(done)} of {len(plan.videos)} videos already written")
        times, peak = [], {}
        cpu_pairs = 0
        total = sum(len(plan.pairs[v.name]) for v in plan.videos)
        n_done = sum(len(plan.pairs[v]) for v in done)
        t_start = time.perf_counter()
        for v in plan.videos:
            if v.name in done:
                continue
            h, w = plan.sizes[v.name]
            size_key = f"{w}x{h}"
            on_gpu = str(raft.device).startswith("cuda")
            if on_gpu:
                torch.cuda.reset_peak_memory_stats()
            cache: dict[int, np.ndarray] = {}

            def frame(t: int) -> np.ndarray:
                if t not in cache:
                    img = plan.reader.read(v, t)
                    if img.shape[:2] != (h, w):
                        raise StoreError(f"{v.name}/{v.blurry[t].name}: size {img.shape[:2]}, video is {(h, w)}")
                    cache[t] = img
                return cache[t]

            records = []
            txn = env.begin(write=True)
            try:
                for i, (t, j) in enumerate(plan.pairs[v.name]):
                    for old_t in [k for k in cache if k < t - plan.base["model"]["neighbours"]["radius"] - 1]:
                        del cache[old_t]
                    rf, nf = v.blurry[t].name, v.blurry[j].name
                    if v.sharp[t].name != rf:
                        raise StoreError(f"{v.name}: blurry/sharp names differ at {t}")
                    if on_gpu:
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    r = raft.pair(frame(t), frame(j))
                    if on_gpu:
                        torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
                    if r["warped"].shape != (h, w, 3) or r["confidence"].shape != (h, w):
                        raise StoreError(f"{v.name} {rf}->{nf}: result has the wrong size")
                    wb, cb = r["warped"].tobytes(), r["confidence"].tobytes()
                    txn.put(pair_key("warp", v.name, rf, nf), wb)
                    txn.put(pair_key("conf", v.name, rf, nf), cb)
                    flow = t in plan.flow_refs[v.name]
                    if flow:
                        txn.put(pair_key("flow_fwd", v.name, rf, nf), r["flow_fwd"].astype(np.float32).tobytes())
                        txn.put(pair_key("flow_bwd", v.name, rf, nf), r["flow_bwd"].astype(np.float32).tobytes())
                    cpu_pairs += r["device"] == "cpu"
                    records.append({"ref": t, "nbr": j, "ref_file": rf, "nbr_file": nf, "offset": j - t,
                                    "warp_sha256": _sha(wb), "conf_sha256": _sha(cb), "device": r["device"],
                                    "inside_frac": round(float(r["inside"].mean()), 6),
                                    "conf_mean": round(float(r["confidence"].mean()) / 255.0, 6),
                                    "flow_sample": flow, "needed_by": plan.needed_by[(v.name, t, j)]})
                    if (i + 1) % commit_every == 0:
                        txn.commit()
                        txn = env.begin(write=True)
                rec = {"video": v.name, "split": plan.split[v.name], "height": h, "width": w,
                       "frame_files": [p.name for p in v.blurry], "flow_sample_refs": plan.flow_refs[v.name],
                       "n_pairs": len(records), "pairs": records, "completed_utc": _now()}
                txn.put(video_key(v.name), json.dumps(rec, sort_keys=True).encode())
                m = json.loads(bytes(txn.get(MANIFEST_KEY)))
                m["videos_done"] = sorted(set(m["videos_done"]) | {v.name})
                txn.put(MANIFEST_KEY, json.dumps(m, sort_keys=True).encode())
                txn.commit()
            except BaseException:
                txn.abort()
                raise
            if on_gpu:
                peak[size_key] = max(peak.get(size_key, 0), round(torch.cuda.max_memory_allocated() / 2**20, 1))
            n_done += len(records)
            el = time.perf_counter() - t_start
            log(f"  {v.name} ({plan.split[v.name]}, {size_key}): {len(records)} pairs  "
                f"({n_done}/{total}, {el / 60:.1f} min, store {_used_bytes(env) / 1e9:.2f} GB)")
        with env.begin(write=True) as txn:
            m = json.loads(bytes(txn.get(MANIFEST_KEY)))
            missing = [v.name for v in plan.videos if txn.get(video_key(v.name)) is None]
            if missing:
                raise StoreError(f"videos not written: {missing}")
            m.update(status="complete", completed_utc=_now(), cpu_fallback_pairs=cpu_pairs)
            txn.put(MANIFEST_KEY, json.dumps(m, sort_keys=True).encode())
        env.sync(True)
        used = _used_bytes(env)
    finally:
        env.close()
    os.rename(partial, out_path)
    if measure is not None and times:
        measure.update({"pairs_timed_this_session": len(times),
                        "ms_per_pair_median": round(1000 * float(np.median(times)), 2),
                        "ms_per_pair_mean": round(1000 * float(np.mean(times)), 2),
                        "what": "two RAFT calls (ref->nbr, nbr->ref) + warp + confidence + copy to CPU, "
                                "device synchronised; reading frames and writing to the LMDB not included",
                        "peak_gpu_allocated_mib_by_frame_size": peak, "cpu_fallback_pairs": cpu_pairs,
                        "store_bytes_used": used})
    log(f"written: {out_path}  ({used / 1e9:.2f} GB used, {cpu_pairs} pairs on CPU after GPU out of memory)")
    return {"path": str(out_path), "bytes_used": used, "identity_hash": plan.identity_hash}


# Read

class FlowStore:
    """Read-only access to a complete store, opened lazily per process."""

    def __init__(self, path: str | Path, readahead: bool = True):
        self.path = Path(path)
        self.readahead = bool(readahead)
        if not (self.path / "data.mdb").is_file():
            raise StoreError(f"no RAFT store at {self.path} (build it with scripts/run_raft_store.py)")
        with self._open().begin() as txn:
            raw = txn.get(MANIFEST_KEY)
        if raw is None:
            raise StoreError(f"{self.path}: no manifest")
        self.manifest = json.loads(bytes(raw))
        if self.manifest.get("schema") != SCHEMA or self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise StoreError(f"{self.path}: schema {self.manifest.get('schema')} v{self.manifest.get('schema_version')}")
        if self.manifest.get("status") != "complete":
            raise StoreError(f"{self.path}: status {self.manifest.get('status')!r}, not complete")
        self.fingerprint = _json_hash(self.manifest)
        self._videos: dict[str, dict] = {}

    def _open(self):
        from dataloaders.frame_lmdb import _open_env
        return _open_env(self.path, self.readahead)

    def __getstate__(self):  # picklable for DataLoader workers (spawn/forkserver)
        return {"path": self.path, "readahead": self.readahead, "manifest": self.manifest,
                "fingerprint": self.fingerprint, "_videos": self._videos}

    def video(self, name: str) -> dict:
        if name not in self._videos:
            with self._open().begin() as txn:
                raw = txn.get(video_key(name))
            if raw is None:
                raise StoreError(f"video {name!r} is not in the RAFT store {self.path}")
            self._videos[name] = json.loads(bytes(raw))
        return self._videos[name]

    def _get(self, key: bytes, nbytes: int) -> np.ndarray:
        with self._open().begin(buffers=True) as txn:
            buf = txn.get(key)
            if buf is None:
                raise StoreError(f"{self.path}: missing {key.decode()}")
            if len(buf) != nbytes:
                raise StoreError(f"{key.decode()}: {len(buf)} bytes, expected {nbytes}")
            return np.frombuffer(buf, dtype=np.uint8).copy()

    def read_pair(self, video: str, ref_file: str, nbr_file: str) -> tuple[np.ndarray, np.ndarray]:
        """(warped uint8 HxWx3, confidence uint8 HxW)."""
        rec = self.video(video)
        h, w = rec["height"], rec["width"]
        warped = self._get(pair_key("warp", video, ref_file, nbr_file), h * w * 3).reshape(h, w, 3)
        conf = self._get(pair_key("conf", video, ref_file, nbr_file), h * w).reshape(h, w)
        return warped, conf

    def read_flows(self, video: str, ref_file: str, nbr_file: str) -> tuple[np.ndarray, np.ndarray]:
        rec = self.video(video)
        h, w = rec["height"], rec["width"]
        f = lambda k: self._get(pair_key(k, video, ref_file, nbr_file), h * w * 8).view(np.float32).reshape(h, w, 2)  # noqa: E731
        return f("flow_fwd"), f("flow_bwd")

    def has(self, video: str, ref_file: str, nbr_file: str) -> bool:
        with self._open().begin() as txn:
            return all(txn.get(pair_key(k, video, ref_file, nbr_file)) is not None for k in ("warp", "conf"))

    def keys(self) -> list[bytes]:
        with self._open().begin() as txn:
            return [bytes(k) for k in txn.cursor().iternext(keys=True, values=False)]

    def bytes_used(self) -> int:
        return _used_bytes(self._open())


def _identity_diff(a: dict, b: dict) -> str:
    out = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            out.append(f"{k}: store={json.dumps(a.get(k), sort_keys=True)[:160]} now={json.dumps(b.get(k), sort_keys=True)[:160]}")
    return "; ".join(out) or "(hash differs)"


def check_identity(store: FlowStore, expected: dict, expected_hash: str) -> None:
    if store.manifest.get("identity_hash") != expected_hash:
        diff = _identity_diff(store.manifest.get("identity", {}), expected)
        hint = " The CLIP picks changed since the store was built: rebuild the store." \
            if store.manifest.get("identity", {}).get("clip_record") != expected.get("clip_record") else ""
        raise StoreError(f"the RAFT store {store.path} does not belong to this config/CLIP record/frames: "
                         f"{diff}.{hint}")


def check_coverage(store: FlowStore, cfg: dict, videos: Sequence, selection_dir=None) -> dict:
    """Every pair ``cfg`` needs for ``videos`` must be in the store, with the same frame files."""
    need = needed_pairs(cfg, videos, selection_dir)
    missing, checked = [], 0
    with store._open().begin() as txn:
        for v in videos:
            raw = txn.get(video_key(v.name))
            if raw is None:
                missing.append(f"{v.name}: whole video missing")
                continue
            rec = json.loads(bytes(raw))
            if rec["frame_files"] != [p.name for p in v.blurry]:
                raise StoreError(f"{v.name}: frame files on disk differ from the RAFT store")
            for t, j in sorted(need[v.name]):
                checked += 1
                for k in ("warp", "conf"):
                    if txn.get(pair_key(k, v.name, v.blurry[t].name, v.blurry[j].name)) is None:
                        missing.append(f"{v.name} {v.blurry[t].name}->{v.blurry[j].name} ({k})")
    return {"config": cfg["experiment"]["name"], "videos": len(videos), "pairs_checked": checked,
            "missing": len(missing), "missing_examples": missing[:20]}


class StoreWarp:
    """The dataset's ``warp`` callable: neighbours from the store, gated if the config says so."""

    def __init__(self, store: FlowStore, gating: bool, frame_files: dict[str, list[str]]):
        self.store, self.gating, self.frame_files = store, bool(gating), frame_files

    def __call__(self, video: str, t: int, picks: list, ref_img: np.ndarray, nbr_imgs: list) -> list:
        files = self.frame_files[video]
        out = []
        for j in picks:
            warped, conf = self.store.read_pair(video, files[t], files[int(j)])
            if warped.shape != ref_img.shape:
                raise StoreError(f"{video} {files[t]}: stored size {warped.shape}, frame {ref_img.shape}")
            x = warped.astype(np.float32) / np.float32(255.0)
            if self.gating:
                x = x * (conf.astype(np.float32) / np.float32(255.0))[..., None]
            out.append(x)
        return out


def store_for(cfg: dict, selection_dir=None, counts_root: Path | None = None, path: str | Path | None = None):
    """(FlowStore, expected identity, its hash, all videos) for a warping config."""
    videos = load_videos(cfg, counts_root)
    reader = FrameReader(cfg, videos)
    frames_fp = frames_fingerprint(cfg, videos, reader)
    clip_fp = clip_fingerprint(cfg, [v.name for v in videos], selection_dir)
    ident = identity(cfg, clip_fp, frames_fp)
    h = _json_hash(ident)
    where = Path(path) if path else default_store_path(cfg, h)
    if not path and not (where / "data.mdb").is_file():
        others = [d for d in sorted(where.parent.glob("*")) if (d / "data.mdb").is_file()
                  and not d.name.endswith((".partial", "_measure"))] if where.parent.is_dir() else []
        for d in others:   # explain why an existing store does not fit
            try:
                check_identity(FlowStore(d), ident, h)
            except StoreError as e:
                raise StoreError(f"no RAFT store for this config at {where}. {e}") from None
    store = FlowStore(where)
    check_identity(store, ident, h)
    return store, ident, h, videos


def make_warp(cfg: dict, splits: Sequence[str], selection_dir=None, counts_root: Path | None = None,
              path: str | Path | None = None, log: Callable[[str], None] = print) -> tuple[StoreWarp, dict]:
    """The warp callable for ``cfg`` after all checks, plus a record of the store used."""
    store, _, h, videos = store_for(cfg, selection_dir, counts_root, path)
    split = split_of(cfg)
    used = [v for v in videos if split[v.name] in splits]
    if store.manifest.get("partial_videos"):
        raise StoreError(f"{store.path} holds only some videos (a measurement store); it cannot be used to "
                         "train or evaluate")
    cov = check_coverage(store, cfg, used, selection_dir)
    if cov["missing"]:
        raise StoreError(f"the RAFT store {store.path} lacks {cov['missing']} pair(s) that "
                         f"{cfg['experiment']['name']} needs: {cov['missing_examples'][:5]}")
    log(f"RAFT store {store.path}: {cov['pairs_checked']} pairs of {cfg['experiment']['name']} "
        f"({', '.join(splits)}) present; gating {'on' if cfg['model']['use_gating'] else 'off'}")
    warp = StoreWarp(store, cfg["model"]["use_gating"], {v.name: [p.name for p in v.blurry] for v in videos})
    info = {"path": str(store.path), "identity_hash": h, "manifest_fingerprint": store.fingerprint,
            "clip_record_fingerprint": store.manifest["identity"]["clip_record"]["fingerprint"],
            "splits_checked": list(splits), "pairs_checked": cov["pairs_checked"],
            "gating": bool(cfg["model"]["use_gating"])}
    return warp, info
