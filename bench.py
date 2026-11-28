"""Benchmark Gaussian blur and Sobel across CPU / GPU / ONNX Runtime (FP32, INT8) backends.

Methodology
  * setup (export, quantize, compile, session creation) is timed separately
  * warm-up batches are run and discarded before measuring
  * steady-state latency per batch: mean / p50 / p90 / p99, plus the cold first run
  * accuracy: per-image MSE and max abs error against an FP64 CPU reference
  * memory: process RSS delta and (CUDA) peak allocated memory
  * optional power: NVML (GPU) or Intel RAPL (CPU) -> images per joule

Example
  python bench.py --ops gaussian sobel --backends opencv torch-cpu ort-cpu-fp32 ort-cpu-int8 \
      --batches 1 8 32 128 --repeats 10 --out results.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import platform
import threading
import time

import cv2
import numpy as np
import psutil
import torch

from backends import available_backends
from ops import golden, op_variants


# --------------------------------------------------------------------------- data
def synthetic_images(n: int, hw: tuple[int, int], seed: int) -> np.ndarray:
    """Deterministic images with smooth regions, hard edges and sensor-like noise."""
    rng = np.random.default_rng(seed)
    h, w = hw
    out = np.empty((n, 1, h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for i in range(n):
        a, b = rng.uniform(-1, 1, 2)
        img = 0.5 + 0.25 * (a * xx / w + b * yy / h)
        for _ in range(rng.integers(3, 8)):
            c = float(rng.uniform(0, 1))
            if rng.random() < 0.5:
                x0, y0 = rng.integers(0, w - 20), rng.integers(0, h - 20)
                x1, y1 = x0 + rng.integers(10, w // 2), y0 + rng.integers(10, h // 2)
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), c, -1)
            else:
                cx, cy, r = rng.integers(0, w), rng.integers(0, h), rng.integers(5, h // 3)
                cv2.circle(img, (int(cx), int(cy)), int(r), c, -1)
        img += rng.normal(0, 0.02, img.shape).astype(np.float32)
        out[i, 0] = np.clip(img, 0, 1)
    return out


def load_images(folder: str, n: int, hw: tuple[int, int]) -> np.ndarray:
    files = sorted(f for ext in ("png", "jpg", "jpeg", "bmp")
                   for f in glob.glob(os.path.join(folder, f"*.{ext}")))[:n]
    if not files:
        raise SystemExit(f"no images found in {folder}")
    imgs = [cv2.resize(cv2.imread(f, cv2.IMREAD_GRAYSCALE), hw[::-1]) for f in files]
    return (np.stack(imgs)[:, None].astype(np.float32) / 255.0)


# --------------------------------------------------------------------------- power
class PowerSampler:
    """Averages device power over the measured window. Silently disabled if no sensor."""

    def __init__(self, kind: str, interval: float = 0.05):
        self.kind, self.interval = kind, interval
        self.samples: list[float] = []
        self.ok = False
        self._stop = threading.Event()
        self._rapl = "/sys/class/powercap/intel-rapl:0/energy_uj"
        if kind == "cuda":
            try:
                import pynvml
                pynvml.nvmlInit()
                self._nv = pynvml
                self._h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
                self.ok = True
            except Exception:
                pass
        elif os.access(self._rapl, os.R_OK):
            self.ok = True

    def _loop(self):
        while not self._stop.is_set():
            self.samples.append(self._nv.nvmlDeviceGetPowerUsage(self._h) / 1000.0)
            time.sleep(self.interval)

    def __enter__(self):
        if self.ok and self.kind == "cuda":
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()
        elif self.ok:
            self._e0, self._t0 = int(open(self._rapl).read()), time.perf_counter()
        return self

    def __exit__(self, *exc):
        if not self.ok:
            return
        if self.kind == "cuda":
            self._stop.set()
            self._t.join()
        else:  # RAPL: package energy counter (wraps rarely; ignored for short runs)
            e1, t1 = int(open(self._rapl).read()), time.perf_counter()
            self.samples = [(e1 - self._e0) / 1e6 / (t1 - self._t0)]

    @property
    def avg_w(self) -> float | None:
        return float(np.mean(self.samples)) if self.ok and self.samples else None


# --------------------------------------------------------------------------- harness
def batches_of(n_images: int, bs: int) -> list[np.ndarray]:
    """Index batches of exactly `bs` (static shapes). Cycles the dataset if needed."""
    n_batches = max(1, n_images // bs)
    idx = np.arange(n_batches * bs) % n_images
    return [idx[i * bs:(i + 1) * bs] for i in range(n_batches)]


def pct(a, q):
    return float(np.percentile(a, q))


def run_case(be, op, variant, ksize, bs, images, calib, ref, args):
    hw = images.shape[2:]
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    setup = be.setup(op, variant, ksize, bs, hw, calib)
    groups = batches_of(len(images), bs)

    # cold first call (often where NPU runtimes pay lazy init), then discarded warm-up
    t0 = time.perf_counter()
    be.run(images[groups[0]])
    first_ms = (time.perf_counter() - t0) * 1e3
    for i in range(args.warmup):
        be.run(images[groups[i % len(groups)]])

    # accuracy pass (not timed)
    se, maxabs = [], 0.0
    for g in groups:
        y = be.run(images[g]).astype(np.float64)
        d = y - ref[g]
        se.extend(np.mean(d ** 2, axis=(1, 2, 3)).tolist())
        maxabs = max(maxabs, float(np.abs(d).max()))

    # timed steady state
    mode = args.mode
    if mode == "resident":
        try:
            be.load_resident(images[groups[0]])
        except NotImplementedError:
            mode = "e2e"  # backend has no separate device memory (CPU backends)

    lat = []
    with PowerSampler(be.device_kind) as ps:
        t_start = time.perf_counter()
        for _ in range(args.repeats):
            for g in groups:
                x = images[g]  # host-side gather stays outside the timed region
                if mode == "resident":
                    be.load_resident(x)
                    t0 = time.perf_counter()
                    be.run_resident()
                else:
                    t0 = time.perf_counter()
                    be.run(x)
                lat.append((time.perf_counter() - t0) * 1e3)
        wall = time.perf_counter() - t_start
    lat = np.array(lat)
    n_imgs = args.repeats * len(groups) * bs
    thr = n_imgs / (lat.sum() / 1e3)
    row = {
        "op": op, "variant": variant, "ksize": ksize if op == "gaussian" else 3,
        "backend": be.name, "mode": mode, "batch": bs,
        "setup_total_s": round(sum(setup.values()), 4),
        **{f"setup_{k}": round(v, 4) for k, v in setup.items()},
        "first_run_ms": round(first_ms, 3),
        "lat_mean_ms": round(lat.mean(), 4), "lat_p50_ms": round(pct(lat, 50), 4),
        "lat_p90_ms": round(pct(lat, 90), 4), "lat_p99_ms": round(pct(lat, 99), 4),
        "per_image_ms": round(lat.mean() / bs, 5),
        "throughput_img_s": round(thr, 1),
        "mse_mean": float(f"{np.mean(se):.3e}"), "mse_max": float(f"{np.max(se):.3e}"),
        "max_abs_err": float(f"{maxabs:.3e}"),
        "rss_delta_mib": round((proc.memory_info().rss - rss0) / 2 ** 20, 1),
        "gpu_peak_mib": None if be.memory_peak_mib() is None else round(be.memory_peak_mib(), 1),
        "avg_power_w": None if ps.avg_w is None else round(ps.avg_w, 1),
        "img_per_joule": None if ps.avg_w is None else round(n_imgs / (ps.avg_w * wall), 1),
        "n_timed_batches": len(lat),
    }
    be.teardown()
    return row


def env_info(args, backends):
    import onnxruntime as ort
    info = {
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(), "cpu_threads_used": args.threads,
        "torch": torch.__version__, "opencv": cv2.__version__, "onnxruntime": ort.__version__,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "backends": [b.name for b in backends], "args": vars(args),
    }
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ops", nargs="+", default=["gaussian", "sobel"], choices=["gaussian", "sobel"])
    ap.add_argument("--ksizes", nargs="+", type=int, default=[3, 5], help="Gaussian kernel sizes")
    ap.add_argument("--backends", nargs="+",
                    default=["opencv", "torch-cpu", "torch-cuda", "ort-cpu-fp32", "ort-cpu-int8"])
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32, 128])
    ap.add_argument("--n-images", type=int, default=256)
    ap.add_argument("--n-calib", type=int, default=64, help="separate calibration images for INT8")
    ap.add_argument("--size", type=int, nargs=2, default=[224, 224], metavar=("H", "W"))
    ap.add_argument("--images", help="folder of real images (default: synthetic)")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--mode", choices=["e2e", "resident"], default="e2e",
                    help="e2e: host->device->host per batch; resident: data already on device")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads for every backend")
    ap.add_argument("--calib-method", default="minmax", choices=["minmax", "percentile", "entropy"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    hw = tuple(args.size)
    if args.images:
        images = load_images(args.images, args.n_images + args.n_calib, hw)
        calib, images = images[:args.n_calib], images[args.n_calib:]
    else:
        images = synthetic_images(args.n_images, hw, args.seed)
        calib = synthetic_images(args.n_calib, hw, args.seed + 1)  # disjoint from eval set

    backends = available_backends(args.backends, args.threads, args.calib_method)
    rows = []
    for op in args.ops:
        for variant in op_variants(op):
            for ksize in (args.ksizes if op == "gaussian" else [3]):
                ref = golden(op, variant, ksize, images)
                for be in backends:
                    for bs in args.batches:
                        r = run_case(be, op, variant, ksize, bs, images, calib, ref, args)
                        rows.append(r)
                        print(f"{op:8s} {variant:9s} k{r['ksize']} {be.name:18s} b{bs:<4d} "
                              f"p50 {r['lat_p50_ms']:8.3f}ms  p99 {r['lat_p99_ms']:8.3f}ms  "
                              f"{r['throughput_img_s']:9.1f} img/s  mse {r['mse_mean']:.1e}  "
                              f"setup {r['setup_total_s']:.2f}s")

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.splitext(args.out)[0] + "_env.json", "w") as f:
        json.dump(env_info(args, backends), f, indent=2, default=str)
    print(f"\nwrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
