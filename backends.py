"""Backends. Each backend separates one-time setup (export / quantize / compile /
session creation) from steady-state execution, so setup cost never leaks into
latency numbers.

To add an NPU (Warboy, RNGD, ATOM, ...): subclass Backend, build or load the ONNX
file written by `export_onnx` (or the torch module) in `setup`, and run it in `run`.
Keep every one-time cost in `setup` and return it in the timing dict.
"""
from __future__ import annotations

import os
import tempfile
import time

import cv2
import numpy as np
import torch

from ops import SOBEL_NORM, SOBEL_X, SOBEL_Y, build_op, gaussian_kernel_1d


class Backend:
    name = "base"
    device_kind = "cpu"  # "cpu" or "cuda": decides which power sensor is read

    def setup(self, op: str, variant: str, ksize: int, batch: int, hw: tuple[int, int],
              calib: np.ndarray | None) -> dict:
        """One-time work. Returns {stage_name: seconds}."""
        raise NotImplementedError

    def run(self, x: np.ndarray) -> np.ndarray:
        """Host array in, host array out (end-to-end: includes any H2D/D2H copies)."""
        raise NotImplementedError

    def run_resident(self) -> None:
        """Optional: compute only, data already on the device. Used for mode=resident."""
        raise NotImplementedError

    def load_resident(self, x: np.ndarray) -> None:
        raise NotImplementedError

    def memory_peak_mib(self) -> float | None:
        return None

    def teardown(self) -> None:
        pass


# --------------------------------------------------------------------------- OpenCV
class OpenCVBackend(Backend):
    name = "opencv"

    def setup(self, op, variant, ksize, batch, hw, calib):
        self.op = op
        self.variant = variant
        k1 = gaussian_kernel_1d(ksize).astype(np.float32)
        self.k1 = k1
        self.k2 = np.outer(k1, k1).astype(np.float32)
        self.sx = SOBEL_X.astype(np.float32)
        self.sy = SOBEL_Y.astype(np.float32)
        return {}

    def _one(self, img: np.ndarray) -> np.ndarray:
        b = cv2.BORDER_REPLICATE
        if self.op == "gaussian":
            if self.variant == "separable":
                return cv2.sepFilter2D(img, cv2.CV_32F, self.k1, self.k1, borderType=b)
            return cv2.filter2D(img, cv2.CV_32F, self.k2, borderType=b)
        gx = cv2.filter2D(img, cv2.CV_32F, self.sx, borderType=b)
        gy = cv2.filter2D(img, cv2.CV_32F, self.sy, borderType=b)
        return cv2.magnitude(gx, gy) / np.float32(SOBEL_NORM)

    def run(self, x):
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            out[i, 0] = self._one(x[i, 0])
        return out


# --------------------------------------------------------------------------- PyTorch
class TorchBackend(Backend):
    def __init__(self, device: str, compile_mode: bool = False):
        self.device = torch.device(device)
        self.device_kind = "cuda" if self.device.type == "cuda" else "cpu"
        self.compile_mode = compile_mode
        self.name = f"torch-{self.device.type}" + ("-compile" if compile_mode else "")

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def setup(self, op, variant, ksize, batch, hw, calib):
        t = {}
        m = build_op(op, variant, ksize).to(self.device)
        if self.compile_mode:
            t0 = time.perf_counter()
            m = torch.compile(m)
            with torch.no_grad():  # first call triggers the actual compilation
                m(torch.zeros(batch, 1, *hw, device=self.device))
            self._sync()
            t["compile_s"] = time.perf_counter() - t0
        self.m = m
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        return t

    @torch.no_grad()
    def run(self, x):
        xt = torch.from_numpy(x).to(self.device, non_blocking=False)
        y = self.m(xt).cpu().numpy()  # .cpu() synchronises
        return y

    def load_resident(self, x):
        self._x = torch.from_numpy(x).to(self.device)
        self._sync()

    @torch.no_grad()
    def run_resident(self):
        self._y = self.m(self._x)
        self._sync()

    def memory_peak_mib(self):
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / 2 ** 20
        return None


# --------------------------------------------------------------------------- ONNX
def export_onnx(op, variant, ksize, batch, hw, path):
    """Static-shape export: NPU compilers typically compile one graph per input shape."""
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="torch.onnx")
    m = build_op(op, variant, ksize)
    dummy = torch.zeros(batch, 1, *hw)
    torch.onnx.export(m, (dummy,), path, input_names=["input"], output_names=["output"],
                      opset_version=17, dynamo=False)


class _CalibReader:
    def __init__(self, calib: np.ndarray, batch: int):
        n = (calib.shape[0] // batch) * batch
        if n == 0:  # fewer calibration images than one batch: tile them
            reps = int(np.ceil(batch / calib.shape[0]))
            calib = np.concatenate([calib] * reps)[:batch]
            n = batch
        self.batches = iter([calib[i:i + batch] for i in range(0, n, batch)])

    def get_next(self):
        b = next(self.batches, None)
        return None if b is None else {"input": b}


class ORTBackend(Backend):
    """ONNX Runtime. int8=True runs static QDQ post-training quantization first,
    which reproduces the accuracy side of an INT8 NPU path (e.g. Warboy) on any machine."""

    def __init__(self, provider: str = "CPUExecutionProvider", int8: bool = False,
                 calib_method: str = "minmax", threads: int = 1):
        self.provider = provider
        self.int8 = int8
        self.calib_method = calib_method
        self.threads = threads
        self.device_kind = "cuda" if provider.startswith("CUDA") else "cpu"
        prov = "cuda" if self.device_kind == "cuda" else "cpu"
        self.name = f"ort-{prov}-" + (f"int8-{calib_method}" if int8 else "fp32")
        self._tmp = tempfile.mkdtemp(prefix="pbench_")

    def setup(self, op, variant, ksize, batch, hw, calib):
        import onnxruntime as ort
        t = {}
        fp32 = os.path.join(self._tmp, f"{op}_{variant}_k{ksize}_b{batch}.onnx")
        t0 = time.perf_counter()
        export_onnx(op, variant, ksize, batch, hw, fp32)
        t["export_s"] = time.perf_counter() - t0
        path = fp32
        if self.int8:
            from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                                  quantize_static)
            if calib is None:
                raise ValueError("INT8 backend needs calibration images")
            import logging
            logging.getLogger().setLevel(logging.ERROR)  # silence ORT pre-processing hints
            method = {"minmax": CalibrationMethod.MinMax,
                      "percentile": CalibrationMethod.Percentile,
                      "entropy": CalibrationMethod.Entropy}[self.calib_method]
            path = fp32.replace(".onnx", f"_int8_{self.calib_method}.onnx")
            t0 = time.perf_counter()
            quantize_static(fp32, path, _CalibReader(calib, batch),
                            quant_format=QuantFormat.QDQ,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                            calibrate_method=method)
            t["quantize_s"] = time.perf_counter() - t0
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t0 = time.perf_counter()
        self.sess = ort.InferenceSession(path, so, providers=[self.provider])
        t["session_s"] = time.perf_counter() - t0
        return t

    def run(self, x):
        return self.sess.run(None, {"input": x})[0]


def available_backends(names: list[str], threads: int, calib_method: str) -> list[Backend]:
    import onnxruntime as ort
    has_cuda = torch.cuda.is_available()
    ort_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    factory = {
        "opencv": lambda: OpenCVBackend(),
        "torch-cpu": lambda: TorchBackend("cpu"),
        "torch-cpu-compile": lambda: TorchBackend("cpu", compile_mode=True),
        "torch-cuda": (lambda: TorchBackend("cuda")) if has_cuda else None,
        "torch-cuda-compile": (lambda: TorchBackend("cuda", compile_mode=True)) if has_cuda else None,
        "ort-cpu-fp32": lambda: ORTBackend(threads=threads),
        "ort-cpu-int8": lambda: ORTBackend(int8=True, calib_method=calib_method, threads=threads),
        "ort-cuda-fp32": (lambda: ORTBackend("CUDAExecutionProvider", threads=threads)) if ort_cuda else None,
    }
    out = []
    for n in names:
        if n not in factory:
            raise SystemExit(f"unknown backend {n!r}; choose from {sorted(factory)}")
        if factory[n] is None:
            print(f"[skip] {n}: device not available")
            continue
        out.append(factory[n]())
    return out
