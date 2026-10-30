"""The ball model as TensorRT half-precision engines (compute profile `gpu-tensorrt`).

The ball tracker spends about two thirds of its time in the model on a real match, and on a T4 that
time is the GPU's own (profile, 2026-10-14). An engine replaces the half-precision TorchScript trace
of one batch size: rfdetr's ONNX export of the same weights (its own settings: opset 17, one fixed
batch size, exported on the CPU), built by TensorRT 10 with half precision allowed. Everything
around the model stays: the same tiles, preparation, postprocess and thresholds. The numbers
differ slightly from the trace's, so the engine counts as a model change: the ball benchmark of
record decides.

An engine only runs on the GPU model and TensorRT version that built it. Engines are built on first
use and kept in a cache folder (SKILLYTICS_TENSORRT_CACHE, default ~/.cache/skillytics/tensorrt),
named by weights, input size, batch size, GPU and TensorRT version.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

CACHE_ENV = "SKILLYTICS_TENSORRT_CACHE"
TENSORRT_PIN = "tensorrt-cu12==10.13.3.9"


def _tensorrt():
    try:
        import tensorrt
    except ImportError as exc:
        raise RuntimeError(
            f"--compute-profile gpu-tensorrt needs TensorRT 10 ({TENSORRT_PIN}), which is not installed here"
        ) from exc
    return tensorrt


def engine_cache_dir() -> Path:
    return Path(os.environ.get(CACHE_ENV) or Path.home() / ".cache" / "skillytics" / "tensorrt")


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()[:16]


def engine_name(weights_path: Path, resolution: int, batch_size: int) -> str:
    import torch

    trt = _tensorrt()
    gpu = "".join(c if c.isalnum() else "-" for c in torch.cuda.get_device_name(0))
    major, minor = torch.cuda.get_device_capability(0)
    return f"ball-{_digest(weights_path)}-r{resolution}-b{batch_size}-fp16-{gpu}-sm{major}{minor}-trt{trt.__version__}.engine"


class TensorRTModel:
    """A TensorRT engine called like the trace it replaces: a CUDA batch in, (boxes, logits) out.

    It runs on torch's current CUDA stream, so it is ordered with the tensor work around it and does
    not wait for the GPU. One call at a time: the detector calls it under its lock, which also lets
    the engines of one detector share their working memory (`load_ball_engines`).
    """

    def __init__(self, plan: bytes):
        import torch

        trt = _tensorrt()
        self._trt, self._torch = trt, torch
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._engine = trt.Runtime(self._logger).deserialize_cuda_engine(plan)
        if self._engine is None:
            raise RuntimeError("TensorRT could not load the ball engine (built by another TensorRT version or GPU?)")
        self._context = None
        self._scratch = None
        names = [self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)]
        self._input = next(n for n in names if self._engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        dtypes = {trt.float32: torch.float32, trt.float16: torch.float16}
        self._outputs = [
            (n, tuple(self._engine.get_tensor_shape(n)), dtypes[self._engine.get_tensor_dtype(n)])
            for n in names
            if self._engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
        ]
        self.batch_size = int(self._engine.get_tensor_shape(self._input)[0])
        self.working_memory_bytes = int(self._engine.device_memory_size_v2)

    def use_working_memory(self, scratch) -> None:
        """Run in `scratch` (a CUDA byte tensor at least `working_memory_bytes` long) instead of
        memory of its own."""
        strategy = self._trt.ExecutionContextAllocationStrategy.USER_MANAGED
        self._context = self._engine.create_execution_context(strategy)
        self._context.set_device_memory(scratch.data_ptr(), self.working_memory_bytes)
        self._scratch = scratch  # kept alive with the context

    def __call__(self, batch) -> Tuple[Any, Any]:
        if self._context is None:
            self._context = self._engine.create_execution_context()
        batch = batch.contiguous()  # full precision: the engine casts inside
        self._context.set_tensor_address(self._input, batch.data_ptr())
        out = {}
        for name, shape, dtype in self._outputs:
            out[name] = self._torch.empty(shape, dtype=dtype, device=batch.device)
            self._context.set_tensor_address(name, out[name].data_ptr())
        if not self._context.execute_async_v3(self._torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT could not run the ball engine")
        return out["dets"], out["labels"]


def build_plan(rfdetr_model, batch_size: int, workdir: Path) -> bytes:
    """rfdetr's ONNX export of the model for one batch size, built by TensorRT with half precision allowed."""
    import torch

    trt = _tensorrt()
    inner = rfdetr_model.model
    net = deepcopy(inner.model).eval().cpu()
    net.export()
    onnx_path = workdir / f"ball_b{batch_size}.onnx"
    torch.onnx.export(
        net,
        torch.randn(batch_size, 3, inner.resolution, inner.resolution),
        str(onnx_path),
        input_names=["input"],
        output_names=["dets", "labels"],
        export_params=True,
        keep_initializers_as_inputs=False,
        do_constant_folding=True,
        opset_version=17,
        dynamic_axes=None,
        dynamo=False,
    )
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not read the ball model's ONNX export: {errors}")
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT could not build the ball engine for batch {batch_size}")
    return bytes(plan)


def _engine_plan(rfdetr_model, weights_path: Path, batch_size: int, cache: Path) -> bytes:
    """The engine for these weights and batch size on this GPU: from the cache, built if missing."""
    path = cache / engine_name(Path(weights_path), rfdetr_model.model.resolution, batch_size)
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as workdir:
            built = Path(workdir) / path.name
            built.write_bytes(build_plan(rfdetr_model, batch_size, Path(workdir)))
            os.replace(built, path)  # only whole engines appear, also when two runs build at once
    return path.read_bytes()


def load_ball_engines(
    rfdetr_model, weights_path: Path, batch_sizes: Sequence[int], cache_dir: Path | None = None
) -> Dict[int, TensorRTModel]:
    """One engine per batch size, sharing one working memory: the detector runs one at a time."""
    import torch

    cache = Path(cache_dir or engine_cache_dir())
    engines = {size: TensorRTModel(_engine_plan(rfdetr_model, weights_path, size, cache)) for size in batch_sizes}
    scratch = torch.empty(max(e.working_memory_bytes for e in engines.values()), dtype=torch.uint8, device="cuda")
    for engine in engines.values():
        engine.use_working_memory(scratch)
    return engines
