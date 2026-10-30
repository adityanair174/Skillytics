"""Is a TensorRT engine worth it for the ball model? Speed and numbers on a T4 with 4 CPUs (a g4dn.xlarge).

The ball tracker's model calls are most of its time on a real match (ball_profile.py). This runs
the tracker over QF-1 play (both cameras, frames 9000-9300 by default, gpu profile, production
setting) and keeps the model inputs it really sends: batches of 32 broad-search tiles and single
local-search crops, as the full-precision tensors the half-precision traces are given, and how many
real images each call had (a broad search skips tiles off the pitch and pads the rest to 32). Then,
on the same machine, for the same inputs:

1. TorchScript traces, half precision, as the gpu profile runs them (batch 1 and 32), and at batch
   8, 16 and 24;
2. a full-precision reference: the same weights, run eagerly at full precision;
3. TensorRT engines built from the ONNX export (rfdetr's own export settings: opset 17), half
   precision (TensorRT 10's FP16 flag): fixed batch 1 and 32, and one with a free batch dimension
   (1 to 32), which runs only the real images.

It reports milliseconds per model call, the model time per camera frame each way of running the
model would take on these frames, and how far each half-precision model's scores and boxes are from
the full-precision reference, including detections that cross the tracker's thresholds (raw 0.06,
local 0.18, global 0.27). Speed alone decides nothing: the ball benchmark of record decides whether
an engine can replace the trace.

  modal run deploy/gpu/cloud_tests/ball_tensorrt.py [--tag NAME] [--code code_gpu.tar.gz]

Outputs on the `skillytics-bench` volume under /ball_tensorrt/<tag>/: report.json, the ONNX files
and the engines (an engine only runs on the GPU model and TensorRT version that built it). Needs the
code tarball, /payload (models, the QF-era calibration) and /qf1_videos.
"""

import json
import os
import shutil
import subprocess
import tarfile
import time

import modal

app = modal.App("skillytics-ball-tensorrt")
volume = modal.Volume.from_name("skillytics-bench", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "numpy==2.0.2",
        "opencv-python-headless==4.10.0.84",
        "opencv-python==4.10.0.84",
        "PyYAML==6.0.2",
        "rfdetr==1.4.3",
        "supervision==0.26.1",
        "trackers==2.2.0",
        "transformers==4.57.6",
        "peft==0.18.1",
        "scipy==1.17.1",
        "onnx==1.17.0",
        "tensorrt-cu12==10.13.3.9",
    )
)
WORK = "/root/skillytics"
GPU = dict(image=image, gpu="T4", cpu=(4.0, 4.0), memory=24576, timeout=3 * 3600, volumes={"/bench": volume})

BENCH = r'''
import json
import sys
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
import torchvision.transforms.functional as F

import product_pipeline.ball_tracking as bt
import product_pipeline.run_game as run_game
from product_pipeline.ball_track_manager_v2 import RFDETRRoiBallDetector
from product_pipeline.calibrate_field import load_field_spec, solve_field_calibration
from product_pipeline.compute_profile import resolve_compute_profile

out_dir, start, frames = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "tensorrt": trt.__version__}
weights = Path("models/ball-rfdetr-base-phase2i.pth")
THRESHOLDS = {"raw": 0.06, "local": 0.18, "global": 0.27}
SIZES = (1, 8, 12, 16, 20, 24, 28, 32)

def log(**kv):
    print(json.dumps(kv), flush=True)

# ---- 1. the tracker's real model inputs and how many real images each call has, both cameras ----
args = run_game.build_parser().parse_args([
    "--left-video", "/root/videos/cam0.mp4", "--right-video", "/root/videos/cam1.mp4",
    "--calibration-points", "output/qf_era_calibration/calibration_qf_era_camera_model.yaml",
    "--field-spec", "product_pipeline/calibration/field_37_25x27_75.yaml",
    "--camera-intrinsics", "output/qf_era_calibration/camera_intrinsics_qf_era.json",
    "--undistort-mode", "fisheye", "--fisheye-balance", "0.0", "--output-dir", "/tmp/unused",
])
field_spec = load_field_spec(args.field_spec)
calibration = solve_field_calibration(args.calibration_points, args.field_spec)
_, transforms = run_game.image_point_transforms_for(args)
profile = resolve_compute_profile("gpu")
detector = bt.make_ball_detector("rfdetr-base", weights, profile)

captured = {32: [], 1: []}
real_counts = {}
original = RFDETRRoiBallDetector._gpu_predict

def capture(self, model, images, threshold):
    n = len(images)
    real = len({id(image) for image in images})  # a padded batch repeats its last image
    real_counts[CAMERA][f"{n}:{real}"] += 1
    if len(captured[n]) < (6 if n == 32 else 64):
        size = (model.model.resolution, model.model.resolution)
        batch = torch.stack([F.resize(img.sub(self._mean).div_(self._std), size) for img in images])
        captured[n].append((batch.clone(), [tuple(img.shape[1:]) for img in images], real))
    return original(self, model, images, threshold)

RFDETRRoiBallDetector._gpu_predict = capture
for CAMERA, video in (("left", "cam0"), ("right", "cam1")):
    real_counts[CAMERA] = Counter()
    bt.run_ball_tracking_single_camera(
        video_path=Path(f"/root/videos/{video}.mp4"), camera_id=CAMERA, weights_path=weights, model_name="rfdetr-base",
        homography_img_to_field=np.asarray(calibration[f"{CAMERA}_camera"]["homography_img_to_field"], dtype=np.float64),
        field_spec=field_spec, config=bt.load_ball_track_config(bt.default_product_ball_track_config_path()),
        image_point_transform=transforms.get(f"{CAMERA}_camera"), compute_profile=profile, detector=detector,
        start_frame=start, end_frame=start + frames,
    )
RFDETRRoiBallDetector._gpu_predict = original
report["real_images_per_call"] = {cam: dict(sorted(c.items(), key=lambda kv: tuple(map(int, kv[0].split(":"))))) for cam, c in real_counts.items()}
singles = captured[1]
numbers = [(x, s, real) for x, s, real in captured[32]] + [
    (torch.cat([x for x, _, _ in singles[i : i + 32]]), sum((s for _, s, _ in singles[i : i + 32]), []), 32)
    for i in range(0, len(singles) - 31, 32)
]
resolution = detector._model.model.resolution
postprocess = detector._model.model.postprocess
tile_batch = captured[32][0][0]
log(real_images_per_call=report["real_images_per_call"], resolution=resolution)

def ms_per_call(fn, x, n=30):
    with torch.no_grad():
        for _ in range(5):
            fn(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn(x)
        torch.cuda.synchronize()
    return round(1000 * (time.perf_counter() - t0) / n, 2)

def plain(out):
    return out[0].float().cpu(), out[1].float().cpu()

def batch_of(n):
    return tile_batch[:n].contiguous() if n <= 32 else None

# ---- 2. TorchScript traces, half precision (production: 1 and 32), and other fixed sizes ----
traces = {1: detector._model.model.inference_model, 32: detector._batch_model.model.inference_model}
from rfdetr import RFDETRBase

for n in (8, 16, 24):
    extra = RFDETRBase(num_classes=1, pretrain_weights=str(weights))
    extra.optimize_for_inference(compile=True, batch_size=n, dtype=torch.float16)
    traces[n] = extra.model.inference_model
report["trace_fp16_ms_per_call"] = {f"batch{n}": ms_per_call(lambda x: traces[n](x.half()), batch_of(n)) for n in sorted(traces)}
with torch.no_grad():
    trace_out = [plain(traces[32](x.half())) for x, _, _ in numbers]
log(trace_fp16_ms_per_call=report["trace_fp16_ms_per_call"])
del detector, traces, extra
torch.cuda.empty_cache()

# ---- 3. full-precision reference and the ONNX exports (fixed batch, and a free batch dimension) ----
net = deepcopy(RFDETRBase(num_classes=1, pretrain_weights=str(weights)).model.model).eval()
net.export()
net = net.to("cuda")
with torch.no_grad():
    ref_out = [plain(net(x)) for x, _, _ in numbers]
net = net.cpu()
torch.cuda.empty_cache()

def export(name, n, dynamic):
    path = out_dir / f"{name}.onnx"
    torch.onnx.export(
        net, torch.randn(n, 3, resolution, resolution), str(path),
        input_names=["input"], output_names=["dets", "labels"], export_params=True,
        keep_initializers_as_inputs=False, do_constant_folding=True, opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "dets": {0: "batch"}, "labels": {0: "batch"}} if dynamic else None,
        dynamo=False,
    )
    return path

onnx = {"b1": export("rfdetr_b1", 1, False), "b32": export("rfdetr_b32", 32, False), "dyn": export("rfdetr_dynamic", 2, True)}

# ---- 4. TensorRT engines, half precision ----
LOGGER = trt.Logger(trt.Logger.WARNING)

def build(onnx_path, dynamic):
    builder = trt.Builder(LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if dynamic:
        shape = (3, resolution, resolution)
        opt = builder.create_optimization_profile()
        opt.set_shape("input", (1, *shape), (32, *shape), (32, *shape))
        config.add_optimization_profile(opt)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT could not build {onnx_path}")
    return bytes(plan)

TORCH_DTYPES = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64}

class Engine:
    # A TensorRT engine called like the trace: a CUDA batch in, (boxes, logits) out, on torch's stream.
    def __init__(self, plan):
        self.engine = trt.Runtime(LOGGER).deserialize_cuda_engine(plan)
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]

    def __call__(self, batch):
        batch = batch.contiguous()
        if not self.context.set_input_shape(self.input, tuple(batch.shape)):
            raise RuntimeError(f"engine refused input shape {tuple(batch.shape)}")
        self.context.set_tensor_address(self.input, batch.data_ptr())
        out = {}
        for name in self.outputs:
            out[name] = torch.empty(tuple(self.context.get_tensor_shape(name)), dtype=TORCH_DTYPES[self.engine.get_tensor_dtype(name)], device="cuda")
            self.context.set_tensor_address(name, out[name].data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("engine run failed")
        return out["dets"], out["labels"]

engines, build_s = {}, {}
for key, dynamic in (("b1", False), ("b32", False), ("dyn", True)):
    t0 = time.perf_counter()
    try:
        plan = build(onnx[key], dynamic)
    except Exception as exc:
        report[f"build_failed_{key}"] = str(exc)[:2000]
        log(build_failed=key, error=str(exc)[:500])
        continue
    build_s[key] = round(time.perf_counter() - t0, 1)
    (out_dir / f"rfdetr_{key}_fp16.engine").write_bytes(plan)
    engines[key] = Engine(plan)
report["tensorrt_build_s"] = build_s
timing = {}
if "b1" in engines:
    timing["static_b1"] = {"batch1": ms_per_call(engines["b1"], batch_of(1))}
if "b32" in engines:
    timing["static_b32"] = {"batch32": ms_per_call(engines["b32"], batch_of(32))}
if "dyn" in engines:
    try:
        timing["dynamic"] = {f"batch{n}": ms_per_call(engines["dyn"], batch_of(n)) for n in SIZES}
    except Exception as exc:
        report["dynamic_failed"] = str(exc)[:2000]
        log(dynamic_failed=str(exc)[:500])
        del engines["dyn"]
report["tensorrt_fp16_ms_per_call"] = timing
log(tensorrt_build_s=build_s, tensorrt_fp16_ms_per_call=timing)

# ---- 5. how far apart the numbers are ----
def detections(out, sizes):
    boxes, logits = out
    results = postprocess({"pred_logits": logits, "pred_boxes": boxes}, target_sizes=torch.tensor(sizes))
    return [(r["scores"].numpy(), r["boxes"].numpy()) for r in results]

def iou(a, b):
    x1, y1 = np.maximum(a[0], b[0]), np.maximum(a[1], b[1])
    x2, y2 = np.minimum(a[2], b[2]), np.minimum(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def compare(name, cand_out, base_out):
    # Scores of every query (sigmoid) of the real images, and the detections kept at each tracker threshold.
    row = {"pair": name, "images": 0, "max_abs_score_diff": 0.0}
    diffs = []
    kept = {k: {"both": 0, "only_first": 0, "only_second": 0, "max_score_diff": 0.0, "max_box_shift_px": 0.0} for k in THRESHOLDS}
    for (c_boxes, c_logits), (b_boxes, b_logits), (_, sizes, real) in zip(cand_out, base_out, numbers):
        c_boxes, c_logits, b_boxes, b_logits, sizes = c_boxes[:real], c_logits[:real], b_boxes[:real], b_logits[:real], sizes[:real]
        c_sig, b_sig = c_logits.sigmoid(), b_logits.sigmoid()
        row["max_abs_score_diff"] = max(row["max_abs_score_diff"], float((c_sig - b_sig).abs().max()))
        mask = torch.maximum(c_sig, b_sig) > 0.05
        if mask.any():
            diffs.append((c_sig - b_sig).abs()[mask])
        for (cs, cb), (bs, bb) in zip(detections((c_boxes, c_logits), sizes), detections((b_boxes, b_logits), sizes)):
            row["images"] += 1
            for key, t in THRESHOLDS.items():
                ci, bi = np.nonzero(cs > t)[0], np.nonzero(bs > t)[0]
                used = set()
                for i in ci:
                    match = max(((iou(cb[i], bb[j]), j) for j in bi if j not in used), default=(0.0, None))
                    if match[0] >= 0.5:
                        used.add(match[1])
                        kept[key]["both"] += 1
                        kept[key]["max_score_diff"] = max(kept[key]["max_score_diff"], float(abs(cs[i] - bs[match[1]])))
                        kept[key]["max_box_shift_px"] = max(kept[key]["max_box_shift_px"], float(np.abs(cb[i] - bb[match[1]]).max()))
                    else:
                        kept[key]["only_first"] += 1
                kept[key]["only_second"] += len(bi) - len(used)
    row["mean_abs_score_diff_where_score_over_0.05"] = float(torch.cat(diffs).mean()) if diffs else 0.0
    row["kept_at_threshold"] = kept
    return row

rows = [compare("trace_fp16 vs fp32", trace_out, ref_out)]
with torch.no_grad():
    if "b32" in engines:
        static_out = [plain(engines["b32"](x)) for x, _, _ in numbers]
        rows.append(compare("tensorrt_static32_fp16 vs fp32", static_out, ref_out))
    if "dyn" in engines:
        # the real images only, no padding
        dyn_out = []
        for x, _, real in numbers:
            boxes, logits = plain(engines["dyn"](x[:real]))
            pad = x.shape[0] - real
            dyn_out.append((torch.cat([boxes, boxes[-1:].repeat(pad, 1, 1)]), torch.cat([logits, logits[-1:].repeat(pad, 1, 1)])))
        rows.append(compare("tensorrt_dynamic_fp16 vs fp32", dyn_out, ref_out))
        rows.append(compare("tensorrt_dynamic_fp16 vs trace_fp16", dyn_out, trace_out))
report["numbers"] = rows
for row in rows:
    log(**row)

# ---- 6. model time per frame on these 2 x 300 frames, for each way of running the model ----
def per_frame(call_ms):
    total = 0.0
    for counts in real_counts.values():
        for key, k in counts.items():
            n, real = map(int, key.split(":"))
            total += k * call_ms(n, real)
    return round(total / (2 * frames), 1)

trace_ms = {int(k[5:]): v for k, v in report["trace_fp16_ms_per_call"].items()}
designs = {
    "traces 1 + 32 (production)": lambda n, r: trace_ms[n],
    "traces 1, 8, 16, 24, 32": lambda n, r: trace_ms[1] if n == 1 else trace_ms[min(s for s in (8, 16, 24, 32) if s >= r)],
}
if "static_b1" in timing and "static_b32" in timing:
    designs["tensorrt static 1 + 32"] = lambda n, r: timing["static_b1"]["batch1"] if n == 1 else timing["static_b32"]["batch32"]
if "static_b1" in timing and "dynamic" in timing:
    dyn = {int(k[5:]): v for k, v in timing["dynamic"].items()}
    xs = sorted(dyn)
    designs["tensorrt static 1 + free batch (no padding)"] = lambda n, r: timing["static_b1"]["batch1"] if n == 1 else float(np.interp(r, xs, [dyn[x] for x in xs]))
report["model_ms_per_camera_frame"] = {name: per_frame(f) for name, f in designs.items()}
log(model_ms_per_camera_frame=report["model_ms_per_camera_frame"])
(out_dir / "report.json").write_text(json.dumps(report, indent=1))
'''


@app.function(**GPU)
def bench(tag: str, code: str, start: int, frames: int) -> dict:
    os.makedirs(WORK, exist_ok=True)
    with tarfile.open(f"/bench/{code}") as archive:
        archive.extractall(WORK)
    for sub in ("models", "output"):
        shutil.copytree(f"/bench/payload/{sub}", f"{WORK}/{sub}", dirs_exist_ok=True)
    os.makedirs("/root/videos", exist_ok=True)
    for camera in ("cam0", "cam1"):
        shutil.copy(f"/bench/qf1_videos/{camera}_2025-07-05_16-52-17.mp4", f"/root/videos/{camera}.mp4")
    with open(f"{WORK}/trt_bench.py", "w") as f:
        f.write(BENCH)
    out = f"/root/out/{tag}"
    started = time.time()
    proc = subprocess.run(
        ["python", "-u", "trt_bench.py", out, str(start), str(frames)],
        cwd=WORK, env=dict(os.environ, PYTHONPATH="product_pipeline/src"), capture_output=True, text=True,
    )
    if os.path.isdir(out):
        shutil.copytree(out, f"/bench/ball_tensorrt/{tag}", dirs_exist_ok=True)
    volume.commit()
    log = proc.stdout + proc.stderr
    return {"exit": proc.returncode, "wall_s": round(time.time() - started, 1), "log": [line for line in log.splitlines() if line.startswith("{")], "log_tail": log[-4000:]}


@app.local_entrypoint()
def main(tag: str = "qf1_9000", code: str = "code_gpu.tar.gz", start: int = 9000, frames: int = 300):
    print(json.dumps(bench.remote(tag, code, start, frames), indent=1), flush=True)
