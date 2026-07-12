"""Benchmark YOLO inference backends on this machine.

Why: 5 concurrent PyTorch-CPU detectors starve each other (~6 Hz/camera on this Intel
i9), and detection rate is what tracking quality rides on. PyTorch cannot use this
machine's discrete AMD GPU (no CUDA; MPS is Apple-Silicon only), so the alternatives
are worth measuring rather than guessing at:

  torch      - baseline (what we run today)
  onnx       - ONNX Runtime, CPU
  openvino   - Intel's runtime, tuned for this i9
  coreml     - Apple's runtime; CAN target the Radeon Pro 5500M via Metal

Run in an isolated venv so a bad dependency can't break the live server.
"""
import time
import numpy as np

IMGSZ = 384
FRAME = (np.random.rand(360, 640, 3) * 255).astype(np.uint8)   # a 360p camera frame
RUNS = 25


def bench(name: str, model_path: str, **kw) -> None:
    from ultralytics import YOLO
    try:
        t0 = time.time()
        m = YOLO(model_path, task="detect")
        load = time.time() - t0
        m.predict(FRAME, imgsz=IMGSZ, verbose=False, **kw)          # warm up
        m.predict(FRAME, imgsz=IMGSZ, verbose=False, **kw)
        ts = []
        for _ in range(RUNS):
            t = time.time()
            m.predict(FRAME, imgsz=IMGSZ, verbose=False, **kw)
            ts.append((time.time() - t) * 1000)
        ts.sort()
        med = ts[len(ts) // 2]
        print(f"  {name:22} {med:6.1f} ms/frame   ({1000/med:5.1f} fps)   "
              f"load {load:.1f}s", flush=True)
    except Exception as e:
        print(f"  {name:22} FAILED: {type(e).__name__}: {str(e)[:70]}", flush=True)


if __name__ == "__main__":
    from ultralytics import YOLO

    print(f"Exporting yolov8n (imgsz={IMGSZ})…", flush=True)
    for fmt in ("onnx", "openvino", "coreml"):
        try:
            YOLO("yolov8n.pt").export(format=fmt, imgsz=IMGSZ, verbose=False)
            print(f"  exported {fmt}", flush=True)
        except Exception as e:
            print(f"  export {fmt} FAILED: {str(e)[:80]}", flush=True)

    print(f"\nBenchmark ({RUNS} runs, 640x360 frame, imgsz={IMGSZ}):", flush=True)
    bench("torch (current)", "yolov8n.pt")
    bench("onnxruntime CPU", "yolov8n.onnx")
    bench("openvino (Intel)", "yolov8n_openvino_model")
    bench("coreml (AMD GPU)", "yolov8n.mlpackage")
