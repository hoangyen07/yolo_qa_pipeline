# Performance

Latency, FPS, CPU and memory of single-image inference on the CPU. The time covers reading the image, preprocessing, inference and postprocessing.

```bash
python -m scripts.benchmark_model            # 100 calls
python -m scripts.benchmark_model --stress   # 60 seconds
python -m scripts.performance_experiment     # compare configurations
pytest -m perf
pytest -m stress
```

The scripts write JSON reports, including the environment, to `artifacts/performance/`.

## Environment

Unless stated otherwise, the results below were measured on 31 December 2026 on this machine. They say nothing about other machines.

| | |
|---|---|
| CPU | Apple M4 Pro, 12 cores |
| RAM | 24 GB |
| OS | macOS 26.6.2 |
| Software | Python 3.13.14, PyTorch 2.16.0, Ultralytics 8.4.254 |
| PyTorch threads | 8, chosen by Ultralytics |
| Input | `yolo26n`, `bus.jpg`, `imgsz` 640 |

## Stress test

60 seconds of constant load after 10 warm-up calls:

| Result | Value | Limit |
|---|---|---|
| Calls | 2753 | |
| Latency p50 / p95 / p99 | 21.2 / 24.2 / 25.7 ms | p95 ≤ 50 ms |
| FPS | 45.9 | ≥ 20 (100-call benchmark only) |
| p50 drift, last quarter against first | −3.1% | ≤ 25% |
| CPU, mean | 260% (2.6 cores) | reported only |
| RAM, peak | 355 MB | ≤ 1024 MB |
| RAM growth | −1.9 MB | ≤ 50 MB |

One minute can show a fast leak, but not a slow one. A 10–15 minute run is planned.

## GitHub runner

From the [first nightly run](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52930465157) on 31 December 2026, in Docker on an AMD EPYC 7763 with 3 PyTorch threads:

| Result | 100 calls | 60 seconds | Limit |
|---|---|---|---|
| Latency p50 / p95 | 68.0 / 71.1 ms | 63.5 / 68.8 ms | p95 ≤ 300 ms |
| FPS | 14.7 | 15.7 | ≥ 5 (100-call benchmark only) |
| p50 drift, last quarter against first | −2.4% | −5.7% | ≤ 25% (stress test only) |
| RAM, peak | 422 MB | 424 MB | ≤ 1024 MB |
| RAM growth | −4.6 MB | 1.8 MB | ≤ 50 MB |

The limits are the ones for Docker. Inference could become almost three times slower before one of them fails. Limits for the runner need results from several nights, because GitHub may assign a different CPU each time.

## Experiment

One setting changes at a time. Each value is the median of three rounds of 100 calls, with the configurations taking turns.

| Configuration | p50 | p95 | FPS | CPU, mean |
|---|---|---|---|---|
| A: `imgsz` 640, 8 threads (default) | 20.9 ms | 23.3 ms | 46.9 | 263% |
| B: `imgsz` 320, 8 threads | 11.0 ms | 11.5 ms | 90.5 | 202% |
| C: `imgsz` 640, 1 thread | 32.2 ms | 34.9 ms | 30.7 | 101% |

- **B is about twice as fast but fails the accuracy gate.** On the golden set, mAP50-95 falls from 0.514 to 0.396. Speed alone would have made it look like an improvement.
- **C is 1.5 times slower but uses less than half the CPU.** Eight threads do not make inference eight times faster, so one thread per process may suit a server that handles many images at once. That was not measured here.

## How it is tested

- Warm-up calls are not measured. The first call after loading the model took about three times as long as later ones.
- Performance tests are skipped unless `-m nightly`, `-m perf` or `-m stress` asks for them, and they refuse to run in parallel.
- The gate itself is tested with an added delay and a deliberate memory leak.
- Limits are in `configs/performance_thresholds.json`. They leave about twice the measured latency as headroom, so they catch large slowdowns only. Docker has [its own limits](docker.md#why-inference-is-slower-in-docker), which the nightly run on GitHub uses for now.
