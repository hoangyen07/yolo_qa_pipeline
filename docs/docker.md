# Docker

The image gives every machine the same Python, libraries and test command. It holds the code and the CPU build of PyTorch. Build and run commands are in the [README](../README.md#docker).

| Not in the image | How it gets there |
|---|---|
| Model weights | Mounted read-only, checksum verified before each run |
| Golden images, COCO128 | Mounted read-only; labels and checksums are in the image |
| Reports | Written to a mounted folder, so they outlive the container |

If the model or golden images are missing, the run stops with exit code 1. Otherwise the tests that need them could be skipped and look like a pass.

## Local and Docker results

Measured on 31 December 2026 on an Apple M4 Pro: macOS directly, and Docker Desktop with Linux on ARM.

| | Local | Docker |
|---|---|---|
| Full suite | 395 passed | 395 passed |
| Tests with a different outcome | | 0 |
| Functional tests | 12 passed | 12 passed |
| Golden mAP50-95 | 0.513755 | 0.513755 |
| COCO128 mAP50-95 | 0.487853 | 0.487853 |
| Smoke suite, including container start | 6 s | 10 s |
| p95 latency, stress test | 24 ms | 83 ms |
| FPS, stress test | 45.9 | 14.4 |

Accuracy is the same, so baselines created locally are valid in Docker. Speed is not.

## Why inference is slower in Docker

PyTorch uses a different math library on each platform. On this Linux ARM virtual machine the default one, oneDNN, was the slow part: turning it off reduced the median latency from about 50 ms to 22 ms, the same as on macOS.

It stays on, because this may not hold on x86 machines such as most CI runners. Results in Docker also varied a lot between runs, with p95 from 60 to 151 ms.

Docker therefore has its own limits in `configs/performance_thresholds_docker.json`, chosen with the `PERFORMANCE_CONFIG` environment variable. They are wide (p95 ≤ 300 ms, FPS ≥ 5) and catch only severe slowdowns. A CI runner should get its own file after measuring there.

## x86

The image also builds for x86, and the smoke suite passes there under emulation. mAP50 on the smoke set differs from ARM by 0.0002 and mAP50-95 by 0.002, well within the allowed drop of 0.02. Speed was not measured, because emulation distorts it.
