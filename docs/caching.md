# Asset versioning and caching

A score only means something if it is known which model and which images produced it. A cache makes that harder: it returns files that were saved by an earlier run. Every restored file is therefore verified before it is used.

## Asset versions

[`assets/assets_manifest.json`](../assets/assets_manifest.json) is committed and records what the assets must be:

| Asset | Identified by |
|---|---|
| Model weights | SHA-256 of the file |
| Smoke, golden and COCO128 datasets | Fingerprint: one SHA-256 over the path and checksum of every image and label |

The fingerprint is the same on every machine. It does not depend on the folder, file dates or the order in which files are listed, and it ignores other files such as the label cache of Ultralytics. Changing, adding, removing or renaming an image or label changes it.

Reports and baselines contain the checksum of the model and the fingerprint of the dataset. If a report and its baseline have different dataset fingerprints, the gate refuses to compare them.

After an intended change, run `python -m scripts.update_assets_manifest` and review the difference in Git.

## Where assets are verified

| Step | Wrong or missing file |
|---|---|
| `scripts.prepare_model` | Missing: downloaded, verified, then put in place. Wrong: stops, or replaces it with `--replace-invalid` |
| `scripts.prepare_golden` | Copied again from COCO128, then verified |
| `run_tests.sh` | Stops with exit code 1 before any test |
| Loading the project model | Raises an error before the file is opened as a model |
| `scripts.evaluate_model` | Stops before the model is loaded if the dataset is wrong |

Both `prepare` commands can be repeated: with valid files they change nothing and download nothing.

A model passed with `--model` is not compared with the manifest, because evaluating a candidate is the purpose of that option. Its checksum is still in the report.

## CI cache

The model and golden images are cached. The hash of `assets_manifest.json` is the cache key, so the entry is reused until a checksum changes. Docker layers are not cached in CI, [because that was slower](#on-github).

```mermaid
flowchart LR
    R[Restore cache] --> V{Checksums<br/>match?}
    V -->|yes: hit| S[Smoke suite]
    V -->|missing: miss| D[Download<br/>and verify]
    V -->|no: mismatch| D
    D --> S
```

- Assets are saved only after they were verified, so a broken download is never cached.
- Runs on `main` fill the cache. GitHub lets a pull request read the cache of `main`, but not those of other pull requests.
- GitHub does not overwrite a cache entry. If one is damaged, each run repairs its own copy and still passes; delete the entry under **Actions → Caches** to fix it for good.

## Results

### Hit, miss and mismatch

Simulated on 31 December 2026 with the commands of the workflow, in Docker on an Apple M4 Pro:

| Case | What happened | Time |
|---|---|---|
| Miss: no files | Model and COCO128 downloaded and verified | 6.5 s |
| Hit: valid files | Verified; nothing downloaded or changed | 2.1 s |
| Mismatch: model and one image damaged | Detected, downloaded again, smoke suite passed | 4.8 s |
| Mismatch, smoke suite started without the repair | Stopped with exit code 1 before any test | 0.3 s |

| Image build | Time |
|---|---|
| Cold, without layer cache | 74 s |
| Only code changed | 1.6 s |

These are single runs, and download times depend on the network.

### On GitHub

Measured on 31 December 2026, one run each:

| | [No cache](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52922550132) | [Cold: caches empty](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52924029484) | [Warm: caches used](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52925045455) |
|---|---|---|---|
| Set up Buildx | not used | 14 s | 9 s |
| Build the image | 52 s | 171 s | 73 s |
| Restore, fetch and verify assets | 6 s | 5 s | 13 s |
| Smoke suite | 12 s | 14 s | 10 s |
| **Whole job** | **1 min 16 s** | **3 min 40 s** | **1 min 59 s** |

With the layer cache removed and the asset cache kept, [the next run](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52925627422) took 1 min 11 s: 49 s for the image, 5 s for the assets and 11 s for the smoke suite. In that run the restored model was damaged on purpose. It was replaced, and the smoke suite passed.

![CI log: the checksum does not match, then the model is replaced](images/cache-mismatch.png)



All of these runs are within the 4-minute target, but caching did not make the job clearly faster:

- **Docker layers:** even a warm cache was slower than building from scratch, so this cache was removed. In Docker on one machine the layers are already on disk, which is why the local rebuild above takes 1.6 s.
- **Model and images:** the difference is a few seconds either way. This cache stays because a hit needs no download from Ultralytics, so an outage there does not block pull requests.

### Repeat the demo on GitHub

Under **Actions → PR quality gate → Run workflow**, run the same branch three times. The run page shows whether the assets came from the cache.

1. First run: miss.
2. Second run: hit.
3. Third run with `corrupt_cache` ticked: the restored model is damaged on purpose, and the log must show `checksum does not match` followed by `Model replaced`.
