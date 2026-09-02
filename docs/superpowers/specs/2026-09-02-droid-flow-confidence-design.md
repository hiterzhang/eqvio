# DROID Flow + Confidence Frontend Design

## Goal

Run a full-precision experiment in which GIFT remains responsible for corner detection, feature IDs, and replenishment, while the original DROID-SLAM learned optical-flow module supplies frame-to-frame correspondences and confidence to EqVIO. Existing GIFT, LET-NET, and RLOF configurations and result directories remain unchanged.

## Context and constraints

- EqVIO currently consumes a `VisionMeasurement` containing a timestamp, camera pointer, and `map<int, Eigen::Vector2d>` of feature coordinates.
- GIFT already owns Harris/FAST detection, pyramidal LK tracking, track IDs/lifetimes, spacing, RANSAC, and replenishment. Its public API exposes the current feature list but does not expose a detector-only mode.
- The original DROID model is PyTorch/CUDA. The checked-out upstream source is `/home/zzh/Droid/DROID-SLAM`; the available checkpoint is `/home/zzh/GS/VIGS/pretrained_models/droid.pth` and is documented there as a DROID-SLAM checkpoint.
- The machine has an RTX 4060 Laptop GPU with 8 GB VRAM. The upstream DROID implementation normally expects a larger GPU for full SLAM, so this experiment must measure memory/runtime and may need a reduced inference resolution or iteration count while preserving the original network weights.
- UZH-FPV images use a camera model/distortion setup different from the TartanAir training distribution. The adapter must preserve the original image normalization and explicitly record resizing, grayscale conversion, camera calibration handling, and all thresholds.

## Selected architecture

Use an out-of-process Python DROID adapter for the first precision experiment:

```text
cv::Mat frame_t
    │
    ├── GIFT PointFeatureTracker
    │     └── IDs, detections, LK tracks, replenishment
    │
    └── DROIDFlowClient (persistent Python helper)
          ├── original DroidNet feature/context encoders
          ├── correlation volume for frame t-1 → t
          ├── recurrent update iterations
          ├── dense flow + confidence at 1/8 resolution
          └── bilinear sample at GIFT feature locations
                    │
                    ├── confidence gate
                    ├── forward/backward or residual consistency gate
                    ├── image-bound and finite-value checks
                    └── GIFT fallback for rejected/new tracks
                              │
                         VisionMeasurement
                              │
                           EqVIO filter
```

The DROID backend, bundle adjustment, loop closure, depth video, and pose graph are not imported. EqVIO remains the only state estimator. DROID output is keyed by the existing GIFT feature ID; newly replenished GIFT features are passed through at their detected location until a subsequent DROID pair is available.

### DROID inference contract

The helper receives one current image and the previous GIFT feature coordinates/IDs. It returns one record per requested ID:

```json
{
  "id": 123,
  "x": 418.25,
  "y": 207.50,
  "confidence": 0.81,
  "valid": true,
  "flow_x": 3.25,
  "flow_y": -1.50,
  "residual": 0.22
}
```

The first frame has no previous image and is passed through from GIFT. The helper uses the original DROID learned weights and normalization, converts input to grayscale as required by the experiment protocol, resizes only inside the helper, and maps sampled coordinates back to the original image resolution. The exact model input resolution and iteration count are configuration values and are written into the run manifest.

### Filtering and confidence use

For each mature GIFT track, accept the DROID result only if:

1. output is finite and inside the original image bounds;
2. confidence is at least the configured threshold (initial value 0.30, matching the paper protocol);
3. the sampled flow/residual passes the configured consistency gate;
4. the result does not move farther than the configured maximum displacement from the GIFT prediction when predictions are available.

Rejected DROID tracks fall back to the corresponding GIFT/LK position for the first experiment, so this stage measures DROID correspondence quality without allowing a single network failure to destroy GIFT track management. Confidence is initially logged but is not injected into EqVIO covariance until a separate controlled ablation; this avoids mixing a learned confidence trained with DROID data association with GIFT/LK measurements.

## Alternatives considered

1. **In-process libtorch C++ integration.** Lowest per-frame IPC cost, but requires a libtorch toolchain and linking changes that are not present in EqVIO. It is deferred until the Python experiment demonstrates a gain.
2. **Full DROID-SLAM replacement.** Rejected for this task because it duplicates EqVIO's estimator, requires depth/pose-graph state, and would not isolate whether learned correspondence improves EqVIO.
3. **LET-NET candidate scoring plus DROID tracking.** Not selected for the first experiment; LET-NET is the component being replaced and must remain available as a separate control.

## Experiment protocol

- Add a new frontend type, `gift_droid_flow`, behind a dedicated CMake option and configuration namespace.
- Keep `frontend.type: gift` as the exact control configuration.
- Run smoke tests first on `indoor_forward_7` and `indoor_forward_9`, which previously exposed frontend degradation.
- Then run the complete UZH indoor-forward set and the requested outdoor sequences using identical calibration, camera lag, filter settings, and output naming conventions.
- Record per-frame runtime, GPU memory, number of GIFT tracks, DROID valid/rejected/fallback counts, confidence quantiles, and EqVIO robust-vision statistics.
- Compare position, attitude, and velocity RMSE against the same-build GIFT control. Promote the frontend only if it improves or matches all three metrics on the smoke gates without unacceptable runtime or memory regression.

## Versioning and safety

- All code/configuration/report changes live on `feature/droid-flow-confidence` in the isolated worktree.
- New files use `droid` in their names and live under `include/eqvio/frontend`, `src/frontend`, `configs/droid_experiments`, and `scripts/droid_flow`.
- Existing LET-NET/RLOF files and prior result directories are not edited or deleted.
- The external DROID checkout and checkpoint remain outside the EqVIO Git history; the run manifest records their absolute paths and SHA-256 hashes.
