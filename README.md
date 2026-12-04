# Dynamic Parameter Skeleton Network (DPSN)

**A scientific observatory for neural-network learning dynamics.** Record actual model parameters, gradients, optimizer updates and activations; inspect how the network changes during training rather than treating the final checkpoint as the whole story.

## Status

Early v0.1 prototype. P0: a CPU-trained XOR MLP (2 → 8 → 8 → 2; 114 parameters including biases). P1: small Transformer for modular addition/grokking; P2: DQN in non-stationary GridWorld. P1/P2 are planned, not yet implemented.

## Quick start

Python 3.10+ and a compatible PyTorch installation are required. Run from the repository root:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[test,video]"
python -m dpsn --steps 2000 --every 10 --out runs/xor.jsonl
python -m http.server 8000 --bind 127.0.0.1
```

Open http://127.0.0.1:8000/viewer/ in your browser, then click **Connect / follow** or upload the recorded JSONL file. Drag to rotate the 3D skeleton; switch the edge signal; click nodes/edges to inspect values; scrub the time axis and play/pause. No cloud API, JS dependency or GPU is required.

For a slow live run, start the local server in one terminal and run this in another:

```bash
python -m dpsn --steps 2000 --every 10 --delay 0.1 --out runs/live.jsonl
```

Set the viewer URL to `../runs/live.jsonl` and connect. Each sample is flushed to disk, and the viewer polls approximately once per second. This is near-real-time for small files, not per-step streaming. Use a new filename or explicitly pass `--overwrite` for repeated runs.

## Export a video

Install the system FFmpeg executable and ensure it is on PATH. The optional Python video dependencies are included above.

```bash
python -m dpsn.video runs/xor.jsonl runs/xor.mp4 --mode delta --fps 24
```

The video is a fixed orthographic projection of the 3D coordinates and a synchronized probe-accuracy trace. It shows actual recorded frames without interpolating tensor measurements.

## Observation contract

| Channel | Measurement |
| --- | --- |
| Weight | Signed scalar parameter after optimizer.step() |
| Gradient | Signed gradient from the immediately preceding backward() |
| Delta | Observed parameter change across one optimizer step, not across the sampling interval |
| Activation | Mean absolute activation on a fixed 256-example evaluation grid, after the update |
| Bias | Explicit constant-one source node, one edge per bias parameter |
| Metrics | Training batch loss before update; probe loss and accuracy after update |

The graph has 23 nodes (20 computational units and 3 bias nodes) and 114 edges. Stable IDs preserve tensor index identity across steps. Coordinates, color scales and node-size scales are fixed, with clipping indicated. Initialization has no gradient or delta. Frame timing is recorded in seconds; playback speed is configurable and does not claim to reproduce actual wall time.

## Test

```bash
python -m pytest -q
```

See [recording schema](docs/schema.md) and [roadmap](docs/roadmap.md). Current scope is dense sequential models with pointwise activations and a classification probe. Parameter magnitude or visual correlation does not establish causality. Offline replay and whole-file polling are intentionally simple; large models will require multiscale aggregation and incremental storage.

## Contributing

Open an issue with a reproducible hypothesis, experiment configuration, seed, and expected vs. observed result. Do not include private datasets or model credentials in recordings. Generated runs are ignored by Git.
