# Final engineering report

**CPU research workflow verified. Docker CPU and [local Kubernetes](../kubernetes/README.md) verified. NVIDIA validation remains blocked.** No remote deployment, patient data or clinical claims.

## Evidence

[Launch and measured comparison](../README.md) · [Audit and methodology](ARCHITECTURE.md) · [Development and cleanup](LOG.md) · [Overview](overview.png) · [Analysis](analysis.png) · [Benchmarks](benchmarks.png)

The initial batch-1,024 CPU run measured 2.07× lower median inference time for plain ONNX relative to PyTorch when expressed as a speedup (0.072208 / 0.0348545). Mean pipeline throughput increased 1.66×. FP32 maximum prediction difference was 1.79e−7. INT8 increased MAE by 0.000106 and reached 0.01878 maximum difference. Keep FP32 ONNX as the starting configuration for this host. [Browser repeat](../experiments/4aae889bcc304087b39c4337dcacb7a9.json) and other runs are preserved, including slower outcomes.

[PNG benchmark](images.json), 192 × 128 synthetic image, three warm-ups and 30 timed repetitions including model load. Mean throughput was 382.7 images/s PyTorch, 51.3 XGBoost, 491.8 ONNX, 491.3 fused and 407.2 INT8. These are local in-memory measurements. No network service capacity was measured.

## Acceptance

| # | Status | Evidence or blocker |
|---|---|---|
| 1 | Passed locally | Uvicorn startup, health and readiness |
| 2 | Passed | Browser performed live inference, conversion and benchmarking |
| 3 | Passed | Trained PyTorch checkpoint and XGBoost UBJ |
| 4 | Passed | CSV, PNG, TIFF, synthetic scene and upstream simulation adapter |
| 5 | Passed on synthetic data | 4,096 held-out labels, MLP MAE .040384 |
| 6 | Passed on CPU | ONNX, extended graph and calibrated INT8 |
| 7 | Passed on CPU | Validation and full test comparisons |
| 8 | Blocked | Apple M4 and CI hosts without NVIDIA CUDA. A [Kaggle notebook](BIL-005.md#nvidia) ran the same models on Tesla T4 GPUs, but not this code. GPU tests skipped, GPU failures only simulated |
| 9 | Passed on CPU | Raw timing rows, profile and image run |
| 10 | Passed | Live model, history, status and experiment exports |
| 11 | Partial | The original eight automated tests passed and one hardware test skipped. Prediction regression tests were added later, and GPU engines are now skipped individually. Chrome workflow passed. CPU container tests and Kubernetes smoke tests passed. GPU unverified |
| 12 | Verified on CPU | Local retraining and launch verified. Both Compose configs parsed. Docker API returned HTTP 500 on build. Clean Linux reproduction and GPU image remain unverified |
| 13 | Passed | Upstream repositories accessed read-only |
| 14 | Passed | Limitations documented in architecture and README |
| 15 | Passed | Synthetic provenance labeled, real CPU timings separated from modeled data |
| 16 | Passed | Resource inventory and cleanup in LOG.md |

## Module map

- spectral.py, import_spectra.py and optimize_pre.py contain simulation, adaptation, training and preprocessing.
- engines.py handles artifact checks, conversion, backend dispatch, quality gates and benchmark timing.
- server.py provides FastAPI, serialized jobs, file checks, recovery and exports.
- registry.py stores model versions, validations, datasets and releases. provenance.py identifies code, processing and environment, checks records and builds exports. reproduce.py runs inside an export. manage.py is the command line.
- datasets.py imports and splits research data. research.py holds the study protocol, evaluation and the training-range detector. upstream.sh repeats the recorded study.
- acceleration.py measures engines in isolated processes and decides which accelerated ones are validated. request_profile.py times the stages of an image request.
- measure.py and image_bench.py reproduce CPU measurements.
- frontend/ contains React TypeScript, built JavaScript, CSS, local React runtime and license.
- models/ contains five shipped artifacts. models/registry holds local versions and history, outside Git. experiments/ holds immutable-by-convention JSON records. docs/ contains reports, profiler output, timing arrays and browser captures.
- tests/, Dockerfile, Compose files and the repository-level .github/workflows/inference-lab.yml cover verification and deployment configuration.

## Portfolio wording

Built a local spectral inference lab with PyTorch, XGBoost, FastAPI, React and ONNX Runtime. Measured roughly 2× median inference speedup with FP32 ONNX versus eager PyTorch in an Apple M4 CPU run at batch 1,024. Evaluated calibrated INT8 quality and latency on synthetic data. Implemented GPU provider selection pending NVIDIA hardware validation.
