# BioVision Inference Lab

A local research application for comparing pixel-wise three-band oxygenation regressors. All training and reported accuracy use synthetic spectra. No clinical validation. Do not use for diagnosis, treatment decisions, or processing patient data.

[Engineering report and acceptance checklist](docs/REPORT.md) · [Architecture and audit](docs/ARCHITECTURE.md) · [Development and cleanup](docs/LOG.md) · [Model registry design](docs/BIL-003.md) · [Research protocol and results](docs/BIL-004.md) · [Acceleration design and results](docs/BIL-005.md)

![Image analysis](docs/analysis.png)

A [portfolio demo](demo/README.md) runs the shipped models in the browser, on simulated spectra laid out on a photograph of real vessels.

## Deployment status

| Environment | Status | What was verified |
| --- | --- | --- |
| Local Kubernetes (kind) | CPU deployment verified | Browser workflow, five inference engines, report export and persistence after pod replacement |
| Google Cloud Run | Prepared locally, deployment deferred | Docker build, readiness, synthetic PyTorch inference and cross-origin rejection on the development Mac |
| GitHub Actions | CPU workflow configured | Each run builds the CPU image, runs the automated tests, smoke tests the live API with a five-engine synthetic benchmark, then promotes, rolls back, restarts and reproduces an export. See the [runs](https://github.com/paulopotapov/DeepVision/actions/workflows/inference-lab.yml) for current status |
| Apple M4 | Engines measured | MPS FP32, MPS FP16 and CoreML ran and matched CPU PyTorch. No useful speedup, see [results](docs/BIL-005.md#apple) |
| NVIDIA GPU | Unverified for this code | A separate Kaggle notebook ran the same models on Tesla T4 GPUs, see [what it shows](docs/BIL-005.md#nvidia) |

## Validation status

| Category | Scope |
| --- | --- |
| Validated on CPU, synthetic data only | Five engines (PyTorch, XGBoost, ONNX, ONNX fused, ONNX INT8), conversion and its quality gates, uploads, benchmark records, prediction checks and clipping. Model registry, promotion, rollback, traceability and export reproduction |
| Validated on simulated spectra only | Research datasets, MCX/PMCX import, leakage checks and the study protocol. The [recorded study](docs/BIL-004.md#results) used 6,750 upstream Monte Carlo samples for training sources and 2,350 more for external evaluation |
| Simulated failures | GPU out-of-memory and missing CUDA (`test_gpu_failure`), interrupted jobs, corrupted checkpoint, and stub engines that return invalid shapes, non-finite or out-of-range values. These verify error handling. They are not evidence of GPU execution |
| Skipped without hardware | `test_cuda` and `test_accelerated_engines` report each accelerated engine separately. A skip is not a pass |
| Unverified | NVIDIA execution, accuracy and performance of this code, the GPU container image, Cloud Run deployment, multi-user operation, accuracy on measured spectra, any clinical use |

## Prediction semantics

Benchmarking and inference share one `postprocess` step in `engines.py`.

| Output | Definition | Where it appears |
| --- | --- | --- |
| Raw | Engine output as returned, one finite value per spectrum, never clipped | `raw` in the inference response. `max_delta`, `raw_mae`, `raw_rmse`, `raw_min`, `raw_max` and `out_of_range` in benchmark records |
| Post-processed | Raw limited to [0, 1] | `map` and `mean` in the inference response, and the browser export. `mae`, `rmse` and `mae_change` in benchmark records |

Each engine output is checked against its own input batch before batches are joined. An output with the wrong shape or a non-finite value is rejected before clipping, so neither joining nor clipping can disguise it. `out_of_range` counts the values that clipping changed. The equivalence gate uses raw outputs. The `raw_ms` field holds timings, not predictions.

Records created before this change have no `raw_*` prediction fields, and their `mae` and `rmse` describe raw outputs. Their `post_ms` timed clipping alone, whereas it now also includes the validation, so post-processing and throughput figures are not directly comparable. The shipped models produce no out-of-range values on the fixed test set, so the MAE values below are unchanged.

## Model registry and provenance

![Model registry](docs/registry.png)

Every model version is stored under its SHA-256 in `models/registry`, next to an append-only SQLite history. On first start, the files in `models/` are imported as version 1 and become release 1. They are never modified afterwards.

- **Convert or train** creates a candidate and validates it. The active models do not change.
- **Promote** activates validated versions as a new release. ONNX, fused and INT8 must have been validated against the PyTorch version of that release, so a new PyTorch model is promoted together with its conversions.
- **Roll back** creates a new release with the models of an earlier one. Nothing is deleted.
- **Trace** (Reports page) shows the models, data, processing, code and environment of an experiment, and checks that the stored files are intact. Records made before the registry existed are shown as not fully traceable.
- **Reproducible export** downloads a zip with the record, exact models, exact spectra and source code. In an environment with the pinned requirements, `python code/reproduce.py` checks every file and recomputes the quality metrics. It does not repeat timing, training or conversion.

Every load verifies the SHA-256 and fails if the file was damaged. Inference responses also identify the model, processing and environment, and the uploaded input by hash. Uploaded spectra are not stored. The same operations are available on the command line.

```sh
./launch-local.sh manage.py list
./launch-local.sh manage.py convert --torch 2
./launch-local.sh manage.py promote torch=2 onnx=2 fused=2 int8=2
./launch-local.sh manage.py rollback 1
./launch-local.sh manage.py verify
./launch-local.sh manage.py export EXPERIMENT_ID export.zip
```

Limits: hashes reveal corruption and accidental edits, not deliberate tampering by someone who can write to the folder. There is no automatic backup, so copy `models/registry` and `experiments` together with the server stopped. The system libraries of the host are not recorded. `load_ms` and image analysis times now include the hash check, so they are not directly comparable with older records.

## Research

![Research page](docs/research.png)

The **Research** page trains the same models on different simulations and evaluates each one on data that it has never seen. It reports error, bias, residuals, interval coverage and sensitivity, each next to a constant that uses no spectra. The [protocol and results](docs/BIL-004.md) describe the design. Main result so far: models work on the simulator that they were trained on and fail on the others, so a low synthetic error says little about real tissue.

- **Datasets** are versioned by content. Importing requires a source, an authorization and a declaration that no patient data are included. The application stores these statements but cannot verify them.
- **Splits** keep all rows of one physical sample together. A study stops if an external set shares a sample or a spectrum with a training source.
- **Research models** are recorded in the registry as candidates of their study. No release can contain them, so they cannot be promoted.
- **Image analysis** also marks spectra that are unlike the training data of the active model. An unmarked spectrum can still be predicted wrongly.

Import MCX and PMCX folders from the command line. `pmcx-run` reads a folder with `manifest.csv` and one vector per sample. `mcx-grid` reads 6 × height × width detector grids with the parameters in the file name. `band-images` reads three grayscale TIFF files by prefix.

```sh
./launch-local.sh manage.py import my-run pmcx-run /path/to/run --kind simulated \
  --source "Where it comes from" --authorization "Why you may use it" --non-patient
./launch-local.sh manage.py study --train synthetic-study my-run
```

`upstream.sh` repeats the recorded study from local checkouts of the two upstream repositories. Their files have no license, so they are not included here. A study export contains its datasets, so check their authorization before you share it.

## Acceleration

![Acceleration page](docs/acceleration.png)

The **Acceleration** page measures every engine that the computer supports: latency, throughput, cold start, memory, precision and where the time goes. Each engine runs in three separate processes. The [design and results](docs/BIL-005.md) list the gates, which were fixed before measuring.

- **States.** NVIDIA and Apple engines start as *experimental*. One becomes *validated* on this computer when a measurement shows that it ran on its device and matched CPU PyTorch within its limit. Image analysis refuses experimental engines. A change of driver, package, model or engine code withdraws the state.
- **Speed claims.** An engine is called faster only if all of its processes beat all processes of the other. Accelerated engines are compared with the fastest CPU engine as well as with PyTorch.
- **Records** can be traced and exported like any other experiment. `reproduce.py` recomputes the quality metrics, not the timing.

```sh
./launch-local.sh manage.py accelerate
./launch-local.sh request_profile.py
```

On an NVIDIA Linux host, start the GPU image as described under [Isolated deployment](#isolated-deployment), then run `docker compose exec lab python manage.py accelerate`. This code has no NVIDIA result yet. A [separate notebook](docs/BIL-005.md#nvidia) has. On an Apple M4, MPS and CoreML matched PyTorch, but MPS was slower than the CPU and CoreML was slower than ONNX Runtime with four CPU threads.

## Kubernetes

Docker Desktop hosts a single-node kind cluster. The [manifest](kubernetes/lab.yaml) creates a Deployment, an internal Service and a 1 GiB persistent volume claim. An init container seeds the trained models and initial records. The application stores subsequent changes on the volume. One replica and the Recreate strategy prevent concurrent writers during updates.

From the module directory, use the [cluster setup guide](kubernetes/README.md) to create a dedicated context and load the CPU image. With that context selected, run the following commands.

```sh
kubectl --context kind-biovision apply -f kubernetes/lab.yaml
kubectl --context kind-biovision rollout status deployment/biovision
kubectl --context kind-biovision get pods,svc,pvc
kubectl --context kind-biovision port-forward --address 127.0.0.1 service/biovision 18742:8000
```

Open http://127.0.0.1:18742 while forwarding is active. Restart forwarding after replacing the pod. For a live check, run `python3 tests/live_cpu.py http://127.0.0.1:18742` in another terminal. It creates a benchmark and verifies the exported report. The [recorded Kubernetes run](docs/kubernetes-run.json) contains CPU measurements on synthetic spectra. Deleting the cluster can destroy its local volume.

## Google Cloud Run

Cloud deployment is deferred. The proposed private service runs the CPU container directly on Cloud Run, independently of the local Kubernetes cluster. No cloud endpoint, billing activation or Google-hosted benchmark is claimed.

The [deployment notes](cloud-run/README.md) describe the separate build context and the proposed configuration. Access depends on Google Cloud IAM. The application has no built-in user accounts. Keep anonymous access disabled. The initial design uses one vCPU, 1 GiB of RAM and zero to one instance. The container filesystem is temporary. Export reports before shutdown. A durable shared store is required before scaling out.

Before deploying, verify project ownership, remaining credits, billing status and the costs of Cloud Run, Cloud Build and Artifact Registry. Scaling to zero does not guarantee a zero bill. Use synthetic data only.

## Run locally

For a fresh checkout, use the Docker Compose instructions below. If Python 3.12 and the dependencies are already available, run the following command from this directory and open http://127.0.0.1:18741.

```sh
./launch-local.sh
```

Open **Image analysis** and run the synthetic example. For a dataset, supply a headerless CSV of normalized reflectance triples or an 8-bit RGB PNG or TIFF whose channels contain registered 660, 730 and 850 nm bands. A standard color photograph is unsuitable. Use at most 4 MiB, 262,144 pixels or rows, and 1,024 pixels per side. Remove black pixels. Preview intensity scales to the maximum. Each CSV row is one spectrum in a single-column map. Exported predictions are flat in row-major order.

To adapt authorized upstream simulation vectors, run the following command and upload bands.csv. The importer accepts numeric three-element vectors or 63-element vectors on the original three-window grid. The application cannot verify instrument calibration.

```sh
./launch-local.sh import_spectra.py /path/to/simulation/*.npy > bands.csv
```

**Benchmarks** compares engines on a fixed test set independent of uploads. **Optimization lab** creates and validates one candidate at a time. Promote it in **Model registry**. Export full experiment records from **Reports**. The FastAPI schema is at /docs. Use a single local process. There is no multi-user authentication.

## Isolated deployment

From a clean checkout with a functioning Docker daemon, use one of these alternatives. Stop any previous server on port 18741 first. Compose configuration validated locally. CPU image validated on local Kubernetes. GPU build unverified. See [Kubernetes](kubernetes/README.md).

```sh
docker compose up --build
# NVIDIA Linux host with compatible drivers and NVIDIA Container Toolkit
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

The GPU target replaces CPU PyTorch and ORT. Native TensorRT libraries are external prerequisites for the optional TensorRT execution provider. No standalone TensorRT engine is shipped. CPU pins are in requirements.txt. Linux platform packages, the image base and additional GPU dependencies are not fully locked. For an isolated Linux development environment with Python 3.12 and libgomp, use the CPU Dockerfile dependency steps. Prebuilt React 18.3.1 assets are local. To regenerate lab.js, make TypeScript 5.8.3 available to Node and run `node frontend/build.cjs`. Transpilation does not check types.

## Reproduce

Run from the module root. The first command uses temporary model copies. Training and conversion below add candidates to the local registry and leave the active models unchanged. Stop the web server first, because only one job can run at a time. Inside Docker replace ./launch-local.sh with python.

```sh
./launch-local.sh -m unittest discover -s tests -v
./launch-local.sh spectral.py
./launch-local.sh engines.py
./launch-local.sh measure.py
./launch-local.sh optimize_pre.py
./launch-local.sh image_bench.py
```

With a live server, Chrome and Playwright available to Node, run `node tests/browser.cjs`. This regenerates screenshots, converts the fused graph, promotes it, rolls it back, creates a benchmark and downloads its export. The repository-level workflow `.github/workflows/inference-lab.yml` runs the CPU container checks on pushes to main and on pull requests that touch this module. It does not run the browser workflow or any GPU engine.

## Results

Recorded before the validation step was added to post-processing timing. Apple M4, 16 GiB, macOS arm64, Python 3.12.15, PyTorch 2.7.1, ONNX Runtime 1.22.0. [Initial measured batch of 1,024](experiments/c8d7ad40dacc4f8ca4ec56f9d0bb3abd.json). Times in milliseconds. MAE in fractional units on 4,096 held-out synthetic labels.

| CPU engine | Median | P95 | P99 | Mean pipeline | Spectra/s | MAE |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch | .07221 | .07275 | .07329 | .11893 | 8,609,869 | .040384 |
| XGBoost | .75410 | .77814 | .86368 | .79250 | 1,292,119 | .040664 |
| ONNX | .03485 | .04064 | .04796 | .07147 | 14,327,361 | .040384 |
| ONNX fused | .03429 | .03780 | .04330 | .06962 | 14,708,594 | .040384 |
| ONNX INT8 | .04663 | .04731 | .04765 | .08098 | 12,645,472 | .040490 |

ONNX FP32 was consistently faster than eager PyTorch in the 1,024-spectrum runs. The small difference between FP32 ONNX variants reversed on repeat runs. INT8 increased MAE and ran slower than FP32 ONNX. The 6,497-byte QDQ graph also exceeds the 5,581-byte plain graph. Quantization metadata and rescaling can outweigh savings in a network this small. No GPU measurements are available.

![Benchmark repeat](docs/benchmarks.png)
![Overview](docs/overview.png)

## Engineering summary

FastAPI serves React and TypeScript, exposes in-memory inference, and serializes model changes and benchmarks. NumPy applies L1 normalization, negative log, L2 normalization and fixed rescaling. A 3–32–32–1 ReLU MLP learns a sigmoid fraction by minimizing squared error. The tree comparison uses native XGBoost. ONNX exports support dynamic batches, extended graph optimization and calibrated static INT8. Each run stores timings, quality and the exact identity of its models, data, processing, code and environment. See the architecture note for assumptions and thresholds.

Credit belongs to the original [DeepVision](https://github.com/paulopotapov/DeepVision) and [geralmedrobots](https://github.com/geralmedrobots) contributors for the upstream imaging ecosystem and three-band convention. This independent module contains freshly trained weights. React and ReactDOM retain their [MIT notice](frontend/REACT-LICENSE.txt).
