# Architecture and audit

## Read-only repository review

Public GitHub trees and selected source files were inspected. No upstream writes, checkouts, patient images or deserialization of Joblib objects. No clear project license file was found in the five trees. Public visibility alone does not establish redistribution permission.

| Source at inspected commit | Observed implementation |
|---|---|
| [DeepVision](https://github.com/paulopotapov/DeepVision/tree/c663fe9bdfa95c8d49c1b094930ddf57cb06561f) | .gitmodules links capture, annotation, oxygenation and optics projects |
| [Capture](https://github.com/geralmedrobots/deepvision/tree/a908b59c5bfd0ca5589bae4fa67f916a5242e05e) | Python camera pipeline, webcam setup and depth ROI handling |
| [Annotation](https://github.com/geralmedrobots/BioVision-ComentarioEspecialista/tree/c3da67125d8beb48110f9e37fc0672ed06f96761) | Annotation controller, ROI editor and session state |
| [Optics](https://github.com/geralmedrobots/MCX_XGBOOST/tree/1a3da6cd1f257e5b0ed8d1957d589842840bd5e9) | Optical absorption tables, dataset module, QE CSV and skin Joblib artifacts |
| [290626_xgb](https://github.com/geralmedrobots/290626_xgb/tree/145c956cacf438cb025468f9a8bf00f00e32d26d) | PMCX simulation workflow, manifests, 63-value NPY spectra, Gaussian band reduction, TIFF mapping, Joblib models and shift analysis |

One public synthetic vector from outputs/simulations/my_63band_run/000000.npy passed through the importer and running API. The adapter weights all wavelengths by normalized Gaussians of sigma 10 nm centered at 660, 730 and 850 nm. Each window spans ±20 nm in 2 nm steps. No upstream validation cohort was established. The smoke test says nothing about accuracy on that distribution. The independent tree baseline does not reproduce an upstream checkpoint.

## Assumptions and objective

The simulator approximates attenuation with R = A (λ/730)^p exp(−d [s u + (1−s) v]) + ε. Relative coefficients u=(.12,.18,.42), v=(1.2,.43,.28) illustrate differing absorber responses. They are illustrative, uncalibrated values. Draw s uniformly in [.2,1], depth d in [.35,1.3], A in [.5,.95], p in [−.45,.05] and independent zero-mean Gaussian noise of standard deviation .003. Clip to [.001,1]. This simplification omits multiple scattering and detailed camera response. It tests regression and runtime behavior only.

Synthetic independent draws use NumPy seeds 42/43/44 for 32,768 training, 4,096 validation and 4,096 test spectra. No fitted normalization statistics. The feature function computes a = −log(R / sum(R) + 1e−8), then 10(a / ||a||₂ − .57). The fixed affine adjustment and epsilon differ from upstream. Adam at .004, batch 512, 45 epochs, torch seed 42. Select minimum validation MAE. MSE trains the MLP. XGBoost squared loss uses depth 5, 120 rounds and eta .09. MAE is the average absolute residual and RMSE is the square root of mean squared residual, both on post-processed predictions. Raw counterparts are recorded separately, as defined in the [README](../README.md#prediction-semantics). Synthetic image fields serve visualization and throughput tests only.

## Conversion, timing and GPU design

Export dynamic batch ONNX opset 17. Plain ORT disables graph rewrites. Extended optimization serializes a separate graph. Static signed INT8 QDQ uses per-channel weights and 16 calibration batches of 128 from the training seed. Run the ONNX checker and validation on every candidate. Promotion is a separate step, described in the [registry design](BIL-003.md). Maximum absolute raw prediction difference against PyTorch must be ≤1e−5 FP32 CPU, .06 INT8, .01 CUDA half or .001 other GPU. Allowed increase in post-processed MAE ≤.003. These engineering tolerances carry no clinical meaning. The independent tree has no equivalence gate. Quantization-aware training, pruning and distillation were deferred because the tiny model already spends substantial time outside dense computation.

Five warm-ups and 50 trials use the same prefix of seed 44 at each batch size. Cache-hot single-process execution with OMP and OpenBLAS limited to one thread, ORT intra-op one. Raw rows in milliseconds contain feature extraction, prediction, post-processing (output validation and clipping) and their combined elapsed time using perf_counter_ns. Throughput divides batch size by mean combined time. Loading is separate. Accuracy evaluates every test sample with the selected batch. Process RSS is a snapshot, not per-model peak. Results vary with frequency, contention and order. Image throughput includes PNG decoding, loading, optimized normalization, prediction and list construction in memory. HTTP, JSON serialization and browser rendering are excluded.

[CPU profile](profile.txt) attributes 45.34% of sampled self time to normalization and 34.96% to clamp_min at batch 1,024. Column additions and an einsum norm reduce repeated array reductions. [Paired inputs](preprocessing.json) show median 105,959 to 57,374.5 ns per 4,096 spectra, 10 warm-ups and 200 observations per implementation. Maximum absolute feature difference was zero here. Image analysis uses this path. Engine benchmarks retain the reference implementation.

GPU selection requires CUDA availability. Torch transfers inputs to model dtype and device and returns host predictions. ORT requests the specific provider, disables CPU fallback and checks provider ordering. Runtime dependency failures remain possible. TensorRT is an ORT provider path only. GPU timing includes host transfers and synchronization. nvidia-smi samples device 0, including other processes. Torch peak allocation covers Torch CUDA paths only. No NVIDIA driver, CUDA runtime, Nsight, stream overlap, kernel timings, GPU bandwidth or memory reuse measurements were available here. No custom GPU kernel is justified by CPU profiling. Validate on a compatible Linux host before any performance claim.

The local process uses a lock, bounded input sizes and synchronous worker calls. Concurrent experiments return 409. Status remains pollable. Records transition from running to passed or failed via atomic replacement. Startup marks stale runs interrupted. Do not run multiple workers against one directory. A file lock extends the same rule to command-line jobs on that directory. Model versions, promotion and rollback are described in the [registry design](BIL-003.md). Research datasets, splits and studies follow the [research protocol](BIL-004.md). There is no durable distributed queue or clinical privacy certification.
