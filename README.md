# DeepVision

DeepVision is a wound imaging project: capturing wound photographs, annotating them, and studying how to estimate tissue oxygenation from images. Parts of the code call it BioVision. This repository brings its software together in one place.

| Folder | What it is | Main technologies |
| --- | --- | --- |
| [deepvision-capture](https://github.com/geralmedrobots/deepvision) | Desktop app that photographs wounds at a set distance and marks their areas | Python, OpenCV, Tkinter, Intel RealSense |
| [deepvision-annotation](https://github.com/geralmedrobots/BioVision-ComentarioEspecialista) | Desktop app for specialists to review and annotate wound images | Python, OpenCV, Tkinter |
| [deepvision-oxygenation](https://github.com/geralmedrobots/290626_xgb) | Simulates light in skin and trains models that map oxygen saturation from three-band images | Python, Monte Carlo (PMCX), XGBoost |
| [deepvision-optics-research](https://github.com/geralmedrobots/MCX_XGBOOST) | Earlier skin optics simulations and model experiments | Python, Monte Carlo (MCX), XGBoost |
| [inference-lab](inference-lab/) | Compares trained spectral regressors and inference engines on synthetic data | PyTorch, XGBoost, ONNX Runtime, FastAPI, React, Docker, Kubernetes |

The first four folders link to upstream repositories. The inference lab is maintained in this repository.

### BioVision Inference Lab

The [local Kubernetes deployment](inference-lab/README.md#kubernetes) passed CPU inference, browser and report persistence checks. The [Google Cloud Run configuration](inference-lab/README.md#google-cloud-run) was built locally. Cloud deployment is deferred. Research use only.
