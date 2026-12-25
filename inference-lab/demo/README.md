# Portfolio demo

`index.html` is one self-contained page that shows BioVision Inference Lab without a server. Open it in a browser. Only the font is loaded from the network, and the page works without it. It is separate from the full application and changes nothing in it.

![Demo](screenshot.jpg)

## What is real and what is simulated

| Part | Origin |
| --- | --- |
| Picture under "View" | A real photograph of a normal retina, `photos/retina.jpg`, cropped. It is an ordinary colour picture without oxygen data, and the models never read it. Source: [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg), Mikael Häggström, CC0 1.0 (no credit required), copied from scikit-image 0.25.2 |
| Three bands and true oxygen | Simulated. `phantoms.py` takes the position of the vessels from the photograph and assigns the oxygen values, and `spectral.optics` turns them into three bands. No oxygen is measured from the photograph |
| Oxygen maps, regions, charts and errors | Computed in the browser from the shipped FP32, INT8 and XGBoost weights |
| CPU and GPU choice | Real. JavaScript on one CPU thread, or a WebGL 2 shader on the graphics hardware. The GPU is offered only if it agrees with the CPU to within 0.001. A software renderer is named as such |
| Inference engines and test errors | Records in `../experiments`, measured by the full application on an Apple M4 CPU |
| NVIDIA Tesla T4 table | Record of 2026-12-24 in `t4.json`: the shipped models, measured by a notebook on Kaggle with its own code. The build checks the model hashes. It does not validate the NVIDIA engines of the application, and the page does not let anyone choose CUDA |

The phantoms come from the same simulator as the training data, so the errors shown are optimistic. See [BIL-004](../docs/BIL-004.md).

## Rebuild and check

```sh
python3 -m venv env && env/bin/pip install -r requirements.txt onnxruntime
env/bin/python build.py          # writes index.html
env/bin/python check.py          # compares every pixel with ONNX Runtime and XGBoost
node capture.mjs OUTPUT_FOLDER   # measures this computer and takes the screenshots
```

`check.py` needs Node with Playwright. `capture.mjs` needs Node 22 and Chrome. If `device.json` from `capture.mjs` is placed here, the next build shows it as a recorded measurement until the visitor measures their own computer.
