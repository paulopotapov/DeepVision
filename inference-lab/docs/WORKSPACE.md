# Image inference workspace (UI preview)

The standalone workspace at `/workspace/` is intentionally isolated from the
existing React laboratory (including its pending GPU/acceleration work). Open
the **Image workspace** link in the existing application or visit
`http://127.0.0.1:18741/workspace/` after starting the lab normally.

- The default vascular phantom is a deterministic spatial pattern of synthetic
  optical parameters, using the illustrative reflectance coefficients and
  wavelength dependence in `spectral.optics`. It is not a photograph, measured
  tissue, a physical phantom, or a clinical validation. No MCX data are used.
- The browser makes an RGB PNG (channels are 660, 730, 850 nm; not camera
  colors) and submits it to the existing `/api/infer/{engine}?fmt=image`.
  The estimated saturation map is the model's actual returned output.
  The false-color display uses the normalized input preview with a fixed
  channel mapping. It should not be mistaken for an ordinary RGB photograph.
- ROI rectangles are linked across both images. Region saturation and spatial
  standard deviation come from the returned map; the latter is **not**
  predictive uncertainty. The plotted reflectance is approximate because
  the API returns normalized 8-bit values plus a peak scale, not the full
  decoded float cube. The region OOD share comes from the API flags when
  available. OOD flags never establish clinical safety.
- Model comparison uses only the last completed benchmark from the API and
  is explicitly separate from the current image. It is empty until a
  benchmark exists. The CPU benchmark button uses only available CPU engines.
- An optional local image/CSV upload requires an explicit no-patient-data
  checkbox. Very long CSV previews are limited to 8192 pixels on one side. The app cannot verify that declaration. Do not upload personal
  or unauthorized material.
- Export contains the full inference response, actual model provenance,
  source metadata, ROI bounds and derived summaries. Do not distribute
  exports of input data unless permitted. The phantom can be reconstructed
  from its generator version and seed; the response carries the input hash.
- This is a separate UI preview, not a change to the API, trained models,
  registry, scientific protocol, or GPU validation. The existing lab remains
  available at `/`.

## Verification

From inference-lab with the server running at the usual port and Playwright
available (as for tests/browser.cjs):

```sh
node --check frontend/workspace/workspace.js
node tests/workspace-unit.cjs
node tests/workspace-browser.cjs http://127.0.0.1:18741
```

Set `BIOVISION_WORKSPACE_SHOT=docs/workspace.png` to take an actual screenshot
after inference. Do not claim that a design reference, fixture or unvalidated
backend is the real product. Review and test on the GPU work's final branch
before integrating; do not overwrite its frontend files.
