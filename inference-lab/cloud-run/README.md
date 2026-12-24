# Google Cloud Run preparation

Status — tested locally on ARM64 before the model registry was added. The current file list and patch were checked by starting the server outside a container. Deployment and remote validation are pending. No cloud resources are needed for the following checks.

From the inference-lab directory, prepare a minimal context without experiment history, user uploads, credentials or Kubernetes configuration. Use the CPU Dockerfile here because the main Dockerfile ends with a GPU stage.

```sh
context=$(mktemp -d)
cp -R frontend models requirements.txt acceleration.py datasets.py engines.py import_spectra.py optimize_pre.py provenance.py registry.py reproduce.py research.py spectral.py server.py "$context/"
# Local model history stays local. The service starts its own from the shipped models
rm -rf "$context/models/registry"
cp cloud-run/Dockerfile "$context/"
patch "$context/server.py" < cloud-run/server.patch
docker build -t biovision:gcp "$context"
docker run --rm -p 127.0.0.1:8080:8080 biovision:gcp
```

In another terminal, check readiness and synthetic inference.

```sh
curl -fsS http://127.0.0.1:8080/api/ready
curl -fsS -X POST http://127.0.0.1:8080/api/infer/torch -o /dev/null
```

## Future deployment checklist

1. Confirm the intended project, IAM permissions and billing limits. Check [trial eligibility](https://cloud.google.com/free/docs/free-cloud-features) and [Cloud Run pricing](https://cloud.google.com/run/pricing). A student Gemini subscription does not establish a Cloud Billing balance.
2. Build for the target Linux architecture from the prepared directory. Use a private Cloud Run service in europe-west1 with IAM authentication required, one CPU, 1 GiB memory, zero minimum instances and one maximum instance. Use port 8080. Source deployment can also consume Cloud Build and Artifact Registry resources.
3. Check that unauthenticated requests are denied. Use the authenticated Google Cloud CLI service proxy on localhost port 8080 for browser access. Host and origin checks in the patch support that proxy. They do not authenticate users.
4. Repeat the synthetic inference and export checks in the deployed service. Record remote performance separately. Instance replacement discards changes to models and reports. The Kubernetes volume stays on the local cluster.
5. After the experiment, review the service, stored images, build artifacts and any associated charges. Delete only resources created for this experiment.
