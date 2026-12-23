# Local Kubernetes CPU deployment

Docker Desktop runs a dedicated kind cluster (kind 0.33, Kubernetes 1.37, Linux ARM64). The built image biovision:cpu-v1 uses the CPU stage. Eight container tests passed, one NVIDIA test skipped. pip check passed. A browser run and a live five-engine test both succeeded. See [raw run](../docs/kubernetes-run.json).

The standalone Mac app and cluster keep separate data. The cluster uses a single replica, Recreate updates and a 1 GiB PVC. Keep a single writer until the file store and lock are replaced. Probe Host headers match the application's local host policy. No public endpoint or registry upload.

For a new isolated environment with Docker, kind and kubectl, from this module directory:

```sh
export KUBECONFIG="$(mktemp -d)/config"
docker build --target cpu -t biovision:cpu-v1 .
docker run --rm biovision:cpu-v1 python -m unittest discover -s tests -v
kind create cluster --name biovision --wait 120s
kind load docker-image biovision:cpu-v1 --name biovision
kubectl apply -f kubernetes/lab.yaml
kubectl rollout status deployment/biovision
kubectl port-forward --address 127.0.0.1 service/biovision 18742:8000
# In another terminal
python3 tests/live_cpu.py http://127.0.0.1:18742
```

Keep the generated kubeconfig private. To stop resources temporarily, stop the port forward and run `docker stop biovision-control-plane`. Deleting the cluster destroys local PVC contents. After exporting results, use `kind delete cluster --name biovision` with the dedicated KUBECONFIG above. Remove the image with `docker image rm biovision:cpu-v1` when unused. The node image and build cache may be shared.
