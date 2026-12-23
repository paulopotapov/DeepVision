#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"
export KUBECONFIG="$PWD/../../../work/bio.kubeconfig"
if curl -fsS http://127.0.0.1:18742/api/status | grep -q '"models"'; then
  open http://127.0.0.1:18742
  exit
fi
docker desktop start --timeout 120
docker start biovision-control-plane >/dev/null
for attempt in {1..60}; do
  kubectl --context kind-biovision get service biovision >/dev/null 2>&1 && break
  sleep 2
done
kubectl --context kind-biovision rollout status deployment/biovision --timeout=150s
kubectl --context kind-biovision port-forward --address 127.0.0.1 service/biovision 18742:8000 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for attempt in {1..30}; do
  kill -0 "$pid" || exit 1
  if curl -fsS http://127.0.0.1:18742/api/ready >/dev/null 2>&1; then
    open http://127.0.0.1:18742
    wait "$pid"
    exit
  fi
  sleep 1
done
exit 1
