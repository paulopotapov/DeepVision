# Development log and cleanup

## Execution sequence

1. Audited macOS arm64, Apple M4, 16 GiB, existing Python 3.12.15, Docker CLI, Node 24, Chrome and five upstream repositories. Docker socket timed out, followed by HTTP 500. No NVIDIA device.
2. Resolved dependencies into temporary workspace files. Trained MLP. Switched XGBoost from its scikit-learn wrapper to native Booster after a missing dependency. Reran both trainings. Best MLP validation MAE .04150648.
3. Exported ONNX, optimized graph and static INT8. ORT warned about optional preprocessing before quantization. Checker and numerical gates passed. Profiled CPU and measured an alternative normalization path.
4. Implemented API and browser interface. A live benchmark POST initially returned 422 because integer literals rejected query strings. Corrected parsing and added regression coverage. Fixed static asset resolution after an interrupted-run recovery test changed directories. Checked cross-origin rejection and failure paths.
5. Validated both Compose configurations. Docker build and Compose build failed at daemon connection. No successful container build, CI run or remote deployment.
6. Tested one upstream simulation vector. Fixed dark visualization by scaling preview only. Reran Chrome and unit tests after changes. Eight passed, NVIDIA test skipped. Expected exceptions in logs come from deliberate fault injection. Screenshots, additional benchmark repeats and JSON records retained.

## Resources

- outputs/inference-lab contains all project files listed in the engineering report. outputs/inference-lab.zip contains a portable copy excluding temporary runtime files. No system package installation, global configuration change, remote write, paid resource or persistent background registration.
- The sibling workspace work/ directory holds read-only GitHub tree snapshots, source excerpts, one public NPY vector and converted CSV, resolution files and logs, temporary React and TypeScript downloads, screenshot thumbnails, wheel downloads and unpacked libraries. requirements.txt records the 36 Python distributions. Existing Python, uv, pip download, Node, Chrome, Playwright and Docker CLI were used. Libraries are imported by path. The launcher points XGBoost to PyTorch's bundled libomp on this Mac.
- External reads used GitHub API and raw public files, Python package indexes and jsDelivr for React/ReactDOM 18.3.1 and TypeScript 5.8.3. No uploaded user data was sent. Headless Chrome test instances closed. Only the local Uvicorn process is intended to remain running at 127.0.0.1 port 18741. No Docker services or volumes were successfully launched.
- To stop a foreground launch, press Control-C. For the workspace server, inspect `lsof -nP -iTCP:18741 -sTCP:LISTEN` and send TERM only to the matching lab process. The final launch used PID 40962. Check the current process identity before stopping it.
- After stopping, remove this task's work/libs and work/wheels to reclaim about 830 MiB if local relaunch is no longer needed. Other task-specific scratch files can also be removed. Removing the project and archive deletes their contained records, screenshots and weights. Back up any new experiments first. If subsequently launched with Docker, use `docker compose down` and optionally `docker compose down -v --rmi local` to discard project volumes and local images.
7. Recovered Docker Desktop, built the Linux CPU image, passed eight tests with one GPU skip and deployed to kind. See [local Kubernetes](../kubernetes/README.md) for updated resources, access and cleanup. The earlier failed builds are historical.
