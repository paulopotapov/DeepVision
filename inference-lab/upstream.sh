#!/bin/sh
# Import the upstream Monte Carlo data and run the BIL-004 study on it.
# Usage: upstream.sh OXYGENATION_CHECKOUT OPTICS_CHECKOUT, from the folder that holds models/ and experiments/.
# The data have no license file. They are read from local checkouts and must not be redistributed.
set -eu
code="$(cd "$(dirname "$0")" && pwd)"
runs="$1/outputs/simulations"
grids="$2/xgboost_skin"
python="${PYTHON:-python3}"
add() {
  "$python" "$code/manage.py" import "$@" --kind simulated --non-patient \
    --authorization "Public repository without a license file. Read for local research, not redistributed"
}
one="github.com/geralmedrobots/290626_xgb, outputs/simulations"
two="github.com/geralmedrobots/MCX_XGBOOST, xgboost_skin"
# Training sources
add mcx-integrated pmcx-run "$runs/not_vary_only_250" "$runs/not_vary_only_500" "$runs/not_vary_only_1000" --source "$one. Integrated surface return. Mean bands match my_63band_run, so no camera response is apparent"
add mcx-detectors mcx-grid "$grids/qe_dataset" --source "$two/qe_dataset. Detector counts with quantum efficiency"
# External sets, simulated in separate runs
add mcx-integrated-repeat pmcx-run "$runs/not_vary_only" --source "$one/not_vary_only"
add mcx-integrated-fixed pmcx-run "$runs/qe_and_shot" --source "$one/qe_and_shot. Only saturation varies"
add mcx-integrated-63band pmcx-run "$runs/my_63band_run" --source "$one/my_63band_run. 63 wavelengths, reduced on import"
add mcx-detectors-repeat mcx-grid "$grids/qe_samples" --source "$two/qe_samples"
add mcx-detectors-shot mcx-grid "$grids/shot_noise" --source "$two/shot_noise. Quantum efficiency and photon noise"
add mcx-detectors-raw mcx-grid "$grids/no_fat" --source "$two/no_fat. Mean bands times quantum efficiency match qe_dataset, so none was applied"
# Contains copies of mcx-detectors, so the study has to refuse this combination
add mcx-detectors-union mcx-grid "$grids/qe_and_shot" --source "$two/qe_and_shot"
refused="$("$python" "$code/manage.py" study --train mcx-detectors --external mcx-detectors-union 2>&1 || true)"
echo "$refused" | tail -n 1
case "$refused" in
  *"Data leakage: 5000 of 6000"*) ;;
  *) echo 'Leakage was not detected' >&2; exit 1 ;;
esac
"$python" "$code/manage.py" study --train synthetic-study mcx-integrated mcx-detectors \
  --external mcx-integrated-repeat mcx-integrated-fixed mcx-integrated-63band mcx-detectors-repeat mcx-detectors-shot mcx-detectors-raw
