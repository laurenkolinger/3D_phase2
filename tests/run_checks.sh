#!/bin/bash
# The VOYAGER 2 checks. `quick` runs the unit tests in under two minutes; `full`
# runs the whole suite. Neither starts Metashape, takes a graphics card, reaches
# the network or reads real data: the fake executable in tests/fake_metashape/
# stands in for Metashape, and every path a test writes is under pytest's own
# temporary folder.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="${VICARIUS_MODULE_PYTHON:-${VOYAGER2_TEST_PYTHON:-/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python}}"
level="${1:-quick}"
if [ "$#" -gt 0 ]; then
    shift
fi

export CUDA_VISIBLE_DEVICES=""
export VICARIUS_GPU_BYPASS=1
cd "$here"

case "$level" in
    quick)
        "$python" -B tests/test_house_rules.py
        "$python" -B -m pytest -q -p no:cacheprovider \
            tests/test_cli_contract.py tests/test_module_yaml_argv.py tests/test_code_rules.py \
            tests/test_config_and_state.py tests/test_pure_modules.py tests/test_locations_resolve.py \
            tests/test_sketchfab_key.py tests/test_sketchfab_gate.py tests/test_code_record.py \
            tests/test_no_terminal_wait.py tests/test_no_share_names.py "$@"
        ;;
    full)
        "$python" -B tests/test_house_rules.py
        "$python" -B -m pytest -q -p no:cacheprovider tests "$@"
        ;;
    *)
        echo "usage: tests/run_checks.sh quick|full [pytest arguments]" >&2
        exit 2
        ;;
esac
